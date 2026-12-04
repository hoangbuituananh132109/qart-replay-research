"""BF16 chronological SFT using the exact previous QAT update implementation."""
import gc
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from qart.core import read_json,atomic_json,put_immutable,append_jsonl
from qart.policy import MasterAdam,completion_logprobs,sft_loss
from qart.sft_data import load_selected
from qart.sft_trainer import update_sft,SFTMonitor
from qart.trainer import rng_state,set_rng,checkpoint_state
from qat_support import snapshot_state,restore_state


def train(folder):
    root=folder.parent.parent
    manifest=read_json(folder/'manifest.json')
    cfg={**manifest['config'],'max_wall_seconds':3300,'run_budget_usd':9.,'all_in_usd_per_hour_ceiling':9.}
    source=root/'runs'/manifest['source_run'];initial=Path(manifest['initial_checkpoint'])
    monitor=SFTMonitor(folder,lambda:None,cfg)
    result={'status':'STARTED','kind':'MATCHED_RUNTIME_BF16_CHRONOLOGICAL_SFT','config':cfg}
    try:
        random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed']);torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        generator=torch.Generator(device='cuda').manual_seed(cfg['seed']+1000)
        monitor.update('load_original')
        model=AutoModelForCausalLM.from_pretrained(initial,local_files_only=True,torch_dtype=torch.bfloat16,
                                                  attn_implementation='sdpa').cuda().eval()
        model.config.use_cache=False;model.config.attention_dropout=0.
        for module in model.modules():
            if isinstance(module,torch.nn.Dropout):module.p=0.
        assert all(p.dtype==torch.bfloat16 for p in model.parameters())
        assert not any('quantizer' in n for n,_ in model.named_modules())
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.train()
        saved=snapshot_state(model);saved_rng=rng_state(generator)
        smoke_rows=[]
        for row in load_selected(source,manifest['batches'][0])[:2]:
            smoke_rows.append({**row,'completion_token_ids':row['completion_token_ids'][:128],
                               'completion_loss_mask':row['completion_loss_mask'][:128]})
        optimizer=MasterAdam(model,cfg['learning_rate'],tuple(cfg['adam_betas']),cfg['adam_eps'])
        monitor.update('smoke_gradient')
        total=sum(len(r['completion_token_ids']) for r in smoke_rows)
        for row in smoke_rows:
            lp=completion_logprobs(model,row['prompt_token_ids'],row['completion_token_ids'],cfg['logit_chunk_size'])
            sft_loss(lp,torch.tensor(row['completion_loss_mask'],device='cuda'),total).backward()
        gradients={}
        for name in ('model.layers.0.self_attn.q_proj.weight','model.layers.0.mlp.down_proj.weight'):
            p=dict(model.named_parameters())[name]
            assert p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)>0
            gradients[name]={'norm':float(p.grad.float().norm()),'nonzero':int(torch.count_nonzero(p.grad))}
        info=optimizer.step(cfg['learning_rate'],cfg['max_grad_norm'])
        assert info['grad_norm']>0 and info['bf16_elements_changed']>0
        del optimizer
        model.zero_grad(set_to_none=True);restore_state(model,saved);set_rng(saved_rng,generator)
        del saved;gc.collect();torch.cuda.empty_cache()
        optimizer=MasterAdam(model,cfg['learning_rate'],tuple(cfg['adam_betas']),cfg['adam_eps'])
        assert len(optimizer.opt.state)==0
        atomic_json(folder/'smoke.json',{'status':'PASS','gradients':gradients,'optimizer':info,
                    'exact_initial_weights_and_buffers_restored':True,'rng_restored':True,'fresh_optimizer':True})
        print('MATCHED_SMOKE_PASS',json.dumps(info),flush=True)
        consumed,tokens=0,0
        for batch in manifest['batches']:
            step=batch['source_step'];rows=load_selected(source,batch)
            lr=cfg['learning_rate']*min(step/cfg['warmup_steps'],1.)
            info=update_sft(model,optimizer,rows,cfg,folder,step,monitor,lambda:None,lr)
            consumed+=len(rows);tokens+=batch['tokens']
            info.update(optimizer_steps=step,consumed_records=consumed,trained_tokens_total=tokens,
                        source_step=step,source_behavior_sha256=batch['behavior_sha256'],
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,utc=time.time())
            put_immutable(folder/'sft_steps'/f'{step:04d}.UPDATED.json',info)
            append_jsonl(folder/'metrics.jsonl',info)
            monitor.update('sft_step_complete',step=step,optimizer_steps=step,last_metrics=info)
            print('MATCHED_STEP',json.dumps(info),flush=True)
            if step in (25,50):
                monitor.update('checkpoint',step=step)
                append_jsonl(folder/'checkpoint_metrics.jsonl',checkpoint_state(model,optimizer,generator,folder,step,consumed,cfg,lambda:None))
        assert (consumed,tokens)==(1845,868424)
        result.update(status='TRAIN_COMPLETE',optimizer_steps=50,consumed_records=consumed,completion_tokens=tokens,
                      wall_s=time.monotonic()-monitor.start,no_training_generation=True)
        atomic_json(folder/'train_report.json',result);monitor.update('train_complete',step=50)
    except BaseException as exc:
        import traceback
        result.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc())
        atomic_json(folder/'train_failure.json',result);monitor.update('FAIL',status='FAIL',error=repr(exc));raise
    finally:monitor.done.set();monitor.thread.join(timeout=10)


if __name__=='__main__':train(Path(sys.argv[1]))
