"""Exactly one chronological SFT pass with vendor NVFP4 QDQ and STE."""
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint
from transformers import AutoModelForCausalLM,AutoTokenizer
from qart.core import read_json,atomic_json,put_immutable,sha256,append_jsonl
from qart.policy import MasterAdam,completion_logprobs,sft_loss
from qart.sft_data import load_selected
from qart.sft_trainer import update_sft,SFTMonitor
from qart.trainer import rng_state,set_rng
from qat_support import snapshot_state,restore_state,freeze_calibration


def buffer_digest(model):
    digest=hashlib.sha256()
    for name,value in model.named_buffers():
        if '_amax' in name or 'pre_quant_scale' in name:
            digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def checkpoint(model,optimizer,generator,folder,step,cfg):
    start=time.monotonic(); path=folder/'checkpoints'/f'step_{step:04d}'
    path.mkdir(parents=True,exist_ok=False)
    mto.save(model,path/'modelopt_model.pt')
    torch.save({'step':step,'config':cfg,'optimizer':optimizer.state_dict(),'rng':rng_state(generator)},
               path/'training_state.pt')
    put_immutable(path/'COMPLETE.json',{'step':step,'checkpoint_s':time.monotonic()-start,
        'restore':'mto.restore(original HF model, modelopt_model.pt); restore MasterAdam/RNG from training_state.pt',
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in path.iterdir() if p.is_file()}})
    return {'step':step,'wall_s':time.monotonic()-start,'path':str(path)}


def train(folder):
    root=folder.parent.parent
    manifest=read_json(folder/'manifest.json'); calibration=read_json(folder/'calibration_manifest.json')
    cfg={**manifest['config'],'max_wall_seconds':3300,'run_budget_usd':9.,'all_in_usd_per_hour_ceiling':9.}
    source=root/'runs'/manifest['source_run']; initial=Path(manifest['initial_checkpoint'])
    monitor=SFTMonitor(folder,lambda:None,cfg)
    result={'status':'STARTED','kind':'NVFP4_QDQ_STE_CHRONOLOGICAL_SFT','config':cfg}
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
        names_before={name:tuple(p.shape) for name,p in model.named_parameters()}
        def calibrate(current):
            with torch.inference_mode():
                for i,row in enumerate(calibration['calibration']):
                    current(input_ids=torch.tensor([row['input_ids']],device='cuda'),use_cache=False)
                    if (i+1)%16==0:
                        monitor.update('calibration',calibrated=i+1,total=128)
                        print('QAT_CALIB',i+1,'/128',flush=True)
        monitor.update('initialize_nvfp4')
        import copy
        quant_cfg=copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
        atomic_json(folder/'resolved_quant_config.json',quant_cfg)
        model=mtq.quantize(model,quant_cfg,calibrate)
        inventory=freeze_calibration(model)
        active=[r for r in inventory['inventory'] if r['enabled']]
        assert sum(r['name'].endswith('weight_quantizer') for r in active)==196
        assert sum(r['name'].endswith('input_quantizer') for r in active)==196
        assert all(r['fake_quant'] and tuple(r['num_bits'])==(2,1) for r in active)
        assert names_before=={name:tuple(p.shape) for name,p in model.named_parameters()}
        assert all(p.dtype==torch.bfloat16 for p in model.parameters())
        atomic_json(folder/'quantizer_inventory.json',inventory)
        # Calibration inserts quantizers but must not alter the original weights.
        from safetensors.torch import load_file
        original={}
        for shard in initial.glob('*.safetensors'):original.update(load_file(str(shard)))
        for name,p in model.named_parameters():assert torch.equal(p.detach().cpu(),original[name]),name
        del original
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.train()
        saved=snapshot_state(model); saved_rng=rng_state(generator)
        initial_buffers=buffer_digest(model)
        probes={};handles=[]
        # Observe actual vendor QDQ in one representative weight and activation.
        def hook(name):
            def observe(module,inputs,output):
                if name not in probes:
                    x=inputs[0].detach();y=output.detach()
                    probes[name]={'shape':list(x.shape),'changed':int(torch.count_nonzero(x!=y)),
                                  'max_abs_error':float((x-y).abs().max()),'grad_fn':str(output.grad_fn)}
            return observe
        for suffix in ('weight_quantizer','input_quantizer'):
            name='model.layers.0.self_attn.q_proj.'+suffix
            handles.append(dict(model.named_modules())[name].register_forward_hook(hook(suffix)))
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
        assert all(v['changed']>0 and v['max_abs_error']>0 for v in probes.values()) and len(probes)==2
        for h in handles:h.remove()
        del optimizer
        model.zero_grad(set_to_none=True);restore_state(model,saved);set_rng(saved_rng,generator)
        del saved;gc.collect();torch.cuda.empty_cache()
        assert buffer_digest(model)==initial_buffers
        optimizer=MasterAdam(model,cfg['learning_rate'],tuple(cfg['adam_betas']),cfg['adam_eps'])
        assert len(optimizer.opt.state)==0
        atomic_json(folder/'smoke.json',{'status':'PASS','qdq_forward':probes,'gradients':gradients,'optimizer':info,
                    'exact_initial_weights_and_buffers_restored':True,'rng_restored':True,'fresh_optimizer':True})
        print('QAT_SMOKE_PASS',json.dumps(info),flush=True)
        consumed,tokens=0,0
        for batch in manifest['batches']:
            step=batch['source_step'];rows=load_selected(source,batch)
            lr=cfg['learning_rate']*min(step/cfg['warmup_steps'],1.)
            info=update_sft(model,optimizer,rows,cfg,folder,step,monitor,lambda:None,lr)
            consumed+=len(rows);tokens+=batch['tokens']
            assert buffer_digest(model)==initial_buffers,'calibration state changed during QAT'
            info.update(optimizer_steps=step,consumed_records=consumed,trained_tokens_total=tokens,
                        source_step=step,source_behavior_sha256=batch['behavior_sha256'],
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,utc=time.time())
            put_immutable(folder/'sft_steps'/f'{step:04d}.UPDATED.json',info)
            append_jsonl(folder/'metrics.jsonl',info)
            monitor.update('qat_step_complete',step=step,optimizer_steps=step,last_metrics=info)
            print('QAT_STEP',json.dumps(info),flush=True)
            if step in (25,50):
                monitor.update('checkpoint',step=step)
                append_jsonl(folder/'checkpoint_metrics.jsonl',checkpoint(model,optimizer,generator,folder,step,cfg))
        assert (consumed,tokens)==(1845,868424)
        monitor.update('export_native_nvfp4',step=50)
        model.eval();model.config.use_cache=True
        with torch.inference_mode():export_hf_checkpoint(model,export_dir=str(folder/'nvfp4_checkpoint'))
        tokenizer=AutoTokenizer.from_pretrained(calibration['tokenizer'],local_files_only=True)
        tokenizer.save_pretrained(folder/'nvfp4_checkpoint')
        assert read_json(folder/'nvfp4_checkpoint/hf_quant_config.json')['quantization']['quant_algo']=='NVFP4'
        # Validate packed tensors without reading them all into memory.
        from safetensors import safe_open
        counts={}
        for shard in (folder/'nvfp4_checkpoint').glob('*.safetensors'):
            with safe_open(shard,framework='pt') as sf:
                for key in sf.keys():
                    dtype=sf.get_slice(key).get_dtype();counts[dtype]=counts.get(dtype,0)+1
        assert counts.get('U8')==196 and counts.get('F8_E4M3')==196
        result.update(status='TRAIN_COMPLETE',optimizer_steps=50,consumed_records=consumed,completion_tokens=tokens,
                      frozen_calibration_digest=initial_buffers,export_dtype_counts=counts,
                      wall_s=time.monotonic()-monitor.start,no_training_generation=True)
        atomic_json(folder/'train_report.json',result)
        monitor.update('train_complete',step=50)
    except BaseException as exc:
        import traceback
        result.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc())
        atomic_json(folder/'train_failure.json',result);monitor.update('FAIL',status='FAIL',error=repr(exc));raise
    finally:monitor.done.set();monitor.thread.join(timeout=10)


if __name__=='__main__':train(Path(sys.argv[1]))
