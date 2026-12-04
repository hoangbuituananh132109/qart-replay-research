"""One chronological pass of correct-only SFT from the exact original BF16 init."""
import gc
import json
import os
import random
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qart.core import atomic_json, put_immutable, read_json, sha256, append_jsonl
from qart.policy import MasterAdam, completion_logprobs, sft_loss
from qart.sft_data import load_selected, identities
from qart.trainer import Monitor, evaluate, checkpoint_state, rng_state, set_rng, parquet_once


class SFTMonitor(Monitor):
    def update(self, phase=None, **fields):
        if phase not in ('FAILED','COMPLETE') and time.monotonic()-self.start > self.cfg['max_wall_seconds']:
            raise TimeoutError('SFT global wall guard reached')
        return super().update(phase, **fields)


def update_sft(model, optimizer, rows, cfg, folder, step, monitor, commit, lr):
    optimizer.zero_grad()
    start = time.monotonic()
    total_tokens = sum(sum(r['completion_loss_mask']) for r in rows)
    if not total_tokens:
        return {'step':step,'skip':'no_correct_tokens','records':0,'tokens':0,'grad_norm':0.,'nll':0.}
    model.train()
    per_row, total_loss = [],0.
    for i,row in enumerate(rows):
        monitor.update('sft_update',step=step,microbatch=i,total_microbatches=len(rows))
        lp = completion_logprobs(model,row['prompt_token_ids'],row['completion_token_ids'],cfg['logit_chunk_size'])
        mask = torch.tensor(row['completion_loss_mask'],device=lp.device,dtype=torch.bool)
        loss = sft_loss(lp,mask,total_tokens)
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite SFT loss')
        per_row.append({'source_step':row['source_step'],'group_id':row['group_id'],'sample_id':row['sample_id'],
                        'prompt_id':row['prompt_id'],'finish_reason':row['finish_reason'],
                        'origin':'sft_learner_pre_update','old_training_logprobs':lp.detach().cpu().tolist(),
                        'completion_loss_mask':row['completion_loss_mask'],'tokens':int(mask.sum()),
                        'nll':float(-(lp.detach()*mask).sum()/mask.sum())})
        total_loss += float(loss.detach())
        loss.backward()
        del lp, mask, loss
    folder.mkdir(parents=True,exist_ok=True)
    parquet_once(folder/'sft_steps'/f'{step:04d}.learner_pre_update.parquet',per_row)
    put_immutable(folder/'sft_steps'/f'{step:04d}.PENDING.json',
                  {'step':step,'records':len(rows),'tokens':total_tokens,'selected_ids':identities(rows)})
    commit()
    backward_io_s = time.monotonic()-start
    info = optimizer.step(lr,cfg['max_grad_norm'])
    info.update({'step':step,'nll':total_loss,'records':len(rows),'tokens':total_tokens,
                 'correct_cap_hit':sum(r['finish_reason']=='length' for r in rows),
                 'from_all_correct_groups':sum(r.get('group_reward_mean')==1 for r in rows),
                 'backward_io_s':backward_io_s,'update_total_s':time.monotonic()-start,'lr':lr})
    model.eval()
    return info


def run_sft(root,run_id,commit):
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in run_id):
        raise ValueError('unsafe run ID')
    gate = read_json(root/'sft_prepared'/'gate.json')
    manifest = read_json(root/'sft_prepared'/'manifest.json')
    assert gate['status']=='PASS'
    assert sha256(root/'sft_prepared'/'manifest.json')==gate['manifest_sha256']
    assert gate['source_sha256']=={p.name:sha256(p) for p in Path('/root/qart').glob('*.py')}
    assert sha256('/root/experiment_binding.py')==gate['binding_sha256']
    cfg = manifest['config']
    source = root/'runs'/cfg['source_run']
    initial = Path(manifest['initial_checkpoint'])
    assert sha256(source/'report.json')==manifest['source_report_sha256']
    assert sha256(initial/'COMPLETE.json')==manifest['initial_complete_sha256']
    folder = root/'runs'/run_id
    folder.mkdir(parents=True,exist_ok=False)
    for name,data in [('config.json',cfg),('manifest.json',manifest),('cpu_gate.json',gate)]:
        put_immutable(folder/name,data)
    put_immutable(folder/'attempt.json',{'run_id':run_id,'kind':'QART_RS_BF16_CHRONOLOGICAL_SFT',
        'source_run':cfg['source_run'],'initial_checkpoint':str(initial),'fresh_optimizer':True,
        'started_utc':time.time(),'modal_task_id':os.getenv('MODAL_TASK_ID'),
        'modal_image_id':os.getenv('MODAL_IMAGE_ID'),'config':cfg})
    monitor = SFTMonitor(folder,commit,cfg)
    commit()
    report = {'run_id':run_id,'kind':'QART_RS_BF16_CHRONOLOGICAL_SFT','status':'STARTED','config':cfg,
              'reference_initial':manifest['reference_initial'],'reference_rl':manifest['reference_rl'],'evals':{}}
    try:
        random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed']); torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        generator=torch.Generator(device='cuda').manual_seed(cfg['seed']+1000)
        initial_rng=rng_state(generator)
        (folder/'nvidia-smi.txt').write_text(subprocess.run(['nvidia-smi','-q'],capture_output=True,text=True,timeout=10).stdout)
        (folder/'packages.txt').write_text(subprocess.run(['python','-m','pip','freeze'],capture_output=True,text=True).stdout)
        for name in ('dev.json','math500.json'):
            (folder/name).write_bytes((source/name).read_bytes())
        dev, math500 = read_json(source/'dev.json'),read_json(source/'math500.json')
        monitor.update('load_checkpoint0')
        started=time.monotonic()
        model=AutoModelForCausalLM.from_pretrained(initial,local_files_only=True,
                    torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
        tokenizer=AutoTokenizer.from_pretrained(read_json(source/'metadata.json')['model_dir'],local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id=tokenizer.eos_token_id
        assert all(p.dtype==torch.bfloat16 for p in model.parameters())
        for module in model.modules():
            if isinstance(module,torch.nn.Dropout): module.p=0.
        model.config.attention_dropout=0.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.eval()
        report['load_s']=time.monotonic()-started
        report['device']={'name':torch.cuda.get_device_name(),'cuda':torch.version.cuda,'torch':str(torch.__version__)}
        put_immutable(folder/'INITIAL_CHECKPOINT_REFERENCE.json',{'path':str(initial),
            'complete_sha256':manifest['initial_complete_sha256'],'fresh_master_from_initial_bf16':True})

        # Smoke uses observed prefixes only; never enters the main SFT chronology.
        smoke_rows=[]
        for row in load_selected(source,manifest['batches'][0])[:2]:
            short={**row,'completion_token_ids':row['completion_token_ids'][:128],
                   'completion_loss_mask':row['completion_loss_mask'][:128]}
            smoke_rows.append(short)
        smoke_opt=MasterAdam(model,cfg['learning_rate'],tuple(cfg['adam_betas']),cfg['adam_eps'])
        smoke=update_sft(model,smoke_opt,smoke_rows,cfg,folder/'smoke',0,monitor,commit,cfg['learning_rate'])
        assert smoke['grad_norm']>0 and smoke['bf16_elements_changed']>0
        put_immutable(folder/'smoke'/'result.json',smoke)
        del smoke_opt
        model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
        from safetensors.torch import load_file
        state={}
        for shard in sorted(initial.glob('*.safetensors')):
            state.update(load_file(str(shard),device='cpu'))
        restored=model.load_state_dict(state,strict=False)
        assert not restored.unexpected_keys and set(restored.missing_keys).issubset({'lm_head.weight'})
        for name,p in model.named_parameters():
            assert torch.equal(p.detach().cpu(),state[name]),name
        del state
        set_rng(initial_rng,generator)
        optimizer=MasterAdam(model,cfg['learning_rate'],tuple(cfg['adam_betas']),cfg['adam_eps'])
        assert len(optimizer.opt.state)==0
        put_immutable(folder/'smoke'/'RESTORE_PASS.json',{'exact_initial_weights':True,'rng_restored':True,'fresh_optimizer_state':True})
        torch.save(rng_state(generator),folder/'sft_initial_rng.pt')
        commit()

        consumed,trained_tokens,updates=0,0,0
        for batch in manifest['batches']:
            step=batch['source_step']
            selected=load_selected(source,batch)
            assert all(row['reward']==1 for row in selected)
            lr=cfg['learning_rate']*min((updates+1)/cfg['warmup_steps'],1.)
            info=update_sft(model,optimizer,selected,cfg,folder,step,monitor,commit,lr)
            if not info.get('skip'): updates+=1
            consumed+=len(selected);trained_tokens+=batch['tokens']
            info.update({'optimizer_steps':updates,'consumed_records':consumed,'trained_tokens_total':trained_tokens,
                         'source_step':step,'source_behavior_sha256':batch['behavior_sha256'],
                         'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                         'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'utc':time.time()})
            put_immutable(folder/'sft_steps'/f'{step:04d}.UPDATED.json',info)
            append_jsonl(folder/'metrics.jsonl',info)
            monitor.update('sft_step_complete',step=step,optimizer_steps=updates,last_metrics=info)
            commit()
            print('SFT_STEP',json.dumps(info),flush=True)
            if step in (25,50):
                monitor.update('checkpoint',step=step)
                cp=checkpoint_state(model,optimizer,generator,folder,step,consumed,cfg,commit)
                append_jsonl(folder/'checkpoint_metrics.jsonl',cp)
            if step==25:
                report['evals']['dev_step25']=evaluate(model,tokenizer,dev,cfg,generator,monitor,folder,'dev_step25',commit)
        report['evals']['dev_step50']=evaluate(model,tokenizer,dev,cfg,generator,monitor,folder,'dev_step50',commit)
        report['evals']['math500_step50']=evaluate(model,tokenizer,math500,cfg,generator,monitor,folder,'math500_step50',commit)
        assert (consumed,trained_tokens,updates)==(1845,868424,50)
        for batch in manifest['batches']:
            step=batch['source_step']
            path=folder/'sft_steps'/f'{step:04d}.learner_pre_update.parquet'
            assert sha256(path)==read_json(path.with_suffix('.sha256.json'))['sha256']
            rows=pq.read_table(path).to_pylist()
            assert identities(rows)==batch['selected_ids']
            assert sum(r['tokens'] for r in rows)==batch['tokens']
            for row in rows:
                assert len(row['old_training_logprobs'])==len(row['completion_loss_mask'])
        report.update({'status':'COMPLETE','history_validation':'PASS','source_steps':50,'optimizer_steps':updates,
                       'consumed_records':consumed,'completion_tokens':trained_tokens,'ended_utc':time.time(),
                       'wall_s':time.monotonic()-monitor.start,'no_training_generation':True})
    except BaseException as e:
        report.update({'status':'FAILED','error':repr(e),'traceback':traceback.format_exc(),
                       'ended_utc':time.time(),'wall_s':time.monotonic()-monitor.start,'last_status':dict(monitor.state)})
        print(report['traceback'],flush=True)
    finally:
        atomic_json(folder/'report.json',report)
        monitor.update(report['status'],report_path=str(folder/'report.json'))
        monitor.done.set();monitor.thread.join(timeout=10);commit()
    return read_json(folder/'report.json')
