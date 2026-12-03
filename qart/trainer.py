import copy
import gc
import importlib.metadata
import json
import math
import os
import platform
import random
import subprocess
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qart.core import (advantages, append_jsonl, atomic_json, put_immutable, quantiles,
                       read_json, sha256, verify_answer)
from qart.policy import MasterAdam, completion_logprobs, grpo_loss, sample


def rng_state(generator):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(),
            'sampler': generator.get_state()}


def set_rng(state, generator):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])
    generator.set_state(state['sampler'])


def parquet_once(path, rows):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    # FP32 token probabilities; int32 token IDs; keep scalar diagnostics precise.
    for name in ('behavior_logprobs', 'old_training_logprobs'):
        if name in table.column_names:
            i = table.column_names.index(name)
            table = table.set_column(i, name, table[name].cast(pa.list_(pa.float32())))
    for name in ('prompt_token_ids','completion_token_ids'):
        if name in table.column_names:
            i = table.column_names.index(name)
            table = table.set_column(i, name, table[name].cast(pa.list_(pa.int32())))
    tmp = path.with_suffix('.tmp')
    pq.write_table(table, tmp, compression='zstd')
    os.replace(tmp, path)
    put_immutable(path.with_suffix('.sha256.json'), {'sha256': sha256(path), 'rows': len(rows)})


class Monitor:
    def __init__(self, folder, commit, cfg):
        self.folder, self.commit, self.cfg = folder, commit, cfg
        self.start = time.monotonic()
        self.last_progress = self.start
        self.state = {'phase': 'initializing', 'step': 0, 'started_utc': time.time()}
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def update(self, phase=None, **fields):
        with self.lock:
            if phase is not None:
                self.state['phase'] = phase
            self.state.update(fields)
            self.last_progress = time.monotonic()
            self.save()

    def save(self):
        self.state['heartbeat_utc'] = time.time()
        self.state['wall_s'] = time.monotonic()-self.start
        self.state['cost_upper_estimate_usd'] = self.state['wall_s']/3600*self.cfg['all_in_usd_per_hour_ceiling']
        atomic_json(self.folder/'status.json', self.state)

    def loop(self):
        while not self.done.wait(30):
            try:
                gpu = subprocess.run(['nvidia-smi','--query-gpu=uuid,name,utilization.gpu,memory.used,power.draw,temperature.gpu',
                                      '--format=csv,noheader,nounits'], capture_output=True,text=True,timeout=5)
                append_jsonl(self.folder/'resources.jsonl', {'utc':time.time(),'gpu_csv':gpu.stdout.strip(),
                             'gpu_error':gpu.stderr.strip(),'rss_bytes':__import__('psutil').Process().memory_info().rss})
                with self.lock:
                    self.state['gpu_csv'] = gpu.stdout.strip()
                    stale = time.monotonic()-self.last_progress
                    self.save()
                self.commit()
                if stale > 1200:
                    atomic_json(self.folder/'watchdog_failure.json', {'reason':'no_phase_progress_20min','state':self.state})
                    self.commit()
                    os._exit(70)  # End the paid container rather than spin indefinitely.
            except Exception as e:
                print('MONITOR_WARNING', repr(e), flush=True)


def decode_batches(model, tokenizer, rows, cfg, generator, monitor, phase, max_new=None, greedy=False):
    outputs = []
    batch_size = cfg['rollout_batch_size']
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i+batch_size]
        monitor.update(phase, completed_sequences=i, total_sequences=len(rows))
        def progress(n, alive):
            monitor.update(phase, decode_position=n, live_sequences=alive)
            if n % 512 == 0:
                print(f'{phase}: batch {i}/{len(rows)} token {n} alive={alive}', flush=True)
        sampled = sample(model, [r['prompt_token_ids'] for r in chunk], max_new or cfg['response_tokens'],
                         tokenizer.pad_token_id, [tokenizer.eos_token_id], cfg['temperature'],
                         greedy=greedy, generator=generator, progress=progress)
        outputs.extend(sampled)
    return outputs


def evaluate(model, tokenizer, data, cfg, generator, monitor, folder, label, commit):
    start = time.monotonic()
    outputs = decode_batches(model, tokenizer, data, cfg, generator, monitor, 'eval_'+label, greedy=True)
    records = []
    for i, (source, out) in enumerate(zip(data, outputs)):
        text = tokenizer.decode(out['completion_token_ids'], skip_special_tokens=True)
        reward, info = verify_answer(text, source['solution'])
        records.append({**source, **out, 'reward': reward, 'verification_json': json.dumps(info), 'text': text})
        if i % 32 == 0:
            monitor.update('verify_'+label, verified=i)
    parquet_once(folder/'eval'/f'{label}.parquet', records)
    result = {'label':label, 'n':len(records), 'correct':sum(r['reward'] for r in records),
              'accuracy':sum(r['reward'] for r in records)/len(records),
              'cap_hit_rate':sum(r['finish_reason']=='length' for r in records)/len(records),
              'length_quantiles':quantiles([len(r['completion_token_ids']) for r in records]),
              'wall_s':time.monotonic()-start, 'utc':time.time()}
    put_immutable(folder/'eval'/f'{label}.json', result)
    append_jsonl(folder/'eval_metrics.jsonl', result)
    commit()
    print('EVAL', json.dumps(result), flush=True)
    return result


def checkpoint_state(model, optimizer, generator, folder, step, cursor, cfg, commit, initial=False):
    start = time.monotonic()
    path = folder/'checkpoints'/f'step_{step:04d}'
    path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(path, safe_serialization=True, max_shard_size='2GB')
    state = {'step':step,'cursor':cursor,'rng':rng_state(generator),'config':cfg,
             'optimizer':None if optimizer is None else optimizer.state_dict()}
    tmp = path/'training_state.tmp'
    torch.save(state, tmp)
    os.replace(tmp, path/'training_state.pt')
    put_immutable(path/'COMPLETE.json', {'step':step,'cursor':cursor, 'files':{
        p.name: {'bytes':p.stat().st_size,'sha256':sha256(p)} for p in path.iterdir() if p.is_file()}})
    commit()
    return {'checkpoint':str(path),'checkpoint_s':time.monotonic()-start}


def update_batch(model, optimizer, rows, cfg, folder, step, monitor, commit, lr, smoke=False):
    start = time.monotonic()
    optimizer.zero_grad()
    model.train()
    total_tokens = sum(len(r['completion_token_ids']) for r in rows)
    active = sum(len(r['completion_token_ids']) for r in rows if r['advantage'] != 0)
    lp_rows, deltas, ratios = [], [], []
    scalar_loss, clip_count = 0., 0
    for i, row in enumerate(rows):
        monitor.update('smoke_update' if smoke else 'update', microbatch=i, update_sequences=len(rows))
        nonzero = row['advantage'] != 0
        with torch.set_grad_enabled(nonzero):
            lp = completion_logprobs(model, row['prompt_token_ids'], row['completion_token_ids'],
                                    cfg['logit_chunk_size'], grad=nonzero)
            old = torch.tensor(row['behavior_logprobs'], device=lp.device)
            loss = grpo_loss(lp, old, row['advantage'], total_tokens, cfg['clip_epsilon'])
        detached = lp.detach()
        delta = (detached-old).cpu()
        ratio = delta.exp()
        deltas.extend(delta.abs().tolist())
        ratios.extend(ratio.tolist())
        clip_count += int(((ratio < .8)|(ratio > 1.2)).sum())
        lp_rows.append({'group_id':row['group_id'],'sample_id':row['sample_id'],
                        'old_training_logprobs':detached.cpu().tolist()})
        scalar_loss += float(loss.detach())
        if nonzero:
            loss.backward()
        del loss, lp, detached
    # These are pre-update probabilities. Persist them before optimizer.step.
    parquet_once(folder/'rollouts'/f'{step:04d}.training_logp.parquet', lp_rows)
    commit()
    logp_s = time.monotonic()-start
    mean_delta = sum(deltas)/len(deltas)
    clip_fraction = clip_count/total_tokens
    if mean_delta > .05 or clip_fraction > .05:
        raise RuntimeError(f'behavior/training alignment failed: mean_abs={mean_delta}, clip_frac={clip_fraction}')
    if active:
        info = optimizer.step(lr, cfg['max_grad_norm'])
    else:
        info = {'grad_norm':0.,'master_update_norm':0.,'bf16_elements_changed':0,'skip':'all_advantages_zero'}
        optimizer.zero_grad()
    info.update({'loss':scalar_loss,'completion_tokens':total_tokens,'active_signal_tokens':active,
                 'logp_backward_io_s':logp_s,'update_total_s':time.monotonic()-start,
                 'mean_abs_logp_mismatch':mean_delta,'abs_logp_mismatch_quantiles':quantiles(deltas),
                 'ratio_quantiles':quantiles(ratios),'initial_effective_clip_fraction':clip_fraction,'lr':lr})
    model.eval()
    return info


def run(root, run_id, commit):
    if not run_id or any(x not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for x in run_id):
        raise ValueError('unsafe run id')
    prepared = root/'prepared'
    meta = read_json(prepared/'metadata.json')
    gate = read_json(prepared/'cpu_gate.json')
    assert gate['status'] == 'PASS'
    assert gate['source_sha256'] == {p.name:sha256(p) for p in Path('/root/qart').glob('*.py')}, 'exact CPU-gated source required'
    cfg = meta['config']
    folder = root/'runs'/run_id
    folder.mkdir(parents=True, exist_ok=False)  # Unique execution identity, never overwrite.
    put_immutable(folder/'attempt.json', {'run_id':run_id,'started_utc':time.time(), 'modal_task_id':os.getenv('MODAL_TASK_ID'),
                                        'modal_environment':{k:os.environ[k] for k in ('MODAL_TASK_ID','MODAL_IMAGE_ID') if k in os.environ},
                                        'config':cfg,'metadata':meta})
    monitor = Monitor(folder, commit, cfg)
    commit()
    report = {'run_id':run_id,'status':'STARTED','evals':{},'config':cfg}
    try:
        random.seed(cfg['seed'])
        np.random.seed(cfg['seed'])
        torch.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed'])
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        generator = torch.Generator(device='cuda').manual_seed(cfg['seed']+1000)
        train, dev, math500 = [read_json(prepared/f'{x}.json') for x in ('train','dev','math500')]
        for name in ('train','dev','math500'):
            assert sha256(prepared/f'{name}.json') == meta['manifest_sha256'][name]
        for name in ('config.json','metadata.json','train.json','dev.json','math500.json'):
            (folder/name).write_bytes((prepared/name).read_bytes())
        gpu = subprocess.run(['nvidia-smi','-q'],capture_output=True,text=True,timeout=10)
        (folder/'nvidia-smi.txt').write_text(gpu.stdout)
        (folder/'packages.txt').write_text(subprocess.run(['python','-m','pip','freeze'],capture_output=True,text=True).stdout)
        monitor.update('load_model')
        load_start = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(meta['model_dir'],local_files_only=True,torch_dtype=torch.bfloat16,
                                                   attn_implementation='sdpa').to('cuda')
        tokenizer = AutoTokenizer.from_pretrained(meta['model_dir'],local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        assert cfg['prompt_tokens']+cfg['response_tokens'] <= model.config.max_position_embeddings
        assert all(p.dtype == torch.bfloat16 for p in model.parameters())
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.
        model.config.attention_dropout = 0.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.eval()
        report['load_s'] = time.monotonic()-load_start
        report['device'] = {'name':torch.cuda.get_device_name(),'capability':torch.cuda.get_device_capability(),
                            'cuda':torch.version.cuda,'torch':torch.__version__}
        monitor.update('save_initial')
        initial = checkpoint_state(model,None,generator,folder,0,0,cfg,commit)
        tokenizer.save_pretrained(initial['checkpoint'])
        # Small real-model smoke. Synthetic alternating advantages only exercise
        # backward/update; they NEVER enter the scientific collector history.
        smoke_folder = folder/'smoke'
        smoke_folder.mkdir()
        smoke_src = [train[0],train[0],train[1],train[1]]
        smoke_out = decode_batches(model,tokenizer,smoke_src,cfg,generator,monitor,'smoke_decode',max_new=128)
        smoke_rows = []
        for i,(src,out) in enumerate(zip(smoke_src,smoke_out)):
            smoke_rows.append({**out,'prompt_token_ids':src['prompt_token_ids'],'advantage':1. if i%2 == 0 else -1.,
                               'group_id':i//2,'sample_id':i%2})
        smoke_opt = MasterAdam(model,cfg['learning_rate'],tuple(cfg['adam_betas']),cfg['adam_eps'])
        smoke_info = update_batch(model,smoke_opt,smoke_rows,cfg,smoke_folder,0,monitor,commit,cfg['learning_rate'],smoke=True)
        assert smoke_info['grad_norm'] > 0 and smoke_info['bf16_elements_changed'] > 0
        put_immutable(smoke_folder/'result.json',smoke_info)
        del smoke_opt
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        # Restore exact initial BF16 parameters and all RNG streams. No hidden warmup.
        from safetensors.torch import load_file
        state = {}
        for shard in sorted(Path(initial['checkpoint']).glob('*.safetensors')):
            state.update(load_file(str(shard),device='cpu'))
        result = model.load_state_dict(state,strict=False)
        assert not result.unexpected_keys
        assert set(result.missing_keys).issubset({'lm_head.weight'})
        for name,p in model.named_parameters():
            assert torch.equal(p.detach().cpu(),state[name]), name
        del state
        set_rng(torch.load(Path(initial['checkpoint'])/'training_state.pt',weights_only=False)['rng'],generator)
        put_immutable(smoke_folder/'RESTORE_PASS.json',{'exact_bf16_parameters':True,'rng_restored':True})
        commit()
        report['smoke'] = smoke_info
        monitor.update('baseline_eval')
        report['evals']['dev_step0'] = evaluate(model,tokenizer,dev,cfg,generator,monitor,folder,'dev_step0',commit)
        report['evals']['math500_step0'] = evaluate(model,tokenizer,math500,cfg,generator,monitor,folder,'math500_step0',commit)
        optimizer = MasterAdam(model,cfg['learning_rate'],tuple(cfg['adam_betas']),cfg['adam_eps'])
        # Greedy evaluation consumes no sampling RNG. Save all streams immediately
        # before the scientific history begins as replay's authoritative initial state.
        torch.save(rng_state(generator),folder/'collector_initial_rng.pt')
        cursor, updates, done_steps = 0,0,0
        step_times = []
        for step in range(1,cfg['steps']+1):
            elapsed = time.monotonic()-monitor.start
            reserve = max(1800, report['evals']['math500_step0']['wall_s']+report['evals']['dev_step0']['wall_s']+600)
            if elapsed+reserve+max(step_times[-3:] or [0]) > cfg['max_wall_seconds']:
                report['early_stop'] = 'reserved_time_for_final_evaluation'
                break
            if elapsed/3600*cfg['all_in_usd_per_hour_ceiling'] > cfg['run_budget_usd']-2:
                report['early_stop'] = 'budget_guard'
                break
            start = time.monotonic()
            monitor.update('rollout',step=step,policy_version=updates,prompt_cursor=cursor)
            prompts = [train[(cursor+i)%len(train)] for i in range(cfg['prompts_per_step'])]
            expanded = [p for p in prompts for _ in range(cfg['group_size'])]
            torch.save(rng_state(generator),folder/f'rng_step_{step:04d}_before.pt')
            out = decode_batches(model,tokenizer,expanded,cfg,generator,monitor,'rollout')
            rollout_s = time.monotonic()-start
            monitor.update('verify',step=step)
            verify_start = time.monotonic()
            records, counts = [],[]
            for group_index,prompt in enumerate(prompts):
                group = out[group_index*cfg['group_size']:(group_index+1)*cfg['group_size']]
                rewards, texts, infos = [],[],[]
                for row in group:
                    text = tokenizer.decode(row['completion_token_ids'],skip_special_tokens=True)
                    r,info = verify_answer(text,prompt['solution'])
                    if info.get('error') == 'invalid_gold':
                        raise RuntimeError('invalid locked gold')
                    rewards.append(r); texts.append(text); infos.append(info)
                adv,mean,std = advantages(rewards)
                counts.append(sum(rewards))
                for j,row in enumerate(group):
                    records.append({**row,'run_id':run_id,'source_step':step,'policy_version':updates,
                                    'prompt_id':prompt['prompt_id'],'prompt_token_ids':prompt['prompt_token_ids'],
                                    'group_id':group_index,'sample_id':j,'reward':rewards[j],
                                    'advantage':adv[j],'group_reward_mean':mean,'group_reward_std_population':std,
                                    'text':texts[j],'verification_json':json.dumps(infos[j]),
                                    'prompt_cursor':cursor+group_index,'model_revision':cfg['revision']})
            verifier_s = time.monotonic()-verify_start
            parquet_once(folder/'rollouts'/f'{step:04d}.behavior.parquet',records)
            torch.save(rng_state(generator),folder/f'rng_step_{step:04d}_after_rollout.pt')
            put_immutable(folder/'rollouts'/f'{step:04d}.PENDING.json',{'step':step,'policy_version':updates,'cursor':cursor})
            commit()
            lr = cfg['learning_rate']*min((updates+1)/cfg['warmup_steps'],1.)
            info = update_batch(model,optimizer,records,cfg,folder,step,monitor,commit,lr)
            if 'skip' not in info:
                updates += 1
            cursor += len(prompts)
            done_steps = step
            info.update({'step':step,'optimizer_steps':updates,'prompt_visits':cursor,'utc':time.time(),
                         'reward_mean':sum(r['reward'] for r in records)/len(records),'group_k':counts,
                         'f0':counts.count(0)/len(counts),'f1':counts.count(cfg['group_size'])/len(counts),
                         'fm':sum(0<k<cfg['group_size'] for k in counts)/len(counts),
                         'cap_hit_rate':sum(r['finish_reason']=='length' for r in records)/len(records),
                         'length_quantiles':quantiles([len(r['completion_token_ids']) for r in records]),
                         'rollout_s':rollout_s,'verifier_s':verifier_s,
                         'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                         'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30})
            put_immutable(folder/'rollouts'/f'{step:04d}.UPDATED.json',info)
            append_jsonl(folder/'metrics.jsonl',info)
            step_times.append(time.monotonic()-start)
            monitor.update('step_complete',step=step,optimizer_steps=updates,prompt_cursor=cursor,last_metrics=info)
            commit()
            print('STEP',json.dumps(info),flush=True)
            if step in (10,25,cfg['steps']):
                monitor.update('checkpoint',step=step)
                cp = checkpoint_state(model,optimizer,generator,folder,step,cursor,cfg,commit)
                append_jsonl(folder/'checkpoint_metrics.jsonl',cp)
                # Keep checkpoint0 and milestones25/50; step10 is an extra recovery point.
            if step == 25:
                report['evals']['dev_step25'] = evaluate(model,tokenizer,dev,cfg,generator,monitor,folder,'dev_step25',commit)
            if step >= 5 and all(x['grad_norm']==0 for x in [info]) and updates == 0:
                raise RuntimeError('no learning signal after five source batches')
        if done_steps == 0:
            raise RuntimeError('no scientific training steps completed')
        if not (folder/'checkpoints'/f'step_{done_steps:04d}'/'COMPLETE.json').exists():
            checkpoint_state(model,optimizer,generator,folder,done_steps,cursor,cfg,commit)
        report['evals'][f'dev_step{done_steps}'] = evaluate(model,tokenizer,dev,cfg,generator,monitor,folder,f'dev_step{done_steps}',commit)
        report['evals'][f'math500_step{done_steps}'] = evaluate(model,tokenizer,math500,cfg,generator,monitor,folder,f'math500_step{done_steps}',commit)
        report.update({'status':'COMPLETE','source_steps':done_steps,'optimizer_steps':updates,'prompt_visits':cursor,
                       'rollout_records':done_steps*cfg['prompts_per_step']*cfg['group_size'],
                       'wall_s':time.monotonic()-monitor.start,'ended_utc':time.time()})
        # Verify history completeness before reporting a replay-ready artifact.
        for step in range(1,done_steps+1):
            b = pq.read_table(folder/'rollouts'/f'{step:04d}.behavior.parquet').to_pylist()
            p = pq.read_table(folder/'rollouts'/f'{step:04d}.training_logp.parquet').to_pylist()
            assert len(b)==len(p)==cfg['prompts_per_step']*cfg['group_size']
            for x,y in zip(b,p):
                assert (x['group_id'],x['sample_id']) == (y['group_id'],y['sample_id'])
                assert len(x['completion_token_ids'])==len(x['behavior_logprobs'])==len(y['old_training_logprobs'])
        report['history_validation'] = 'PASS'
    except BaseException as e:
        report.update({'status':'FAILED','error':repr(e),'traceback':traceback.format_exc(),'ended_utc':time.time(),
                       'last_status':dict(monitor.state),'wall_s':time.monotonic()-monitor.start})
        print(report['traceback'],flush=True)
    finally:
        atomic_json(folder/'report.json',report)
        monitor.update(report['status'],report_path=str(folder/'report.json'))
        monitor.done.set()
        monitor.thread.join(timeout=10)
        commit()
    # torch.__version__ is a TorchVersion str subclass. Return the persisted
    # JSON receipt so desktop clients without torch can deserialize the result.
    return read_json(folder/'report.json')
