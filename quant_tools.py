"""Frozen PTQ inputs and streaming vLLM measurements; does not modify training."""
import asyncio
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from qart.core import atomic_json, append_jsonl, read_json, sha256, verify_answer

SOURCE_RUN = 'qart-bf16-s42-20261204-a03'


def select_calibration(rows, train_ids, count=128, max_tokens=2048):
    selected, seen = [], set()
    for row in rows:
        pid = row['prompt_id']
        if pid not in train_ids:
            raise ValueError('calibration outside train split')
        if row['sample_id'] != 0 or pid in seen:
            continue
        seen.add(pid)
        ids = (row['prompt_token_ids'] + row['completion_token_ids'])[:max_tokens]
        selected.append({'prompt_id':pid, 'source_step':row['source_step'],
                         'group_id':row['group_id'], 'sample_id':0, 'input_ids':ids})
        if len(selected) == count:
            break
    return selected


def distribution(values):
    vals = sorted(x for x in values if x is not None and math.isfinite(x))
    def p(q):
        if not vals: return None
        x=(len(vals)-1)*q; lo=int(x); hi=min(lo+1,len(vals)-1)
        return vals[lo]*(hi-x)+vals[hi]*(x-lo) if hi>lo else vals[lo]
    return {'n':len(vals),'mean':statistics.mean(vals) if vals else None,
            'p50':p(.5),'p95':p(.95),'min':vals[0] if vals else None,'max':vals[-1] if vals else None}


def prepare(root):
    import pyarrow.parquet as pq
    source = root/'runs'/SOURCE_RUN
    meta = read_json(source/'metadata.json')
    for name in ('train','dev','math500'):
        assert sha256(source/f'{name}.json') == meta['manifest_sha256'][name]
    train = read_json(source/'train.json')
    reporting = read_json(source/'dev.json') + read_json(source/'math500.json')
    assert not ({r['question_hash'] for r in train} & {r['question_hash'] for r in reporting})
    initial = source/'checkpoints/step_0000'
    complete = read_json(initial/'COMPLETE.json')
    for name, receipt in complete['files'].items():
        assert sha256(initial/name) == receipt['sha256'], name
    rows, receipts = [], {}
    for step in range(1,17):
        path = source/'rollouts'/f'{step:04d}.behavior.parquet'
        assert sha256(path) == read_json(path.with_suffix('.sha256.json'))['sha256']
        receipts[str(step)] = sha256(path)
        rows.extend(pq.read_table(path).to_pylist())
    calib = select_calibration(rows, {r['prompt_id'] for r in train})
    assert len(calib) == 128 and len({r['prompt_id'] for r in calib}) == 128
    result = {'source_run':SOURCE_RUN,'initial':str(initial),'tokenizer':meta['model_dir'],
              'initial_receipt_sha256':sha256(initial/'COMPLETE.json'),
              'dataset_sha256':meta['manifest_sha256'],'calibration':calib,
              'source_behavior_sha256':receipts,'calibration_tokens':sum(len(r['input_ids']) for r in calib),
              'calibration_policy':'first 128 unique train prompts, sample 0, no reward filtering, observed prefix <=2048'}
    atomic_json(root/'quant_prepared/manifest.json', result)
    return result


def quantize(manifest_path, output):
    import copy
    import torch
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer
    manifest = read_json(manifest_path)
    start = time.monotonic()
    print('QUANT_PHASE load_original', flush=True)
    model = AutoModelForCausalLM.from_pretrained(manifest['initial'], torch_dtype=torch.bfloat16,
                                                local_files_only=True).eval().cuda()
    model.config.use_cache = False
    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    atomic_json(output.parent/'resolved_quant_config.json', cfg)
    load_s = time.monotonic()-start
    def forward_loop(current):
        with torch.inference_mode():
            for i, row in enumerate(manifest['calibration']):
                ids = torch.tensor([row['input_ids']], device='cuda')
                current(input_ids=ids, use_cache=False)
                if (i+1)%16 == 0: print('CALIBRATION',i+1,'/128',flush=True)
    print('QUANT_PHASE calibrate', flush=True)
    stamp = time.monotonic()
    model = mtq.quantize(model, cfg, forward_loop)
    calib_s = time.monotonic()-stamp
    mtq.print_quant_summary(model)
    print('QUANT_PHASE export', flush=True)
    model.config.use_cache = True
    with torch.inference_mode():
        export_hf_checkpoint(model, export_dir=str(output))
    AutoTokenizer.from_pretrained(manifest['tokenizer'],local_files_only=True).save_pretrained(output)
    export_s = time.monotonic()-stamp-calib_s
    quant_config = read_json(output/'hf_quant_config.json')
    if quant_config['quantization']['quant_algo'] != 'NVFP4':
        raise ValueError(f'Unexpected quant format: {quant_config}')
    from safetensors import safe_open
    dtype_bytes, tensors = {}, []
    for path in sorted(output.glob('*.safetensors')):
        with safe_open(path,framework='pt',device='cpu') as sf:
            for key in sf.keys():
                sl = sf.get_slice(key)
                tensors.append({'key':key,'dtype':sl.get_dtype(),'shape':sl.get_shape()})
                dtype_bytes[sl.get_dtype()] = dtype_bytes.get(sl.get_dtype(),0)+1
    assert any(r['dtype']=='U8' and r['key'].endswith('.weight') for r in tensors)
    assert any('weight_scale' in r['key'] for r in tensors)
    report = {'status':'PASS','load_s':load_s,'quant_calibration_s':calib_s,'export_s':export_s,
              'wall_s':time.monotonic()-start,'quant_config':quant_config,'tensor_dtype_counts':dtype_bytes,
              'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in output.iterdir() if p.is_file()},
              'tensors':tensors,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
    atomic_json(output.parent/'quant_report.json',report)
    print('QUANT_COMPLETE',json.dumps({k:v for k,v in report.items() if k not in ('files','tensors','quant_config')}),flush=True)


def stop_process(proc):
    if proc is None: return
    try:
        os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError: return
    try: proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait(timeout=10)


def gpu_snapshot():
    p = subprocess.run(['nvidia-smi','--query-gpu=uuid,name,utilization.gpu,memory.used,power.draw',
                        '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=8)
    return {'utc':time.time(),'gpu_csv':p.stdout.strip(),'rc':p.returncode}


async def burst(rows, label, folder, progress):
    import httpx
    start = time.perf_counter()
    observations, samples = [], []
    finish = asyncio.Event()
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8000',
            limits=httpx.Limits(max_connections=505,max_keepalive_connections=505),timeout=900) as client:
        async def observe():
            while not finish.is_set():
                try:
                    metrics = (await client.get('/metrics')).text
                    item={'elapsed_s':time.perf_counter()-start,'raw':metrics}
                    observations.append(item)
                    append_jsonl(folder/f'{label}.engine_metrics.jsonl',item)
                except Exception as e:
                    append_jsonl(folder/f'{label}.engine_metrics.jsonl',{'error':repr(e)})
                try: await asyncio.wait_for(finish.wait(),timeout=1)
                except asyncio.TimeoutError: pass
        async def request(row):
            t0=time.perf_counter(); first=None; last=None; usage={}; text=''; token_ids=[]; reason=None
            payload={'model':'qart','prompt':row['prompt_token_ids'],'max_tokens':3072,'temperature':0,
                     'stream':True,'stream_options':{'include_usage':True},'return_token_ids':True,'seed':42}
            async with client.stream('POST','/v1/completions',json=payload) as response:
                if response.status_code != 200:
                    raise RuntimeError(f'HTTP {response.status_code}: {(await response.aread())[:1000]}')
                async for line in response.aiter_lines():
                    if not line.startswith('data: '): continue
                    data=line[6:]
                    if data=='[DONE]': break
                    obj=json.loads(data)
                    if obj.get('error'): raise RuntimeError(str(obj['error']))
                    if obj.get('usage'): usage=obj['usage']
                    for choice in obj.get('choices',[]):
                        piece=choice.get('text',''); ids=choice.get('token_ids') or []
                        if piece or ids:
                            stamp=time.perf_counter()
                            if first is None: first=stamp
                            last=stamp
                        text+=piece; token_ids.extend(ids)
                        reason=choice.get('finish_reason') or reason
            elapsed=time.perf_counter()-t0
            if not usage or reason not in ('stop','length'):
                raise RuntimeError(f'incomplete stream for {row["prompt_id"]}: {usage}, {reason}')
            assert usage['prompt_tokens']==len(row['prompt_token_ids'])
            n=usage['completion_tokens']
            record={**row,'text':text,'completion_token_ids':token_ids,'finish_reason':reason,
                    'completion_tokens':n,'ttft_s':None if first is None else first-t0,'e2e_s':elapsed,
                    'tpot_s':(last-first)/(n-1) if first is not None and n>1 else None,
                    'usage':usage,'error':None}
            samples.append(record)
            append_jsonl(folder/f'{label}.raw.jsonl',record)
            if len(samples)%25==0: progress(label,completed=len(samples),total=len(rows))
            return record
        observer=asyncio.create_task(observe())
        try:
            # A single burst, all tasks created before yielding; client capacity is >=500.
            results=await asyncio.gather(*(request(r) for r in rows))
        finally:
            finish.set(); await observer
    wall=time.perf_counter()-start
    generation_done=time.perf_counter()
    for i,r in enumerate(results):
        reward,info=verify_answer(r['text'],r['solution'])
        r.update(reward=reward,verification=info)
        if i%100==0: progress('verify_'+label,completed=i,total=len(results))
    verification_s=time.perf_counter()-generation_done
    import pyarrow as pa
    import pyarrow.parquet as pq
    path=folder/f'{label}.parquet'
    pq.write_table(pa.Table.from_pylist(results),path,compression='zstd')
    atomic_json(path.with_suffix('.sha256.json'),{'sha256':sha256(path)})
    def gauge(name):
        values=[]
        for observation in observations:
            total=0.
            for line in observation['raw'].splitlines():
                if line.startswith(name+' ') or line.startswith(name+'{'):
                    total+=float(line.rsplit(' ',1)[-1])
            values.append(total)
        return max(values,default=0)
    tokens=sum(r['completion_tokens'] for r in results)
    summary={'label':label,'n':len(results),'correct':sum(r['reward'] for r in results),
             'accuracy':sum(r['reward'] for r in results)/len(results),'generation_wall_s':wall,
             'verification_s':verification_s,'cap_hit':sum(r['finish_reason']=='length' for r in results),
             'input_tokens':sum(len(r['prompt_token_ids']) for r in results),'output_tokens':tokens,
             'output_tok_s':tokens/wall,'requests_s':len(results)/wall,
             'ttft_s':distribution([r['ttft_s'] for r in results]),
             'tpot_s':distribution([r['tpot_s'] for r in results]),
             'e2e_s':distribution([r['e2e_s'] for r in results]),
             'output_length':distribution([r['completion_tokens'] for r in results]),
             'max_running':gauge('vllm:num_requests_running'),
             'max_waiting':gauge('vllm:num_requests_waiting'),
             'client_cc_limit':500,'metric_note':'TTFT first nonempty streamed token; TPOT observed first-to-last stream span/(usage tokens-1); burst includes queueing'}
    atomic_json(folder/f'{label}.json',summary)
    print('EVAL',json.dumps(summary),flush=True)
    return summary


def serve_variant(model, tokenizer, source, folder, variant, progress):
    import urllib.request
    folder.mkdir(parents=True,exist_ok=False)
    cmd=[sys.executable,'-m','vllm.entrypoints.cli.main','serve',str(model),'--tokenizer',tokenizer,
         '--served-model-name','qart','--host','127.0.0.1','--port','8000','--dtype','bfloat16',
         '--max-model-len','4096','--gpu-memory-utilization','0.96','--tensor-parallel-size','1',
         '--max-num-seqs','500','--max-num-batched-tokens','16384','--kv-cache-dtype','auto',
         '--enable-chunked-prefill','--no-enable-prefix-caching','--generation-config','vllm',
         '--seed','42','--no-enable-log-requests']
    if variant=='nvfp4': cmd+=['--quantization','modelopt_fp4','--linear-backend','cutlass']
    atomic_json(folder/'command.json',cmd)
    proc=None; start=time.monotonic(); log_file=(folder/'server.log').open('w',buffering=1)
    try:
        print('SERVE',variant,json.dumps(cmd),flush=True)
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
        def drain():
            for line in proc.stdout:
                log_file.write(line)
                print(variant,line.rstrip(),flush=True)
        thread=threading.Thread(target=drain,daemon=True); thread.start()
        while True:
            if proc.poll() is not None: raise RuntimeError(f'{variant} server exited {proc.returncode}')
            if time.monotonic()-start>900: raise TimeoutError('loader/compile not ready within 15 minutes')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2) as resp:
                    if resp.status==200: break
            except Exception: pass
            progress('load_'+variant,elapsed_s=time.monotonic()-start)
            time.sleep(3)
        ready_s=time.monotonic()-start
        atomic_json(folder/'ready.json',{'ready_s':ready_s,**gpu_snapshot()})
        smoke={'prompt_id':'systems-smoke','prompt_token_ids':[9707,0],
               'solution':r'\boxed{4}','question_hash':'systems-only'}
        # Warm request has the same API and natural EOS policy, but only 16 tokens.
        data=json.dumps({'model':'qart','prompt':'Question: What is 2+2?\nAnswer:','max_tokens':16,'temperature':0}).encode()
        req=urllib.request.Request('http://127.0.0.1:8000/v1/completions',data=data,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as resp:
            atomic_json(folder/'smoke.json',json.loads(resp.read()))
        if variant=='nvfp4':
            log= (folder/'server.log').read_text()
            if 'marlin' in log.lower() and ('fallback' in log.lower() or 'MarlinLinearKernel' in log):
                raise RuntimeError('NVFP4 native kernel not established; unexpected Marlin fallback')
        results={}
        for split in ('dev','math500'):
            progress(variant+'_'+split,completed=0,total=256 if split=='dev' else 500)
            results[split]=asyncio.run(burst(read_json(source/f'{split}.json'),split,folder,progress))
        return {'ready_s':ready_s,'evals':results}
    finally:
        stop_process(proc)
        if proc is not None: thread.join(timeout=10)
        log_file.close()
        atomic_json(folder/'server_shutdown.json',{'returncode':None if proc is None else proc.returncode,'utc':time.time()})


def run(root, run_id, commit):
    import importlib.metadata as metadata
    root=Path(root); folder=root/'quant_runs'/run_id
    folder.mkdir(parents=True,exist_ok=False)
    start=time.monotonic(); done=threading.Event(); state={'status':'STARTED'}
    def progress(phase,**values):
        state.update(phase=phase,utc=time.time(),wall_s=time.monotonic()-start,**values)
        atomic_json(folder/'status.json',state)
    def monitor():
        while not done.wait(10):
            append_jsonl(folder/'resources.jsonl',gpu_snapshot())
            try: commit()
            except Exception as exc: print('COMMIT_WARNING',repr(exc),flush=True)
            if time.monotonic()-start>2500:
                progress('DEADLINE',status='FAIL'); commit(); os._exit(70)
    atomic_json(folder/'attempt.json',{'run_id':run_id,'task_id':os.environ.get('MODAL_TASK_ID'),
                                     'utc':time.time(),'source_run':SOURCE_RUN,**gpu_snapshot()})
    for args,name in [(['nvidia-smi'],'nvidia-smi.txt'),(['nvidia-smi','topo','-m'],'gpu-topology.txt')]:
        probe=subprocess.run(args,capture_output=True,text=True,timeout=15)
        (folder/name).write_text(probe.stdout+probe.stderr)
    assert 'B200' in gpu_snapshot()['gpu_csv']
    progress('STARTED'); commit()
    worker=threading.Thread(target=monitor,daemon=True);worker.start()
    report={}
    try:
        gate=read_json(root/'quant_prepared/gate.json')
        assert gate['status']=='PASS' and gate['code_sha256']==sha256(__file__)
        assert gate['binding_sha256']==sha256('/root/modal_quant_binding.py')
        assert gate['core_sha256']==sha256('/root/qart/core.py')
        manifest_path=root/'quant_prepared/manifest.json'
        assert sha256(manifest_path)==gate['manifest_sha256']
        manifest=read_json(manifest_path); source=root/'runs'/SOURCE_RUN
        atomic_json(folder/'manifest.json',manifest)
        atomic_json(folder/'packages.json',{n:metadata.version(n) for n in
                    ('torch','transformers','vllm','nvidia-modelopt','math-verify','pyarrow','httpx')})
        progress('quantizing')
        log=(folder/'quant.log').open('w',buffering=1)
        proc=subprocess.Popen([sys.executable,__file__,'quantize',str(manifest_path),str(folder/'nvfp4_checkpoint')],
                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while proc.poll() is None:
                if time.monotonic()-start>1200: raise TimeoutError('quant load/calibration/export >20min')
                time.sleep(3)
            if proc.returncode: raise RuntimeError('PTQ failed; see quant.log')
        finally: stop_process(proc); log.close()
        commit()
        for variant in ('bf16','nvfp4'):
            model=Path(manifest['initial']) if variant=='bf16' else folder/'nvfp4_checkpoint'
            report[variant]=serve_variant(model,manifest['tokenizer'],source,folder/variant,variant,progress)
            atomic_json(folder/'partial_report.json',report); commit()
        report.update(status='COMPLETE',wall_s=time.monotonic()-start,run_id=run_id,
                      quant_report='quant_report.json',no_training=True,gpu=gpu_snapshot())
        atomic_json(folder/'report.json',report)
        progress('COMPLETE',status='COMPLETE'); commit()
        return report
    except BaseException as exc:
        report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),wall_s=time.monotonic()-start)
        atomic_json(folder/'failure.json',report); progress('FAIL',status='FAIL',error=repr(exc));commit()
        raise
    finally:
        done.set();worker.join(timeout=15);commit()


if __name__=='__main__':
    if sys.argv[1]=='quantize': quantize(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=='gate':
        import importlib.metadata as metadata
        import modelopt.torch.quantization as mtq
        from modelopt.torch.export import export_hf_checkpoint
        from vllm.entrypoints.openai.completion.protocol import CompletionRequest
        assert 'return_token_ids' in CompletionRequest.model_fields
        test=subprocess.run([sys.executable,'-m','unittest','discover','-s','/root/tests',
                             '-p','test_quant_tools.py','-v'],capture_output=True,text=True)
        print(test.stdout,test.stderr,flush=True)
        if test.returncode: raise RuntimeError('CPU unit tests failed')
        # vLLM CLI builds DeviceConfig even for --help and cannot infer a CUDA
        # device on a CPU-only worker. Check its actual configuration schema here;
        # device/kernel dispatch is verified by the single real GPU execution.
        import inspect
        from vllm.config.kernel import KernelConfig
        assert 'linear_backend' in KernelConfig.__annotations__
        assert 'cutlass' in inspect.getsource(KernelConfig)
        assert metadata.version('vllm')=='0.33.0'
        assert metadata.version('nvidia-modelopt')=='0.48.0'
        root=Path(sys.argv[2]);manifest=prepare(root)
        receipt={'status':'PASS','tests':test.stderr,'manifest_sha256':sha256(root/'quant_prepared/manifest.json'),
                 'code_sha256':sha256(__file__),'core_sha256':sha256('/root/qart/core.py'),
                 'binding_sha256':sha256('/root/modal_quant_binding.py'),
                 'packages':{n:metadata.version(n) for n in ('torch','transformers','vllm','nvidia-modelopt','math-verify')},
                 'vllm_extensions':[str(p) for p in Path(__import__('vllm').__file__).parent.glob('_C*')],
                 'calibration_records':len(manifest['calibration']),
                 'calibration_tokens':manifest['calibration_tokens'],'quant_config':mtq.NVFP4_DEFAULT_CFG}
        atomic_json(root/'quant_prepared/gate.json',receipt)
        print('GATE_PASS',json.dumps(receipt),flush=True)
    elif sys.argv[1]=='run':
        # The parent owns the mounted volume and commits this worker's changes.
        run(Path(sys.argv[2]),sys.argv[3],lambda: None)
    else: raise ValueError(sys.argv[1])
