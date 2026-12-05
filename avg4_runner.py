"""One GPU, sequential existing exports, eval only. No training imports."""
import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from qart.core import read_json,atomic_json,put_immutable,append_jsonl,sha256
from avg4_eval import request_payload
from quant_tools import gpu_snapshot,stop_process

PREP='avg4_prepared_20261205_a01'
MAX_WALL=4200


def code_hashes():
    return {name:sha256('/root/'+name) for name in
        ('avg4_eval.py','avg4_runner.py','avg4_binding.py','quant_tools.py','qart/core.py','tests/test_avg4_eval.py')}


def gate(root):
    import importlib.metadata as metadata
    import unittest
    from safetensors import safe_open
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from avg4_eval import score_response
    protocol=read_json('/root/avg4_protocol.json')
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('/root/tests',pattern='test_avg4_eval.py'))
    assert tests.wasSuccessful()
    packages={n:metadata.version(n) for n in ('torch','transformers','vllm','nvidia-modelopt','math-verify','pyarrow')}
    assert packages==dict(torch='2.14.0+cu130',transformers='5.20.2',vllm='0.33.0',
                          **{'nvidia-modelopt':'0.48.0','math-verify':'0.9.0','pyarrow':'19.0.1'})
    data={};tokenizer=protocol['tokenizer']
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True)
    for split,expected in (('dev',256),('math500',500)):
        path=root/'runs'/protocol['source_run']/f'{split}.json';rows=read_json(path)
        assert len(rows)==len({r['prompt_id'] for r in rows})==expected
        for row in rows:
            assert tok.encode(__import__('qart.core',fromlist=['prompt_text']).prompt_text(row['problem']),add_special_tokens=False)==row['prompt_token_ids']
            assert score_response(row['solution'],row['solution'])['reward']==1,row['prompt_id']
            for j in range(4):CompletionRequest.model_validate(request_payload(row,j))
        data[split]=dict(path=str(path),sha256=sha256(path),prompts=expected,samples=expected*4,
                         max_prompt_tokens=max(len(r['prompt_token_ids']) for r in rows))
    exports={}
    for variant in protocol['variants']:
        path=Path(variant['path']);assert path.is_dir(),str(path)
        cfg=read_json(path/'config.json');assert cfg['max_position_embeddings']==4096
        assert cfg.get('rope_scaling') is None and (cfg.get('rope_parameters') or {}).get('rope_type','default')=='default'
        counts={};files={}
        for p in sorted(path.glob('*.safetensors')):
            files[p.name]=dict(bytes=p.stat().st_size,sha256=sha256(p))
            with safe_open(p,framework='pt') as sf:
                for key in sf.keys():
                    dt=sf.get_slice(key).get_dtype();counts[dt]=counts.get(dt,0)+1
        assert files
        if variant['precision']=='nvfp4':
            assert read_json(path/'hf_quant_config.json')['quantization']['quant_algo']=='NVFP4'
            assert counts.get('U8')==counts.get('F8_E4M3')==196
        else:assert counts.get('BF16') and not counts.get('U8')
        exports[variant['name']]=dict(path=str(path),files=files,dtype_counts=counts,config_sha256=sha256(path/'config.json'))
        print('AVG4_EXPORT_READY',variant['name'],sum(x['bytes'] for x in files.values()),flush=True)
    result=dict(status='PASS',protocol=protocol,protocol_sha256=sha256('/root/avg4_protocol.json'),
                tests=tests.testsRun,packages=packages,data=data,exports=exports,code_hashes=code_hashes(),no_training=True)
    target=root/PREP;target.mkdir(exist_ok=False);put_immutable(target/'gate.json',result)
    print('AVG4_CPU_GATE_PASS',json.dumps({k:v for k,v in result.items() if k not in ('exports','protocol','code_hashes')}),flush=True)


async def burst(rows,split,folder,progress,remaining):
    import httpx
    samples=[];observations=[];finish=asyncio.Event();start=time.perf_counter()
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8000',timeout=1200,
        limits=httpx.Limits(max_connections=2056,max_keepalive_connections=2056)) as client:
        async def observe():
            while not finish.is_set():
                try:
                    raw=(await client.get('/metrics')).text
                    observations.append(raw);append_jsonl(folder/f'{split}.engine_metrics.jsonl',dict(elapsed_s=time.perf_counter()-start,raw=raw))
                except Exception as e:append_jsonl(folder/f'{split}.engine_metrics.jsonl',dict(error=repr(e)))
                try:await asyncio.wait_for(finish.wait(),timeout=1)
                except asyncio.TimeoutError:pass
        async def request(row,j,index):
            payload=request_payload(row,j);t0=time.perf_counter();first=None;last=None;ids=[];text='';reason=None;usage={}
            async with client.stream('POST','/v1/completions',json=payload) as response:
                if response.status_code!=200:raise RuntimeError(f'HTTP{response.status_code}: {(await response.aread())[:600]}')
                async for line in response.aiter_lines():
                    if not line.startswith('data: '):continue
                    if line[6:]=='[DONE]':break
                    obj=json.loads(line[6:])
                    if obj.get('error'):raise RuntimeError(str(obj['error']))
                    if obj.get('usage'):usage=obj['usage']
                    for choice in obj.get('choices',[]):
                        piece=choice.get('text','');tokens=choice.get('token_ids') or []
                        if piece or tokens:
                            now=time.perf_counter();first=now if first is None else first;last=now
                        text+=piece;ids.extend(tokens);reason=choice.get('finish_reason') or reason
            if reason not in ('stop','length') or not usage:raise RuntimeError('Incomplete stream')
            assert len(ids)==usage['completion_tokens'] and usage['prompt_tokens']==len(row['prompt_token_ids'])
            result={**row,'sample_id':j,'dataset_index':index,'seed':payload['seed'],'temperature':1.,'top_p':1.,
                'max_tokens':payload['max_tokens'],'text':text,'completion_token_ids':ids,'completion_tokens':len(ids),
                'finish_reason':reason,'usage':usage,'error':None,'e2e_s':time.perf_counter()-t0,
                'ttft_s':None if first is None else first-t0,'tpot_s':None if first is None or len(ids)<2 else (last-first)/(len(ids)-1)}
            append_jsonl(folder/f'{split}.raw.jsonl',result);samples.append(result)
            if len(samples)%128==0:progress(split,completed=len(samples),total=len(rows)*4)
            return result
        observer=asyncio.create_task(observe())
        try:results=await asyncio.wait_for(asyncio.gather(*(request(row,j,i) for i,row in enumerate(rows) for j in range(4))),timeout=remaining)
        finally:finish.set();await observer
    def maximum_gauge(name):
        return max((sum(float(line.rsplit(' ',1)[-1]) for line in raw.splitlines()
                    if line.startswith(name+' ') or line.startswith(name+'{')) for raw in observations),default=0.)
    wall=time.perf_counter()-start;tokens=sum(r['completion_tokens'] for r in results)
    result=dict(prompts=len(rows),samples=len(results),generation_wall_s=wall,output_tokens=tokens,output_tok_s=tokens/wall,
        cap_hit=sum(r['finish_reason']=='length' for r in results),max_running=maximum_gauge('vllm:num_requests_running'),
        max_waiting=maximum_gauge('vllm:num_requests_waiting'),client_cc=2048,raw_sha256=sha256(folder/f'{split}.raw.jsonl'))
    atomic_json(folder/f'{split}.generation.json',result);print('AVG4_GENERATION',split,json.dumps(result),flush=True)
    return result


def serve_one(variant,info,folder,progress,remaining):
    import urllib.request
    folder.mkdir(exist_ok=False)
    cmd=[sys.executable,'-m','vllm.entrypoints.cli.main','serve',variant['path'],'--tokenizer',info['protocol']['tokenizer'],
        '--served-model-name','qart','--host','127.0.0.1','--port','8000','--dtype','bfloat16',
        '--max-model-len','4096','--gpu-memory-utilization','0.96','--tensor-parallel-size','1',
        '--max-num-seqs','2048','--max-num-batched-tokens','32768','--kv-cache-dtype','auto',
        '--enable-chunked-prefill','--no-enable-prefix-caching','--generation-config','vllm','--seed','42','--no-enable-log-requests']
    if variant['precision']=='nvfp4':cmd+=['--quantization','modelopt_fp4','--linear-backend','cutlass']
    atomic_json(folder/'command.json',cmd);proc=None;stream=(folder/'server.log').open('w',buffering=1);start=time.monotonic()
    try:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
        def drain():
            for line in proc.stdout:stream.write(line);print(variant['name'],line.rstrip(),flush=True)
        thread=threading.Thread(target=drain,daemon=True);thread.start()
        while True:
            if proc.poll() is not None:raise RuntimeError(f'server exited{proc.returncode}')
            if time.monotonic()-start>900:raise TimeoutError('Loader exceeded15min')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2) as response:
                    if response.status==200:break
            except Exception:pass
            progress('loading',elapsed_s=time.monotonic()-start);time.sleep(3)
        ready=time.monotonic()-start;atomic_json(folder/'ready.json',dict(ready_s=ready,**gpu_snapshot()))
        smoke=dict(model='qart',prompt='Question: What is 2+2?\nAnswer:',temperature=0,max_tokens=16)
        req=urllib.request.Request('http://127.0.0.1:8000/v1/completions',data=json.dumps(smoke).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as response:atomic_json(folder/'smoke.json',json.loads(response.read()))
        if variant['precision']=='nvfp4':
            log=(folder/'server.log').read_text()
            assert 'MarlinLinearKernel' not in log,'Unexpected native NVFP4 fallback'
        result=dict(ready_s=ready,splits={})
        for split,metadata in info['data'].items():
            assert sha256(metadata['path'])==metadata['sha256']
            progress(split,completed=0,total=metadata['samples'])
            result['splits'][split]=asyncio.run(burst(read_json(metadata['path']),split,folder,progress,remaining()))
        return result
    finally:
        stop_process(proc)
        if proc is not None:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            thread.join(timeout=10)
        stream.close();atomic_json(folder/'server_shutdown.json',dict(time=time.time(),**gpu_snapshot()))


def run(root,run_id):
    info=read_json(root/PREP/'gate.json');assert info['status']=='PASS' and info['code_hashes']==code_hashes()
    assert run_id.startswith('qart-avg4-') and all(c.isalnum() or c in '-_' for c in run_id)
    folder=root/'eval_runs'/run_id;folder.mkdir(parents=True,exist_ok=False)
    put_immutable(folder/'cpu_gate.json',info);start=time.monotonic();done=threading.Event();state={}
    def progress(phase,**kwargs):
        if time.monotonic()-start>MAX_WALL:raise TimeoutError('70minute GPU wall guard')
        state.update(phase=phase,wall_s=time.monotonic()-start,utc=time.time(),**kwargs);atomic_json(folder/'status.json',state)
    def monitor():
        while not done.wait(10):append_jsonl(folder/'resources.jsonl',dict(wall_s=time.monotonic()-start,**gpu_snapshot()))
    probe=gpu_snapshot();assert 'B200' in probe['gpu_csv']
    put_immutable(folder/'attempt.json',dict(run_id=run_id,time=time.time(),
        modal_environment={k:os.environ[k] for k in ('MODAL_TASK_ID','MODAL_IMAGE_ID','MODAL_FUNCTION_ID') if k in os.environ},**probe))
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    report=dict(status='STARTED',run_id=run_id,protocol=info['protocol'],variants={},new_optimizer_steps=0)
    try:
        for variant in info['protocol']['variants']:
            name=variant['name'];state['variant']=name
            # No conversion or training: only the already sealed export files.
            for file,meta in info['exports'][name]['files'].items():assert (Path(variant['path'])/file).stat().st_size==meta['bytes']
            report['variants'][name]=serve_one(variant,info,folder/name,progress,lambda:MAX_WALL-(time.monotonic()-start))
            atomic_json(folder/'partial_generation_report.json',report)
            print('AVG4_VARIANT_COMPLETE',name,flush=True)
        report.update(status='COMPLETE',wall_s=time.monotonic()-start,shutdown_gpu=gpu_snapshot())
        atomic_json(folder/'generation_report.json',report);progress('COMPLETE',status='COMPLETE')
    except BaseException as e:
        report.update(status='FAIL',error=repr(e),traceback=traceback.format_exc(),wall_s=time.monotonic()-start)
        atomic_json(folder/'failure.json',report);raise
    finally:done.set();thread.join(timeout=10)


if __name__=='__main__':
    if sys.argv[1]=='gate':gate(Path(sys.argv[2]))
    elif sys.argv[1]=='run':run(Path(sys.argv[2]),sys.argv[3])
    else:raise ValueError(sys.argv[1])
