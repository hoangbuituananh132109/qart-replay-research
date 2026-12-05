"""One bounded B200 generation function; all answer scoring runs on CPU."""
import json
from pathlib import Path
import modal
ROOT=Path(__file__).parent
volume=modal.Volume.from_name('qart-bf16-20261204',create_if_missing=False)
base=(modal.Image.from_registry('vllm/vllm-openai:v0.33.0',add_python='3.12').entrypoint([])
      .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
      .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
      .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
            'DO_NOT_TRACK':'1','VLLM_NO_USAGE_STATS':'1','PYTHONPATH':'/root'}))
image=base.add_local_dir(str(ROOT/'qart'),'/root/qart').add_local_dir(str(ROOT/'tests'),'/root/tests')
for name in ('avg4_eval.py','avg4_runner.py','quant_tools.py'):
    image=image.add_local_file(str(ROOT/name),'/root/'+name)
image=image.add_local_file(str(ROOT/'modal_avg4_eval.py'),'/root/avg4_binding.py')
image=image.add_local_file(str(ROOT/'avg4_protocol_20261205.json'),'/root/avg4_protocol.json')
app=modal.App('qart-standard-avg4-eval')

@app.function(image=image,cpu=4,memory=16384,timeout=1200,retries=0,max_containers=1,scaledown_window=2,volumes={'/data':volume})
def prepare():
    import subprocess
    p=subprocess.run(['/usr/bin/python3','/root/avg4_runner.py','gate','/data'],cwd='/root',capture_output=True,text=True,timeout=1100)
    print(p.stdout,p.stderr,flush=True);volume.commit()
    if p.returncode:raise RuntimeError('avg4 CPU gate failed')
    return json.loads(Path('/data/avg4_prepared_20261205_a01/gate.json').read_text())

@app.function(image=image,gpu='B200',cpu=8,memory=65536,timeout=4500,retries=0,max_containers=1,
              scaledown_window=2,volumes={'/data':volume})
def generate(run_id:str):
    import os,signal,subprocess,time
    p=subprocess.Popen(['/usr/bin/python3','/root/avg4_runner.py','run','/data',run_id],cwd='/root',start_new_session=True)
    try:
        while p.poll() is None:time.sleep(10);volume.commit()
        if p.returncode:raise RuntimeError(f'avg4 GPU worker exited{p.returncode}')
        return json.loads((Path('/data/eval_runs')/run_id/'generation_report.json').read_text())
    finally:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        volume.commit()

@app.function(image=image,cpu=8,memory=32768,timeout=2400,retries=0,max_containers=1,scaledown_window=2,volumes={'/data':volume})
def score(run_id:str):
    import subprocess
    p=subprocess.Popen(['/usr/bin/python3','/root/avg4_eval.py','score',str(Path('/data/eval_runs')/run_id)],cwd='/root')
    import time
    while p.poll() is None:time.sleep(10);volume.commit()
    volume.commit()
    if p.returncode:raise RuntimeError('avg4 CPU scoring failed')
    return json.loads((Path('/data/eval_runs')/run_id/'report.json').read_text())

@app.local_entrypoint()
def main(action:str='gate',run_id:str=''):
    if action=='gate':result=prepare.remote()
    elif action=='generate':result=generate.remote(run_id)
    elif action=='score':result=score.remote(run_id)
    else:raise ValueError(action)
    path=ROOT/'local_runs'/('avg4_gate_20261205.json' if action=='gate' else f'{run_id}_{action}_report.json')
    assert not path.exists();path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('exports','protocol','code_hashes','variants')},indent=2))
