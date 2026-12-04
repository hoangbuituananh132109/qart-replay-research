"""Pinned replay NVFP4 + frozen final-teacher KL, one allocation only."""
import json
from pathlib import Path
import modal
ROOT=Path(__file__).parent
app=modal.App('qart-replay-final-teacher-kl')
volume=modal.Volume.from_name('qart-bf16-20261204',create_if_missing=False)
base=(modal.Image.from_registry('vllm/vllm-openai:v0.33.0',add_python='3.12').entrypoint([])
      .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
      .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
      .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
            'DO_NOT_TRACK':'1','VLLM_NO_USAGE_STATS':'1','PYTHONPATH':'/root'}))
image=base.add_local_dir(str(ROOT/'tests'),'/root/tests').add_local_dir(str(ROOT/'qart'),'/root/qart')
for name in ('replay_kl.py','kl_train.py','kl_runner.py','kl_diagnostics.py','qat_train.py','qat_support.py',
             'quant_tools.py','audit_sft_history.py','recovery_diagnostics.py','fidelity_metrics.py'):
    image=image.add_local_file(str(ROOT/name),'/root/'+name)
image=image.add_local_file(str(ROOT/'modal_kl.py'),'/root/kl_binding.py')

@app.function(image=image,cpu=4,memory=8192,timeout=300,retries=0,max_containers=1,scaledown_window=2)
def tests():
    import subprocess
    p=subprocess.run(['/usr/bin/python3','-m','unittest','discover','-s','/root/tests','-p','test_replay_kl.py','-v'],
                     capture_output=True,text=True,timeout=240,cwd='/root')
    return {'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}

@app.function(image=image,cpu=4,memory=32768,timeout=900,retries=0,max_containers=1,
              scaledown_window=2,volumes={'/data':volume})
def prepare():
    import subprocess
    p=subprocess.run(['/usr/bin/python3','/root/kl_runner.py','gate','/data'],cwd='/root',
                     capture_output=True,text=True,timeout=800)
    print(p.stdout,p.stderr,flush=True);volume.commit()
    if p.returncode:raise RuntimeError('KL exact CPU gate failed')
    return json.loads(Path('/data/kl_replay_prepared_20261204_a01/gate.json').read_text())

@app.function(image=image,gpu='B200',cpu=8,memory=65536,timeout=3600,retries=0,
              max_containers=1,scaledown_window=2,volumes={'/data':volume})
def train_and_eval(run_id:str):
    import subprocess,time,os,signal
    p=subprocess.Popen(['/usr/bin/python3','/root/kl_runner.py','run','/data',run_id],cwd='/root',start_new_session=True)
    try:
        while p.poll() is None:time.sleep(10);volume.commit()
        if p.returncode:raise RuntimeError(f'KL worker exited {p.returncode}')
        return json.loads((Path('/data/qat_runs')/run_id/'report.json').read_text())
    finally:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        volume.commit()

@app.local_entrypoint()
def main(action:str='gate',run_id:str=''):
    if action in ('red','green'):
        result=tests.remote();print(json.dumps(result,indent=2))
        if action=='red':assert result['returncode'] and 'NotImplementedError' in result['stderr']
        else:assert result['returncode']==0
    elif action=='gate':print(json.dumps(prepare.remote(),indent=2))
    elif action=='run':
        assert run_id;print(json.dumps(train_and_eval.remote(run_id),indent=2))
    else:raise ValueError(action)
