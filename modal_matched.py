"""Same-runtime BF16-SFT control plus saved QAT evaluated with all QDQ off."""
import json
from pathlib import Path
import modal

ROOT=Path(__file__).parent
app=modal.App('qart-matched-bf16-and-qat-off')
volume=modal.Volume.from_name('qart-bf16-20261204',create_if_missing=False)
base=(modal.Image.from_registry('vllm/vllm-openai:v0.33.0',add_python='3.12').entrypoint([])
      .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
      .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
      .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
            'DO_NOT_TRACK':'1','VLLM_NO_USAGE_STATS':'1','PYTHONPATH':'/root'}))
image=(base.add_local_dir(str(ROOT/'qart'),'/root/qart')
       .add_local_dir(str(ROOT/'tests'),'/root/tests')
       .add_local_file(str(ROOT/'matched_control_train.py'),'/root/matched_control_train.py')
       .add_local_file(str(ROOT/'matched_runner.py'),'/root/matched_runner.py')
       .add_local_file(str(ROOT/'qat_support.py'),'/root/qat_support.py')
       .add_local_file(str(ROOT/'quant_tools.py'),'/root/quant_tools.py')
       .add_local_file(str(ROOT/'audit_sft_history.py'),'/root/audit_sft_history.py')
       .add_local_file(str(ROOT/'modal_matched.py'),'/root/matched_binding.py'))


@app.function(image=image,cpu=4,memory=32768,timeout=900,retries=0,max_containers=1,
              scaledown_window=2,volumes={'/data':volume})
def prepare(action:str='gate'):
    import subprocess
    p=subprocess.run(['/usr/bin/python3','/root/matched_runner.py',action,'/data'],cwd='/root',
                     capture_output=True,text=True,timeout=800)
    print(p.stdout,p.stderr,flush=True);volume.commit()
    if p.returncode:raise RuntimeError('matched CPU preparation failed')
    if action=='gate':return json.loads(Path('/data/matched_prepared_20261204_a01/gate.json').read_text())
    return {'status':'PASS'}


@app.function(image=image,gpu='B200',cpu=8,memory=65536,timeout=3600,retries=0,
              max_containers=1,scaledown_window=2,volumes={'/data':volume})
def train_and_eval(run_id:str):
    import subprocess,time,os,signal
    p=subprocess.Popen(['/usr/bin/python3','/root/matched_runner.py','run','/data',run_id],cwd='/root',start_new_session=True)
    try:
        while p.poll() is None:time.sleep(10);volume.commit()
        if p.returncode:raise RuntimeError(f'matched worker exited {p.returncode}')
        return json.loads((Path('/data/qat_runs')/run_id/'report.json').read_text())
    finally:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        volume.commit()


@app.local_entrypoint()
def main(action:str='gate',run_id:str=''):
    if action in ('probe','gate'):print(json.dumps(prepare.remote(action),indent=2))
    elif action=='run':
        if not run_id:raise ValueError('unique run id required')
        print(json.dumps(train_and_eval.remote(run_id),indent=2))
    else:raise ValueError(action)
