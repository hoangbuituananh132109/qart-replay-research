"""Evaluation-only binding. No training function is registered."""
import json
from pathlib import Path
import modal
ROOT=Path(__file__).parent
app=modal.App('qart-kl-eval-resume')
volume=modal.Volume.from_name('qart-bf16-20261204',create_if_missing=False)
base=(modal.Image.from_registry('vllm/vllm-openai:v0.33.0',add_python='3.12').entrypoint([])
      .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
      .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
      .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
            'DO_NOT_TRACK':'1','VLLM_NO_USAGE_STATS':'1','PYTHONPATH':'/root'}))
image=base.add_local_dir(str(ROOT/'qart'),'/root/qart').add_local_dir(str(ROOT/'tests'),'/root/tests')
for name in ('kl_eval_runner.py','quant_tools.py','recovery_diagnostics.py','fidelity_metrics.py','audit_sft_history.py','kl_runner.py'):
    image=image.add_local_file(str(ROOT/name),'/root/'+name)
image=image.add_local_file(str(ROOT/'modal_kl_eval.py'),'/root/kl_eval_binding.py')

@app.function(image=image,cpu=4,memory=16384,timeout=700,retries=0,max_containers=1,scaledown_window=2,volumes={'/data':volume})
def prepare():
    import subprocess
    p=subprocess.run(['/usr/bin/python3','/root/kl_eval_runner.py','gate','/data'],cwd='/root',capture_output=True,text=True,timeout=600)
    print(p.stdout,p.stderr,flush=True);volume.commit()
    if p.returncode:raise RuntimeError('eval-only CPU gate failed')
    return json.loads(Path('/data/kl_eval_prepared_20261204_a01/gate.json').read_text())

@app.function(image=image,gpu='B200',cpu=8,memory=65536,timeout=1200,retries=0,max_containers=1,
              scaledown_window=2,volumes={'/data':volume})
def eval_only(run_id:str):
    import subprocess,time,os,signal
    p=subprocess.Popen(['/usr/bin/python3','/root/kl_eval_runner.py','run','/data',run_id],cwd='/root',start_new_session=True)
    try:
        while p.poll() is None:time.sleep(10);volume.commit()
        if p.returncode:raise RuntimeError(f'eval-only worker exited {p.returncode}')
        return json.loads((Path('/data/qat_runs')/run_id/'report.json').read_text())
    finally:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        volume.commit()

@app.local_entrypoint()
def main(action:str='gate',run_id:str=''):
    if action=='gate':print(json.dumps(prepare.remote(),indent=2))
    elif action=='run':
        assert run_id;print(json.dumps(eval_only.remote(run_id),indent=2))
    else:raise ValueError(action)
