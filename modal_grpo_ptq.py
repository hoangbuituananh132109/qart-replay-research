"""Complete the GRPO BF16 -> NVFP4 PTQ control using the proven runtime."""
import json
from pathlib import Path
import modal

ROOT=Path(__file__).parent
app=modal.App('qart-grpo-bf16-ptq-nvfp4-cc500')
volume=modal.Volume.from_name('qart-bf16-20261204',create_if_missing=False)
base=(modal.Image.from_registry('vllm/vllm-openai:v0.33.0',add_python='3.12').entrypoint([])
      .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
      .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
      .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
            'DO_NOT_TRACK':'1','VLLM_NO_USAGE_STATS':'1','PYTHONPATH':'/root'}))
image=(base.add_local_dir(str(ROOT/'qart'),'/root/qart')
       .add_local_file(str(ROOT/'quant_tools.py'),'/root/quant_tools.py')
       .add_local_file(str(ROOT/'grpo_ptq_runner.py'),'/root/grpo_ptq_runner.py')
       .add_local_file(str(ROOT/'modal_grpo_ptq.py'),'/root/grpo_binding.py'))


@app.function(image=image,cpu=4,memory=8192,timeout=600,retries=0,max_containers=1,
              scaledown_window=2,volumes={'/data':volume})
def gate():
    import subprocess
    p=subprocess.run(['/usr/bin/python3','/root/grpo_ptq_runner.py','gate','/data'],cwd='/root',
                     capture_output=True,text=True,timeout=500)
    print(p.stdout,p.stderr,flush=True);volume.commit()
    if p.returncode:raise RuntimeError('GRPO PTQ source gate failed')
    return json.loads(Path('/data/grpo_ptq_prepared/gate.json').read_text())


@app.function(image=image,gpu='B200',cpu=8,memory=32768,timeout=1500,retries=0,
              max_containers=1,scaledown_window=2,volumes={'/data':volume})
def measure(run_id:str):
    import subprocess,time,os,signal
    p=subprocess.Popen(['/usr/bin/python3','/root/grpo_ptq_runner.py','run','/data',run_id],cwd='/root',start_new_session=True)
    try:
        while p.poll() is None:time.sleep(10);volume.commit()
        if p.returncode:raise RuntimeError(f'GRPO PTQ worker exited {p.returncode}')
        return json.loads((Path('/data/quant_runs')/run_id/'report.json').read_text())
    finally:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        volume.commit()


@app.local_entrypoint()
def main(action:str='gate',run_id:str=''):
    if action=='gate':print(json.dumps(gate.remote(),indent=2))
    elif action=='run':
        if not run_id:raise ValueError('unique run id required')
        print(json.dumps(measure.remote(run_id),indent=2))
    else:raise ValueError(action)
