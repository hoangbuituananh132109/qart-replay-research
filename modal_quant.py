"""One personally rented B200: original-checkpoint NVFP4 PTQ and vLLM eval."""
import json
from pathlib import Path
import modal

ROOT = Path(__file__).parent
app = modal.App('qart-original-nvfp4-vllm-cc500')
volume = modal.Volume.from_name('qart-bf16-20261204', create_if_missing=False)
base = (modal.Image.from_registry('vllm/vllm-openai:v0.33.0', add_python='3.12')
        .entrypoint([])
        .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
        .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
        .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
              'HF_HUB_DISABLE_TELEMETRY':'1','DO_NOT_TRACK':'1','VLLM_NO_USAGE_STATS':'1',
              'PYTHONPATH':'/root'}))
image = (base.add_local_dir(str(ROOT/'qart'),'/root/qart')
         .add_local_dir(str(ROOT/'tests'),'/root/tests')
         .add_local_file(str(ROOT/'quant_tools.py'),'/root/quant_tools.py')
         .add_local_file(str(ROOT/'modal_quant.py'),'/root/modal_quant_binding.py'))


@app.function(image=base, cpu=2, memory=8192, timeout=600, retries=0,
              max_containers=1, scaledown_window=2)
def environment_probe():
    import subprocess
    code = '''import sys, importlib.metadata as m, inspect, json
import torch, transformers
import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint
import vllm
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
print(json.dumps({'python':sys.executable,'packages':{n:m.version(n) for n in
['torch','transformers','vllm','nvidia-modelopt','math-verify','httpx','pyarrow']},
'export_signature':str(inspect.signature(export_hf_checkpoint)),
'nvfp4_config':mtq.NVFP4_DEFAULT_CFG,
'return_token_ids':'return_token_ids' in CompletionRequest.model_fields},default=str))
'''
    p = subprocess.run(['/usr/bin/python3','-c',code], text=True, capture_output=True, timeout=300)
    print(p.stdout, p.stderr, flush=True)
    return {'rc':p.returncode,'stdout':p.stdout,'stderr':p.stderr}


@app.function(image=image, cpu=4, memory=8192, timeout=600, retries=0,
              max_containers=1,scaledown_window=2,volumes={'/data':volume})
def gate():
    import subprocess
    p=subprocess.run(['/usr/bin/python3','/root/quant_tools.py','gate','/data'],
                     capture_output=True,text=True,timeout=500,cwd='/root')
    print(p.stdout,p.stderr,flush=True)
    volume.commit()
    if p.returncode: raise RuntimeError('quant CPU gate failed')
    return json.loads(Path('/data/quant_prepared/gate.json').read_text())


@app.function(image=image,gpu='B200',cpu=8,memory=32768,timeout=2700,retries=0,
              max_containers=1,scaledown_window=2,volumes={'/data':volume})
def measure(run_id:str):
    import subprocess
    p=subprocess.Popen(['/usr/bin/python3','/root/quant_tools.py','run','/data',run_id],
                       cwd='/root',start_new_session=True)
    try:
        while p.poll() is None:
            import time
            time.sleep(10)
            volume.commit()
        if p.returncode: raise RuntimeError(f'quant GPU worker exited {p.returncode}')
        return json.loads((Path('/data/quant_runs')/run_id/'report.json').read_text())
    finally:
        import os,signal
        try: os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError: pass
        volume.commit()


@app.local_entrypoint()
def main(action:str='probe', run_id:str=''):
    if action == 'probe':
        result = environment_probe.remote()
        print(json.dumps(result, indent=2))
        if result['rc']: raise RuntimeError('CPU environment probe failed')
    elif action == 'gate': print(json.dumps(gate.remote(),indent=2))
    elif action == 'run':
        if not run_id: raise ValueError('unique run-id required')
        print(json.dumps(measure.remote(run_id),indent=2))
    else:
        raise ValueError(action)
