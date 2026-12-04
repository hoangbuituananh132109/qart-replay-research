"""CPU-only exact-source inspection; no GPU/model downloads or mutations."""
import json
from pathlib import Path
import modal
base=(modal.Image.from_registry('vllm/vllm-openai:v0.33.0',add_python='3.12').entrypoint([])
      .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
      .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
      .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
            'DO_NOT_TRACK':'1','VLLM_NO_USAGE_STATS':'1','PYTHONPATH':'/root'}))
app=modal.App('qart-nvfp4-source-audit-cpu')

@app.function(image=base,cpu=2,memory=8192,timeout=300,retries=0,max_containers=1,scaledown_window=2)
def inspect_source():
    import subprocess
    code='''import inspect,json
from modelopt.torch.quantization.nn import TensorQuantizer
import modelopt.torch.quantization.tensor_quant as tq
result={}
for name in ('_fake_quantize','_get_amax','forward','_quant_forward'):
 if hasattr(TensorQuantizer,name):result['TensorQuantizer.'+name]=inspect.getsource(getattr(TensorQuantizer,name))
for name in dir(tq):
 if 'dynamic' in name and 'quant' in name:
  try:result['tensor_quant.'+name]=inspect.getsource(getattr(tq,name))
  except (TypeError,OSError):pass
print(json.dumps(result))
'''
    p=subprocess.run(['/usr/bin/python3','-c',code],capture_output=True,text=True,timeout=240)
    if p.returncode:raise RuntimeError(p.stderr)
    return {'stdout':p.stdout,'stderr':p.stderr}

@app.local_entrypoint()
def main():
    result=inspect_source.remote()
    Path('local_runs/recovery_nvfp4_source_audit.json').write_text(json.dumps(result),encoding='utf-8')
    print('CPU_SOURCE_AUDIT_SAVED',flush=True)
