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
image=(base.add_local_dir(str(ROOT/'tests'),'/root/tests').add_local_dir(str(ROOT/'qart'),'/root/qart')
       .add_local_file(str(ROOT/'replay_kl.py'),'/root/replay_kl.py'))

@app.function(image=image,cpu=4,memory=8192,timeout=300,retries=0,max_containers=1,scaledown_window=2)
def tests():
    import subprocess
    p=subprocess.run(['/usr/bin/python3','-m','unittest','discover','-s','/root/tests','-p','test_replay_kl.py','-v'],
                     capture_output=True,text=True,timeout=240,cwd='/root')
    return {'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}

@app.local_entrypoint()
def main(action:str='green'):
    result=tests.remote();print(json.dumps(result,indent=2))
    if action=='red':assert result['returncode'] and 'NotImplementedError' in result['stderr']
    else:assert result['returncode']==0
