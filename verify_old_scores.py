"""Read-only CPU check: rescore old HF outputs with the current verifier."""
import json
from pathlib import Path
import modal

app=modal.App('qart-verifier-consistency-cpu-only')
volume=modal.Volume.from_name('qart-bf16-20261204',create_if_missing=False)
image=(modal.Image.from_registry('vllm/vllm-openai:v0.33.0',add_python='3.12').entrypoint([])
       .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
       .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
       .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
             'DO_NOT_TRACK':'1','VLLM_NO_USAGE_STATS':'1','PYTHONPATH':'/root'})
       .add_local_dir(str(Path(__file__).parent/'qart'),'/root/qart'))


@app.function(image=image,cpu=2,memory=4096,timeout=300,retries=0,max_containers=1,
              scaledown_window=2,volumes={'/data':volume})
def check():
    import subprocess
    code='''import json,pyarrow.parquet as pq
from qart.core import verify_answer
paths={'original':'/data/runs/qart-bf16-s42-20261204-a03/eval/math500_step0.parquet',
'rl':'/data/runs/qart-bf16-s42-20261204-a03/eval/math500_step50.parquet',
'sft':'/data/runs/qart-rs-bf16-s42-20261204-a01/eval/math500_step50.parquet'}
out={}
for key,path in paths.items():
 rows=pq.read_table(path).to_pylist();changes=[];correct=0
 for r in rows:
  reward,info=verify_answer(r['text'],r['solution']);correct+=reward
  if reward!=r['reward']:changes.append({'id':r['prompt_id'],'old':r['reward'],'new':reward})
 out[key]={'old_correct':sum(r['reward'] for r in rows),'new_correct':correct,'changed':changes,'n':len(rows)}
print(json.dumps(out))
'''
    p=subprocess.run(['/usr/bin/python3','-c',code],capture_output=True,text=True,timeout=240)
    if p.returncode:raise RuntimeError(p.stderr)
    return json.loads(p.stdout)


@app.local_entrypoint()
def main():print(json.dumps(check.remote(),indent=2))
