"""CPU-only sensitivity check of old no-box failures; never replace old scores."""
import gzip
import hashlib
import json
from pathlib import Path
import modal

ROOT = Path(__file__).parent
INPUT = ROOT/'local_runs/eval_format_candidates_20261205.jsonl.gz'
base = (modal.Image.from_registry('vllm/vllm-openai:v0.33.0', add_python='3.12').entrypoint([])
        .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
        .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
        .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
              'DO_NOT_TRACK':'1','VLLM_NO_USAGE_STATS':'1'}))
image = base.add_local_file(str(INPUT), '/root/candidates.jsonl.gz')
app = modal.App('qart-eval-format-audit-cpu-only')

@app.function(image=image, cpu=4, memory=8192, timeout=900, retries=0,
              max_containers=1, scaledown_window=2)
def inspect_saved_outputs():
    import subprocess
    code = r'''
import gzip,json,time,importlib.metadata,collections,inspect
from math_verify import parse,verify,LatexExtractionConfig,ExprExtractionConfig
started=time.monotonic();results=[];errors=collections.Counter()
with gzip.open('/root/candidates.jsonl.gz','rt',encoding='utf-8') as stream:
 for i,line in enumerate(stream):
  row=json.loads(line)
  try:
   gold=parse('\\boxed{'+row['gold_box']+'}',extraction_config=[LatexExtractionConfig()],parsing_timeout=2)
   prediction=parse(row['text'],extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()],parsing_timeout=2)
   ok=bool(gold) and bool(prediction) and bool(verify(gold,prediction,timeout_seconds=2))
   result={k:row[k] for k in ('variant','split','prompt_id','capped','repetition_flag','text_sha256')}
   result.update(fallback_correct=ok,gold_parsed=[str(v) for v in gold],pred_parsed=[str(v) for v in prediction])
  except Exception as e:
   errors[type(e).__name__]+=1
   result={k:row[k] for k in ('variant','split','prompt_id','capped','repetition_flag','text_sha256')}
   result.update(fallback_correct=False,error=repr(e))
  results.append(result)
  if (i+1)%100==0:print('FORMAT_CPU_PROGRESS',i+1,flush=True)
summary={}
for r in results:
 key=r['variant']+'_'+r['split'];s=summary.setdefault(key,dict(no_box_cases=0,fallback_matches=0,uncapped_nonloop_matches=0))
 s['no_box_cases']+=1;s['fallback_matches']+=r['fallback_correct']
 s['uncapped_nonloop_matches']+=r['fallback_correct'] and not r['capped'] and not r['repetition_flag']
print('RESULT_JSON '+json.dumps(dict(status='COMPLETE',scope='no-box-only parser sensitivity, not a new primary benchmark',
    packages={n:importlib.metadata.version(n) for n in ('math-verify','latex2sympy2_extended','sympy')},
    parse_signature=str(inspect.signature(parse)),summary=summary,rows=results,errors=dict(errors),wall_s=time.monotonic()-started)))
'''
    p = subprocess.run(['/usr/bin/python3', '-c', code], capture_output=True, text=True, timeout=840)
    if p.returncode:
        return dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
    prefix, raw = p.stdout.split('RESULT_JSON ', 1)
    return dict(returncode=0,result=json.loads(raw),progress=prefix,stderr=p.stderr)

@app.local_entrypoint()
def main():
    result = inspect_saved_outputs.remote()
    path = ROOT/'local_runs/eval_format_audit_cpu_20261205.json'
    assert not path.exists()
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='result'},ensure_ascii=False))
    if result['returncode']:
        raise RuntimeError('CPU format audit failed; raw evidence retained')
    print(json.dumps({k:v for k,v in result['result'].items() if k!='rows'},ensure_ascii=False,indent=2))


def prepare_payload():
    import pyarrow.parquet as pq
    from audit_eval_outputs import VARIANTS,boxes,repetition
    count=0
    with gzip.open(INPUT,'wt',encoding='utf-8') as stream:
        for variant,(run,folder) in VARIANTS.items():
            for split in ('dev','math500'):
                path=ROOT/'local_runs'/run/folder/f'{split}.parquet'
                for row in pq.read_table(path).to_pylist():
                    if (row.get('verification') or {}).get('error')!='no_boxed_answer':
                        continue
                    gold=boxes(row['solution']);assert gold and row['reward']==0
                    payload=dict(variant=variant,split=split,prompt_id=row['prompt_id'],
                        text=row['text'],gold_box=gold[-1],capped=row['finish_reason']=='length',
                        repetition_flag=repetition(row['completion_token_ids'],row['text'])['flag'],
                        text_sha256=hashlib.sha256(row['text'].encode()).hexdigest())
                    stream.write(json.dumps(payload,ensure_ascii=False)+'\n');count+=1
    print('CPU_FORMAT_PAYLOAD',count,'records',INPUT.stat().st_size,'bytes')
