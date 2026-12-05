"""Evaluation-only helpers, independent of every training entrypoint."""
import hashlib
import json
from collections import defaultdict

def request_payload(row,sample_id):
    if sample_id not in range(4) or not 0<len(row['prompt_token_ids'])<4096:
        raise ValueError('invalid sample or context')
    material=f"qart-avg4-v1|42|{row['question_hash']}|{sample_id}".encode()
    seed=int.from_bytes(hashlib.sha256(material).digest()[:4],'big')%(2**31)
    return dict(model='qart',prompt=row['prompt_token_ids'],max_tokens=4096-len(row['prompt_token_ids']),
                temperature=1.,top_p=1.,top_k=-1,seed=seed,stream=True,
                stream_options={'include_usage':True},return_token_ids=True,
                repetition_penalty=1.,presence_penalty=0.,frequency_penalty=0.,ignore_eos=False)

def score_response(text,solution):
    from math_verify import parse,verify,LatexExtractionConfig,ExprExtractionConfig
    from qart.core import extract_boxed
    gold_box=extract_boxed(solution)
    if gold_box is None:raise ValueError('missing gold answer')
    # Parse the full reference: taking only its last box loses multi-answer sets.
    gold=parse(solution,extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
               extraction_mode='any_match',fallback_mode='first_match',parsing_timeout=2)
    if not gold:raise ValueError('invalid gold answer')
    try:
        pred=parse(text,extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()],
                   extraction_mode='any_match',fallback_mode='first_match',parsing_timeout=2)
        reward=int(bool(pred) and bool(verify(gold,pred,timeout_seconds=2)))
        info=dict(gold_parsed=[str(v) for v in gold],pred_parsed=[str(v) for v in pred])
    except Exception as e:
        reward=0;info=dict(gold_parsed=[str(v) for v in gold],pred_parsed=[],error=repr(e))
    box=extract_boxed(text)
    info['has_box']=box is not None and bool(box.strip())
    return dict(reward=reward,verification=info)

def summarize(rows):
    import numpy as np
    grouped=defaultdict(dict)
    for row in rows:
        q,j=row['prompt_id'],row['sample_id']
        if j not in range(4) or j in grouped[q]:raise ValueError('duplicate or invalid sample')
        grouped[q][j]=row
    if not grouped or any(set(v)!=set(range(4)) for v in grouped.values()):
        raise ValueError('incomplete avg@4')
    samples=np.array([[v[j]['reward'] for j in range(4)] for v in grouped.values()],dtype=float)
    if not np.isin(samples,[0,1]).all():raise ValueError('invalid reward')
    per_prompt=samples.mean(-1);rng=np.random.default_rng(42)
    boot=per_prompt[rng.integers(0,len(samples),size=(10000,len(samples)))].mean(-1)
    n=len(rows)
    return dict(prompts=len(samples),samples=n,correct=int(samples.sum()),avg_at_4=float(samples.mean()),
        pass_at_4=float((samples.max(-1)>0).mean()),per_replica_accuracy=samples.mean(0).tolist(),
        prompt_bootstrap_95_percentile_ci=np.quantile(boot,[.025,.975]).tolist(),
        cap_hit=sum(r['finish_reason']=='length' for r in rows),
        no_box=sum(not r['verification']['has_box'] for r in rows),
        parse_empty=sum(not r['verification']['pred_parsed'] for r in rows),
        mean_completion_tokens=float(np.mean([r['completion_tokens'] for r in rows])),
        p95_completion_tokens=float(np.quantile([r['completion_tokens'] for r in rows],.95)),
        note='Full-response Math-Verify; avg@4 estimates sampled pass@1; bootstrap clusters all4 samples by prompt')


def score_record(row):
    return {**row,**score_response(row['text'],row['solution'])}


def score_all(folder):
    """Runs only after the GPU function returned, so parsing cannot hold GPU idle."""
    import time
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    import pyarrow as pa
    import pyarrow.parquet as pq
    from qart.core import read_json,atomic_json,sha256
    folder=Path(folder);run=read_json(folder/'generation_report.json')
    assert run['status']=='COMPLETE' and run['new_optimizer_steps']==0
    start=time.monotonic();report=dict(status='SCORING',run_id=run['run_id'],protocol=run['protocol'],variants={})
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
        for variant in run['variants']:
            directory=folder/variant;entry={}
            for split in ('dev','math500'):
                raw=directory/f'{split}.raw.jsonl'
                receipt=read_json(directory/f'{split}.generation.json');assert sha256(raw)==receipt['raw_sha256']
                rows=[json.loads(line) for line in raw.read_text().splitlines()]
                scored=list(pool.map(score_record,rows,chunksize=16))
                summary=summarize(scored);summary.update(generation=receipt,parser='math-verify0.9.0/full-response/default-extraction',
                    scoring_wall_s=time.monotonic()-start)
                path=directory/f'{split}.parquet';pq.write_table(pa.Table.from_pylist(scored),path,compression='zstd')
                atomic_json(path.with_suffix('.sha256.json'),dict(sha256=sha256(path)))
                atomic_json(directory/f'{split}.json',summary);entry[split]=summary
                atomic_json(folder/'scoring_status.json',dict(variant=variant,split=split,summary=summary))
                print('AVG4_SCORE',variant,split,json.dumps(summary),flush=True)
            report['variants'][variant]=entry;atomic_json(folder/'partial_scored_report.json',report)
    report.update(status='COMPLETE',scoring_wall_s=time.monotonic()-start,new_optimizer_steps=0)
    atomic_json(folder/'report.json',report);print('AVG4_SCORING_COMPLETE',flush=True)
    return report


if __name__=='__main__':
    import sys
    if sys.argv[1]=='score':score_all(sys.argv[2])
    else:raise ValueError(sys.argv[1])
