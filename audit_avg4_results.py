"""Offline matched-seed integrity and prompt-cluster paired comparisons."""
import json
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from qart.core import sha256

def audit(run_id):
    root=Path(__file__).parent;folder=root/'local_runs'/run_id
    report=json.loads((folder/'report.json').read_text());gate=json.loads((folder/'cpu_gate.json').read_text())
    data={};rows_total=0;reference={};common_command=None;gpu_uuids=set()
    for name,entry in report['variants'].items():
        command=json.loads((folder/name/'command.json').read_text())
        normalized=command.copy();normalized[normalized.index('serve')+1]='<MODEL>'
        for flag in ('--quantization','--linear-backend'):
            if flag in normalized:
                index=normalized.index(flag);del normalized[index:index+2]
        if common_command is None:common_command=normalized
        assert normalized==common_command,(name,'serve controls differ')
        assert command[command.index('--max-model-len')+1]=='4096'
        assert command[command.index('--max-num-seqs')+1]=='2048'
        gpu_uuids.add(json.loads((folder/name/'ready.json').read_text())['gpu_csv'].split(',')[0])
        for split,n in (('dev',256),('math500',500)):
            path=folder/name/(split+'.parquet');assert sha256(path)==json.loads(path.with_suffix('.sha256.json').read_text())['sha256']
            rows=pq.read_table(path).to_pylist();assert len(rows)==n*4
            grouped={}
            for r in rows:
                key=(r['prompt_id'],r['sample_id']);assert key not in grouped
                assert len(r['prompt_token_ids'])+len(r['completion_token_ids'])<=4096
                assert r['max_tokens']==4096-len(r['prompt_token_ids'])
                assert r['completion_tokens']==len(r['completion_token_ids']) and not r['error']
                assert r['temperature']==r['top_p']==1.
                grouped[key]=r
            keys=sorted(grouped);assert len({k[0] for k in keys})==n
            fingerprints={k:(grouped[k]['seed'],grouped[k]['question_hash'],tuple(grouped[k]['prompt_token_ids'])) for k in keys}
            if split not in reference:reference[split]=fingerprints
            assert fingerprints==reference[split],(name,split,'seed/prompt differs')
            y=np.array([grouped[k]['reward'] for k in keys],dtype=float).reshape(n,4)
            assert abs(y.mean()-entry[split]['avg_at_4'])<1e-12
            assert int(y.sum())==entry[split]['correct']
            assert int(sum(r['finish_reason']=='length' for r in rows))==entry[split]['cap_hit']
            data[name,split]=y.mean(-1);rows_total+=len(rows)
    assert rows_total==42336 and len(report['variants'])==14
    assert len(gpu_uuids)==1
    pairs={};rng=np.random.default_rng(42)
    for left,right in [('c0_bf16','c0_ptq'),('rl_bf16','rl_ptq'),('matched_sft_ptq','qat_nvfp4'),
                       ('rl_ptq','qat_nvfp4'),('recovery_nvfp4','qat_nvfp4'),('qat_nvfp4','kl_nvfp4'),
                       ('qat_bf16_off','qat_nvfp4'),('kl_bf16_off','kl_nvfp4')]:
        for split in ('dev','math500'):
            delta=data[right,split]-data[left,split]
            boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(-1)
            pairs[f'{left}__to__{right}_{split}']=dict(right_minus_left=float(delta.mean()),
                bootstrap95=np.quantile(boot,[.025,.975]).tolist(),prompts_better=int((delta>0).sum()),
                prompts_worse=int((delta<0).sum()),prompts_tied=int((delta==0).sum()))
    contrasts={}
    for split in ('dev','math500'):
        definitions={
            'qat_vs_matched_sft_quant_gap':(data['qat_nvfp4',split]-data['qat_bf16_off',split])-(data['matched_sft_ptq',split]-data['matched_sft_bf16',split]),
            'kl_vs_qat_quant_gap':(data['kl_nvfp4',split]-data['kl_bf16_off',split])-(data['qat_nvfp4',split]-data['qat_bf16_off',split])}
        for name,delta in definitions.items():
            boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(-1)
            contrasts[name+'_'+split]=dict(difference_in_quant_gaps=float(delta.mean()),
                bootstrap95=np.quantile(boot,[.025,.975]).tolist(),note='Exploratory difference-in-differences; positive means smaller observed quantization gap')
    result=dict(status='PASS',total_responses=rows_total,variants=14,parquet_files=28,
        same_seed_and_prompt_map=True,identical_serve_controls=True,same_physical_gpu=list(gpu_uuids),
        all_contexts_within4096=True,new_optimizer_steps=report['new_optimizer_steps'],pairs=pairs,contrasts=contrasts)
    (folder/'independent_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':audit(sys.argv[1])
