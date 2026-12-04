"""Read-only audits and reporting for the exact-runtime BF16/QAT controls."""
import argparse
import json
from pathlib import Path
import pyarrow.parquet as pq
from qart.core import read_json,sha256,atomic_json
from audit_sft_history import audit


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_id');args=parser.parse_args()
    root=Path(__file__).parent;folder=root/'local_runs'/args.run_id
    report=read_json(folder/'report.json');assert report['status']=='COMPLETE'
    previous=read_json(root/'local_runs/qart-grpo-ptq-nvfp4-s42-20261204-a01/comparison_summary.json')
    variants={**previous['variants'],**report['variants']}
    source=root/'local_runs/qart-bf16-s42-20261204-a03'
    history=audit(folder,source);assert history==report['history_validation']
    gate=read_json(folder/'cpu_gate.json')
    assert gate['qat_off_export']['clean_parameter_equality']=='bitwise'
    assert gate['qat_off_export']['cpu_forward_max_abs_error']==0
    assert gate['qat_off_export']['quantizers_disabled']==392
    locations={n:folder/n for n in report['variants']}
    locations.update(sft_nvfp4_forward=root/'local_runs/qart-sft-nvfp4-s42-20261204-a01/sft_nvfp4_forward',
                     sft_bf16=root/'local_runs/qart-sft-nvfp4-s42-20261204-a01/sft_bf16',
                     sft_bf16_ptq=root/'local_runs/qart-sft-nvfp4-s42-20261204-a01/sft_bf16_ptq')
    tables={}
    for name,location in locations.items():
        tables[name]={}
        for split,n in [('dev',256),('math500',500)]:
            path=location/f'{split}.parquet';assert sha256(path)==read_json(path.with_suffix('.sha256.json'))['sha256']
            rows=pq.read_table(path).to_pylist();tables[name][split]=rows
            assert len(rows)==n and all(r['error'] is None for r in rows)
            assert sum(r['reward'] for r in rows)==variants[name]['evals'][split]['correct']
    pairs={}
    for label,a,b in [('same_runtime_qat_vs_ptq','matched_sft_ptq','sft_nvfp4_forward'),
                       ('matched_sft_quant_loss','matched_sft_bf16','matched_sft_ptq'),
                       ('qat_quant_loss','qat_qdq_off_bf16','sft_nvfp4_forward'),
                       ('same_runtime_bf16_difference','matched_sft_bf16','qat_qdq_off_bf16'),
                       ('runtime_bf16_difference','sft_bf16','matched_sft_bf16'),
                       ('runtime_ptq_difference','sft_bf16_ptq','matched_sft_ptq')]:
        pairs[label]={}
        for split in ('dev','math500'):
            first,second=tables[a][split],tables[b][split]
            assert all(x['prompt_id']==y['prompt_id'] and x['prompt_token_ids']==y['prompt_token_ids'] for x,y in zip(first,second))
            pairs[label][split]={'wrong_to_right':sum(x['reward']==0 and y['reward']==1 for x,y in zip(first,second)),
                                'right_to_wrong':sum(x['reward']==1 and y['reward']==0 for x,y in zip(first,second)),
                                'net':sum(y['reward']-x['reward'] for x,y in zip(first,second))}
    assert 'Using CutlassNvFp4LinearKernel' in (folder/'matched_sft_ptq/server.log').read_text(encoding='utf-8')
    off_log=(folder/'qat_qdq_off_bf16/server.log').read_text(encoding='utf-8')
    assert 'Using CutlassNvFp4LinearKernel' not in off_log
    proof=read_json(root/'local_runs/matched_shutdown_proof.json')
    assert proof['containers']==[] and proof['app']['state']=='stopped'
    before=read_json(root/'local_runs/matched_billing_before.json');after=read_json(root/'local_runs/matched_billing_after.json')
    cost=float(after['metered_cost_breakdown']['ephemeral_apps'])-float(before['metered_cost_breakdown']['ephemeral_apps'])
    metrics=[json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
    assert len(metrics)==50 and [r['step'] for r in metrics]==list(range(1,51))
    stats={'update_s':sum(r['update_total_s'] for r in metrics),'peak_allocated_gib':max(r['peak_allocated_gib'] for r in metrics),
           'peak_reserved_gib':max(r['peak_reserved_gib'] for r in metrics)}
    summary={'status':'PASS','variants':variants,'paired':pairs,'history':history,'stats':stats,'compute_snapshot_delta_usd':cost}
    atomic_json(folder/'comparison_summary.json',summary)
    names={'original_bf16':'Gốc BF16','original_ptq':'Gốc → PTQ NVFP4',
           'grpo_bf16':'GRPO BF16','grpo_ptq':'GRPO → PTQ NVFP4',
           'sft_bf16':'SFT BF16, runtime cũ','sft_bf16_ptq':'SFT → PTQ, runtime cũ',
           'matched_sft_bf16':'SFT BF16, runtime khớp QAT','matched_sft_ptq':'SFT → PTQ, runtime khớp QAT',
           'qat_qdq_off_bf16':'QAT learned weights, tắt QDQ → BF16',
           'sft_nvfp4_forward':'QAT learned weights → packed NVFP4'}
    rows=[]
    for name in names:
        d,m=(variants[name]['evals'][s] for s in ('dev','math500'))
        rows.append(f'| {names[name]} | {d["correct"]}/256 ({100*d["accuracy"]:.2f}%) | {m["correct"]}/500 ({100*m["accuracy"]:.1f}%) | {m["cap_hit"]}/500 |')
    table='\n'.join(rows)
    delta=pairs['same_runtime_qat_vs_ptq']['math500']['net']
    text=f'''# QART — matched training runtime and QAT QDQ-off control

2026-12-04. COMPLETE. Raw-output/SHA/chronology/NLL audits PASS; GPU stopped.

| Training/deployment | Dev256 | MATH500 | MATH cap-hit |
|---|---:|---:|---:|
{table}

Mỗi câu một completion greedy, natural EOS/max3072 tokens. CC500 là concurrency.
MATH500/Dev256 không vào training hoặc calibration. Historical Transformers
scores remain separate in COMPARISON_GRPO_PTQ_REPORT.md.

Matched-runtime QAT vs BF16-SFT→PTQ: net {delta:+d} questions/{delta/5:+.1f}pp MATH500.
Full paired transitions for both splits are in comparison_summary.json.
On MATH500 both learned BF16 checkpoints score347/500; their NVFP4 versions
score294/500 vs326/500. The measured quantization gap is53 vs21 questions,
or10.6pp vs4.2pp. Equal aggregate accuracy is not identical behavior.

## What changed and what remained fixed

- New BF16-SFT starts from exact C0, never from RL/SFT final. Same1845 records,
  original source/group/sample order,868424 completiontokens,50steps, masks,
  LR1e-6/warmup5/betas.9,.999/eps1e-8/wd0/clip1/micro1/full BF16+FP32master.
- New training uses the same pinned QAT image package versions and B200 class,
  SDPA/nonreentrant gradient checkpointing, TF32 off/dropout0/seed42.
  Original qart.update_sft/MasterAdam/evaluation helpers have identical SHA.
- BF16 smoke weights/buffers/RNG restored exactly, fresh optimizer. Full
  checkpoints25/50 and learner probabilities retained. History audit PASS.
- PTQ uses unchanged NVFP4_DEFAULT_CFG/max and128train-only calibration
  sequences/78591tokens, same exclusions. No recipe/benchmark tuning.
- QAT-off uses original BF16 learned weights from the full saved ModelOpt
  step50 checkpoint, not weights reconstructed from packed FP4. All392 QDQ
  disabled, clean HF export exact parameter equality and CPU forward logits
  bitwise identical to restored QAT with QDQ off. No additional QAT update.
- All three new evals stockvLLM0.33/TP1/CC500/util.96/context4096/output3072/
  maxbatched16384/BF16KV, normal CUDAgraph/compile, chunkedprefill, no prefix
  or speculation. NVFP4 native CUTLASS; BF16 clean config has no quant metadata.
- Existing QAT packed score is reused with the same vLLM/package/settings;
  separate run/GPU UUID means exact same physical GPU was not guaranteed.

One training seed/recipe; no shuffled control, new source RL, new QAT, new data
or scale training. The runtime confound of the old BF16 control is now addressed
by an actual same-runtime control; sampling/seed/physical-device variability
and the untested chronological-order contribution remain limitations.

The NVFP4 server printed EngineDeadError during controlled process-group
shutdown after both evaluations had completed. All2268 new evaluated requests
have error=null and intact outputs/counts; this was not a failed inference run.
The raw shutdown traceback and final no-container proof are preserved.

GPU wall {report['wall_s']/60:.2f}min, BF16 update {stats['update_s']/60:.2f}min,
peakallocated/reserved {stats['peak_allocated_gib']:.2f}/{stats['peak_reserved_gib']:.2f}GiB.
Account compute snapshotdelta ~${cost:.3f}credit, not a per-job invoice and may reconcile.
Raw evidence: local_runs/{args.run_id}/. Model/optimizer weights remain private
on Modal Volume qart-bf16-20261204:/qat_runs/{args.run_id}/checkpoints/.
QAT clean BF16 export: /matched_prepared_20261204_a01/qat_off_bf16_checkpoint.

STOP. No GPU containers remain. No automatic next training or tuning run.
'''
    (root/'MATCHED_RUNTIME_SESSION_REPORT.md').write_text(text,encoding='utf-8')
    print(table);print(json.dumps({'paired':pairs,'stats':stats,'cost':cost,'wall_minutes':report['wall_s']/60},indent=2))


if __name__=='__main__':main()
