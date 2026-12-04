"""Offline paired comparison of native QAT/SFT/PTQ serving results."""
import argparse
import csv
import json
from pathlib import Path
import pyarrow.parquet as pq
from qart.core import read_json,sha256,atomic_json
from audit_sft_history import audit


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_id');args=parser.parse_args()
    project=Path(__file__).parent;folder=project/'local_runs'/args.run_id
    report=read_json(folder/'report.json');assert report['status']=='COMPLETE'
    history=audit(folder,project/'local_runs/qart-bf16-s42-20261204-a03')
    assert history['status']=='PASS'
    smoke=read_json(folder/'smoke.json');assert smoke['status']=='PASS'
    assert smoke['exact_initial_weights_and_buffers_restored'] and smoke['fresh_optimizer'] and smoke['rng_restored']
    original=project/'local_runs/qart-ptq-c0-nvfp4-s42-20261204-a01'
    variants={'original_bf16':report['original_bf16'],'original_ptq':report['original_ptq'],**report['variants']}
    paths={'original_bf16':original/'bf16','original_ptq':original/'nvfp4',
           **{key:folder/key for key in report['variants']}}
    tables={};paired={}
    for name,location in paths.items():
        tables[name]={}
        for split in ('dev','math500'):
            path=location/f'{split}.parquet'
            assert sha256(path)==read_json(path.with_suffix('.sha256.json'))['sha256']
            rows=pq.read_table(path).to_pylist();tables[name][split]=rows
            assert len(rows)==variants[name]['evals'][split]['n']
            assert sum(r['reward'] for r in rows)==variants[name]['evals'][split]['correct']
            assert all(r['error'] is None for r in rows)
    target=tables['sft_nvfp4_forward']
    for name,reference in tables.items():
        paired[name]={}
        for split in ('dev','math500'):
            first,second=reference[split],target[split]
            assert [r['prompt_id'] for r in first]==[r['prompt_id'] for r in second]
            assert all(a['prompt_token_ids']==b['prompt_token_ids'] for a,b in zip(first,second))
            paired[name][split]={'wrong_to_right':sum(a['reward']==0 and b['reward']==1 for a,b in zip(first,second)),
                                 'right_to_wrong':sum(a['reward']==1 and b['reward']==0 for a,b in zip(first,second)),
                                 'net_questions':sum(b['reward']-a['reward'] for a,b in zip(first,second))}
    shutdown=read_json(project/'local_runs/qat_shutdown_proof.json')
    assert shutdown['containers']==[] and shutdown['app']['state']=='stopped'
    for name in ('sft_bf16_ptq','sft_nvfp4_forward'):
        assert 'Using CutlassNvFp4LinearKernel' in (folder/name/'server.log').read_text(encoding='utf-8')
    before=read_json(project/'local_runs/qat_billing_before.json')
    after=read_json(project/'local_runs/qat_billing_after.json')
    cost=float(after['metered_cost_breakdown']['ephemeral_apps'])-float(before['metered_cost_breakdown']['ephemeral_apps'])
    metrics=[json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()]
    fields=('step','nll','grad_norm','lr','records','tokens','correct_cap_hit',
            'from_all_correct_groups','update_total_s','master_update_norm','bf16_elements_changed')
    with (folder/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(metrics)
    stats={'update_wall_s':sum(r['update_total_s'] for r in metrics),
           'peak_allocated_gib':max(r['peak_allocated_gib'] for r in metrics),
           'peak_reserved_gib':max(r['peak_reserved_gib'] for r in metrics),
           'grad_norm_min':min(r['grad_norm'] for r in metrics),'grad_norm_max':max(r['grad_norm'] for r in metrics)}
    result={'status':'PASS','paired':paired,'stats':stats,'compute_snapshot_delta_usd':cost,'variants':variants}
    verifier=read_json(project/'local_runs/qat_verifier_consistency.json')
    assert all(not v['changed'] for v in verifier.values())
    result['historical_verifier_consistency']=verifier
    atomic_json(folder/'summary.json',result)
    names={'original_bf16':'C0 BF16','original_ptq':'C0 → PTQ NVFP4','sft_bf16':'SFT BF16 → BF16',
           'sft_bf16_ptq':'SFT BF16 → PTQ NVFP4','sft_nvfp4_forward':'SFT NVFP4-forward → NVFP4'}
    quality='\n'.join(f'| {names[name]} | {v["evals"]["dev"]["correct"]}/256 '
                      f'({100*v["evals"]["dev"]["accuracy"]:.2f}%) | '
                      f'{v["evals"]["math500"]["correct"]}/500 ({100*v["evals"]["math500"]["accuracy"]:.1f}%) |'
                      for name,v in variants.items())
    perf='\n'.join(f'| {names[name]} | {v["evals"]["math500"]["generation_wall_s"]:.2f} | '
                   f'{v["evals"]["math500"]["output_tok_s"]:.0f} | '
                   f'{v["evals"]["math500"]["ttft_s"]["p50"]:.3f}/'
                   f'{v["evals"]["math500"]["ttft_s"]["p95"]:.3f} | '
                   f'{1000*v["evals"]["math500"]["tpot_s"]["p50"]:.2f}/'
                   f'{1000*v["evals"]["math500"]["tpot_s"]["p95"]:.2f} | '
                   f'{v["evals"]["math500"]["output_length"]["mean"]:.1f} | '
                   f'{v["evals"]["math500"]["cap_hit"]}/500 |' for name,v in variants.items())
    text=f'''# QART — chronological NVFP4-forward SFT, 2026-12-04

COMPLETE, history/gradient/export/native-serving audits PASS; GPU đã tắt.

## Kết quả cùng vLLM CC500/B200

| Training/deployment | Dev256 | MATH-500 |
|---|---:|---:|
{quality}

QAT so với C0-PTQ: {paired['original_ptq']['math500']['net_questions']:+d} câu,
{paired['original_ptq']['math500']['net_questions']/5:+.1f} điểm phần trăm.
QAT so với BF16-SFT rồi PTQ: {paired['sft_bf16_ptq']['math500']['net_questions']:+d} câu,
{paired['sft_bf16_ptq']['math500']['net_questions']/5:+.1f} điểm phần trăm.
QAT so với BF16-SFT giữ BF16: {paired['sft_bf16']['math500']['net_questions']:+d} câu.
Paired wrong→right/right→wrong đầy đủ trong summary.json. C0 BF16/PTQ được dùng
lại từ lượt trước, cùng model GPU/runtime/settings; không load/eval lại chúng.

## Chính xác đã train gì

- Init C0, không init từ SFT/RL final hoặc packed low-bit weights.
- ModelOpt0.48.0 NVFP4_DEFAULT_CFG: QDQ weight+activation trong forward, vendor
  STE backward; GEMM training vẫn dùng BF16. Không gọi đây là native FP4 training.
- BF16 full weights + FP32 master/Adam, đúng LR1e-6/warmup5/betas.9,.999/eps1e-8/
  weightdecay0/gradclip1, microbatch1 và gradient checkpointing như BF16-SFT.
- 1845positive trajectories,377prompts,868424completiontokens,50source batches,
  một pass/50updates. Không shuffle, không pack qua boundary, không sinh rollout
  training mới. Giữ9correct cap-hit và208records từ all-correct groups.
- Completion-only NLL tổng theo token/batch, không dùng behaviorlogp/advantage
  làm trọng số. Dữ liệu/tokens/masks/sourceIDs/NLL được audit toàn bộ.
- Calib128unique train prompts/sample0/78591tokens, đúng manifest PTQ cũ.
  Freeze calibration sau init; giữ thuật toán dynamic blockscales, không học
  scale, không thay exclusions, không post-train recalibration.
- Smoke xác nhận QDQ đổi weight/input, gradient attention+MLP finite/nonzero và
  optimizer thực cập nhật; restore weights/buffers/RNG chính xác, fresh optimizer.
- Frozen calibration digest kiểm tra sau mỗi update. Checkpoints25/50 có full
  ModelOpt state + master/optimizer/RNG, giữ riêng trước packed export cuối.
- BF16-SFT final được đo thêm dưới vLLM và quant bằng cùng recipe/calibdata để
  tạo đối chứng SFT→PTQ rẻ; không train lại BF16-SFT.

## Serving và latency

| Model | Generation s | Output tok/s tổng | TTFT p50/p95 s | TPOT p50/p95 ms | Tokens/request TB | Cap-hit |
|---|---:|---:|---:|---:|---:|---:|
{perf}

Stock vLLM0.33.0, one B200/TP1, CC500/maxseqs500/maxbatched16384/util.96,
context4096/outputceiling3072, greedy/naturalEOS, no prefix/speculation, BF16KV,
normal CUDA graphs/compile. NVFP4 variants confirm CutlassNvFp4LinearKernel.
Same prompt IDs/verifier. TTFT includes waiting; TPOT from first-to-last streamed
token divided by usage tokens−1. Different formats generate different lengths;
do not interpret aggregate TPS alone as a latency or capability improvement.
Math prompts average94inputtokens: one burst, not long-context or max-capacity
deployment benchmark. Raw running/waiting and resource traces are retained.

## Tài nguyên và giới hạn kết luận

- GPU job wall {report['wall_s']/60:.2f}min; total update {stats['update_wall_s']/60:.2f}min.
- Peak training allocated/reserved {stats['peak_allocated_gib']:.2f}/{stats['peak_reserved_gib']:.2f}GiB;
  gradnorm range {stats['grad_norm_min']:.4f}–{stats['grad_norm_max']:.4f}.
- Account compute snapshot delta ~USD{cost:.3f}credit, window trước GPU→sau
  shutdown, not per-job invoice; excludes earlier CPU preparation and may reconcile.
- One seed/pilot; không tune LR/recipe/checkpoint từ MATH-500, không shuffled
  control. Kết quả này chưa xác định causal effect của curriculum hay thay thế
  study nhiều seed/recipe và BF16-SFT training control cùng runtime.
- Training runtime mới: torch2.14+cu130/HF5.20.2/B200; BF16-SFT training cũ dùng
  torch2.6/HF4.51.3/L40S. Thuật toán/hyperparameters/data/order giữ nguyên nhưng
  matched evaluation không xóa training-runtime confound. Old HF scores64.8/
  69.4/67.0 không được dùng thay matched vLLM controls ở bảng chính.
- CPU đã re-score toàn bộ1500output HF cũ (C0/RL/SFT) bằng verifier hiện tại:
  không một reward nào đổi. Vì vậy chênh điểm HF/vLLM nằm ở generation output,
  không phải verifier; chưa cô lập riêng ảnh hưởng decoder/GPU/runtime/kernel.
- ModelOpt cảnh báo HF5.20.2 chưa tested chính thức; thực tế gradient/train/
  export/native inference đã PASS. Không sửa vLLM/kernel.

Run {args.run_id}, scientific commit6f0d500, branchqart-sft-nvfp4-forward,
pippa5/snowleopard132109. Source/checksums/codebinding trong cpu_gate.json.
Packed checkpoint: qart-bf16-20261204:/qat_runs/{args.run_id}/nvfp4_checkpoint.
Full recovery: cùng folder/checkpoints/step_0025 vàstep_0050. Không tải weights
về local. Small raw logs/evals: D:/Downloads/qart/local_runs/{args.run_id}/.

STOP: user task completed; no extra epochs, RL, replay-PG or scale-learning run.
'''
    (project/'QAT_SESSION_REPORT.md').write_text(text,encoding='utf-8')
    print(json.dumps({'quality':{k:{s:v['evals'][s]['correct'] for s in ('dev','math500')} for k,v in variants.items()},
                      'paired':paired,'stats':stats,'compute_delta':cost},indent=2))


if __name__=='__main__':main()
