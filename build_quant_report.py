"""Postprocess immutable matched PTQ/vLLM evidence without using a GPU."""
import argparse
import json
import re
from pathlib import Path
import pyarrow.parquet as pq
from qart.core import read_json, sha256, atomic_json


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('run_id'); args=parser.parse_args()
    project=Path(__file__).parent; root=project/'local_runs'/args.run_id
    report=read_json(root/'report.json'); assert report['status']=='COMPLETE'
    quant=read_json(root/'quant_report.json')
    paired={}
    for split in ('dev','math500'):
        tables={}
        for variant in ('bf16','nvfp4'):
            path=root/variant/f'{split}.parquet'
            assert sha256(path)==read_json(path.with_suffix('.sha256.json'))['sha256']
            tables[variant]=pq.read_table(path).to_pylist()
            assert len(tables[variant])==report[variant]['evals'][split]['n']
            assert sum(r['reward'] for r in tables[variant])==report[variant]['evals'][split]['correct']
            assert all(r['error'] is None for r in tables[variant])
        assert [r['prompt_id'] for r in tables['bf16']]==[r['prompt_id'] for r in tables['nvfp4']]
        assert all(a['prompt_token_ids']==b['prompt_token_ids'] for a,b in zip(tables['bf16'],tables['nvfp4']))
        paired[split]={'bf16_correct':sum(r['reward'] for r in tables['bf16']),
                       'nvfp4_correct':sum(r['reward'] for r in tables['nvfp4']),
                       'wrong_to_right':sum(a['reward']==0 and b['reward']==1 for a,b in zip(tables['bf16'],tables['nvfp4'])),
                       'right_to_wrong':sum(a['reward']==1 and b['reward']==0 for a,b in zip(tables['bf16'],tables['nvfp4']))}
    summaries={}
    for variant in ('bf16','nvfp4'):
        log=(root/variant/'server.log').read_text(encoding='utf-8')
        weight=re.search(r'(?:Model loading|Loading model weights) took ([\d.]+) GiB',log)
        cache=re.search(r'GPU KV cache size: ([\d,]+) tokens',log)
        ready=read_json(root/variant/'ready.json')
        summaries[variant]={'ready_s':ready['ready_s'],'ready_gpu_csv':ready['gpu_csv'],
                            'model_loading_gib':float(weight.group(1)) if weight else None,
                            'cache_tokens':int(cache.group(1).replace(',','')) if cache else None,
                            'kernel_evidence':[s for s in log.splitlines() if any(x in s.lower() for x in
                                                ('nvfp4','linear kernel','linearkernel','flash_attn','attention backend'))]}
    assert 'cutlass' in (root/'nvfp4'/'command.json').read_text()
    state=read_json(project/'local_runs/quant_shutdown_proof.json')
    assert state['containers']==[], 'GPU/container must be stopped before final report'
    before=read_json(project/'local_runs/quant_billing_before.json')
    after=read_json(project/'local_runs/quant_billing_after.json')
    cost=float(after['metered_cost_breakdown']['ephemeral_apps'])-float(before['metered_cost_breakdown']['ephemeral_apps'])
    b=report['bf16']['evals']; q=report['nvfp4']['evals']
    delta=100*(q['math500']['accuracy']-b['math500']['accuracy'])
    summary={'status':'AUDIT_PASS','paired':paired,'engine':summaries,'compute_snapshot_delta_usd':cost,
             'math500_accuracy_delta_pp':delta,'report':report}
    atomic_json(root/'summary.json',summary)
    def number(value): return '-' if value is None else f'{value:.3f}'
    quality_rows='\n'.join(f'| {v.upper()} | {report[v]["evals"]["dev"]["correct"]}/256 | '
                           f'{report[v]["evals"]["math500"]["correct"]}/500 '
                           f'({100*report[v]["evals"]["math500"]["accuracy"]:.1f}%) |' for v in ('bf16','nvfp4'))
    speed_rows='\n'.join(f'| {v.upper()} | {report[v]["evals"]["math500"]["generation_wall_s"]:.2f} | '
                         f'{report[v]["evals"]["math500"]["output_tok_s"]:.1f} | '
                         f'{number(report[v]["evals"]["math500"]["ttft_s"]["p50"])} / '
                         f'{number(report[v]["evals"]["math500"]["ttft_s"]["p95"])} | '
                         f'{number(1000*report[v]["evals"]["math500"]["tpot_s"]["p50"])} / '
                         f'{number(1000*report[v]["evals"]["math500"]["tpot_s"]["p95"])} | '
                         f'{report[v]["evals"]["math500"]["output_length"]["mean"]:.1f} | '
                         f'{report[v]["evals"]["math500"]["max_running"]:.0f} / '
                         f'{report[v]["evals"]["math500"]["max_waiting"]:.0f} |' for v in ('bf16','nvfp4'))
    text=f'''# QART — checkpoint gốc NVFP4 PTQ và vLLM CC500, 2026-12-04

COMPLETE; raw evidence audit PASS; GPU/container đã tắt.

## Chất lượng, cùng vLLM trên cùng một B200

| Format | Dev256 | MATH-500 |
|---|---:|---:|
{quality_rows}

NVFP4 − BF16: **{delta:+.1f} điểm phần trăm** trên MATH-500. Paired:
{paired['math500']['wrong_to_right']} sai→đúng, {paired['math500']['right_to_wrong']} đúng→sai.
Một recipe PTQ/một seed; không tune bằng benchmark. BF16 cũ bằng Transformers:
64,8%; RL BF16 69,4%; SFT BF16 67,0%. Các số cũ dùng backend khác, nên delta quant
chính ở đây phải lấy BF16-vLLM đối chứng của chính lượt này.

## Tốc độ: một đợt 500 request MATH-500, EOS tự nhiên

| Format | Generation wall (s) | Output tok/s tổng | TTFT p50/p95 (s) | TPOT p50/p95 (ms) | Token/request TB | Running/waiting max |
|---|---:|---:|---:|---:|---:|---:|
{speed_rows}

Generation wall tách verifier. TTFT đo ở client từ submit đến streamed token
đầu; bao gồm chờ. TPOT dùng khoảng first-to-last streamed token/(usage tokens−1),
không gọi khoảng thời gian giữa HTTP chunks là ITL từng token chính xác. Các
format có thể sinh khác số token/nội dung; luôn xem output length và cap-hit kèm
TPS. Prompt MATH-500 trung bình {b['math500']['input_tokens']/500:.1f} input tokens;
đây là bài toán math với prompt ngắn, không phải benchmark long-context.
Một burst chất lượng đồng thời là smoke tải; chưa phải repeated saturation
benchmark hoặc đo max sustainable concurrency, cũng không so tốc độ hai GPU khác.

Engine settings: stock vLLM0.33.0, one B200/TP1, max_num_seqs500, clientCC500,
max_num_batched_tokens16384, util0.96, max_model_len4096, chunkedprefill, CUDA
graph/compile mặc định, no prefix cache/speculation, BF16 KV. Ceiling3072,
greedy/natural EOS, prompt IDs và verifier giữ nguyên cho hai format.

## Quant và memory

- ModelOpt0.48.0 NVFP4_DEFAULT_CFG, algorithm max, không train/QAD.
- Calib128 unique train prompts/sample0, không lọc reward, observed prefix≤2048,
  tổng78.591tokens. Không dùng dev/MATH500 để calib hoặc chọn recipe.
- Quant load {quant['load_s']:.2f}s, calibration {quant['quant_calibration_s']:.2f}s,
  export {quant['export_s']:.2f}s, total {quant['wall_s']:.2f}s.
- Tensor dtypes: {json.dumps(quant['tensor_dtype_counts'])}. Packed weights và
  scales đã kiểm tra; embeddings/norm/lm_head được giữ theo recipe. Không gọi
  toàn model 4bit; đây là mixed representation của NVFP4 checkpoint.
- NVFP4 linear backend ép CUTLASS trên SM100/B200. Raw kernel/attention evidence
  trong server.log và summary.json; không dùng Hopper/Marlin W4A16 fallback.
- Model-associated load memory GiB: BF16 {summaries['bf16']['model_loading_gib']},
  NVFP4 {summaries['nvfp4']['model_loading_gib']}. KV capacity tokens: BF16
  {summaries['bf16']['cache_tokens']}, NVFP4 {summaries['nvfp4']['cache_tokens']}.
- Ready nvidia-smi BF16: {summaries['bf16']['ready_gpu_csv']}.
- Ready nvidia-smi NVFP4: {summaries['nvfp4']['ready_gpu_csv']}.
- Với util=.96, vLLM sử dụng phần lớn VRAM trống làm KV cache; tổng ready VRAM
  gần nhau không có nghĩa weight footprint bằng nhau. Peak/power/utilization raw
  theo thời gian trong resources.jsonl; running/waiting trong engine_metrics.

## Thời gian và lưu trữ

Job GPU wall {report['wall_s']/60:.2f}phút, gồm quant/load/compile/4eval/ghi.
Account compute snapshot delta ~USD {cost:.3f} credit, trong cửa sổ từ trước GPU
đến sau shutdown; không phải per-job invoice, chưa gồm phần CPU preparation
trước snapshot đầu. Số liệu billing có thể reconcile.
GPU shutdown đã xác nhận containerlist[]. Không chạy tiếp QAT, replay hay quant
bản RL/SFT cuối. Không tải weights về local.

Run {args.run_id}; source qart-bf16-s42-20261204-a03
checkpointstep_0000. Scientific commit2937fcb, exact code/binding receipt và
source archive ở Volume provenance/quant_a01_source.zip. GPU app
ap-y7s7Gw89KEKGmpMNHGMnjQ; profilepippa5/snowleopard132109.

Cloud model: qart-bf16-20261204:/quant_runs/{args.run_id}/nvfp4_checkpoint.
Local small evidence: D:/Downloads/qart/local_runs/{args.run_id}/.
Report: D:/Downloads/qart/NVFP4_SESSION_REPORT.md. Existing RL/SFT reports kept.
'''
    (project/'NVFP4_SESSION_REPORT.md').write_text(text,encoding='utf-8')
    print(json.dumps({'paired':paired,'compute_delta':cost,'engine':summaries},indent=2))


if __name__=='__main__': main()
