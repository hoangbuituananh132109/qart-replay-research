"""Audit the final GRPO control and build the complete matched score table."""
import argparse
import json
from pathlib import Path
import pyarrow.parquet as pq
from qart.core import read_json,sha256,atomic_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_id');args=parser.parse_args()
    project=Path(__file__).parent;folder=project/'local_runs'/args.run_id
    report=read_json(folder/'report.json');assert report['status']=='COMPLETE' and report['no_training']
    previous=read_json(project/'local_runs/qart-sft-nvfp4-s42-20261204-a01/summary.json')
    variants={**previous['variants'],'grpo_bf16':report['grpo_bf16'],'grpo_ptq':report['grpo_ptq']}
    locations={name:project/'local_runs/qart-sft-nvfp4-s42-20261204-a01'/name
               for name in ('sft_bf16','sft_bf16_ptq','sft_nvfp4_forward')}
    locations.update(original_bf16=project/'local_runs/qart-ptq-c0-nvfp4-s42-20261204-a01/bf16',
                     original_ptq=project/'local_runs/qart-ptq-c0-nvfp4-s42-20261204-a01/nvfp4',
                     grpo_bf16=folder/'grpo_bf16',grpo_ptq=folder/'grpo_ptq')
    tables={};pairs={}
    for name,location in locations.items():
        tables[name]={}
        for split in ('dev','math500'):
            path=location/f'{split}.parquet'
            assert sha256(path)==read_json(path.with_suffix('.sha256.json'))['sha256']
            rows=pq.read_table(path).to_pylist();tables[name][split]=rows
            assert len(rows)==variants[name]['evals'][split]['n']
            assert sum(r['reward'] for r in rows)==variants[name]['evals'][split]['correct']
            assert all(r['error'] is None for r in rows)
    for label,first,second in [('grpo_quant_loss','grpo_bf16','grpo_ptq'),
                               ('qat_vs_grpo_ptq','grpo_ptq','sft_nvfp4_forward')]:
        pairs[label]={}
        for split in ('dev','math500'):
            a,b=tables[first][split],tables[second][split]
            assert [r['prompt_id'] for r in a]==[r['prompt_id'] for r in b]
            assert all(x['prompt_token_ids']==y['prompt_token_ids'] for x,y in zip(a,b))
            pairs[label][split]={'wrong_to_right':sum(x['reward']==0 and y['reward']==1 for x,y in zip(a,b)),
                                 'right_to_wrong':sum(x['reward']==1 and y['reward']==0 for x,y in zip(a,b)),
                                 'net_questions':sum(y['reward']-x['reward'] for x,y in zip(a,b))}
    assert 'Using CutlassNvFp4LinearKernel' in (folder/'grpo_ptq/server.log').read_text(encoding='utf-8')
    proof=read_json(project/'local_runs/grpo_ptq_shutdown_proof.json')
    assert proof['containers']==[] and proof['app']['state']=='stopped'
    before=read_json(project/'local_runs/grpo_ptq_billing_before.json')
    after=read_json(project/'local_runs/grpo_ptq_billing_after.json')
    cost=float(after['metered_cost_breakdown']['ephemeral_apps'])-float(before['metered_cost_breakdown']['ephemeral_apps'])
    summary={'status':'PASS','variants':variants,'paired':pairs,'compute_snapshot_delta_usd':cost,
             'source_grpo_step':50,'no_training':True}
    atomic_json(folder/'comparison_summary.json',summary)
    order=('original_bf16','original_ptq','grpo_bf16','grpo_ptq','sft_bf16','sft_bf16_ptq','sft_nvfp4_forward')
    names={'original_bf16':'Gốc BF16','original_ptq':'Gốc → PTQ NVFP4','grpo_bf16':'GRPO BF16 → BF16',
           'grpo_ptq':'GRPO BF16 → PTQ NVFP4','sft_bf16':'SFT BF16 → BF16',
           'sft_bf16_ptq':'SFT BF16 → PTQ NVFP4','sft_nvfp4_forward':'SFT NVFP4-forward → NVFP4'}
    rows=[]
    for name in order:
        v=variants[name]['evals'];d,m=v['dev'],v['math500']
        rows.append(f'| {names[name]} | {d["correct"]}/256 ({100*d["accuracy"]:.2f}%) | '
                    f'{m["correct"]}/500 ({100*m["accuracy"]:.1f}%) |')
    table='\n'.join(rows)
    delta=pairs['qat_vs_grpo_ptq']['math500']['net_questions']
    qloss=pairs['grpo_quant_loss']['math500']['net_questions']
    text=f'''# QART — bảng đầy đủ, bổ sung GRPO BF16 → PTQ NVFP4

2026-12-04. COMPLETE, raw-output/SHA/paired audit PASS, GPU stopped.

## Kết quả native vLLM CC500 trên B200

| Nhánh | Dev đúng/tổng | MATH-500 đúng/tổng |
|---|---:|---:|
{table}

Dev256 là fixed holdout từ MATH-lighteval level1–4; MATH-500 là bộ reporting
500câu riêng. Cả hai không vào training/calibration. Mỗi câu một completion
greedy, score accuracy/500 hoặc/256; CC500 là concurrency, không phải pass@500.

GRPO→PTQ làm đổi {qloss:+d}câu/{qloss/5:+.1f}điểm phần trăm so với GRPO BF16.
QAT-SFT so với GRPO→PTQ: {delta:+d}câu/{delta/5:+.1f}điểm phần trăm MATH-500.
Paired wrong→right/right→wrong trong comparison_summary.json. Dùng số đo này,
không suy đoán GRPO→PTQ từ điểm GRPO BF16 hoặc từ SFT→PTQ.

## Kết quả Transformers cũ — giữ riêng

| Nhánh | Dev đúng/tổng | MATH-500 đúng/tổng |
|---|---:|---:|
| Gốc BF16 | 199/256 (77,73%) | 324/500 (64,8%) |
| GRPO step25 | 209/256 (81,64%) | Chưa đo |
| GRPO step50 | 215/256 (83,98%) | 347/500 (69,4%) |
| SFT BF16 step25 | 212/256 (82,81%) | Chưa đo |
| SFT BF16 step50 | 216/256 (84,38%) | 335/500 (67,0%) |

CPU đã re-score1500output cũ, mọi reward giữ nguyên. Chênh HF/vLLM là generation
output; chưa cô lập GPU/decoder/runtime/kernel. Không trộn hai bảng để tính gain.

## Đối chứng mới thực chạy

- Lấy nguyên finalGRPO checkpointstep0050 từ qart-bf16-s42-20261204-a03; không
  train lại. CPU đã kiểm tra model/config SHA, datasetSHA và unchanged helpercode.
- Cùng ModelOpt0.48.0 NVFP4_DEFAULT_CFG/max;128calib records/78591tokens train-only,
  same stored token sequences, no recipe search/recalibration bằng benchmark.
- Đo GRPO BF16 và packed NVFP4 trên cùng1B200, stockvLLM0.33.0, CC500/maxseqs500,
  util.96/TP1/maxbatched16384/nativecontext4096/output3072/greedy/naturalEOS,
  chunkedprefill/no prefix/speculation/BF16KV. NVFP4 dùng CUTLASS native.
- Những nhánh cũ được dùng lại từ native measured outputs; không thuê GPU để đo
  lại C0/SFT/QAT. Cùng versions/setting, riêng GPU UUID giữa các lượt khác nhau.
- Một seed/pilot và một PTQ recipe. QAT training runtime khác GRPO/BF16-SFT cũ
  (Torch2.14/HF5.20/B200 vsTorch2.6/HF4.51/L40S); matched inference không xóa
  training-runtime confound. Chưa có shuffledcontrol hoặc significance study.
- GPU bổ sung {report['wall_s']/60:.2f}min, compute snapshotdelta ~USD{cost:.3f}credit,
  không phải per-job invoice và có thể reconcile. GPU/containerlist[] verified.

Raw outputs/tokens/finish flags/TTFT/TPOT/TPS/running/waiting/resources/quant stats
và logs giữ tại local_runs/{args.run_id}/, weights chỉ lưu privateModalVolume
qart-bf16-20261204:/quant_runs/{args.run_id}/nvfp4_checkpoint.
Source/code commitdf8f3c0 và archive /provenance/grpo_ptq_a01_source.zip.

STOP: đối chứng đã xong. Không chạy tiếp training hoặc tune để đổi thứ hạng.
'''
    (project/'COMPARISON_GRPO_PTQ_REPORT.md').write_text(text,encoding='utf-8')
    print(table)
    print(json.dumps({'paired':pairs,'compute_delta':cost,'wall_minutes':report['wall_s']/60},indent=2))


if __name__=='__main__':main()
