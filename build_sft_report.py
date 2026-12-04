"""Rebuild the SFT comparison from saved artifacts; no model or GPU calls."""
import json
import statistics
from pathlib import Path
import pyarrow.parquet as pq
from qart.core import read_json,sha256

ROOT=Path(__file__).parent
ID='qart-rs-bf16-s42-20261204-a01'
SOURCE='qart-bf16-s42-20261204-a03'
F=ROOT/'local_runs'/ID
S=ROOT/'local_runs'/SOURCE
r=read_json(F/'report.json');a=read_json(F/'sft_history_audit.json')
assert r['status']=='COMPLETE' and r['history_validation']==a['status']=='PASS'
metrics=[json.loads(x) for x in (F/'metrics.jsonl').read_text().splitlines()]
comparison={}
for bench in ('dev','math500'):
    triples=[]
    for folder,step in ((S,0),(S,50),(F,50)):
        path=folder/'eval'/f'{bench}_step{step}.parquet'
        assert sha256(path)==read_json(path.with_suffix('.sha256.json'))['sha256']
        triples.append(pq.read_table(path).to_pylist())
    base,rl,sft=triples
    assert [x['prompt_id'] for x in base]==[x['prompt_id'] for x in rl]==[x['prompt_id'] for x in sft]
    assert [x['prompt_token_ids'] for x in base]==[x['prompt_token_ids'] for x in rl]==[x['prompt_token_ids'] for x in sft]
    b,t,s=(sum(x['reward'] for x in rows) for rows in triples)
    assert s==r['evals'][bench+'_step50']['correct']
    c={'n':len(base),'base_correct':b,'rl_correct':t,'sft_correct':s,
       'delta_base_pp':100*(s-b)/len(base),'delta_rl_pp':100*(s-t)/len(base),
       'net_rl_gain_retention':(s-b)/(t-b)}
    for name,ref in (('base',base),('rl',rl)):
        c[name+'_to_sft_improved']=sum(x['reward']==0 and y['reward']==1 for x,y in zip(ref,sft))
        c[name+'_to_sft_regressed']=sum(x['reward']==1 and y['reward']==0 for x,y in zip(ref,sft))
    c['original_rl_gain_cases']=sum(x['reward']==0 and y['reward']==1 for x,y in zip(base,rl))
    c['rl_gain_cases_sft_correct']=sum(x['reward']==0 and y['reward']==1 and z['reward']==1 for x,y,z in zip(base,rl,sft))
    c['both_base_rl_correct_sft_lost']=sum(x['reward']==1 and y['reward']==1 and z['reward']==0 for x,y,z in zip(base,rl,sft))
    c['both_base_rl_wrong_sft_solved']=sum(x['reward']==0 and y['reward']==0 and z['reward']==1 for x,y,z in zip(base,rl,sft))
    comparison[bench]=c
before=read_json(ROOT/'local_runs/sft_billing_before.json')['metered_cost_breakdown']['ephemeral_apps']
after=read_json(ROOT/'local_runs/sft_billing_after.json')['metered_cost_breakdown']['ephemeral_apps']
delta=float(after)-float(before)
stats={'status':r['status'],'history_validation':a['status'],'source_steps':len(metrics),
       'records':sum(x['records'] for x in metrics),'completion_tokens':sum(x['tokens'] for x in metrics),
       'update_total_s':sum(x['update_total_s'] for x in metrics),
       'update_median_s':statistics.median(x['update_total_s'] for x in metrics),
       'peak_allocated_gib':max(x['peak_allocated_gib'] for x in metrics),
       'peak_reserved_gib':max(x['peak_reserved_gib'] for x in metrics),
       'grad_norm_range':[min(x['grad_norm'] for x in metrics),max(x['grad_norm'] for x in metrics)],
       'comparison':comparison,'wall_s':r['wall_s'],'account_compute_delta_usd':delta}
(F/'summary.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
text=f'''# QART-RS — SFT BF16 đúng thứ tự rollout, 2026-12-04

**COMPLETE. 50 update, audit PASS, GPU đã tắt. Chưa chạy FP4 hoặc PG replay.**

## Kết quả chính

| Model | Dev256 | MATH-500 |
|---|---:|---:|
| Qwen2.5-Math-1.5B Base, checkpoint 0 | 199/256 = 77,73% | 324/500 = 64,80% |
| RL BF16, step 50 | 215/256 = 83,98% | 347/500 = 69,40% |
| SFT BF16 từ checkpoint 0, step 50 | **216/256 = 84,38%** | **335/500 = 67,00%** |

Dev SFT step25:212/256=82,81%. Endpoint50 được khóa trước run, không chọn lại
checkpoint hoặc tune LR theo MATH-500. Các kết quả initial/RL được dùng lại từ
source run; không thuê GPU để eval lại hai model đã có kết quả.

**Kết luận của lượt này: positive transfer một phần.** Trên MATH-500, SFT hơn gốc
11câu/+2,2điểm%, nhưng thấp hơn RL12câu/2,4điểm%. Tỷ lệ giữ mức tăng điểm ròng
là11/23=47,83%. Dev hơn RL một câu không đủ để kết luận SFT tốt hơn RL.
Đây là một seed/một recipe SFT, không phải kết luận SFT tối ưu hoặc không thể
học hết gain; cũng chưa chứng minh tác dụng nhân quả của curriculum/order.

## So từng câu, không chỉ so điểm tổng

- SFT so với gốc: MATH-500 có34sai→đúng và23đúng→sai.
- SFT so với RL: MATH-500 có13sai→đúng và25đúng→sai, net−12câu.
- Trong42câu mà RL sửa từ sai thành đúng so với gốc, SFT giữ được29câu.
- Có12câu cả gốc và RL đều đúng nhưng SFT sai; có5câu cả hai đều sai nhưng SFT đúng.

Vì vậy47,83% là retention của **gain điểm ròng**, không phải29/42 hay tỷ lệ
teacher-correct answers còn giữ. Raw outputs và IDs đã lưu để phân tích thêm.
Chưa xác định nguyên nhân: không quy sự khác biệt này cho FP4 vì toàn bộ lượt
này vẫn BF16. Khi thử quant, BF16-SFT67,0% là baseline tương ứng của nhánh SFT;
gap tới RL69,4% đã có trước quant và phải được tách ra.

## Protocol thực chạy

- Init chính xác RL checkpoint0, optimizer mới. Smoke dùng2observed prefixes,
  sau đó so từng BF16parameter với nguồn, restore RNG và tạo freshAdam state.
- 1845reward1 trajectories từ377prompt,868424completiontokens; giữ toàn bộ
  9correct cap-hit samples và208mẫu từ8/8groups. Không tự thêm EOS.
- Một pass theo(source_step,group_id,sample_id),50source boundaries,20–51positive
  records/batch, một optimizer update/source batch. Không shuffle/pack qua step.
- Completion-only NLL, tổng−logp trên positive completion mask chia tổng positive
  tokens của source batch. Prompt không vào loss. Không dùng advantage, teacher
  logp, importance ratio hoặc PPO clipping làm trọng số. clip_epsilon trong
  inherited source config không được SFT dùng.
- Full BF16 forward/backward/gradient accumulation, FP32 master/Adam, microbatch1,
  gradient checkpointing; LR1e-6,warmup5,betas(.9,.999),eps1e-8,wd0,gradclip1.
- Không generation cho training. Eval greedy/naturalEOS, ceiling3072/native4096,
  cùng tokenizer, prompt, verifier và input token IDs với reference evals.
- Không hiddenSFTwarmup, OPD, LoRA/QLoRA, referenceKL, lengthreward hoặc dataset mới.
- Cả50batch có positive records nên actual source/optimizersteps đều50. Cùng50
  update không đồng nghĩa cùng token budget: SFT dùng868424tokens; RL source
  đã generate1.878.344tokens và dùng một objective khác.

## Audit và tài nguyên

Runtime audit và independent local audit đềuPASS trên1845records: SHA256, source
chronology, original masks/finish reasons, reward1filter, finite learnerLP và
NLL tái dựng từ FP32 logged probabilities. Không NaN/Inf/OOM.

| Chỉ số | Thực đo |
|---|---:|
| Wall SFT, gồm load/smoke/train/eval/checkpoints | {r['wall_s']/60:.2f} phút |
| Tổng50update | {stats['update_total_s']/60:.2f} phút |
| Medianupdate | {stats['update_median_s']:.2f} giây |
| Tổng3eval | {sum(x['wall_s'] for x in r['evals'].values())/60:.2f} phút |
| Peakallocated/reserved | {stats['peak_allocated_gib']:.2f}/{stats['peak_reserved_gib']:.2f} GiB |
| Gradnormrange | {stats['grad_norm_range'][0]:.4f}–{stats['grad_norm_range'][1]:.4f} |
| Account ephemeralcompute snapshot delta | ~{delta:.2f}USD credit |

Một L40S cá nhân thuê, pippa5/snowleopard132109. Compute delta gồm CPU preparation,
không phải per-job invoice; billing có thể reconcile. Raw before/after snapshots
được giữ. Teacher RL collection trước đó vẫn là chi phí tạo nguồn; thời gian SFT
ở đây là chi phí tăng thêm khi tái sử dụng lịch sử, không phải toàn bộ pipeline
tự nhiên chỉ tốn từng này. Eval chiếm phần lớn thời gian còn lại.

SFT cap-hit: dev25=6/256,dev50=2/256,MATH500=10/500. Giữ cờ censored; không gọi
truncated trajectory là reasoning tự thân sai. Internalwall1h/budget3USD,
hardtimeout4500s,retries0,maxcontainers1,scaledown2s. Shutdown proof:containerlist[].

## Provenance và nơi lấy dữ liệu

- Run{ID}, source{SOURCE}; scientific codecommit037dad2,
  branchqart-chronological-sft. Chưa publish GitHub.
- Appap-hTkQoR7Rdxzw9rriQ2r3he; taskta-01M8ZDA1GCQXCKPNZE3Z2D8R7R.
- GPU UUID GPU-70231067-5688-29c7-00b3-b5e07ecc0983, NVIDIA L40S.
- Pinned environment/model/dataset như source RL; source gate17testsPASS và
  checkpoint0hashes verified trước GPU. Smoke exactrestore/freshoptimizerPASS.
- CPU bootstrap đầu thiếu modal_app mount: đã dừng, sửa standalonebinding;
  không GPU nào được cấp cho lượt CPU lỗi đó. Rawpreflightlogs giữ nguyên.
- Cloud Volumeqart-bf16-20261204:/runs/{ID}.
- SFT weights + full master/Adam/RNG state:
  /data/runs/{ID}/checkpoints/step_0050 (vàstep_0025).
- Tokenizer dùng nguyên bản nguồn, ở source checkpoint0 hoặc model_dir ghi trong
  source metadata.json; các tensor model checkpoint là safetensors chuẩn.
- Frozenmanifest, selectedrecordIDs, pre-update learnerLP, NLL/gradients/timings,
  metricsJSONL/CSV, raw eval outputs, exactpackages/device và checksums đều đã lưu.
- Small complete local copy: D:/Downloads/qart/local_runs/{ID}/.
  Không tải model weights về máy local. Source rawhistory vẫn giữ nguyên.
- Report này: D:/Downloads/qart/SFT_SESSION_REPORT.md.
- Source RL report cũ: D:/Downloads/qart/SESSION_REPORT.md, không bị viết lại.

**STOP đúng phạm vi user:** SFT + eval đã xong; không tự tune theo MATH-500,
không chạy thêm epoch, shuffledcontrol, PGparity hoặc FP4. Bước nghiên cứu sau
cần được bàn từ kết quả partialtransfer này.
'''
(ROOT/'SFT_SESSION_REPORT.md').write_text(text,encoding='utf-8')
print(json.dumps({'report_written':str(ROOT/'SFT_SESSION_REPORT.md'),'comparison':comparison,'account_compute_delta_usd':delta},indent=2))
