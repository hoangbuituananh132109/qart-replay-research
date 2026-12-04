# QART-RS — SFT BF16 đúng thứ tự rollout, 2026-12-04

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
| Wall SFT, gồm load/smoke/train/eval/checkpoints | 29.69 phút |
| Tổng50update | 6.91 phút |
| Medianupdate | 8.19 giây |
| Tổng3eval | 18.68 phút |
| Peakallocated/reserved | 31.39/35.66 GiB |
| Gradnormrange | 0.2734–0.5165 |
| Account ephemeralcompute snapshot delta | ~1.34USD credit |

Một L40S cá nhân thuê, pippa5/snowleopard132109. Compute delta gồm CPU preparation,
không phải per-job invoice; billing có thể reconcile. Raw before/after snapshots
được giữ. Teacher RL collection trước đó vẫn là chi phí tạo nguồn; thời gian SFT
ở đây là chi phí tăng thêm khi tái sử dụng lịch sử, không phải toàn bộ pipeline
tự nhiên chỉ tốn từng này. Eval chiếm phần lớn thời gian còn lại.

SFT cap-hit: dev25=6/256,dev50=2/256,MATH500=10/500. Giữ cờ censored; không gọi
truncated trajectory là reasoning tự thân sai. Internalwall1h/budget3USD,
hardtimeout4500s,retries0,maxcontainers1,scaledown2s. Shutdown proof:containerlist[].

## Provenance và nơi lấy dữ liệu

- Runqart-rs-bf16-s42-20261204-a01, sourceqart-bf16-s42-20261204-a03; scientific codecommit037dad2,
  branchqart-chronological-sft. Chưa publish GitHub.
- Appap-hTkQoR7Rdxzw9rriQ2r3he; taskta-01M8ZDA1GCQXCKPNZE3Z2D8R7R.
- GPU UUID GPU-70231067-5688-29c7-00b3-b5e07ecc0983, NVIDIA L40S.
- Pinned environment/model/dataset như source RL; source gate17testsPASS và
  checkpoint0hashes verified trước GPU. Smoke exactrestore/freshoptimizerPASS.
- CPU bootstrap đầu thiếu modal_app mount: đã dừng, sửa standalonebinding;
  không GPU nào được cấp cho lượt CPU lỗi đó. Rawpreflightlogs giữ nguyên.
- Cloud Volumeqart-bf16-20261204:/runs/qart-rs-bf16-s42-20261204-a01.
- SFT weights + full master/Adam/RNG state:
  /data/runs/qart-rs-bf16-s42-20261204-a01/checkpoints/step_0050 (vàstep_0025).
- Tokenizer dùng nguyên bản nguồn, ở source checkpoint0 hoặc model_dir ghi trong
  source metadata.json; các tensor model checkpoint là safetensors chuẩn.
- Frozenmanifest, selectedrecordIDs, pre-update learnerLP, NLL/gradients/timings,
  metricsJSONL/CSV, raw eval outputs, exactpackages/device và checksums đều đã lưu.
- Small complete local copy: D:/Downloads/qart/local_runs/qart-rs-bf16-s42-20261204-a01/.
  Không tải model weights về máy local. Source rawhistory vẫn giữ nguyên.
- Report này: D:/Downloads/qart/SFT_SESSION_REPORT.md.
- Source RL report cũ: D:/Downloads/qart/SESSION_REPORT.md, không bị viết lại.

**STOP đúng phạm vi user:** SFT + eval đã xong; không tự tune theo MATH-500,
không chạy thêm epoch, shuffledcontrol, PGparity hoặc FP4. Bước nghiên cứu sau
cần được bàn từ kết quả partialtransfer này.
