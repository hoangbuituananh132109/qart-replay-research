# QART — chronological NVFP4-forward SFT, 2026-12-04

COMPLETE, history/gradient/export/native-serving audits PASS; GPU đã tắt.

## Kết quả cùng vLLM CC500/B200

| Training/deployment | Dev256 | MATH-500 |
|---|---:|---:|
| C0 BF16 | 206/256 (80.47%) | 317/500 (63.4%) |
| C0 → PTQ NVFP4 | 181/256 (70.70%) | 292/500 (58.4%) |
| SFT BF16 → BF16 | 218/256 (85.16%) | 349/500 (69.8%) |
| SFT BF16 → PTQ NVFP4 | 201/256 (78.52%) | 304/500 (60.8%) |
| SFT NVFP4-forward → NVFP4 | 201/256 (78.52%) | 326/500 (65.2%) |

QAT so với C0-PTQ: +34 câu,
+6.8 điểm phần trăm.
QAT so với BF16-SFT rồi PTQ: +22 câu,
+4.4 điểm phần trăm.
QAT so với BF16-SFT giữ BF16: -23 câu.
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
| C0 BF16 | 12.75 | 23621 | 0.604/0.710 | 19.92/24.50 | 602.1 | 10/500 |
| C0 → PTQ NVFP4 | 13.97 | 24212 | 0.614/0.707 | 21.00/25.10 | 676.4 | 22/500 |
| SFT BF16 → BF16 | 14.56 | 20831 | 0.610/0.738 | 21.89/28.20 | 606.4 | 5/500 |
| SFT BF16 → PTQ NVFP4 | 14.91 | 21615 | 0.708/0.779 | 22.49/26.40 | 644.4 | 12/500 |
| SFT NVFP4-forward → NVFP4 | 15.46 | 21150 | 0.668/0.779 | 22.73/27.73 | 653.8 | 13/500 |

Stock vLLM0.33.0, one B200/TP1, CC500/maxseqs500/maxbatched16384/util.96,
context4096/outputceiling3072, greedy/naturalEOS, no prefix/speculation, BF16KV,
normal CUDA graphs/compile. NVFP4 variants confirm CutlassNvFp4LinearKernel.
Same prompt IDs/verifier. TTFT includes waiting; TPOT from first-to-last streamed
token divided by usage tokens−1. Different formats generate different lengths;
do not interpret aggregate TPS alone as a latency or capability improvement.
Math prompts average94inputtokens: one burst, not long-context or max-capacity
deployment benchmark. Raw running/waiting and resource traces are retained.

## Tài nguyên và giới hạn kết luận

- GPU job wall 20.66min; total update 8.71min.
- Peak training allocated/reserved 31.44/33.89GiB;
  gradnorm range 0.3292–0.5679.
- Account compute snapshot delta ~USD2.909credit, window trước GPU→sau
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

Run qart-sft-nvfp4-s42-20261204-a01, scientific commit6f0d500, branchqart-sft-nvfp4-forward,
pippa5/snowleopard132109. Source/checksums/codebinding trong cpu_gate.json.
Packed checkpoint: qart-bf16-20261204:/qat_runs/qart-sft-nvfp4-s42-20261204-a01/nvfp4_checkpoint.
Full recovery: cùng folder/checkpoints/step_0025 vàstep_0050. Không tải weights
về local. Small raw logs/evals: D:/Downloads/qart/local_runs/qart-sft-nvfp4-s42-20261204-a01/.

STOP: user task completed; no extra epochs, RL, replay-PG or scale-learning run.
