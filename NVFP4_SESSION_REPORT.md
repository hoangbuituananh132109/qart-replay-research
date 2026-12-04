# QART — checkpoint gốc NVFP4 PTQ và vLLM CC500, 2026-12-04

COMPLETE; raw evidence audit PASS; GPU/container đã tắt.

## Chất lượng, cùng vLLM trên cùng một B200

| Format | Dev256 | MATH-500 |
|---|---:|---:|
| BF16 | 206/256 | 317/500 (63.4%) |
| NVFP4 | 181/256 | 292/500 (58.4%) |

NVFP4 − BF16: **-5.0 điểm phần trăm** trên MATH-500. Paired:
41 sai→đúng, 66 đúng→sai.
Một recipe PTQ/một seed; không tune bằng benchmark. BF16 cũ bằng Transformers:
64,8%; RL BF16 69,4%; SFT BF16 67,0%. Các số cũ dùng backend khác, nên delta quant
chính ở đây phải lấy BF16-vLLM đối chứng của chính lượt này.

## Tốc độ: một đợt 500 request MATH-500, EOS tự nhiên

| Format | Generation wall (s) | Output tok/s tổng | TTFT p50/p95 (s) | TPOT p50/p95 (ms) | Token/request TB | Running/waiting max |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 12.75 | 23621.0 | 0.604 / 0.710 | 19.918 / 24.500 | 602.1 | 500 / 0 |
| NVFP4 | 13.97 | 24212.3 | 0.614 / 0.707 | 20.996 / 25.099 | 676.4 | 499 / 0 |

Generation wall tách verifier. TTFT đo ở client từ submit đến streamed token
đầu; bao gồm chờ. TPOT dùng khoảng first-to-last streamed token/(usage tokens−1),
không gọi khoảng thời gian giữa HTTP chunks là ITL từng token chính xác. Các
format có thể sinh khác số token/nội dung; luôn xem output length và cap-hit kèm
TPS. Prompt MATH-500 trung bình 94.1 input tokens;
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
- Quant load 3.90s, calibration 30.68s,
  export 4.85s, total 39.43s.
- Tensor dtypes: {"BF16": 142, "F32": 392, "U8": 196, "F8_E4M3": 196}. Packed weights và
  scales đã kiểm tra; embeddings/norm/lm_head được giữ theo recipe. Không gọi
  toàn model 4bit; đây là mixed representation của NVFP4 checkpoint.
- NVFP4 linear backend ép CUTLASS trên SM100/B200. Raw kernel/attention evidence
  trong server.log và summary.json; không dùng Hopper/Marlin W4A16 fallback.
- Model-associated load memory GiB: BF16 2.97,
  NVFP4 1.14. KV capacity tokens: BF16
  6213312, NVFP4 6281936.
- Ready nvidia-smi BF16: GPU-8fffc9fb-b83d-7834-c72c-cc351e4111ec, NVIDIA B200, 0, 175485, 252.44.
- Ready nvidia-smi NVFP4: GPU-8fffc9fb-b83d-7834-c72c-cc351e4111ec, NVIDIA B200, 0, 175525, 252.24.
- Với util=.96, vLLM sử dụng phần lớn VRAM trống làm KV cache; tổng ready VRAM
  gần nhau không có nghĩa weight footprint bằng nhau. Peak/power/utilization raw
  theo thời gian trong resources.jsonl; running/waiting trong engine_metrics.

## Thời gian và lưu trữ

Job GPU wall 4.88phút, gồm quant/load/compile/4eval/ghi.
Account compute snapshot delta ~USD 0.698 credit, trong cửa sổ từ trước GPU
đến sau shutdown; không phải per-job invoice, chưa gồm phần CPU preparation
trước snapshot đầu. Số liệu billing có thể reconcile.
GPU shutdown đã xác nhận containerlist[]. Không chạy tiếp QAT, replay hay quant
bản RL/SFT cuối. Không tải weights về local.

Run qart-ptq-c0-nvfp4-s42-20261204-a01; source qart-bf16-s42-20261204-a03
checkpointstep_0000. Scientific commit2937fcb, exact code/binding receipt và
source archive ở Volume provenance/quant_a01_source.zip. GPU app
ap-y7s7Gw89KEKGmpMNHGMnjQ; profilepippa5/snowleopard132109.

Cloud model: qart-bf16-20261204:/quant_runs/qart-ptq-c0-nvfp4-s42-20261204-a01/nvfp4_checkpoint.
Local small evidence: D:/Downloads/qart/local_runs/qart-ptq-c0-nvfp4-s42-20261204-a01/.
Report: D:/Downloads/qart/NVFP4_SESSION_REPORT.md. Existing RL/SFT reports kept.
