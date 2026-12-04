# Same-history recovery QAT and fidelity report

One seed; same 1,845 correct responses, 868,424 tokens, 50 chronological optimizer updates. QART starts at original C0; recovery starts at final BF16 RL checkpoint with fresh optimizer. Both receive normal NVFP4 calibration on identical 128 train records. This compares initialization/calibration strategies, not an isolated curriculum or data-source effect.

|Variant|Dev/256|MATH/500|
|---|---:|---:|
|original_bf16|206|317|
|original_ptq|181|292|
|sft_bf16|218|349|
|sft_bf16_ptq|201|304|
|sft_nvfp4_forward|201|326|
|grpo_bf16|214|347|
|grpo_ptq|197|300|
|matched_sft_bf16|216|347|
|matched_sft_ptq|187|294|
|qat_qdq_off_bf16|221|347|
|recovery_nvfp4|208|321|
|recovery_bf16|221|351|

## Diễn giải chính

Dùng chính dữ liệu RL để QAT là một đối chứng hợp lệ. Ở đây cả hai nhánh dùng đúng cùng lịch sử rollout đúng; chỉ khác khởi tạo và hiệu chuẩn thông thường theo khởi tạo đó. Vì thế lượt này chưa tách được giá trị của lịch sử RL so với dữ liệu tĩnh do teacher cuối sinh ra.

Trên lượt này, từ gốc tốt hơn ở MATH500 nhưng hậu RL tốt hơn ở Dev. Hai bản NVFP4 khác đúng/sai ở 99/500 câu; chênh lệch ròng 5 câu. McNemar exact hai phía p=0.6879; chưa có bằng chứng về ưu thế của khởi tạo từ gốc. Đây là kiểm định ghép cặp theo câu trên một seed, không đo biến thiên giữa các lần train.

SFT trên rollout đúng học các hành động được chọn, không trực tiếp khớp toàn bộ phân phối teacher. KL trung bình không giảm đều khi train; kết quả hiện tại không chứng minh đã giảm tổng sai số lượng tử hay đi lại đúng đường cập nhật GRPO.

Probe native có top1 trùng HF ở 8/8 prefix mỗi model. MAE logprob không trọng số nhạy với đuôi xác suất; MAE có trọng số xác suất ở phần top20 chung vẫn khoảng 0,09–0,13 nats với NVFP4, so với 0,002–0,005 ở BF16. Năm prefix gần như tất định; ba prefix còn lại vẫn có dịch chuyển xác suất đáng kể. Đây chỉ là cầu nối runtime hẹp. Bảng KL chính là HF/QDQ, không được gọi là full-vocabulary KL của vLLM native hay kết luận tương đương phân phối triển khai.

## Fixed-prefix full-vocabulary diagnostics

32 uniformly selected heldout Dev prompts ×8positions on final-BF16 native responses; no reward filtering. All candidates share prefix/token positions. Full-vocabulary conditional KL is computed with HF SDPA; it is not a global policy KL or proof of free-running behavioral identity.

|Candidate vs final RL BF16|KL teacher→student (nats)|Top1 agreement|Top20 overlap|Teacher-token NLL|
|---|---:|---:|---:|---:|
|rl_bf16_0|0.002572|98.828%|98.379%|0.169621|
|rl_bf16_25|0.001366|98.828%|98.555%|0.161529|
|qart_25_qdq_on|0.013630|99.609%|87.969%|0.152058|
|qart_50_qdq_on|0.015635|98.828%|88.145%|0.148606|
|qart_50_qdq_off|0.000616|99.609%|97.969%|0.149889|
|recovery_0_qdq_on|0.015575|98.438%|87.500%|0.147627|
|recovery_25_qdq_on|0.015951|98.047%|88.203%|0.147330|
|recovery_50_qdq_on|0.017351|98.828%|88.613%|0.147107|
|recovery_50_qdq_off|0.000751|99.609%|98.066%|0.142935|

## Quantization perturbation at identical learned weights

|Candidate|KL BF16-off→QDQ-on (nats)|Top1 agreement|
|---|---:|---:|
|qart_25|0.014542|99.219%|
|qart_50|0.017078|98.438%|
|recovery_0|0.015575|98.438%|
|recovery_25|0.016119|98.438%|
|recovery_50|0.017938|99.219%|

## Native serving bridge

Eight one-token probes per loaded model; native top20 versus HF expected top20. This is not full native KL.

|Model|Top1 agreement|Shared top20|Shared-token logprob MAE|
|---|---:|---:|---:|
|recovery_nvfp4|100.000%|18.500|0.680299|
|recovery_bf16|100.000%|19.625|0.058071|
|qart_nvfp4|100.000%|18.250|0.793567|
|teacher_bf16|100.000%|19.875|0.077750|

Five of these eight native bridge prefixes are nearly deterministic; matching argmax here is a limited bridge. Unweighted tail-token logprob MAE is not a probability-mass-weighted divergence.

|Model|Min HF top1 probability|Mean shared-mass-weighted absolute LP error|
|---|---:|---:|
|teacher_bf16|0.56706563|0.0019425182|
|qart_nvfp4|0.56629812|0.13371216|
|recovery_nvfp4|0.69212327|0.090290181|
|recovery_bf16|0.56776257|0.0048976378|

## Logged historical likelihood ratios

These are along actual SFT paths, not actual off-policy GRPO paths. All-correct groups are retained for SFT but their native group-relative GRPO advantages are zero. No negative-trajectory gradients were replayed.

|Path|Tokens|Outside [0.8,1.2]|Logratio q05/median/q95|
|---|---:|---:|---|
|qart|868424|8.429%|[-0.22412451952695847, -5.483607651513012e-06, 0.10275812149047847]|
|recovery|868424|8.424%|[-0.2245151937007904, -5.125969437358435e-06, 0.10264092981815334]|

## Provenance and limits

Run `qart-recovery-qat-s42-20261204-a01`, pippa5/snowleopard132109; one B200; wall18.02min. Exact gate/code/package hashes, fixtures, per-position raw metrics, native responses and resource traces are preserved. No existing full benchmark was rerun. Scores are not proof that replay retraces RL gradients or that post-hoc QAT is inherently inferior.

Fresh optimizer and normal calibration occur in both QAT strategies; diagnostic observations have not selected learning hyperparameters. Single training seed and only32diagnostic prompts; no general behavioral-preservation or superiority claim.

Compute account snapshot delta$2.8119; includes preparation/reconciliation, not a per-function invoice. No running containers after completion; appap-7ghMbSRgSMivMROHDm97l5 stopped. Final GPU snapshot 5 MiB. Exact mounted source is archived in provenance/recovery_a01_exact_files.zip, with byte hashes matching the CPU gate. Model weights remain in the Modal volume; only26.53MB evidence downloaded.

Exact ModelOpt 0.48 source was also inspected on CPU after GPU shutdown. `TensorQuantizer._fake_quantize` passes `_get_amax(inputs)` to the dynamic-block operator; `_get_amax` uses an `_amax` buffer when present and computes a dynamic reduction otherwise. The native/QDQ discrepancy has not been assigned a root cause or repaired. No training or serving code was changed after measurement; the CPU inspection source and raw output are preserved.
