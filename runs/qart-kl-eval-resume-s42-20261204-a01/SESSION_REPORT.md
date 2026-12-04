# Replay NVFP4: SFT versus SFT + final-teacher KL

2026-12-04, Asia/Bangkok. One seed; exact original C0, 1,845 correct historical records, 868,424 completion-loss tokens, 50 chronological optimizer updates. Same runtime, calibration and optimizer. Only objective changes: CE + 1×KL(teacher||student), T=1, full vocabulary and identical completion mask. Teacher is frozen final-RL BF16 step50. No GRPO or moving-teacher experiment was run.

|Variant|Dev /256|MATH500 /500|
|---|---:|---:|
|grpo_bf16|214|347|
|grpo_ptq|197|300|
|qat_qdq_off_bf16|221|347|
|sft_nvfp4_forward|201|326|
|kl_replay_bf16|225|357|
|kl_replay_nvfp4|207|331|

## Diễn giải kết quả

Lượt resume chỉ eval hai export đã có: không train, không hiệu chuẩn lại, không chọn checkpoint mới. Hai bản có cùng dữ liệu, thứ tự, số update, calibration digest và runtime như thiết kế.

NVFP4 SFT+KL đạt 207/256 Dev và 331/500 MATH500, so với SFT cũ 201/256 và 326/500. Trên MATH500 có 51 câu sai→đúng và 46 câu đúng→sai; 97 câu khác kết quả, net +5; McNemar exact p=0.6849. Một seed và một lượt greedy eval chưa đủ để khẳng định ưu thế.

KL heldout HF/QDQ tăng 17.49% so với SFT; quy tắc pilot đã chốt không đạt vì mục tiêu fidelity. Đây là KL trên 32 Dev prompt ×8 vị trí, không phải full native vLLM KL; không kết luận QAD nói chung không hiệu quả.

MATH500 khi tắt QDQ tăng 347→357, còn NVFP4 tăng 326→331. Chênh lệch BF16-off với NVFP4 trong từng nhánh là 21 câu ở SFT và 26 câu ở SFT+KL. Vì vậy chưa có bằng chứng rằng KL đã giảm mất mát do quant trên tập này, dù điểm native nhỉnh hơn. Không điều chỉnh lambda hay mở thêm thí nghiệm trong lượt này.

## Teacher fidelity at identical heldout positions

Same frozen 32 Dev prompts ×8 positions on final-BF16 responses, no reward filtering. Full-vocabulary KL is HF/QDQ teacher-forced evidence, not global policy KL or full native vLLM KL. No model selection or lambda tuning uses these observations.

|Candidate vs final BF16|KL teacher→student (nats)|Top1 agreement|Top20 overlap|Teacher-token NLL|
|---|---:|---:|---:|---:|
|SFT50 QDQ-on|0.0156349|98.828%|88.145%|0.1486061|
|SFT+KL0 QDQ-on|0.0257955|96.875%|87.695%|0.1819901|
|SFT+KL0 QDQ-off|0.0025723|98.828%|98.379%|0.1696211|
|SFT+KL25 QDQ-on|0.0177833|98.047%|87.578%|0.1553480|
|SFT+KL25 QDQ-off|0.0005887|99.609%|98.613%|0.1543067|
|SFT+KL50 QDQ-on|0.0183697|97.266%|88.086%|0.1544266|
|SFT+KL50 QDQ-off|0.0010314|99.609%|97.832%|0.1461178|

HF/QDQ heldout KL change: 0.0156349 → 0.0183697 (+17.49%).
Exploratory promotion rule (KL lower and native MATH≥326): False. This is one prespecified pilot decision, not confirmation of superiority or noninferiority.

## Paired native outcomes

|Comparison (first→second)|Split|Wrong→right|Right→wrong|Net|Discordant|Exact McNemar p|
|---|---|---:|---:|---:|---:|---:|
|sft_to_kl_native|dev|25|19|6|44|0.45138|
|sft_to_kl_native|math500|51|46|5|97|0.68486|
|sft_to_kl_bf16|dev|10|6|4|16|0.45450|
|sft_to_kl_bf16|math500|25|15|10|40|0.15386|
|teacher_to_kl_native|dev|14|21|-7|35|0.31050|
|teacher_to_kl_native|math500|41|57|-16|98|0.12929|

All accuracy counts use the same natural-EOS/max3072 policy. MATH500 cap hits: SFT NVFP4 13/500; SFT+KL NVFP4 17/500. No cap was changed or length penalty added. A cap-hit completion is not evidence that its reasoning is intrinsically wrong.

## Smoke and compute

Probe: model.layers.0.self_attn.q_proj.weight, first 128 completion tokens of one smoke record. CE gradient norm 0.051545; KL 0.025932; ratio 0.5031; cosine 0.1448. These are local probe gradients, not total-network contribution estimates. Original student weights/buffers/RNG are restored and optimizer reset before 50 updates. Teacher parameter digests are bitwise unchanged and teacher gradients absent throughout.

|Training arm|Update wall (s)|Token-weighted NLL|Peak allocated (GiB)|
|---|---:|---:|---:|
|sft|522.33|0.263706|31.436|
|sft_plus_kl|585.96|0.263791|34.317|

Additional teacher scoring: 1,002,577 full input tokens in training; 868,424 completion positions contribute KL. Calibration/smoke are separate. Same update/token budget is not equal compute: the teacher adds forward and projection work.

## Native boundary and provenance

The two new models receive stock vLLM0.33 CC500 Dev256+MATH500, natural EOS/max3072, max-model-len4096, utilization0.96, same scheduler and no prefix caching. NVFP4 uses native CutlassNvFp4LinearKernel on B200; training uses ModelOpt QDQ/STE with BF16 arithmetic. Eight native one-token/top20 probes per already loaded model are saved; these are not full native KL.

{"kl_replay_nvfp4": {"positions": 8, "mean_shared_mass_weighted_abs_logprob_error": 0.1465060196276717}, "kl_replay_bf16": {"positions": 8, "mean_shared_mass_weighted_abs_logprob_error": 0.0030130332704158165}}

Training run `qart-replay-kl-final-s42-20261204-a01`; evaluation run `qart-kl-eval-resume-s42-20261204-a01`; pippa5/snowleopard132109; one B200, evaluation-worker wall 4.93 min. Account compute snapshot delta $0.7888 (may reconcile, not a per-function invoice). The resumed execution performs zero optimizer updates and reuses completed diagnostics and exact exported weights. No containers running after completion. Raw outputs, per-token KL/target logprobs, all history audits, teacher and checkpoint hashes, CPU gates, exact mounted source and resource/billing evidence are retained. Model weights stay in Modal. No older full benchmark was repeated.

One seed and 32 diagnostic prompts; no claim of universal behavioral preservation, convergence, optimal lambda, curriculum benefit, or the unique value of historical data versus final-teacher data.
