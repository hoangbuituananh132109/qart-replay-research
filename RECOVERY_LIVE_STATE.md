# Recovery control and fidelity — COMPLETE, 2026-12-04

Project: D:/Downloads/qart. Read RECOVERY_SESSION_REPORT.md and
QART_METHOD_AND_MOTIVATION.md. No new GPU phase authorized by this file.

Run qart-recovery-qat-s42-20261204-a01, pippa5/snowleopard132109.
App ap-7ghMbSRgSMivMROHDm97l5 STOPPED; zero tasks, final GPU 5 MiB.
One B200, wall 18.02 min; account compute snapshot delta $2.8119.
CPU source inspection afterwards also complete; verify final container receipt.

Exact same 1,845 correct historical records, 868,424 tokens, 50 updates/order,
SFT objective, LR/optimizer, NVFP4 recipe and 128 train calibration records.
New recovery starts at final RL BF16; original QART starts at C0.
Independent source/order/mask/logprob/NLL/checkpoint audits PASS.

Native vLLM 0.33, CC500:
- RL BF16: Dev 214/256, MATH500 347/500 (reused).
- RL->PTQ: 197/256, 300/500 (reused).
- C0->historical QAT-SFT: 201/256, 326/500 (reused).
- Final-RL->same historical QAT-SFT: 208/256, 321/500 (new).
- Recovery QDQ-off BF16: 221/256, 351/500 (new).
- Original QART QDQ-off BF16: 221/256, 347/500 (reused).

QART vs recovery: MATH +5 questions but 99 discordant; McNemar p0.6879.
Dev -7, p0.3604. Do not claim original initialization is superior.
Both methods use history: this does not isolate history vs final-teacher data.

Frozen 32 Dev prompts x8 positions, full-vocab HF/QDQ KL and topk/NLL:
- QART50 vs final BF16: KL0.015635, top1 agreement98.828%.
- Recovery50 vs final BF16: KL0.017351, top1 agreement98.828%.
- Before recovery training, QDQ-off KL vs final BF16 exactly0.
- KL does not decrease monotonically, and is not full native serving KL.
Native8prefix probes captured raw top20 and token IDs for four loaded models.
Probability-weighted LP error QDQ/native differs meaningfully for NVFP4;
root cause unresolved. Exact ModelOpt source inspected on CPU; no fix attempted.
Five of eight bridge prefixes are nearly deterministic. Avoid overclaiming.

Evidence: local_runs/qart-recovery-qat-s42-20261204-a01, 277 files/26.53 MB.
Model weights stay in Modal qat_runs/<run>; checkpoints0/25/50 preserved.
Source commit09ebfea; exact mounted bytes/SHA archive in
provenance/recovery_a01_exact_files.zip. Final analysis is committed separately.
CPU-only failed startup/source probes preserved; no additional GPU retries.
Next: discuss the single most useful data-source control; do not automatically
launch final-teacher sampling, shuffled curriculum, PG replay or QAD experiments.
