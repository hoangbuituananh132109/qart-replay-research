# SFT+KL evaluation resume — 2026-12-04

User explicitly resumed only missing eval; NO training, calibration, conversion,
or repeated old benchmark. Source run qart-replay-kl-final-s42-20261204-a01 has
completed50updates, complete full-vocab fidelity diagnostics and both exports.
Preserve all paused raw evidence; create a new eval execution identity.

CPU gate verifies source training/teacher/calibration, step50/export hashes,
immutable completed fidelity/clean-BF16 receipt and exact serving-source hashes.
Resume only new NVFP4 and clean BF16-off Dev256/MATH500 with identical stock
vLLM0.33 CC500 settings/natural EOS. Existing8prefix probes run while loaded.
Reuse old SFT benchmark and all completed diagnostics; no lambda/teacher changes.

One personally rented B200 on pippa5/snowleopard132109, same pinned image;
retries0,maxcontainers1,20min hard timeout,1000s internal guard, approx$3 ceiling.
Expected4-7minutes. Monitor continuously; auto shutdown and container/app/billing
receipts. Then independent history/KL/paired-score audit and comparison report.
Source training outputs stay on Modal; download only small evidence.
