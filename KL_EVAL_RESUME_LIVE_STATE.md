# SFT+KL native evaluation resume — ACTIVE

2026-12-04, Asia/Bangkok. User explicitly resumed evaluation only; no retraining.
Source training: qart-replay-kl-final-s42-20261204-a01 (50 updates COMPLETE).
New eval identity: qart-kl-eval-resume-s42-20261204-a01.
Profile pippa5/snowleopard132109; volume qart-bf16-20261204.
One B200, retries0/maxcontainers1,20min timeout/internal1000s guard.
Exact source/binding commit0b1728a; CPU gate PASS with3resume-contract tests,
full source history/KL audits and checkpoint50/export hashes. Modelopt source,
recipe, runtime and data untouched; calibration digest matches old SFT.

Heldout full-vocab KL/topk and clean BF16 export were COMPLETE before pause.
Reuse them; GPU only serves the existing packed NVFP4 and clean BF16 weights.
Dev256+MATH500, vLLM0.33 CC500, identical natural-EOS and scheduling controls.
8native prefix probes while loaded; no old full benchmark reruns.
Run program has no training or model-conversion invocation; new optimizersteps0.

Monitor local_runs/kl_eval_gpu_a01.log and kl_eval_watch_a01.log. Do not submit
another GPU invocation or relaunch paused training. On completion: fetch only
small source/eval evidence, compare with old SFT, verify app/container shutdown,
capture billing and run:
python build_kl_report.py qart-replay-kl-final-s42-20261204-a01 --eval-run qart-kl-eval-resume-s42-20261204-a01

Old paused evidence stays intact. Source models/checkpoints remain in Modal.
Stop after this eval/report; no GRPO/moving teacher/bit sweep or lambda tuning.
