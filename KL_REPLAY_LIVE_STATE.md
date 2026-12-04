# Replay NVFP4 + final BF16 teacher KL — submitted

2026-12-04, Asia/Bangkok. Project D:/Downloads/qart.
Branch qart-replay-final-teacher-kl, training source commit d74fa4d.

User clarified GRPO/moving-teacher suggestions are ideas, not a request to
change the current controlled study. Proceed with original SFT+fixed-final KL.
No GRPO/moving-teacher experiment is running or implicitly authorized here.

Run qart-replay-kl-final-s42-20261204-a01, pippa5/snowleopard132109,
volume qart-bf16-20261204. ONE B200, retries0/maxcontainers1, hard60min,
internal55min/$9 upper budget. Monitor existing run; never submit a duplicate.

Exact CPU gate PASS: local_runs/kl_exact_cpu_gate.json;19 source files have
byte-hash-matched archive provenance/kl_exact_mounts_a01.zip.
3 objective tests PASS: formula/direction/full-vocab, teacher detachment,
completion mask/global token denominator, lambda0 CE gradient and causal/chunk
alignment. No package changes; same vLLM0.33/ModelOpt0.48 image.

- Student original C0, unchanged qat_train.py initialization/calibration,
  1,845 correct records/868,424 tokens, same source order and50updates.
- Objective CE+1*KL(teacher||student), temperature1, completion tokens only.
- Teacher full final RL BF16step50, frozen/eval, no optimizer participation.
- KL computed full vocabulary FP32, chunked/checkpointed projections;
  BF16 shadow parameters, vendor NVFP4 W/A QDQ and STE as before.
- Light combined smoke; log branch gradients/cosine, then restore exact
  student weights/buffers/RNG/fresh optimizer before the50realupdates.
- Teacher parameter digest before/after; per-token LP/KL and per-step losses.
- Checkpoints0/25/50. Same frozen32Dev*8 positions HF/QDQ diagnostics;
  full new native NVFP4 and clean BF16-off Dev256/MATH500 vLLM CC500.
 8native prefix probes during each engine load; no old full bench reruns.

Follow local_runs/kl_gpu_a01.log and kl_watch_a01.log. On completion/failure,
verify containerlist[], capture billing/app shutdown, fetch small evidence only,
independent SFT and KL audits, paired score comparison and fidelity report.
Primary promotion rule: heldout meanKL<0.015634924 and nativeMATH>=326/500,
exploratory one-seed rule, no statistical/general preservation claim.
Stop after this run. Do not tune lambda or run GRPO on your own.
