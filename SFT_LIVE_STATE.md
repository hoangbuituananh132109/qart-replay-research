# QART-RS — COMPLETE, GPU stopped

Updated 2026-12-04 Asia/Bangkok. The authorized chronological SFT and matched
evaluation are complete. No further GPU task is authorized by this file.

| Model | Dev256 | MATH-500 |
|---|---:|---:|
| Original checkpoint 0 | 199/256 (77.73%) | 324/500 (64.8%) |
| RL BF16 step 50 | 215/256 (83.98%) | 347/500 (69.4%) |
| Chronological SFT BF16 step 50 | 216/256 (84.38%) | 335/500 (67.0%) |

SFT transfers part of the RL gain: +2.2 percentage points over original but
-2.4 points versus RL on MATH-500. Net-score-gain retention is 11/23 = 47.83%.
Separately, it retains 29 of the 42 questions RL changed from wrong to right.
Dev beating RL by one question does not establish superiority. One seed; no
shuffled control, no FP4, no claim that chronology caused the improvement.

## Execution and audit

- Run: qart-rs-bf16-s42-20261204-a01. Source: qart-bf16-s42-20261204-a03.
- Scientific commit 037dad2; local branch qart-chronological-sft, unpublished.
- Modal pippa5 / snowleopard132109, one personally rented L40S.
- App ap-hTkQoR7Rdxzw9rriQ2r3he; task ta-01M8ZDA1GCQXCKPNZE3Z2D8R7R.
- CPU gate PASS 17 tests, checkpoint-0 hashes, frozen manifest.
- Manifest SHA256 bfe099edc9ac66ed0a49f99744d709989ddf93dbe1ef4bfc33e0291c291fbc2d.
- Smoke PASS; exact initial BF16 weights/RNG restored, fresh Adam verified.
- All 50 SFT updates complete. Independent audit PASS on all 1,845 records and
  868,424 completion tokens: SHA, order, masks, finish flags and numerical NLL.
- Retained 9 correct cap-hit records and 208 records from all-correct groups.
- One pass, no shuffle; source-step/group/sample order, 50 original boundaries.
- Completion-only token-mean NLL; no training generation or teacher-logp weighting.
- Full BF16 plus FP32 master/Adam; microbatch 1, gradient checkpointing,
  LR 1e-6 / 5-step warmup, gradient clip 1. Checkpoints 25/50 retained.
- Dev25: 212/256. Final endpoint 50 fixed before eval; no benchmark tuning.
- Wall 29.69 min including eval; updates 6.91 min; peak allocated/reserved
  31.39/35.66 GiB. No NaN/Inf/OOM. Main CLI exited 0.
- Account compute snapshot delta about USD 1.34 credits, including CPU prep;
  not a reconciled per-job invoice.
- App stopped 2026-12-04 09:44:31+07:00, container list [] verified.

## Evidence and recovery

- Human report: D:/Downloads/qart/SFT_SESSION_REPORT.md.
- Local raw logs, learner logprobs, evals, metrics and independent audit:
  D:/Downloads/qart/local_runs/qart-rs-bf16-s42-20261204-a01/.
- Shutdown proof: local_runs/sft_shutdown_proof.json.
- Weights/full optimizer/RNG remain on Modal volume qart-bf16-20261204 under
  /data/runs/qart-rs-bf16-s42-20261204-a01/checkpoints/step_0050 (and step_0025).
- Tokenizer unchanged: source checkpoint 0 / source metadata model path.
- Source RL SESSION_REPORT.md and raw history remain unchanged.
- Earlier CPU-only bootstrap import failure was stopped, raw logs preserved.
  No GPU allocated to that failure. The SFT GPU run required no retry.

STOP. No extra epoch, MATH-500 tuning, shuffled control, PG replay or FP4 launched.
Discuss the next research step using these measured results.
