# Live execution state — read after compact

Date: 2026-12-04 (Asia/Bangkok). Latest user request: execute small smoke then
train RL BF16 Qwen2.5-Math-1.5B continuously; preserve all chronological rollouts
and behavior/training logp. No new research or quantization experiments tonight.

## Active attempt

- Run ID: `qart-bf16-s42-20261204-a03`.
- Profile: `pippa5`, workspace `snowleopard132109`.
- Modal app: `ap-Bf0TPDmYJfvY3EGXZBcrtP`.
- App URL: https://modal.com/apps/snowleopard132109/main/ap-Bf0TPDmYJfvY3EGXZBcrtP
- Local ongoing process exec session: `96370` (poll `write_stdin`, captures console).
- Local console: `D:/Downloads/qart/local_runs/a03_console.log`.
- Cloud volume: `qart-bf16-20261204`; `/data/runs/<run-id>`.
- Current state: a03 actual L40S running, smoke+restore PASS. Baseline dev done:
  199/256=77.734375%, caphit1.5625%, median402tokens,309.14s. MATH500 baseline
  324/500=64.8%, caphit1.8%,median463tokens,570.68s. Now source step1 rollout,
  RLstep1 COMPLETED, optimizerstep1. Reward.75, groupk[7,7,7,2,7,8,4,6],
  fm.875, f0=0,f1=.125; gradnorm.283245, actualBF16elements changed1,740,050.
  35,740completiontokens, caphit3/64,rollout77.38s,update13.40s;
  peakallocated31.40GiB. Meanabslogpmismatch.00596,clipfraction.000364.
  UPDATE: source/optimizerstep10 completed. First-shard independent audit PASS
  64records/35,740tokens: SHA, order, source cursor, original A, policy versions,
  token/logp/mask lengths, finite values and skip accounting. Audit snapshot only
  1.7MB local. Source steps2–10 all finite, noOOM, peak remains31.40GiB.
  UPDATE13source/optimizersteps completed,832rollouts/514,016tokens. Mixed90.38%,
  caphit2.8846%,gradnormrange.2025–.4288. Step10 checkpoint COMPLETE,69.55s.
  Medianrollout78.47s/update13.09s. Now step14. Lastcostupper1.72USD for a03
  at2208s; a01/a02extra~.594upper. Continue25/50; no further code edits needed.
- GPU UUID GPU-30313eb8-36e7-c396-52e1-cd0d5479a7bd. Finished-row pruning works:
  at84s first64prompts reached1792tokens with2stillalive, vs a02 at170s only1792.
- Read-only watcher exec session17577 (45s), writes local status history and
  automatically fetches small reports/metrics when COMPLETE/FAILED.
- Smoke mean_abs_logp_mismatch=.0086988, initial clipfraction0; gradnorm2.6101,
  master update norm.035934, BF16 elements changed13,418,193; synthetic test only.
- Source Git commit: `fe2a741` on local branch `qart-bf16-collector`.
- CPU exact-source gate PASS8tests at app `ap-dweiBQkCriE2atpyyTugNw`.
- CPU download/preparation PASS at app `ap-LCcgqNFpYhhnbvHhKYrWyX`.

## Immediate next action

1. Poll local session96370 and watcher17577; verify actual L40S/model load and smoke.
2. If smoke fails, inspect exact trace, fix only that failure, fresh CPU gate,
   unique new attempt. No automatic cloud retries, never overwrite raw evidence.
3. Main run evaluates fixed dev256 and MATH500 at step0, then50source batches
   (8prompts × G8) with step25 dev and final endpoints. It is not done merely
   because app is detached. Watch progress/logs through completion.
4. Read status with `MODAL_PROFILE=pippa5; python -m modal run modal_app.py
   --action status --run-id qart-bf16-s42-20261204-a03`.
5. After completion retrieve report/metrics/small artifacts locally, verify no GPU
   container remains and save billing snapshot. Do not download model to local.

## Important controls

See RUNBOOK.md/config.json. OneGPU, budget upper24USD,8h internal/9h hardtimeout.
No shuffle, no SFT, no OPD, no KL, no LoRA/QLoRA, no quantization. BF16 forward
with FP32 master/moments. G8, response3072 (native4096context), lr1e-6 warmup5.
Smoke is synthetic-gradient test only; exact original parameters/RNG restored.
Full history committed before updates. Float32 selected-token logp not full-vocab
logits. No recovery/continued run from incomplete PENDING marker without checking
checkpoint/cursor semantics. Initial/final math500 comparisons reporting-only.

## Preserved superseded attempt

a01/appap-Qn0rQSizNMbGqwPzIY7PUL: smoke PASS and exact restore PASS, no scientific
RL update. Batch16 baseline was waiting on one long tail per batch. Ended after
318s (~0.248USD upper estimate); explicitly stopped from CLI for systems change
to rollout/eval batch64. Raw report FAILED/KeyboardInterrupt remains; separate
DISPOSITION.json labels SYSTEMS_SUPERSEDED_BEFORE_RL, not model failure.
Shutdown verified: container list empty before a02 submitted. Both manifests
unchanged across attempts. CPU preparation gate8tests fresh PASS for a02.

a02/appap-UnWqUTXlRzJSkCzrhXFKb5: smoke PASS, no scientific RL update. Batch64
still computed rows after EOS, so did not improve tail time enough. Stopped at
444s (~0.346USD upper); raw FAILED/KeyboardInterrupt preserved. a03 uses native
DynamicCache.batch_select_indices to REMOVE finished rows. Fresh9test CPU gate
PASS (appap-lTYY80l6GLlkZnRh4J9juF), including explicit2rows→1row cache test.
No further speculative speed tuning; follow a03 through training unless real error.
