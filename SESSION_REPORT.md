# QART BF16 collector — session2026-12-04

Status: ACTIVE. Do not treat this partial report as completed training.
Live authority: LIVE_STATE.md and cloud status.json for a03.

## Authorized objective

Quick smoke then RL BF16 Qwen2.5-Math-1.5B Base; preserve every source rollout,
selected behavior log probability, independent teacher-forced log probability,
group statistics and original order for later chronological replay. No QAT,
OPD, replay-SFT or preference optimization is running in this session.

## Runtime and provenance

- Personal Modal profile pippa5 / snowleopard132109; one L40S at a time.
- Active a03: appap-Bf0TPDmYJfvY3EGXZBcrtP, GPU
  GPU-30313eb8-36e7-c396-52e1-cd0d5479a7bd.
- Immutable Modal image im-LzqOAAh3huJm5pkifeEHjL; actual pip freeze and full
  nvidia-smi in cloud run. Source local commitfe2a741, full code ZIP21KiB in
  cloud provenance/a03_code_snapshot.zip; fresh exact-source CPU9tests PASS.
- Pinned model4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2;
  dataset0530c78699ea5e8eb5530600900e1f328b48acad;
  MATH5006e4ed1a2a79af7d8630a6b768ec859cb5af4d3be.
- Main stack: PyTorch2.6.0, Transformers4.51.3, Math-Verify0.9.0,
  datasets3.5.0, pyarrow19.0.1, accelerate1.6.0. This is a Transformers/PyTorch
  collector, not a vLLM throughput benchmark or ModelOpt experiment.

## Fixed protocol

Full-weight BF16 forward/backward, FP32 master weights and Adam state; seed42;
G8,8prompts/source step,64trajectories, response3072/native context4096;
prompt<=1024, generation batch64 with upstream cache removal of finished rows;
train microbatch1, gradient checkpointing; temperature1/top-p1/top-k0;
natural EOS. AdamW lr1e-6, warmup5actualupdates thenconstant, betas.9/.999,
eps1e-8,wd0,maxgradnorm1. Group population-std advantages; clipped GRPO .2,
global completion-token mean including constant groups; no referenceKL.
All-zero-advantage batches skip optimizer and are logged as visits.

1024train/256dev fixed seeded subject/level1–4 manifest; zero exact normalized
question overlap with MATH500. No per-epoch or replay shuffle.50source steps
visit400training prompts. Dev256 and MATH500 greedy before/after; dev at25.
Math500 never controls training/data selection. Internal8h/24USD guard, time
reserved for final eval; estimated upper2.8USD/h including CPU/RAM, not invoice.

## Verified results so far

Real GPU smoke128tokens×4completions: gradnorm2.61019, FP32 update norm.035934,
13,417,825 BF16 elements changed. Synthetic alternating advantages used ONLY for
smoke; exact original BF16 parameters and Python/NumPy/Torch/CUDA/sampler RNG
restored and verified before scientific collector. Smoke mean absolute logp
mismatch.00869877, initial clipfraction0. Independent cached/no-cache BF16
computation differs numerically; raw differences are retained.

Baseline dev256:199correct=77.734375%, caphit4/256=1.5625%, median402tokens,
p95=1214tokens,309.14s. MATH500 baseline:324/500=64.8%, caphit9/500=1.8%,
median463tokens,p95=1330tokens,570.68s.

Actual RLstep1/optimizerstep1: reward.75, groupk[7,7,7,2,7,8,4,6],fm.875,
gradnorm.283245,update norm.007168,BF16 elements changed1,740,050;
35,740completiontokens,cap-hit3/64,rollout77.38s,update13.40s;
peakallocated31.40GiB,reserved33.82GiB. Mean absolute logp mismatch.00596,
initial effective clipfraction.0364%.

Progress13updates:832rollouts/514,016completiontokens; mixed90.38%,caphit2.885%,
gradnorm.2025–.4288. Medianrollout78.47s/update13.09s. Step10 full recovery
checkpoint saved in69.55s. No NaN/Inf/OOM. Current stage14rollout.

## Preserved systems attempts

- a01: batch16 padded finished rows; smoke PASS,0RLupdates,318.31s;
  upper estimated0.2476USD. Stopped for measured long-tail inefficiency.
- a02: batch64 still padded finished rows; smoke PASS,0RLupdates,444.45s;
  upper estimated0.3457USD. Stopped to remove finished KV rows.
- Raw FAILED/KeyboardInterrupt reports kept, with separate DISPOSITION.json
  classifying SYSTEMS_SUPERSEDED_BEFORE_RL. These are not model failures.
- a03 uses upstream DynamicCache.batch_select_indices; cache/row mapping test
  verified2rows→1row. First64prompts reached1792tokens in84s vs171s for a02.
  No custom CUDA kernel, no package change, no scientific config rescue.

## Evidence location and remaining work

Cloud volume qart-bf16-20261204:/runs/qart-bf16-s42-20261204-a03.
Behavior and training-logp Parquet with SHA256 sidecars committed BEFORE each
optimizer step; immutable PENDING/UPDATED markers. Model/optimizer/RNG checkpoints
0/10/25/50; heartbeat and GPU resources every30s, no-progress watchdog20min.

Remaining: actual training, final eval, history validation,
billing/shutdown proof. No RL gain, replay parity or quantized recovery is yet
claimed. Selected-token logp supports policy-gradient replay; it is not a saved
full-vocabulary teacher distribution for arbitrary forward-KL distillation.
