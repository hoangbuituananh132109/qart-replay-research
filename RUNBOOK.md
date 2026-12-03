# QART BF16 collector — 2026-12-04

Latest user authorization: quick smoke, then RL BF16 Qwen2.5-Math-1.5B;
preserve full rollout history and log probabilities for chronological replay.
No QAT, SFT, OPD, or quantization run is authorized by this execution stage.

## Scope and settings

- Personally rented Modal compute, profile `pippa5` / snowleopard132109.
- One L40S, no parallel GPU experiments; 4 CPU, 48 GiB host RAM.
- Pinned Qwen Base revision in `config.json`. BF16 forward/backward; FP32 master
  weights and Adam moments prevent tiny updates being silently rounded away.
- MATH train1024/dev256; fixed seeded stratified level1–4 manifest, no training
  shuffle. MATH-500 is reporting-only and excluded by question hash.
- G8, 8 prompts/source step, 64 completions; 50 source steps initially.
- Rollout/eval generation batch64 after batch16 systems smoke; update microbatch1.
- Finished rows are removed with upstream DynamicCache.batch_select_indices;
  output row mapping remains chronological, EOS/masks/logp preserved.
- Response3072 plus prompt<=1024 stays within checkpoint's native4096 context.
  This replaces the earlier proposed2048 ceiling before any scientific rollout;
  cap hits remain logged and truncated samples are not called intrinsically bad.
- Temperature1, all vocabulary sampled (top-p1/top-k0), EOS naturally ends output.
- Population-std group advantages; one clipped GRPO update per source batch,
  loss=sum(non-padding token losses)/all completion tokens, including zero-A
  groups in that denominator. No reference KL, no teacher, no reward shaping.
- An all-zero-advantage batch skips optimizer entirely; log source steps and
  actual optimizer steps separately. LR warmup is in actual optimizer steps.
- BF16 full weights; no adapters, no quantized rollout actor.
- Smoke uses128 response tokens and synthetic alternating advantages only to
  check real backward/update. Exact original weights and RNG are restored;
  smoke is stored separately and excluded from collector/replay history.
- Estimated all-in upper rate2.8USD/h; internal8h wall,24USD cap; reserve time for
  final eval. Modal function hard timeout9h. GPU ends when function returns.

## Evidence and replay contract

Modal Volume: `qart-bf16-20261204`, mounted `/data`.
Run: `/data/runs/<unique-run-id>`. Unique directory, no overwrite.

`rollouts/NNNN.behavior.parquet` is committed before update. Includes ordered
prompt/completion token IDs, FP32 actual sampled behavior logp, boolean completion
mask (EOS included, padding absent), rewards, original advantages/group stats,
prompt/group/sample identity, policy version, raw text, parser result, finish reason.
`NNNN.training_logp.parquet` stores independent pre-update teacher-forced logp,
committed before optimizer step. Join by source step/group/sample. Both files have
SHA256 sidecars. `PENDING` and `UPDATED` markers distinguish incomplete updates.

`rng_step_*` preserves Python/NumPy/Torch/CUDA/sampler states before each rollout
and after generation. Initial parameters, checkpoint configs, exact revisions,
data hashes, source hashes, packages, GPU/driver, per-phase timing, gradients,
logp mismatch/ratio quantiles, reward/f0/fm/f1, lengths/cap hits and resources saved.

Checkpoints0/10/25/50 include initial or full FP32 optimizer/master state and RNG,
with complete-file hashes. No automatic resume: a retry must read a COMPLETE
checkpoint, original history and cursor; never re-update PENDING data silently.
The initial state is sufficient for ordered replay; online recovery implementation
is not yet provided. Incomplete attempts remain visible and scientifically labeled.

Heartbeat/resource snapshots every30s; no-progress20min guard ends container;
cost and phase cursor live in `status.json`. Detached cloud execution survives a
local disconnect. A detached app ID by itself is not proof of train progress.

## Commands (PowerShell, local)

```powershell
cd D:\Downloads\qart
$env:MODAL_PROFILE='pippa5'
$env:PYTHONUTF8='1'
python -m modal run --detach modal_app.py --action prepare
python -m modal run --detach modal_app.py --action gate
python -m modal run --detach modal_app.py --action train --run-id UNIQUE_ID
python -m modal run modal_app.py --action status --run-id UNIQUE_ID
python -m modal container list --json
python -m modal billing summary --for 'this month' --json
```

`prepare` and `gate` have no GPU binding. Exact source hashes from successful CPU
gate are asserted inside the GPU function before model load. Main does not submit
retries. Inspect logs and fix specific failures using new attempt IDs if needed.

## Interpretation limits

One seed and50source steps are feasibility, not paper confirmation. Scalar signed
GRPO loss near0 can coexist with nonzero gradients. Cap-hit samples are censored.
Teacher-forced/cache BF16 logp may differ numerically; audited mismatch is retained,
not replaced by detached current logp. Endpoints use same greedy protocol. No claim
of replay parity or quantized recovery is made until those experiments execute.
