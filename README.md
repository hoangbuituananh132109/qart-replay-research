# QART — RL trajectory reuse for quantization adaptation

**Active plan2026-12-07:** [small models first: Qwen3-1.7B →4B →8B](company/SMALL_MODEL_PLAN.md),
with DeepScaleR.8B is deferred until larger GPUs are available.
Current phase: environment and workspace/GPU-count resume assessment; **no training**.
[Claude prompt](company/FIRST_TASK_CLAUDE.md) · [immutable study/data pins](company/STUDY_LOCK.json).
The new data is hosted in a private HF dataset; transfer it manually from an
authenticated browser. The previous public release remains the historical1.5B pilot.

**Offline company handoff:** read [company/START_HERE.md](company/START_HERE.md).
Public repository: [qart-replay-research](https://github.com/hoangbuituananh132109/qart-replay-research).
Offline bundle: [handoff-2026-12-05 release](https://github.com/hoangbuituananh132109/qart-replay-research/releases/tag/handoff-2026-12-05).
The release ZIP includes code, fixed datasets, historical RL trajectories and
hash manifests; it excludes model weights. Agent entrypoints are [AGENTS.md](AGENTS.md)
and [CLAUDE.md](CLAUDE.md). The first task is CPU/environment inventory and a
small local text report. Company training-path migration is not yet GPU-verified.
The repository is public; company reports are not automatically uploaded.

Current research question/motivation:
[QART_METHOD_AND_MOTIVATION.md](QART_METHOD_AND_MOTIVATION.md).
Paper motivation and method draft:
[paper/QART_MOTIVATION_AND_METHOD.md](paper/QART_MOTIVATION_AND_METHOD.md).
Core: verifier-accepted BF16 RL trajectories provide supervision for replay
through a quantized forward. Curriculum scheduling and teacher-KL are optional.
The current core is supervised replay with QDQ/STE. No new GPU work is launched.

Mathematical formulation/proofs with explicit assumptions and limits:
[QART_MATHEMATICAL_FOUNDATION.md](QART_MATHEMATICAL_FOUNDATION.md).
Current measured results: [AVG4_SESSION_REPORT.md](AVG4_SESSION_REPORT.md).
The historical greedy/boxed-only results below use a different protocol.
CPU mathematical checks: `python check_qart_mathematics.py` (no GPU/network).

## Historical completion notes

Newest control COMPLETE: same-runtime BF16-SFT and QAT with QDQ off.
MATH500 BF16 scores both347/500; NVFP4 deployment294/500 vs326/500.
Full10-row native table: [MATCHED_RUNTIME_SESSION_REPORT.md](MATCHED_RUNTIME_SESSION_REPORT.md).
[Current state](MATCHED_RUNTIME_LIVE_STATE.md). GPU stopped, all audits PASS.


Latest comparison complete: **7 native vLLM configurations**, with correct/total
for Dev256 and MATH500 in [COMPARISON_GRPO_PTQ_REPORT.md](COMPARISON_GRPO_PTQ_REPORT.md).
GRPO BF16→PTQ scores347→300/500; NVFP4-forward SFT326/500. GPU stopped.
[GRPO_PTQ_LIVE_STATE.md](GRPO_PTQ_LIVE_STATE.md) is the current completion state.

Earlier completion notes follow. Their original measurements remain preserved.

Latest task complete: chronological NVFP4-forward SFT (vendor QDQ/STE), native
vLLM CC500 MATH-500 **65.2%**, versus original PTQ58.4%, BF16-SFT→PTQ60.8%,
BF16-SFT→BF16 69.8%. All1845-record audit PASS; GPU stopped.
See [QAT_SESSION_REPORT.md](QAT_SESSION_REPORT.md) and [QAT_LIVE_STATE.md](QAT_LIVE_STATE.md).
The previous results below remain historical; HF and vLLM scores are separate.

BF16 RL collection, chronological BF16 SFT, and original-checkpoint NVFP4 PTQ
are complete. Latest matched vLLM CC500 results: BF16 MATH-500 63.4%, NVFP4 58.4%,
native CUTLASS NVFP4 on one B200. GPU stopped.
See [NVFP4_SESSION_REPORT.md](NVFP4_SESSION_REPORT.md),
[SFT_SESSION_REPORT.md](SFT_SESSION_REPORT.md),
[SESSION_REPORT.md](SESSION_REPORT.md) for source RL, and
[SFT_LIVE_STATE.md](SFT_LIVE_STATE.md) before continuing.

- Qwen2.5-Math-1.5B Base, one personally rented L40S, G8, full-weight BF16.
- 50 RL updates; MATH-500324→347/500, dev199→215/256.
- 3,200 ordered trajectories with token IDs, rewards, original advantages,
  FP32 sampled and teacher-forced logp. Full history audit PASS.
- Model weights/checkpoints stay on Modal; small complete logs also local.
- Chronological SFT from checkpoint 0: 1,845 correct trajectories, 50 updates,
  MATH-500 335/500 (67.0%), dev 216/256. Full record/order/NLL audit PASS.
- Original PTQ and chronological QAT-SFT now measured; no policy-gradient replay.
  Source RL/SFT historical scores were evaluated with Transformers;
  use the new matched vLLM BF16 reference for the -5pp quant delta.

[RUNBOOK.md](RUNBOOK.md) explains settings, evidence schema and commands.
Default CLI action prepares CPU artifacts; GPU training requires explicit
`--action train --run-id UNIQUE_ID`. Do not rerun a completed collector casually.
