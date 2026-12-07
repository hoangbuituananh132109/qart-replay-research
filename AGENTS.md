# QART — agent instructions

Read `company/START_HERE.md`, `QART_METHOD_AND_MOTIVATION.md`,
`QART_MATHEMATICAL_FOUNDATION.md`, and `AVG4_SESSION_REPORT.md` first.
The active plan is now small-model-first: Qwen3-1.7B-Base, then4B, with8B deferred.
Read `company/SMALL_MODEL_PLAN.md`,
`company/NEXT_STUDY_PLAN.md` and `company/STUDY_LOCK.json`. The currently approved
phase is environment/resume assessment only. Do not train or run CUDA smoke.

## Research contract

- Core: reuse verifier-accepted BF16 RL trajectories for completion-only SFT
  through target QDQ/STE, followed by native low-bit evaluation.
- Curriculum and final-teacher KL are optional extensions. Current chronological
  order is fixed for existing comparisons; do not shuffle or regroup silently.
- Pilot: Qwen2.5-Math-1.5B, exact revision in `config.json`, source50/G8;
  replay1845 records/868424 completion tokens/50 source batches. Preserve masks,
  observed EOS/censoring, source IDs, rewards and all immutable raw evidence.
- Source rewards use the old verifier. Current comparison uses full-reference,
  full-response Math-Verify/temperature1/native4k/avg@4. Do not silently relabel
  training data or mix old greedy scores with the current evaluation protocol.
- Same data/order/token/update budget and quantizer regime in matched branches.
  From-origin initialization is not a proven advantage over final-init recovery.
- QDQ training uses high-precision shadow parameters, vendor STE and frozen
  global calibration buffers; dynamic block scaling remains active. Do not
  claim native FP4 training, convergence, or full teacher-behavior preservation.

## Offline company execution

- First task is environment/asset inventory and resume-capability assessment only.
  See `company/FIRST_TASK_CLAUDE.md`. Fixed-tensor CPU serialization may be checked
  without backward/optimizer steps; actual GPU2→4→2 remains NOT_TESTED.
- Existing Modal wrappers and online preparation are historical code, not a
  company launcher. Map paths and rebuild evidence gates for the exact company
  binding; never delete assertions merely to force a run through.
- Set HF/Transformers/Datasets offline and disable telemetry. Use local model
  and dataset paths. Do not call `snapshot_download`, HfApi, network datasets,
  git/network download commands, or Modal on the company machine.
- Inspect installed packages first. Do not blindly install root `requirements.txt`:
  it describes the old collector, not the matched QAT/vLLM runtime.
- Keep experiments in a dedicated workspace; source data is read-only. Record
  compute provenance as company for company runs, distinct from prior rented runs.
- Use unique attempt IDs/output directories. Preserve failed attempts and logs.
  Cleanup only owned processes; do not stop unrelated workers or services.
- Do not begin a new experiment from historical runbooks. The first handoff
  task is the CPU inventory/report; subsequent training follows the agreed run card.

## Reporting to the researcher

Use `python -m company.offline_handoff report --run-dir RUN_DIR --output NEW_REPORT_DIR`.
Send `REPORT.md` plus `summary.json`, or the <=512KiB `report.zip`.
No automatic upload. Keep weights, full trajectories, secrets and company raw
data out of these small reports and out of the public repository.
Separate CPU/import proof, forward/backward proof, actual optimizer updates,
native serving, quality evaluation and scientific conclusions. Report missing
assets or incompatibilities explicitly, without substituting guessed results.
