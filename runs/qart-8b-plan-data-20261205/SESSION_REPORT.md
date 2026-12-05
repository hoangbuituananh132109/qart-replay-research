# QART 8B plan / private data / offline assessment handoff

Date: 2026-12-05, Asia/Bangkok.
User confirmed Qwen3-8B-Base + DeepScaleR, public GitHub planning/code and private
HF data transfer. Current scope ends at environment/resume assessment report.
No GPU allocation, model weights load, generation, training or CUDA smoke occurred.

## Artifacts and actual CPU preparation

- Plan: `company/NEXT_STUDY_PLAN.md`; pins/scope: `company/STUDY_LOCK.json`.
- Company prompt: `company/FIRST_TASK_CLAUDE.md`; transfer: `DATA_TRANSFER.md`.
- Model revision: `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`.
- DeepScaleR revision: `b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29`.
- Source40,315 -> train37,737 + Dev1,024 + excluded/quarantined1,554.
- Calibration512 is a train subset. Eval: MATH500500, AIME202430, AIME202530.
- Preparation used tokenizer0.22.1 on CPU, prompt<=2048 without truncation,
  seed42 split and seed43 calibration, exact/lexical overlap filtering.
- Golds were preserved; mathematical validation and semantic contamination checks
  are not claimed. Full audit is in private data payload.

Private HF dataset: `TuanAnhHoangBui/qart-deepscaler-8b-20261205`.
Data commit: `13c0fa61446adfa267d06944eeca51619ddd11e6`.
ZIP23,572,690bytes; SHA256:
`059c7e46b6b429b43c2b9b9d22c46e2370ee9e24af245bf4f8d7bb596805746a`.
Upload verified by authenticated repository metadata, remote LFS size/hash and
manifest hash; unauthenticated access was denied. No model weights included.

## Resume status and next action

Current pilot saves optimizer/master/RNG/cursor state, but `MasterAdam` does not
implement state restore and main trainer lacks complete resume/world-size binding.
Saved files alone are not proof of restart, migration or resharding.
Real GPU2->4->2 is **NOT_TESTED**. Claude must inspect installed engines/APIs,
storage/runtime/topology and missing state mapping, optionally round-trip tiny
fixed CPU state without gradients/optimizer step, then return bounded report.zip.

No engine is selected and no run budget/final8B hyperparameters are authorized.
Historical1.5B evidence and release remain unchanged. Proposed8B training settings
are planning inputs only. Review company report before implementation/execution.

## Local verification

Passed:6 offline-handoff tests,4 data-recipe tests and8 mathematical checks.
These are CPU checks of integrity/reporting/splitting and existing mathematics,
not an8B training/resume/quality result. `git diff --check` passed.
