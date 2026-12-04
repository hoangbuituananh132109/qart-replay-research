# Active recovery and fidelity task — 2026-12-04

Project D:/Downloads/qart. Branch qart-recovery-and-logit-diagnostics.
User authorized one same-history recovery QAT control plus probability diagnostics.

- CPU gate PASS: local_runs/recovery_cpu_gate.json; exact source commit09ebfea.
- Modal pippa5/snowleopard132109, volumeqart-bf16-20261204, one B200.
- Run qart-recovery-qat-s42-20261204-a01.
- App ap-7ghMbSRgSMivMROHDm97l5. Submitted, monitor existing app; do not submit duplicate.
- Logs local_runs/recovery_gpu_a01.log and recovery_watch_a01.log.
- Unchanged qat_train.py/update_sft; init finalRL BF16, same1845correct records,
  868424tokens,50steps,order/masks/optimizer settings; normal128train calibration.
- Save0/25/50 QDQ state. Reuse existingQART25/50 and BF16checkpoints.
- Frozen32Dev prompts,8positions each, full-vocab HF conditionalKL/topk/NLL;
  native8prefix bridges per model separately. No new PG/KL training loss.
- New recovery BF16-off/nativeNVFP4 full Dev256+MATH500 vLLM0.33 CC500.
  Reuse old full benchmarks; old models receive prefix probes only.
- Retries0,maxcontainers1, hard60min/internal55min. Cleanup finally; autooff.

Finish: wait statusCOMPLETE/FAIL, fetch small evidence, independent history and
paired audit, run build_recovery_report.py, verify containerlist[], capturebilling,
archive source/report; report actual outcome without forcing a winner.
See RECOVERY_DIAGNOSTICS_PLAN.md, QART_METHOD_AND_MOTIVATION.md and
QART_MINIMAL_CONTROLS_AND_THEORY.md. No automatic later experiment.
