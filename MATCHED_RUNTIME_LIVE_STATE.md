# Matched BF16 control + QAT QDQ-off — ACTIVE

2026-12-04. CPU gate PASS, app ap-48DLqqNs0hAImw18Jx7mlp. No source altered.
Exact same packages as QAT: Torch2.14.0+cu130/HF5.20.2/vLLM0.33/ModelOpt0.48.
392QDQ disabled; clean BF16 export exact parameter equality; CPU logits delta0.
Private BF16 export /matched_prepared_20261204_a01/qat_off_bf16_checkpoint.

One GPU run qart-matched-bf16-qat-off-s42-20261204-a01 on B200, retries0.
Train BF16 from C0, same1845ordered records/868424tokens/50steps and all training
hyperparameters. Audit all history. PTQ default/max same128calibrecords78591tokens.
Eval three variants nativevLLMCC500 Dev256+MATH500: new BF16-SFT, its PTQ NVFP4,
and old QAT learned parameters with every QDQ removed in clean BF16.
See MATCHED_RUNTIME_PLAN.md. No source RL or new QAT training, no shuffle/tuning.

Main console local_runs/matched_a01_console.log, watcher matched_a01_watcher.log.
CPU gate local_runs/matched_cpu_gate.json. Source scripts modal_matched.py,
matched_runner.py, matched_control_train.py. Do not duplicate submission.
Follow through completion, fetch small logs only, audit, comparison report,
verify stopped app/containerlist[], STOP. Models stay private on Modal.
