# QART — NVFP4-forward chronological SFT COMPLETE, GPU stopped

Updated 2026-12-04 Asia/Bangkok. Latest authorized task is complete. No active
GPU/container. Read QAT_SESSION_REPORT.md for measured results and limits.

## Matched native vLLM0.33/B200/CC500 results

| Model | Dev256 | MATH-500 |
|---|---:|---:|
| Original BF16 | 206/256 (80.47%) | 317/500 (63.4%) |
| Original PTQ NVFP4 | 181/256 (70.70%) | 292/500 (58.4%) |
| BF16-SFT kept BF16 | 218/256 (85.16%) | 349/500 (69.8%) |
| BF16-SFT then PTQ NVFP4 | 201/256 (78.52%) | 304/500 (60.8%) |
| NVFP4-forward SFT, packed NVFP4 | 201/256 (78.52%) | 326/500 (65.2%) |

QAT +34questions/+6.8pp over original PTQ, +22questions/+4.4pp over BF16-SFT→PTQ,
but -23questions/-4.6pp versus BF16-SFT kept BF16. Dev QAT and SFT→PTQ tie201/256.
One seed/recipe. Positive pilot signal, not curriculum-causality or general
superiority proof. Old BF16-SFT training runtime torch2.6/HF4.51/L40S differs
from QAT torch2.14/HF5.20/B200; disclose before paper claims. All evals matched.

## Execution proof

- Run qart-sft-nvfp4-s42-20261204-a01; source qart-bf16-s42-20261204-a03/C0.
- Branch qart-sft-nvfp4-forward, scientific commit6f0d500; not published.
- Modal pippa5/snowleopard132109, Volume qart-bf16-20261204.
- One B200 app ap-ZqGs0eMr6ZJI1iu9NNEZnG. Main exec85006 exited0; watcher17153 exited0.
- GPU UUID GPU-260c3756-4dde-42d1-364e-e19c343e275c.
- CPU gate PASS2QAT contracts +2SFT loss/mask tests, source/calibration/model
  checksums and exact code/binding before GPU. Red probe intentionally failed
  on NotImplemented first; raw logs retained. No GPU retry/error.
- NVFP4_DEFAULT_CFG max calibration on the same128train-only records/78591tokens.
  Vendor QDQ in forward, STE backward; BF16 master parameters +FP32 Adam.
  No native FP4 training claim, no learned scales, no changes to exclusions.
- Exact C0 weights after calibration verified. GPU smoke observes QDQ perturbation,
  finite nonzero attention+MLP gradients and actual optimizer update; then restores
  weights/buffers/RNG exactly and creates fresh optimizer before scientific SFT.
- Exactly1845positive records/377prompts/868424tokens, same50source boundaries,
  no shuffle, same LR1e-6/5warmup/betas.9,.999/eps1e-8/wd0/clip1/microbatch1,
  completion-only token-normalized NLL and gradient checkpointing.
- All50updates done, all calibration-digest checks passed. Retained9correct
  cap-hit records and208records from all-correct groups, no fabricated EOS.
- Full checkpoints25/50 saved (ModelOpt model +master/Adam/RNG). Final196packed
  U8weight matrices +196FP8scales exported; native CutlassNvFp4LinearKernel confirmed.
- Independent remote+local all1845record history audit PASS: SHA/order/masks/
  finish flags/tokenLP/reconstructed NLL. No NaN/Inf/OOM.
- GPU job20.66min, update8.71min, peakallocated/reserved31.44/33.89GiB,
  raw gradnorm.3292–.5679. Snapshot compute delta~USD2.909credit, not per-job invoice.
- App stopped2026-12-04 11:00:58+07:00; containerlist[] verified twice.
- CPU-only verifier check ap-JWK32Rgeu9qWF58CyDHCuX also completed. All1500old
  HF outputs(C0/RL/SFT) rescored with current verifier have identical rewards.
  HF/vLLM score changes are generation-output differences; decoder/GPU/runtime/
  kernel contributions have not been isolated. Do not mix old HF and new vLLM.

## Evidence and recovery

- Human report D:/Downloads/qart/QAT_SESSION_REPORT.md.
- Local small evidence local_runs/qart-sft-nvfp4-s42-20261204-a01/: full LP records,
  metricsJSONL/CSV, all raw eval outputs/IDs, paired summary, checksums, resource
  traces, native server logs, quantizer inventory, packages and audit receipts.
- Model/full recovery stay private on Modal; no model weights downloaded local.
  Packed: /data/qat_runs/qart-sft-nvfp4-s42-20261204-a01/nvfp4_checkpoint.
  Recovery: same folder/checkpoints/step_0025 andstep_0050.
- BF16-SFT→PTQ control: same run/bf16_sft_ptq/nvfp4_checkpoint.
- Prior C0/PTQ/RL/SFT runs/reports unchanged. Original C0/PTQ vLLM results reused.
- Source archive /provenance/qat_a01_source.zip, exact hashes in cpu_gate.json.
- Shutdown local_runs/qat_shutdown_proof.json; billing qat_billing_before/after.json.
- Scripts: modal_qat.py/qat_runner.py/qat_train.py/qat_support.py; reuse unchanged
  qart.sft_trainer.update_sft and MasterAdam. Postprocess build_qat_report.py.

STOP. No extra epoch, new RL, replay-PG, shuffled control, scale learning or
baseline retraining launched. Next scientific step requires discussion.
