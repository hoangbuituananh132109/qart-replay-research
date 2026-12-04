# QART — matched training runtime and QAT QDQ-off control

2026-12-04. COMPLETE. Raw-output/SHA/chronology/NLL audits PASS; GPU stopped.

| Training/deployment | Dev256 | MATH500 | MATH cap-hit |
|---|---:|---:|---:|
| Gốc BF16 | 206/256 (80.47%) | 317/500 (63.4%) | 10/500 |
| Gốc → PTQ NVFP4 | 181/256 (70.70%) | 292/500 (58.4%) | 22/500 |
| GRPO BF16 | 214/256 (83.59%) | 347/500 (69.4%) | 5/500 |
| GRPO → PTQ NVFP4 | 197/256 (76.95%) | 300/500 (60.0%) | 24/500 |
| SFT BF16, runtime cũ | 218/256 (85.16%) | 349/500 (69.8%) | 5/500 |
| SFT → PTQ, runtime cũ | 201/256 (78.52%) | 304/500 (60.8%) | 12/500 |
| SFT BF16, runtime khớp QAT | 216/256 (84.38%) | 347/500 (69.4%) | 8/500 |
| SFT → PTQ, runtime khớp QAT | 187/256 (73.05%) | 294/500 (58.8%) | 16/500 |
| QAT learned weights, tắt QDQ → BF16 | 221/256 (86.33%) | 347/500 (69.4%) | 8/500 |
| QAT learned weights → packed NVFP4 | 201/256 (78.52%) | 326/500 (65.2%) | 13/500 |

Mỗi câu một completion greedy, natural EOS/max3072 tokens. CC500 là concurrency.
MATH500/Dev256 không vào training hoặc calibration. Historical Transformers
scores remain separate in COMPARISON_GRPO_PTQ_REPORT.md.

Matched-runtime QAT vs BF16-SFT→PTQ: net +32 questions/+6.4pp MATH500.
Full paired transitions for both splits are in comparison_summary.json.
On MATH500 both learned BF16 checkpoints score347/500; their NVFP4 versions
score294/500 vs326/500. The measured quantization gap is53 vs21 questions,
or10.6pp vs4.2pp. Equal aggregate accuracy is not identical behavior.

## What changed and what remained fixed

- New BF16-SFT starts from exact C0, never from RL/SFT final. Same1845 records,
  original source/group/sample order,868424 completiontokens,50steps, masks,
  LR1e-6/warmup5/betas.9,.999/eps1e-8/wd0/clip1/micro1/full BF16+FP32master.
- New training uses the same pinned QAT image package versions and B200 class,
  SDPA/nonreentrant gradient checkpointing, TF32 off/dropout0/seed42.
  Original qart.update_sft/MasterAdam/evaluation helpers have identical SHA.
- BF16 smoke weights/buffers/RNG restored exactly, fresh optimizer. Full
  checkpoints25/50 and learner probabilities retained. History audit PASS.
- PTQ uses unchanged NVFP4_DEFAULT_CFG/max and128train-only calibration
  sequences/78591tokens, same exclusions. No recipe/benchmark tuning.
- QAT-off uses original BF16 learned weights from the full saved ModelOpt
  step50 checkpoint, not weights reconstructed from packed FP4. All392 QDQ
  disabled, clean HF export exact parameter equality and CPU forward logits
  bitwise identical to restored QAT with QDQ off. No additional QAT update.
- All three new evals stockvLLM0.33/TP1/CC500/util.96/context4096/output3072/
  maxbatched16384/BF16KV, normal CUDAgraph/compile, chunkedprefill, no prefix
  or speculation. NVFP4 native CUTLASS; BF16 clean config has no quant metadata.
- Existing QAT packed score is reused with the same vLLM/package/settings;
  separate run/GPU UUID means exact same physical GPU was not guaranteed.

One training seed/recipe; no shuffled control, new source RL, new QAT, new data
or scale training. The runtime confound of the old BF16 control is now addressed
by an actual same-runtime control; sampling/seed/physical-device variability
and the untested chronological-order contribution remain limitations.

The NVFP4 server printed EngineDeadError during controlled process-group
shutdown after both evaluations had completed. All2268 new evaluated requests
have error=null and intact outputs/counts; this was not a failed inference run.
The raw shutdown traceback and final no-container proof are preserved.

GPU wall 10.25min, BF16 update 3.66min,
peakallocated/reserved 31.44/33.89GiB.
Account compute snapshotdelta ~$1.225credit, not a per-job invoice and may reconcile.
Raw evidence: local_runs/qart-matched-bf16-qat-off-s42-20261204-a01/. Model/optimizer weights remain private
on Modal Volume qart-bf16-20261204:/qat_runs/qart-matched-bf16-qat-off-s42-20261204-a01/checkpoints/.
QAT clean BF16 export: /matched_prepared_20261204_a01/qat_off_bf16_checkpoint.

STOP. No GPU containers remain. No automatic next training or tuning run.
