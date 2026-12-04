# Matched BF16 runtime and QAT QDQ-off — COMPLETE

2026-12-04. Run qart-matched-bf16-qat-off-s42-20261204-a01 completed.
One B200, pippa5/snowleopard132109; no extra GPU jobs or automatic retries.

| Variant | Dev256 | MATH500 |
|---|---:|---:|
| New matched BF16-SFT -> BF16 | 216/256 (84.375%) | 347/500 (69.4%) |
| New matched BF16-SFT -> PTQ NVFP4 | 187/256 (73.046875%) | 294/500 (58.8%) |
| Previous QAT learned weights -> clean BF16/QDQ off | 221/256 (86.328125%) | 347/500 (69.4%) |
| Previous QAT learned weights -> packed NVFP4 (reused) | 201/256 (78.515625%) | 326/500 (65.2%) |

Matched control gives QAT +32questions/+6.4pp MATH500 and +14/+5.46875pp Dev.
Both BF16 checkpoints MATH347; quant gap53questions vs21 (10.6pp vs4.2pp).
One seed only; equal accuracy does not mean identical behavior. No shuffled
control, larger models, sub4bit or curriculum-causal claim. No extra QAT run.

- Exact C0 init,1845records/868424tokens/50updates, no shuffle, same masks/order
  source boundaries/hyperparameters; full history/NLL/SHA/raw eval audit PASS.
- Same QAT runtime/B200 class: Torch2.14.0+cu130/HF5.20.2/vLLM0.33/ModelOpt0.48,
  SDPA/TF32off/dropout0/FP32masterAdam/micro1. GPU UUID differs from old QAT.
- CPU prep verified original saved full ModelOpt step50 parameters, disabled
  all392QDQ and clean BF16 parameter/logit bitwise equivalence (maxerror0).
  No dequantization of packed weights. Clean export kept private Volume at
  /matched_prepared_20261204_a01/qat_off_bf16_checkpoint.
- New BF16 smoke restored original weights/buffers/RNG and fresh optimizer.
  Full checkpoints25/50 at /qat_runs/<run>/checkpoints/ on private Volume.
- PTQ same128training-only calibration records/78591tokens, default/maxNVFP4.
- Three new nativevLLM CC500 evals Dev256+MATH500; all2268 requests error=null.
  Native CUTLASS NVFP4 verified. Controlled shutdown after completed eval logged
  EngineDeadError; raw stack retained, no inference failure or GPU retry.
- GPU wall10.24899min; updates219.5345s=3.66min, peakallocated31.4375GiB,
  reserved33.8867GiB. Compute snapshotdelta~$1.225credit (excludes earlier CPU
  prep, not per-job invoice and may reconcile). FinalGPU0%/4MiB.
- App ap-gPSGWR0IPSWMRG6TiPFdfm stopped; containerlist[] verified.
  Main71302/watcher65102/fetch9284 exited0. Small evidence270files/26,045,597bytes.
- Scientific commit2342555, private /provenance/matched_a01_source.zip SHA
  99ca99c32d8502ab9f3899f41d3e5aaddaf3fd9bd25b1fadeca315565208c2d8.
- Read MATCHED_RUNTIME_SESSION_REPORT.md for all10 native configurations,
  comparison_summary.json for paired transitions. Previous reports preserved.

STOP. No active GPU/container, no next run without a new user request.
