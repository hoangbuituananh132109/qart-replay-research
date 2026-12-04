# Matched BF16 control and QAT QDQ-off evaluation

Authorized 2026-12-04, Asia/Bangkok. One personally rented B200 on Modal
pippa5/snowleopard132109. No source checkpoint or previous result overwritten.

1. CPU gate on exact submit binding/runtime: same vLLM0.33 image layers,
   Torch/Transformers/ModelOpt versions and unchanged SFT objective/eval helpers.
   Verify original C0, fixed1845-record chronological manifest/868424tokens,
   50source-step boundaries, same optimizer/hyperparameters, train-only calib128.
2. Recover original BF16 learned parameters from the saved full QAT step50
   ModelOpt checkpoint, disable every QDQ, copy parameters to a pristine HF model,
   verify exact parameter equality and disabled-QDQ forward equivalence on CPU,
   export a clean BF16 checkpoint with no quantization metadata. This is not
   dequantizing packed FP4 weights. No new QAT training.
3. Fresh BF16-SFT from C0: same B200/runtime/SDPA/TF32-off/dropout-off/seed,
   same full weights+FP32 master/Adam, micro1, loss masks, chronology and50updates.
   Short gradient/update smoke followed by exact weight/buffer/RNG restoration
   and a fresh optimizer. Checkpoints25/50 and all learner logprobs persisted.
4. Same existing default/max NVFP4 recipe and calibration on final new BF16-SFT.
5. Stock vLLM0.33 CC500 eval Dev256+MATH500 for new BF16-SFT, its NVFP4 PTQ,
   and the old QAT learned parameters exported as clean BF16. Reuse every other
   previous result. Exact existing prompt/token IDs/verifier/generation controls.
6. Audit chronology/NLL/checkpoint provenance/raw eval counts; report paired
   transitions, costs/resources/cap-hit, matched-control vs existing QAT result,
   and old QAT BF16 vs packed NVFP4. Stop and verify no GPU containers remain.

One GPU attempt, retries0/maxcontainers1, 60min hard guard/55min internal guard.
Expected about15–25min based on the previous20.66min QAT job; fail-fast on
scientific/runtime errors. CPU preparation finishes before any GPU submission.
No new datasets, shuffle, tuning, source RL, extra epochs, or extra seeds.
