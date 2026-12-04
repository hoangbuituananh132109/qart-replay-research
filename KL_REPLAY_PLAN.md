# Replay NVFP4 + final-BF16 teacher KL

**Execution not submitted.** After this card, user proposed GRPO replay with
an intermediate-teacher schedule. Shared KL CPU tests and full-history audit
are complete; await the pending objective/data choice before any GPU work.
Do not treat this earlier SFT card as authorization to ignore that steering.

Authorized 2026-12-04. One personally rented B200, pippa5/snowleopard132109.
Question: does a frozen final-RL teacher improve fidelity of original-init
historical NVFP4 replay while retaining task accuracy?

- Baseline: qart-sft-nvfp4-s42-20261204-a01, C0 init; no baseline retraining.
- Single change: add full-vocabulary forward KL(teacher || student), lambda=1,
  T=1, to existing completion-only SFT. Teacher is full final RL BF16 step50,
  frozen/eval/no gradients, scored on the identical historical prefixes.
- Exact original C0 init, 1,845 positive records/868,424 completion tokens,
  chronological 50 batches/updates, masks/EOS, no packing or shuffle; same
  seed42/LR1e-6/warmup5/Adam/micro1/gradient checkpointing/recipe/calib128.
- Both CE and KL use the same global completion-token denominator per batch.
  Teacher and student logits/softmax KL use FP32; BF16 shadow weights and
  ModelOpt NVFP4 QDQ/STE remain the training regime. No learned scales.
- Primary: mean HF/QDQ full-vocab teacher->student KL on the already frozen
  32 Dev prompts x8 positions (same fixture and code). Pilot promotion rule:
  KL below SFT baseline0.015634924 with native MATH500 at least326/500.
  This is an exploratory decision rule, not statistical confirmation.
- Guardrails: Dev256, MATH500, BF16-off/native NVFP4 paired outcomes, QDQ-off
  drift, finite gradients, frozen teacher/calibration, cost and phase timings.
  Exact native vLLM0.33 CC500 benchmark settings and natural EOS are reused.
- CPU tests verify full-vocab KL direction, masks/global denominator,
  teacher detachment, lambda0 CE gradients, and causal completion alignment.
- Same-allocation GPU smoke: two original records,128 completion tokens each,
  separate CE/KL gradient norms/cosine, teacher frozen, actual optimizer update;
  restore student weights/buffers/RNG and fresh optimizer before50 updates.
- Save checkpoints0/25/50, per-token student/teacher target logprobs and KL,
  separate step losses, exact input/source/runtime hashes and raw responses.
- Budget: one B200 invocation, no automatic retry, maxcontainers1, hard60min,
  internal55min, existing $9 all-in upper budget; expected20-30min.
  Fail stops the allocation; auto shutdown and container/billing receipts.
- Reuse old benchmark scores and diagnostics. No extra RL, recovery-init QAD,
  bit-width sweep, shuffled curriculum, native kernel changes or λ tuning.

The KL training objective is HF/QDQ; it is not claimed to be exact native
vLLM KL. Capture the same8 native prefix probes while each new model is loaded
to document this boundary. Only50-step checkpoints are primary outcomes.
