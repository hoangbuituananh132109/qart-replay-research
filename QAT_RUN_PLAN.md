# NVFP4-forward chronological SFT — authorized 2026-12-04

Question: can correct chronological RL trajectories recover packed NVFP4 quality
when SFT starts from checkpoint0 with NVFP4 QDQ in forward, and STE backward?
Primary endpoint: fixed step50 MATH-500 correct/500 under native vLLM CC500.
Positive direction: better than original-checkpoint PTQ292/500; stronger evidence
would also beat BF16-SFT followed by the same PTQ. One seed, exploratory pilot;
do not tune on MATH-500 or infer curriculum causality without shuffled controls.

- Source original qart-bf16-s42-20261204-a03/checkpoints/step_0000.
- Exactly1,845 positive trajectories /868,424tokens /377prompts in frozen source
  order. Keep all9correct cap records and208records from all-correct groups.
- Preserve50source boundaries, one optimizer update/batch, no shuffle/packing,
  same completion-only globally token-normalized NLL. LR1e-6,5warmup,Adam(.9,.999),
  eps1e-8,wd0,clip1,microbatch1,gradient checkpointing, BF16 weights/FP32 master.
- Single variant: ModelOpt0.48.0 NVFP4_DEFAULT_CFG QDQ W4A4 in forward. STE is
  vendor autograd; no packed-weight gradient/native FP4 training claim. No LoRA,
  learned scales, new rewards, fresh training rollout or teacher logp weighting.
- Initialize quantizers with the exact128record/78591token train-only calibration
  manifest from the PTQ run; max calibration. Freeze calibration thereafter;
  dynamic per-block scales remain the vendor algorithm. No post-train recalib.
- GPU smoke first: finite nonzero gradients on quantized projections, actual
  QDQ forward perturbation, optimizer changes, complete smoke restoration of
  weights/buffers/RNG and fresh optimizer before scientific chronology.
- Save full ModelOpt state + optimizer/master/RNG at25/50, consumed IDs/tokenLP,
  loss/grad/update/phase/resource metrics, finite checks and quantizer inventory.
- Export final packed NVFP4. Evaluate dev256 and MATH500 through stock vLLM0.33
  on B200/TP1, CC500/max_seqs500, ceiling3072/native4096/util.96/batched16384,
  chunked prefill/no prefix/speculation/BF16KV, greedy/naturalEOS.
- Reuse original PTQ and BF16-vLLM results already saved. Evaluate the existing
  BF16-SFT final checkpoint with vLLM and its PTQ version; no retraining baseline.
- Same proven quant/serve runtime torch2.14+cu130/transformers5.20.2. Prior BF16
  SFT training used torch2.6/transformers4.51.3/L40S: preserve algorithm/settings,
  disclose this runtime difference; matched evaluation alone does not remove it.
- One personally rented B200/pippa5. Expected15–25min;1h hard timeout, estimated
  all-in ceilingUSD9/hour, no automatic retry/duplicate GPU. Monitor continually;
  stop on nonfinite/kernel/gradient failures, retain checkpoint/logs, clean all
  server processes, exit GPU and verify containerlist[] before final report.

Do not overwrite prior runs. No extra RL, replay-PG, epochs or model families.
