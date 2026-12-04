# Active authorized task — original checkpoint NVFP4 + vLLM CC500

2026-12-04. Read NVFP4_RUN_PLAN.md. Source RL and SFT remain complete/immutable.
User explicitly authorized quantizing the original checkpoint and measuring
with vLLM at concurrency 500. No QAT/replay training in this task.

- Branch qart-nvfp4-base; standalone modal_quant.py / quant_tools.py.
- Source qart-bf16-s42-20261204-a03/checkpoints/step_0000, not RL/SFT final.
- Modal pippa5, volume qart-bf16-20261204, one B200 after CPU gate.
- vLLM 0.33.0 stock image, ModelOpt 0.48.0, math-verify 0.9.0.
- Initial CPU environment probe session 50111; local_runs/quant_environment_probe.log.
- Local calibration/order/stats tests 3 PASS. Formal exact-code CPU gate pending.
- No GPU submitted yet. Once CPU gate passes, use one unique run ID, no duplicate
  submission. Watch logs through quant, BF16 eval and NVFP4 eval, then GPU exit.
- Both formats: same prompts/verifier, original IDs, greedy/natural EOS, ceiling
  3072, native context 4096, max_num_seqs=500, CC500 real HTTP burst, util=.96,
  chunked prefill, no prefix/speculation, BF16 KV. Record running/waiting.
- Calib 128 train-only distinct prompts, sample0/no reward filtering, observed
  prompt+trajectory prefix<=2048. No dev/test in calibration.
- Quant recipe NVFP4_DEFAULT_CFG; default max calibration, no tuning/search.
- Expected <20min, hard timeout45min, no automatic GPU retry, auto shutdown.
- Prior eval was custom HF decode with batch64 (not vLLM): final SFT MATH500
  551.13s; all3evals1121.06s. Do not label those as vLLM performance numbers.

Preserve raw evidence and checkpoint cloud; fetch small logs/reports locally.
Do not overwrite SFT_SESSION_REPORT.md or source SESSION_REPORT.md.
