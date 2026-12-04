# Approved task: original-checkpoint NVFP4 PTQ, vLLM CC500

2026-12-04: user authorized quantizing the original checkpoint and measuring with
vLLM, concurrency 500. Do not quantize the RL/SFT final checkpoints in this task.

- Question: how much MATH-500 quality does standard NVFP4 PTQ lose from checkpoint
  zero, when both original BF16 and NVFP4 run in the same vLLM environment?
- Single variable: ModelOpt NVFP4_DEFAULT_CFG versus original BF16 weights.
- Baseline: immutable qart-bf16-s42-20261204-a03 checkpoint step_0000. No training.
- Primary: correct/500, report signed paired change. Exploratory one-seed baseline;
  no claim that a quality improvement is statistically significant.
- Guardrails: completion token counts, finish reasons, cap hits, TTFT, TPOT,
  throughput, engine running/waiting, GPU power/utilization/VRAM and cost.
- Both formats on one B200, one engine at a time, stock vLLM 0.33.0; original
  prompt token IDs, same verifier 0.9.0, greedy/natural EOS, output ceiling 3072,
  max_model_len 4096. No prefix caching/speculation, BF16 KV for both formats.
- Real HTTP streaming requests: CC500 client limit, max_num_seqs=500,
  max_num_batched_tokens=16384, gpu_memory_utilization=0.96, chunked prefill.
  No imposed requirement that 500 are simultaneously running: record observed
  running/waiting and queue behavior. Dev256 naturally has only 256 requests.
- Calibration: deterministic first 128 distinct training prompts in recorded RL
  order, sample 0 only, no reward filtering; prompt plus recorded completion,
  truncated to 2048 observed tokens solely for calibration. No benchmark data.
- Pin ModelOpt 0.48.0; export packed HF checkpoint and verify NVFP4 metadata,
  dtypes/scales and actual vLLM backend. Do not call Marlin W4A16 native W4A4.
- CPU preflight first, short math smoke, then dev256 and MATH500 for both formats.
  Reuse old results as historical reference, but matched vLLM BF16 controls are
  necessary because prior evaluation used the custom Transformers decoder.
- One B200, no automatic GPU retry, 45-minute hard timeout; expected under
  20 minutes, approximate all-in ceiling USD 9/hour and USD 6.75 guard.
  Save/checkpoint artifacts incrementally, stop on real loader/kernel failure,
  clean server process groups, exit and verify no running GPU container.
- Preserve original source and existing reports. No QAT/replay/new RL in this run.
