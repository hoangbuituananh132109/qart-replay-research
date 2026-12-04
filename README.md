# QART — chronological RL history

BF16 RL collection, chronological BF16 SFT, and original-checkpoint NVFP4 PTQ
are complete. Latest matched vLLM CC500 results: BF16 MATH-500 63.4%, NVFP4 58.4%,
native CUTLASS NVFP4 on one B200. GPU stopped.
See [NVFP4_SESSION_REPORT.md](NVFP4_SESSION_REPORT.md),
[SFT_SESSION_REPORT.md](SFT_SESSION_REPORT.md),
[SESSION_REPORT.md](SESSION_REPORT.md) for source RL, and
[SFT_LIVE_STATE.md](SFT_LIVE_STATE.md) before continuing.

- Qwen2.5-Math-1.5B Base, one personally rented L40S, G8, full-weight BF16.
- 50 RL updates; MATH-500324→347/500, dev199→215/256.
- 3,200 ordered trajectories with token IDs, rewards, original advantages,
  FP32 sampled and teacher-forced logp. Full history audit PASS.
- Model weights/checkpoints stay on Modal; small complete logs also local.
- Chronological SFT from checkpoint 0: 1,845 correct trajectories, 50 updates,
  MATH-500 335/500 (67.0%), dev 216/256. Full record/order/NLL audit PASS.
- Original-checkpoint NVFP4 PTQ and both matched vLLM baselines measured; no QAT
  or policy-gradient replay. Source RL/SFT were evaluated with Transformers;
  use the new matched vLLM BF16 reference for the -5pp quant delta.

[RUNBOOK.md](RUNBOOK.md) explains settings, evidence schema and commands.
Default CLI action prepares CPU artifacts; GPU training requires explicit
`--action train --run-id UNIQUE_ID`. Do not rerun a completed collector casually.
