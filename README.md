# QART — chronological RL history

BF16 RL collection and correct-only chronological BF16 SFT are complete.
See [SFT_SESSION_REPORT.md](SFT_SESSION_REPORT.md) for the latest comparison,
[SESSION_REPORT.md](SESSION_REPORT.md) for source RL, and
[SFT_LIVE_STATE.md](SFT_LIVE_STATE.md) before continuing.

- Qwen2.5-Math-1.5B Base, one personally rented L40S, G8, full-weight BF16.
- 50 RL updates; MATH-500324→347/500, dev199→215/256.
- 3,200 ordered trajectories with token IDs, rewards, original advantages,
  FP32 sampled and teacher-forced logp. Full history audit PASS.
- Model weights/checkpoints stay on Modal; small complete logs also local.
- Chronological SFT from checkpoint 0: 1,845 correct trajectories, 50 updates,
  MATH-500 335/500 (67.0%), dev 216/256. Full record/order/NLL audit PASS.
- GPU stopped. No policy-gradient replay or quantization experiment executed.

[RUNBOOK.md](RUNBOOK.md) explains settings, evidence schema and commands.
Default CLI action prepares CPU artifacts; GPU training requires explicit
`--action train --run-id UNIQUE_ID`. Do not rerun a completed collector casually.
