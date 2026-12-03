# QART — chronological RL history

The first BF16 collector is complete. See [SESSION_REPORT.md](SESSION_REPORT.md)
for verified results and [LIVE_STATE.md](LIVE_STATE.md) before continuing.

- Qwen2.5-Math-1.5B Base, one personally rented L40S, G8, full-weight BF16.
- 50 RL updates; MATH-500324→347/500, dev199→215/256.
- 3,200 ordered trajectories with token IDs, rewards, original advantages,
  FP32 sampled and teacher-forced logp. Full history audit PASS.
- Model weights/checkpoints stay on Modal; small complete logs also local.
- GPU stopped. No replay/quantization experiment has been executed yet.

[RUNBOOK.md](RUNBOOK.md) explains settings, evidence schema and commands.
Default CLI action prepares CPU artifacts; GPU training requires explicit
`--action train --run-id UNIQUE_ID`. Do not rerun a completed collector casually.
