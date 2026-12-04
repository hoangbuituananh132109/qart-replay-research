# KL replay preparation — no GPU submitted

2026-12-04, Asia/Bangkok. Branch qart-replay-final-teacher-kl.

Original request: add frozen final-RL BF16 teacher KL to original-init NVFP4
historical SFT, same1,845records/order/868,424tokens/50updates; smoke then eval.

Latest steering: user asks why not GRPO+KL on historical rollouts with
intermediate teachers guiding toward final BF16. An async question is pending:
1. Switch to offline clipped GRPO replay + teacher25->50 using allG8 records;
2. Keep SFT+final-teacher KL as first matched control.

No GPU has been submitted for either. No teacher/model training occurred.
Three exact-runtime CPU objective tests PASS (after expected not-implemented
red run); model/data stay on Modal pippa5, volumeqart-bf16-20261204.
Local Python lacks torch; tests ran in pinned vLLM0.33/ModelOpt0.48 image,
same as previous QAT runs, under /usr/bin/python3.

Shared replay_kl.py implements full-vocabulary KL(teacher||student), T1,
teacher detached, completion-only causal alignment, chunked LM projection,
same global token denominator. tests/test_replay_kl.py verifies formula,
direction, teacher detachment, lambda0 CE gradients, masks and causal/chunk
gradient alignment. Training wrapper/runner have NOT been implemented.

Independent full-history audit:3,200records,1,878,344completiontokens,
400groups G8;351mixed,23zero,26allcorrect;1,845correct;72cap hits.
All behavior SHA/order/group/advantage checks PASS; details
local_runs/kl_full_history_preflight.json. Available cloud checkpoints0/10/25/50.

Scientific distinctions to preserve:
- Correct-only1,845SFT records cannot retain native group GRPO signal alone.
- Full historical replay is off-policy, not fresh on-policy GRPO. Preserve
  original group advantages and report importance ratios/clipping/coverage;
  per-token clipping is not exact state-distribution correction.
- Moving-teacher checkpoints are coarse milestone anchors, not exact
  teacher distribution for every historical source step.
- GRPO+scheduledKL changes objective, record set and teacher schedule compared
  with SFT: label a new exploratory regime, not a one-variable ablation.
- Before a GPU submit, settle chosen arm/card, implement and fresh CPU-gate
  exact binding; one B200, retries0/maxcontainers1, smoke restore/fresh optimizer,
  source/eval/order/masks held fixed as applicable, native vLLM CC500, autooff.
- No new RL generation, kernel rewrite, lambda sweep, or extra research arms
  inferred from this preparation. Prior completed reports remain intact.
