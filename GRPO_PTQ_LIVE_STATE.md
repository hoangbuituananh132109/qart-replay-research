# GRPO BF16 -> NVFP4 PTQ control — COMPLETE

2026-12-04. Full native vLLM comparison complete. No training/retraining.
Source: immutable qart-bf16-s42-20261204-a03/checkpoints/step_0050.

- GRPO BF16: Dev214/256 (83.59375%); MATH500347/500 (69.4%).
- GRPO BF16 -> NVFP4 PTQ: Dev197/256 (76.953125%); MATH500300/500 (60.0%).
- QAT-SFT: Dev201/256 (78.515625%); MATH500326/500 (65.2%).
- GRPO quant MATH500 paired32 wrong->right,79 right->wrong, net-47/-9.4pp.
- QAT vs GRPO-PTQ paired63 wrong->right,37 right->wrong, net+26/+5.2pp.
- Same frozen128 train-only calibration records/78591tokens, max NVFP4 recipe,
  unchanged quant/eval helpers, exact matching runtime versions, stockvLLM0.33,
  native CUTLASS on B200. GPU UUID differs between separate completed runs.
- CC500, maxseqs500, util.96, TP1, maxbatched16384, context4096, output3072,
  greedy, naturalEOS, chunkedprefill, no prefix/speculation, BF16KV.
- One seed/pilot. QAT training runtime differs from original BF16 RL/SFT;
  matched inference does not remove that training-runtime confound.
- Read COMPARISON_GRPO_PTQ_REPORT.md for all7 native rows and separate historical
  Transformers rows. Full raw-output/SHA/count/prompt-token matching audit PASS.
- One GPU app ap-8egoEP0bWbJzYYbZz2tQyK stopped; containerlist[] verified.
- Wall222.5415s (3.71min), account compute snapshotdelta ~$0.449 credit,
  may reconcile; not a per-job invoice. Small evidence14,859,518bytes fetched.
- Code commitdf8f3c0; source /provenance/grpo_ptq_a01_source.zip on private Volume.
- Raw logs and outputs: local_runs/qart-grpo-ptq-nvfp4-s42-20261204-a01/.
- Model weights remain private Modal Volume qart-bf16-20261204 at
  /quant_runs/qart-grpo-ptq-nvfp4-s42-20261204-a01/nvfp4_checkpoint.

STOP. No running GPU job, no automatic follow-up or retry.
