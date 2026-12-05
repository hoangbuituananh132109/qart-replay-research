# Authorized evaluation-only rerun

User approved all existing checkpoints, standard parser, Dev+MATH500 avg@4,
native4k context, no retraining, continuous monitoring and GPU shutdown.
User subsequently requested higher concurrency to save GPU time.

Run: qart-avg4-s42-20261205-a01. Workspace pippa5/snowleopard132109;
existing volume qart-bf16-20261204. Personally rented1xB200, one generation
container only, sequential checkpoints, no additional model copies/downloads.
All14 existing export paths are frozen in avg4_protocol_20261205.json.

Common protocol:
- Existing fixed Dev256 and MATH500; same raw token prompts/tokenizer.
-4samples/question; temperature1.0, top_p1.0, no top-k truncation.
- Per-question/per-sample SHA256-derived seeds frozen across every arm.
- Context4096; per-request output ceiling4096-prompt_length; natural EOS.
- Client CC2048; max_num_seqs2048; max_num_batched_tokens32768;
  gpu_memory_utilization.96, KVauto, TP1, BF16 runtime dtype,
  chunked prefill ON, prefix cache OFF, no speculative decoding.
- Pinned vLLM0.33.0/torch2.14/ModelOpt0.48 image, same original CUTLASS
  nativeNVFP4 path for every packed arm; no quantization/conversion in this run.
- Full-response Math-Verify0.9.0 prediction extraction with Latex+Expr defaults.
  Gold is the complete reference solution with Latex boxed priority0, preserving
  grouped multiple answers. No last-box-only shortcut and no no-box rejection.
  Fixed gold parsing is checked on both reporting datasets before GPU launch.
- Report avg@4, per-replicate scores, prompt-cluster bootstrap intervals;
  optional pass@4 is separate. Track lengths, cap hits, box/parse compliance,
  raw text/token IDs, seed/request budget, running/waiting, VRAM and billing.

CPU preflight caught a gold-extraction limitation in the old evaluator:
Dev math-train-7414 has two boxed possible values, but taking only the last
box loses one. The initial CPU gate stopped before any GPU; raw failure
local_runs/avg4_gate_20261205.log is preserved. Full-reference standard gold
parsing is used for this new evaluation only. The training reward/verifier
and all old scores stay unchanged. This is a new scoring/sampling protocol;
do not compare one arm's old greedy score with another arm's avg@4.

Resource policy: all models loaded once each in one GPU invocation;
generation returns and releases GPU before bulk CPU parsing/scoring.
GPU function max75minutes, internal70minute guard, maxcontainers1,
retries0. Approx all-in ceiling$9/hour => internal cap~$10.5; account snapshot
before task shows$16.22 credit consumption this month, leaving room under
the previously described$30 monthly credit. Snapshot is not a live balance.
No automatic rerun of completed variants. Preserve all raw evidence on errors.

Expected work:14x(1024Dev+2000MATH500)=42,336 responses. CPU checks/tests and
checkpoint fingerprints first; then GPU generation, shutdown proof, CPU
scoring, paired comparison report. Do not train, change weights, extend
context, tune sampling against heldout scores or modify training rewards.
