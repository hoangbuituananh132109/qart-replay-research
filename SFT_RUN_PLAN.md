# Approved execution: QART-RS BF16 chronological correct-only SFT

User authorized2026-12-04: SFT from original checkpoint in exact rollout order,
then eval against original BF16 RL; monitor throughout and stop GPU at completion.

- Source immutable runqart-bf16-s42-20261204-a03, checkpointstep_0000.
- Fresh Adam/FP32master, fullBF16; no hidden initial RL/SFT update.
- All reward1 records retained:1845records,377prompts,868424completiontokens,
  including208records from8/8groups and9correct cap-hit records. Never append EOS.
- Read(source_step,group_id,sample_id);50source boundaries;one optimizer update
  per original source batch. Each batch20–51positive records, one pass, no shuffle.
- Completion-only NLL, sum over retained mask divided by positive token count in
  that source batch. Teacher advantages/behaviorLP never weight the SFT objective.
- LR1e-6,warmup5,Adam betas.9/.999,eps1e-8,wd0,maxgradnorm1,microbatch1,
  gradient checkpointing, same tokenizer and evaluation ceiling3072/native4096.
- CPU gate: selection/order/cap/EOS/masking/causal loss tests; verify source files,
  source checkpoint0hashes and freeze a selected-record manifest before GPU.
- One L40S, pippa5, same pinned runtime. GPU smoke uses two observed prefixes,
  restores exact original weights/RNG and discards smoke optimizer before main.
- No training generation. Reuse existing initial/RL evals. Dev at25/50; MATH500
  only endpoint, same greedy/nativeEOS/3072 protocol. No hyperparameter tuning.
- Save fullcheckpoint25/50, pre-update learnerLP, consumedrecordIDs, perstepNLL,
  gradients/weights, phase times, peakVRAM, resources, packages, device and billing.
- Estimated30–45min based on prior measured phases;1h internal wall,4500s hard
  function timeout, budgetestimate3USD. No automatic retry or parallel GPU jobs.
- Audit all selected IDs/masks/tokens against frozen manifest. Verify no active
  container after final report. No FP4/PG replay/shuffle branch in this task.

Scientific source outputs/reports are immutable; new SFT execution uses newrunID.
Existing RL report remains SESSION_REPORT.md; SFT gets separate SFT_SESSION_REPORT.md.
