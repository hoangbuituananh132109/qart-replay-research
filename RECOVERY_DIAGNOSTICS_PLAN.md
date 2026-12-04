# Same-history recovery control and fixed-prefix diagnostics

Authorized2026-12-04, Asia/Bangkok. One new personally rented B200 training run,
reuse original QART and BF16 checkpoints. Core is reuse of learning history,
not a compulsory SFT-versus-PG-versus-QAD contest. Hold SFT objective fixed now.

- New learner starts from full finalGRPO BF16 step50, fresh optimizer, same
  1845correct responses/868424tokens/50source batches/order/masks/settings as
  original QART from C0. Same pinned QAT runtime and NVFP4 recipe/calib128.
  Each init receives normal calibration from the same data: compare complete
  initialization/calibration strategies, not isolated weight init alone.
- Reuse exact qat_train.py and update_sft/MasterAdam. A wrapper only saves
  initial full ModelOpt state for diagnostics. No PG/KL training loss added.
- Lock32heldout Dev prompts by seed1729, no reward filtering,8positions per
  finalBF16 response. Same prefixes/targetIDs/positions for all candidates;
  never training/calibration, no MATH500 tuning. Fixed-prefix evidence is not
  free-running trajectory equivalence or a global policy KL.
- Full-vocabulary conditional KL both directions, top1 agreement, top5/20
  overlap, teacher-topk probability mass and token NLL in same HF/QDQ runtime.
  Anchor historical BF16 checkpoints25/50, compare saved QART25/50 on/off and
  new recovery0/25/50 on/off; include matched BF16-SFT25/50 if within bound.
- Separately compare recorded historical sampled logprobs to learner logprobs
  along existing SFT paths. This is not full KL and not a PG replay experiment.
- New recovery BF16-off and packedNVFP4 get full Dev256+MATH500 via unchanged
  stockvLLM0.33 CC500 controls. Existing QART/anchor accuracy is reused.
- Small native vLLM prefix probes bridge HF/QDQ diagnostics to deployment:
  same prefixes, next-token/top20 logprobs, sampled/greedy token IDs, raw outputs.
  Native top20 is not full-vocabulary KL. Old models need only probe, not full
  repeated benchmarks. Check exact API binding on CPU before GPU submission.
- Save complete raw metrics/provenance/checkpoint/SHA/resource/billing evidence.
  CPU math/objective/source gate first; no OOM-driven science variable changes.
  One GPU invocation, retries0, maxcontainers1,60min hard/55min internal cap;
  expected20–30min. Fail fast on scientific/runtime corruption, auto shutdown.

Primary comparison: native low-bit MATH500 with matched same-history recovery;
report observed winner, no forced method superiority. Dev/BF16-off quality,
paired regression and KL are guardrails/diagnostics. Single-seed exploratory
pilot; no statistical/global behavioral-preservation claim. No new datasets,
curriculum/shuffle, source RL run or additional QART training in this task.

Interpretation of this control: both branches reuse the
same historical data. This control tests original-init replay versus post-RL
recovery, not whether historical data beats final-teacher or raw-dataset targets.
That data-source question would require a later matched control if warranted.
Correct-only SFT fits selected historical actions, not the complete teacher
distribution; better task accuracy need not imply smaller full-vocabulary KL.
QAD/KL or a valid off-policy PG objective can later use the history strategy,
but historical sampled logprob ratios are not themselves such an objective.
