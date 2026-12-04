**USER RESUMED EVAL ONLY. Read KL_EVAL_RESUME_LIVE_STATE.md. Existing training stays immutable; new eval identity qart-kl-eval-resume-s42-20261204-a01.**

# Replay NVFP4 + final-teacher KL — USER PAUSED

2026-12-04, Asia/Bangkok. User explicitly requested temporary stop.
DO NOT launch/resume GPU work until the user asks to continue.

Run qart-replay-kl-final-s42-20261204-a01, pippa5/snowleopard132109.
App ap-G3YHtglroXSZGa4iu2hJje STOPPED, tasks0, container list[].
Stopped at 18:34:37 Asia/Bangkok. Local watch process also stopped.
Receipts: local_runs/kl_apps_paused.json, kl_containers_paused_final.json,
kl_billing_paused.json, kl_pause_receipt.json, kl_gpu_a01.log.

Training finished50/50,1,845correct records/868,424completion tokens.
Teacher parameters unchanged (before/after digest check passed), no teacher
 gradients. Source/order/mask/KL audits ran before diagnostics.
Checkpoints0/25/50 were written; see saved COMPLETE receipts in pause record.
Native NVFP4 export completed before training exit. Model weights stay in
Modal volume qart-bf16-20261204/qat_runs/<run_id>.

Heldout diagnostics reached at least steps0/25; stopping may interrupt final
clean BF16 export/diagnostics. Full native vLLM Dev256+MATH500 eval is unfinished.
Do NOT mark this run COMPLETE or as a model failure; this is user interruption.
No final comparison report or quality claim is available for this new arm yet.

Scientific plan remains original-init SFT+1*full-vocab KL(finalBF16||student),
T1, exact old positive history/order/50updates. Latest user clarified GRPO and
moving-teacher ideas were suggestions, not instructions to change this run.
Training source commitd74fa4d; exact19-file mount archive in Modal provenance/
kl_exact_mounts_a01.zip. KL_REPLAY_PLAN.md documents the fixed pilot.

On an explicit resume: inspect pause evidence and existing checkpoints/exports;
resume only missing diagnostics/eval under a NEW execution identity. Do not
rerun50trainingsteps, overwrite raw evidence, or reuse mkdir-protected partial
output directories. Fresh CPU gate on exact resume binding, bounded oneGPU,
no automatic retry, cleanup/stop proof. Do not silently add GRPO or move teacher.

