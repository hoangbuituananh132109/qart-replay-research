# SFT+KL evaluation resume — COMPLETE

2026-12-04, Asia/Bangkok. No GPU/container left running.
Source training qart-replay-kl-final-s42-20261204-a01 is reused unchanged;
eval identity qart-kl-eval-resume-s42-20261204-a01. New optimizer updates0.
App ap-qxHlxZ6titAJiSUJhucMeL STOPPED/tasks0; containerlist[];
last GPU snapshot4MiB. Worker eval wall295.64s. Account compute delta~$0.7888.

Native vLLM0.33 CC500, same controls/natural EOS:
- Old SFT NVFP4: Dev201/256, MATH326/500.
- SFT+KL NVFP4: Dev207/256, MATH331/500.
- Old SFT QDQ-off BF16:221/256,347/500.
- SFT+KL QDQ-off BF16:225/256,357/500.
- Source final RL BF16 reference:214/256,347/500.

Fixed heldout HF/QDQ KL vs final teacher:
oldSFT0.015634924 -> SFT+KL0.018369734 (+17.49%). This is not full native KL.
Joint exploratory promotion rule NOT met: accuracy guard passes but KL worsens.
MATH paired SFT->KL:51wrong->right,46right->wrong,97discordant,net+5;
McNemar exactp0.68486. No proven original-method superiority from one seed.
MATH BF16-off to NVFP4 gap21correct(old) vs26(new); do not claim improved
quantization robustness just from +5nativecorrect. Lambda1/T1 only, not optimized.

Independent source order/mask/50step/NLL/KL/teacher frozen audits PASS.
Saved checkpoint50 and both export hashes validated before GPU; calibration
digest bitwise matches oldSFT. Completed fidelity/clean BF16 export reused.
No previous full benchmark or training was repeated.

Report: D:/Downloads/qart/KL_REPLAY_SESSION_REPORT.md.
Analysis/raw native outputs: local_runs/qart-kl-eval-resume-s42-20261204-a01.
Source per-token LP/KL logs: local_runs/qart-replay-kl-final-s42-20261204-a01.
Cloud volume qart-bf16-20261204 retains all model weights and raw runs.
Exact eval mount archive provenance/kl_eval_exact_mounts_a01.zip, source0b1728a.

Stop here. No lambda sweeps, GRPO/moving teachers/low-bit expansions unless
requested. Do not rerun50trainingsteps or revive the old paused application.
