# Active authorized QAT task — read first after compact

2026-12-04. User authorized original-checkpoint chronological SFT with NVFP4
forward, then vLLM CC500 against PTQ and BF16-SFT, continuous monitoring and
automatic GPU shutdown. Read QAT_RUN_PLAN.md. No additional RL/PG replay.

- Branch qart-sft-nvfp4-forward. Repo D:/Downloads/qart, not old Qwen3 v1 project.
- Source qart-bf16-s42-20261204-a03 checkpoint0. Original positive selection
 1845records/868424tokens/377prompts/50source batches; retain9caps and208easy.
- QAT uses ModelOpt0.48 NVFP4_DEFAULT_CFG, vendor QDQ+STE, BF16 weights and FP32
 master/Adam. Same data/order/loss/LR1e-6/warmup5/clip1/microbatch1, no shuffle.
- Calibration is the existing128train-only record/78591token PTQ manifest,
 no reward filtering; freeze observers after init, preserve exclusions. Dynamic
 per-block scales remain vendor NVFP4. No post-training recalibration.
- Actual training code qat_train.py reuses unchanged qart.sft_trainer.update_sft
 and qart.policy.MasterAdam. qat_support.py handles exact smoke restoration and
 calibration freeze. qat_runner.py gate/orchestration; modal_qat.py binds one B200.
- Smoke checks actual QDQ perturbation and projection gradients, optimizer
 changes, then restores weights/buffers/RNG and creates empty fresh optimizer.
- Checkpoint25/50: ModelOpt model state plus full master/optimizer/RNG. Final
 deployment checkpoint packedNVFP4, served through stock vLLM/CUTLASS, CC500.
- Existing BF16-SFT checkpoint50 is evaluated in vLLM as BF16 and after the same
 PTQ. No baseline retraining. Reuse original PTQ292/500 and BF16-vLLM317/500.
- Old BF16-SFT training runtime torch2.6/HF4.51/L40S; this new proven quant/serve
 runtime torch2.14+cu130/HF5.20.2/vLLM0.33/B200 differs. Disclose confound; do not
 claim matched eval alone makes training runtimes identical.
- pippa5/snowleopard132109, Volume qart-bf16-20261204. One B200, no auto retry,
 max_containers1/scaledown2s,1h hard timeout/55min internal guard/USD9hour ceiling.
- CPU red probe session53945 completed:2NotImplemented failures as expected.
 Actual vendor save/restore APIs confirmed; log local_runs/qat_cpu_red_probe.log.
- Formal CPU gate session92304 running, log local_runs/qat_cpu_gate.log.
 NO GPU SUBMITTED YET. Wait for gate PASS on exact code/binding, archive code,
 capture billing, then submit ONE unique GPU run ID. Do not spawn duplicate jobs.
- After GPU start, watch train logs/status every20–30s, fix only real blockers,
 follow through50updates/export/three matched eval variants and then GPU exit.
- watch_quant.py and fetch_quant.py now accept --prefix qat_runs; weights and
 full recovery checkpoints must remain cloud. Fetch small JSON/LP/eval/logs only.
- Reuse audit_sft_history.py on all1845 records, SHA/order/masks/NLL must PASS.
- Prior RL/SFT/PTQ raw evidence and human reports are immutable, separate QAT report.
