# Active missing control: GRPO BF16 -> NVFP4 PTQ

2026-12-04. User explicitly requested comparison against GRPO BF16 + PTQ.
No training/retraining: use immutable qart-bf16-s42-20261204-a03/checkpoints/step_0050.

- One personally rented B200, pippa5/snowleopard132109, same private Volume.
- Same vLLM0.33/ModelOpt0.48/Torch2.14/HF5.20 image as prior native controls.
- Exact same128train-only calibration records/78591tokens, NVFP4_DEFAULT_CFG/max,
  stock CUTLASS NVFP4, no scale search/extra data/hyperparameter tuning.
- Evaluate final GRPO as BF16 and packed NVFP4, each dev256 and MATH500,
  vLLMCC500/maxseqs500/maxbatched16384/util.96/TP1/context4096/output3072,
  greedy/naturalEOS, no prefix/speculation, BF16KV; same helpers unchanged.
- Reuse original/SFT/QAT results, do not rerun those models or GRPO training.
- CPU gate verifies step50 weights and datasets plus unchanged quant/eval code
  and exact package versions before GPU. One GPU attempt, no automatic retry,
  hard25min timeout/23min internal guard, expected5–7min, auto shutdown.
- Main files modal_grpo_ptq.py/grpo_ptq_runner.py; branch qart-grpo-ptq-control.
- Before starting GPU save gate/code archive/billing. After complete fetch small
  logs using fetch_quant.py, paired audit and seven-row native comparison report,
  preserve prior raw evidence and verify stopped app/containerlist[].
- Previous QAT result:326/50065.2%; originalPTQ29258.4%; BF16-SFT→PTQ30460.8%;
  BF16-SFT kept BF1634969.8%. GRPO old HF34769.4% is not native matched reference.

No GPU submitted yet. Do not duplicate submission; follow the one existing job
once started and stop after this comparison. No further QAT/RL experiments.
