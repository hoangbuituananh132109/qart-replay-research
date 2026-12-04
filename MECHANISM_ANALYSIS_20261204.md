# QART — interpretation of the first NVFP4 chronological-SFT pilot

Date: 2026-12-04, Asia/Bangkok. Analysis only: existing local raw outputs and
primary sources; no new GPU job, checkpoint load, or generation.

## CONFIRMED

Completed native vLLM0.33/B200 evaluations under the declared greedy MATH500
protocol give these exact counts. These are measured one-seed outcomes, not a
claim about expected performance over training seeds or other models.

| Branch | BF16 deployment | NVFP4 deployment | Difference |
|---|---:|---:|---:|
| Original C0 | 317/500 | 292/500 | -25 / -5.0pp |
| GRPO BF16 | 347/500 | 300/500 | -47 / -9.4pp |
| Chronological BF16-SFT | 349/500 | 304/500 | -45 / -9.0pp |
| Chronological NVFP4-forward SFT | Not measured | 326/500 | +22 vs SFT-PTQ |

QAT Dev201/256 equals SFT-PTQ201/256; the advantage is not present on every
measured split. QAT vs GRPO-PTQ is +26 MATH500 questions and +4 Dev questions.
All generation errors are absent; raw output/token-ID/SHA audits passed.

## EXPLORATORY

CPU paired audit of previously saved MATH500 outputs:

| Comparison | Wrong->right | Right->wrong | Net | Both non-cap: N / net |
|---|---:|---:|---:|---:|
| C0 -> C0-PTQ | 41 | 66 | -25 | 470 / -20 |
| GRPO -> GRPO-PTQ | 32 | 79 | -47 | 473 / -40 |
| BF16-SFT -> SFT-PTQ | 30 | 75 | -45 | 485 / -43 |
| SFT-PTQ -> NVFP4-forward SFT | 63 | 41 | +22 | 478 / +19 |
| GRPO-PTQ -> NVFP4-forward SFT | 63 | 37 | +26 | 465 / +24 |

Cap = finish_reason length OR completion_tokens>=3072. Subsetting by generated
finish reason is a post-treatment descriptive check, not an unbiased estimator.
It shows the score gap is not confined to truncated generations.

SFT-PTQ has39 unparsed final answers, QAT27. Of63 gained questions,44 already
had a parsed but incorrect answer in SFT-PTQ. Of41 lost questions,34 still have
a parsed but incorrect answer in QAT. Thus the gains include answer-content
changes, alongside changes in whether a final answer is produced/formatted.
Parsing alone does not classify the underlying reasoning failure.

A transparent example is math500-28: rotate7+2i counterclockwise90degrees.
SFT-PTQ states multiply by i but generates a fictitious Python output2-7i;
QAT explicitly expands7i+2i^2 and answers-2+7i. No Python tool was executed.
This is an illustrative selected outcome, not proof of a universal mechanism.
Counterexamples are saved alongside regained examples in the CPU audit.

Likely mechanism: max-calibrated W4A4 rounds both weights and activations; PTQ
has no task-loss optimization. Small changes in intermediate values may alter
token decisions and subsequent autoregressive prefixes. QDQ+STE training
instead optimizes completion NLL through the simulated deployment forward,
allowing parameters to compensate for quantization on the observed prefixes.
This does not establish that matrix MSE, outliers, token margins, or long-form
exposure bias actually improved; those quantities have not been measured.

Training is from C0, one pass over1845 verifier-correct RL trajectories in
50source-step batches/868424completiontokens. Both BF16-SFT and QAT use the
same order/masks/LR/budget. QAT uses ModelOpt0.48 NVFP4_DEFAULT_CFG/max,
weight+activation QDQ and vendor STE, BF16 GEMM and FP32 master/Adam.
The196packed matrices serve with native CutlassNvFp4LinearKernel on B200.
Calibration is128fixed train records/78591tokens, frozen global calibration
state; vendor dynamic block scaling remains active. No learned scales.

Separate hypotheses: (1) useful verified trajectories, (2) quantized forward,
(3) the chronological history order. The current results do not isolate(3),
and chronological order is not automatically a proven easy-to-hard curriculum.

## FAILED / INCOMPLETE

No completed evaluation failed operationally. Missing: same-training-runtime
BF16 control; shuffled replay; multiple seeds; QAT checkpoint evaluated with
QDQ disabled; layerwise quantization error; fixed-prefix logit/probability
comparison; larger models or sub4-bit formats. The current pilot is not a
recovery run initialized from the final RL model and does not prove behavior
preservation. Raw paired flips explicitly show behavioral redistribution.

## HIGHEST VERIFIED RUNG

R6 for the bounded one-seed50-update pilot protocol: all requested training
steps and full Dev256/MATH500 evaluations completed, with artifact audits.
This memo is its R7 review. This does not imply a completed multi-seed/full-scale
study or that every exploratory mechanism hypothesis has been verified.
Evidence: COMPARISON_GRPO_PTQ_REPORT.md, QAT_SESSION_REPORT.md, and
local_runs/qart_mechanism_cpu_audit.json. No new training is implied by R7.

## EVIDENCE GAPS

Training runtime differs: old BF16 RL/SFT usesTorch2.6/HF4.51/L40S, QAT uses
Torch2.14/HF5.20/B200. Matched vLLM inference does not remove that confound.
No layer/logit evidence yet identifies clipping, outliers, or particular layers
as the dominant cause. The current PTQ baseline is a default max recipe,
not the best attainable PTQ. QAT is established; novelty must concern the RL
history reuse/curriculum, objective, or cost-quality tradeoff demonstrated
against appropriate QAT/QAD controls. Scaling to2bit/large models is open.

## RECOMMENDED NEXT

One new control, if later authorized: BF16 chronological SFT from exactC0,
on the exact QAT training runtime/B200 and identical data/order/hyperparameters;
then the identical PTQ and native vLLM evaluation. This closes the largest
current confound before attributing gains to quantized-forward training.
Target: a matched R6 pilot control and updated R7 review. No GPU launched now.

Primary sources consulted:
- NVIDIA ModelOpt QAT/QAD guide:
  https://github.com/NVIDIA/Model-Optimizer/blob/main/docs/source/guides/quantization_aware_training_and_distillation.rst
- NVIDIA NVFP4 representation (E2M1,16-element E4M3 scales, FP32 global scale):
  https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html
- NVIDIA QAD recovery, an existing related approach, not evidence about our run:
  https://arxiv.org/abs/2601.20088
- Reasoning-QAT systematic study:
  https://arxiv.org/abs/2601.14888
- Related quantization-amplified exposure-bias/on-policy low-bit work, whose
  authors report a mechanism relevant to investigate, not confirmed here:
  https://arxiv.org/abs/2609.26708

Verified through the completed bounded pilot and review. Generalization,
causal curriculum benefit, and large-model/sub4-bit success remain unverified.
