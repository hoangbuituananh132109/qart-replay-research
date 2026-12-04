# Audit KL loss, gradients, train/heldout and QDQ/native boundaries

User scope: inspect saved code/evidence and CPU only; no additional GPU.
Scientific training/evaluation files and all old raw evidence remain unchanged.

## Finding

No sign, direction, teacher-detachment, causal-target alignment, masking,
token-denominator, checkpointed-projection or optimizer-integration bug was found
in the checks below. This is not a claim that the CUDA QDQ surrogate exactly
matches native vLLM, or that the true deployed quantized objective must decrease.

The reported +17.49% is the **final heldout HF/QDQ KL relative to the old SFT
arm**, not an observed increase in final train-set KL and not a native-vLLM KL.
The earlier wording needs that qualification. The small heldout diagnostic does
not establish a statistically clear degradation.

## Exact objective and verified implementation

For historical completion contexts h, teacher p and QDQ student q:

    L = (sum_h mask(h) [-log q(y|h) + sum_v p(v|h) log(p(v|h)/q(v|h))]) / N
    N = all active completion tokens across all records in this optimizer step

Coefficient=1, temperature=1, full vocabulary, forward KL(teacher || student).
There is no averaging over vocabulary and no extra sequence-length denominator.
The state at prompt length P-1 predicts the first completion token; EOS is
included and padding/prompt tokens are not loss targets. All 868,424 saved
completion masks are true; different-mask behavior was independently CPU-tested.

At student logits z, the expected derivatives are:

    d KL(p||q) / dz = q-p
    d L / dz = mask/N * [(q-onehot(y)) + (q-p)]

Independent analytic and central finite-difference checks matched these
derivatives. Thus the code does not maximize KL or reverse its direction.
For coefficient=1, ignoring the teacher entropy constant, this is also twice
cross entropy against target (onehot(y)+p)/2. It remains a combined SFT and
distillation objective, not pure KL minimization.

Teacher is final RL BF16 step50, eval/frozen/no optimizer membership, and uses
exactly the student's historical contexts. Its full parameter hash before/after
training is identical. Student gradients flow through its own LM head and body;
teacher logits are detached. Both loss terms are FP32 after **BF16 LM-head
matrix multiplication**. This does not mean the LM-head GEMM was FP32.

All 18 audited source files match the hashes saved by the pre-submission gate.
No audited research source was edited during this investigation.

## New CPU verification

Pinned image/packages reused: torch2.14.0+cu130, transformers5.20.2,
ModelOpt0.48.0, vLLM0.33.0. Tiny random Qwen2 models only; no research checkpoint
or GPU mounted and no weights downloaded.

Four tests PASS:

1. Analytic logit gradients for coefficients0,0.3,1,4, masks and shared denominator.
2. Central finite difference of the implemented objective.
3. All-parameter gradients against independent full-logit PyTorch CE/KL;
   three unequal microbatches, masked tokens, projection chunks1/2/128 and
   nonreentrant transformer/head checkpointing. Teacher remains unchanged.
4. The actual `kl_train.train` wrapper/updater, with only model loading and
   GPU placement replaced by tiny CPU BF16 models, through MasterAdam and clip.
   All27 parameter tensors are inspected. Closed-form first Adam-step maximum
   error: 9.313225746e-10. No teacher gradients/parameter changes.

An initial test compared Adam updates from full versus chunked BF16 projection
shapes with an overly strict tolerance and failed on a4.65e-6 weight difference.
Raw failure is preserved. Investigation found BF16 raw-gradient rounding
(maximum absolute difference0.001953125); FP32 all-parameter reference checks
pass. The corrected test independently checks Adam against the **actual captured
gradients**, rather than requiring identical updates from differently rounded
gradients. It does not change or relax the scientific loss implementation.

Evidence:
- `tests/test_kl_gradient_audit.py`
- `local_runs/kl_loss_gradient_audit_cpu.json` and corresponding `.log`: initial test failure.
- `local_runs/kl_loss_gradient_audit_cpu_a02.json` and `.log`: all4 PASS.
- CPU apps ap-HUnHZUx4ax4ump6cojT1mp and ap-T8tJJOvaQ0hlh206CfpL8Q, both ended.

These tests do not run the vendor CUDA NVFP4 QDQ operation. Its STE/rounding and
the deployed native kernel are separate verification boundaries. The existing
GPU smoke showed a nonzero KL gradient, teacher frozen, and actual student
updates, but measured CE/KL branch norm/cosine on only one q_proj parameter.
It is not a whole-network contribution measurement.

## Train: what can actually be concluded

All50 steps were reconstructed from per-token learner-pre-update Parquets,
including both loss terms. Maximum discrepancy versus logged loss:1.742e-8.
Old/new record identities, order, masks, token counts and source batches match.
Their first-step student logprobs are exactly identical before any training.

| Saved measurement | Old SFT | SFT+KL |
|---|---:|---:|
| Completion tokens |868424|868424|
| Token-weighted pre-update NLL |0.2637058024|0.2637911865|
| Token-weighted full-vocabulary pre-update teacher KL |not recorded|0.0177949814|
| Final checkpoint on a fixed train probe |not measured|not measured|

Teacher target-token NLL on those same saved H+ contexts is0.2456869961.
The sampled action log-ratios teacher-minus-student are0.0180188063 versus
0.0181041903. They are **not full-vocabulary KL**: historical successful tokens
were selected by reward from intermediate policies, not sampled from the final
teacher distribution. They cannot fill the missing old train-KL cell.

New per-step KL: step1=0.01675482, step25=0.01582700,
step50=0.01717491. These are different chronological batches and pre-update
policies, not a fixed-probe learning curve. Ten-step token-weighted windows:
0.019925,0.017953,0.018312,0.016410,0.016471. Neither a monotonically rising
train KL nor a controlled final-train improvement over SFT is demonstrated.

53,992 tokens have tiny negative FP32 roundoff KL; minimum -3.562e-7.
Their entire contribution to the mean is only -8.04e-10, so numerical negative
roundoff cannot explain the observed heldout difference0.002735.

## Heldout: same 32 prompts, 256 conditional positions

Exact fixture hash:
`2c432736340474bdbf467693d041e8e51a09b1d8999c5a3356974b1490065447`.
32 Dev prompts,8 fixed positions per teacher-generated response, no success
filter. Zero prompt-ID overlap with all400 RL training prompt visits. Old/new
target tokens, positions, teacher reference NLL and fixture hashes match.
This is conditional KL on selected teacher prefixes, not a full rollout-policy KL.

| Checkpoint/regime | KL(final BF16 teacher || student), nats/token |
|---|---:|
| New C0, QDQ on |0.02579554|
| New SFT+KL step25, QDQ on |0.01778325|
| New SFT+KL step50, QDQ on |0.01836973|
| Old SFT step50, QDQ on |0.01563492|
| Old SFT step50, QDQ off |0.00061569|
| New SFT+KL step50, QDQ off |0.00103137|

The new arm improved28.79% from its own C0 but ended17.49% above old SFT on
this fixture; it also regressed slightly from its own step25. Do not confuse
these three comparisons.

Paired decomposition:16/32 prompt means improved and16 worsened;115 positions
improved,113 worsened and28 tied. The mean difference is +0.00273481.
Exploratory50,000-resample **prompt-cluster** percentile bootstrap, seed42:
95% interval [-0.00287749,+0.00875956], containing zero. No token-independence
assumption was used. This does not prove equivalence or a global fidelity loss.
The three largest positive prompt shifts together exceed the net aggregate
increase because other prompts improved. Thus reporting only the relative17.5%
without the small fixture and paired dispersion overstates the evidence.

## QDQ versus vLLM: real discrepancy, different measurement

Eight exact native prompt-token prefixes matched stored HF inputs; both paths
had the same argmax at all8 positions. Five prefixes are nearly deterministic,
so8/8 top1 alone hides probability differences.

Metric below = HF-probability-weighted absolute **logprob difference on shared
top20 tokens**, normalized by their retained HF mass, averaged over8 prefixes.
It is not KL, not a full-vocabulary comparison, and not evidence of an exact
deployment match.

| Variant | HF-to-native weighted logprob error |
|---|---:|
| Final teacher BF16 |0.00194252|
| New replay learned BF16, QDQ off |0.00301303|
| Old SFT NVFP4 |0.13371216|
| New SFT+KL NVFP4 |0.14650602|

Example: prompt math-train-2752, prediction position186, same top1 token:
new QDQ assigns probability0.93153, native vLLM0.66990. At that prefix the
BF16 teacher gives HF0.82974 versus native0.83031. This is not only tiny tail
noise. Other prompts move in different directions.

HF diagnostics execute whole stored sequences without cache; native probes use
prefix prefill and native packed-weight kernels/cache. Potential contributors
include QDQ/export scale/layout, accumulation/rounding, activation quantization,
or execution shape. Existing evidence cannot isolate them. Frozen calibration
hashes match old/new training; that alone does not establish native equivalence.
No kernel/export defect is diagnosed here.

Crucially the old/new **heldout KL comparison used HF/QDQ on both sides**.
Native mismatch cannot by itself explain why that HF metric increased; it
limits whether optimizing that metric transfers to deployment.

## Why adding a correct KL term need not reduce this measured KL

- Training minimizes CE+KL, not KL alone. Historical correct trajectories can
  differ from the final teacher's distribution. Equal scalar coefficients do
  not imply equal whole-network gradients; only a limited smoke probe exists.
- Only50 chronological updates were performed. Changing-batch pre-update
  losses and heldout teacher-prefix diagnostics are different expectations.
- Adam momentum, clipping, BF16 shadow rounding and the vendor QDQ STE do not
  guarantee monotone improvement of either loss component or native behavior.
- Even for ideal SGD, first-order KL change depends on
  `-eta*(||g_KL||^2 + dot(g_KL,g_CE))`. Competing gradients can increase KL;
  this formula explains a possibility, not an observed whole-model conflict.
- The diagnostic is only32 prompts and the paired uncertainty is substantial.

The evidence supports a real **measurement/runtime alignment limitation** and
an inconclusive small heldout difference. It does not support blaming a wrong
KL sign, claiming full train KL increased, asserting an export bug, or choosing
a new coefficient without further measurement.

## Deferred verification, not launched

If later GPU work is explicitly requested, reuse the saved checkpoints in one
load session: evaluate a fixed train probe and the frozen heldout probe for
both arms; capture whole-network CE/KL norm, cosine and actual-update direction;
then compare QDQ full-sequence, QDQ exact-prefix/cache and native exact-prefix
probabilities under matched inputs. This separates generalization, optimization
and runtime mismatch before changing coefficient or training again.

Raw reconstructed evidence: `local_runs/kl_saved_evidence_audit.json` and
`audit_kl_saved_evidence.py`. All original experimental results remain valid
within their stated measurement scope. No new GPU, no retraining and no new
checkpoint evaluation occurred. Final pippa5 container inventory is empty:
`local_runs/kl_audit_containers_after.json`.
