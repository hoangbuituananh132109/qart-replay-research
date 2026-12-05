# Reusing Reinforcement Learning Trajectories for Quantization Adaptation

Working paper text · 2026-12-05 · QART is a working method name.

Sections 1–3 are the proposed motivation and method. Section 4 places chronology and teacher distillation outside the core method. Section 5 states the current empirical scope. This revision introduces no experiment, training change, or GPU execution.

## 1. Motivation

A BF16 reinforcement learning run produces two reusable assets: a final policy and a record of the experience collected while improving that policy. The record contains prompts, sampled responses, outcome rewards, and the provenance of the policy that generated each response. When the same model must be deployed at lower precision, this experience provides a possible source of supervision for quantization adaptation. The resulting question is practical: **can experience already collected during BF16 RL be reused to learn a higher-quality low-bit deployment?**

Post-training quantization provides a direct deployment path from the BF16 checkpoint, while quantization-aware training and distillation provide established mechanisms for adapting model parameters to low-precision computation. In particular, quantization-aware distillation can use a full-precision teacher to guide a quantized student through a KL objective. These methods can use existing data; fresh generation is not an inherent requirement of QAT or QAD. Our focus is the adaptation value of a particular data asset: the trajectories already produced by the model's own BF16 RL process. [NVIDIA QAD](https://arxiv.org/abs/2601.20088v3)

Historical trajectories contain concrete examples of task behavior attained during training, including responses accepted before the final policy was reached. Reusing RL logs has also been studied for policy consolidation. We investigate their use across a change in numerical precision: accepted responses become task supervision for a learner whose forward pass includes the target quantization. The same sequence can then be learned in the presence of the weight and activation perturbations that the quantized forward introduces. This motivates adapting task behavior under the quantization constraints, rather than assuming that proximity to the original weights alone determines deployment quality. [Replay, Don't Resample](https://arxiv.org/abs/2611.24059v2)

We study this approach through QART, a replay-based formulation of quantization-aware adaptation. Its core uses completion-only supervised learning on verifier-accepted historical trajectories, with quantize–dequantize operations in the forward pass and a straight-through estimator in the backward pass. The hard-target adaptation stage requires neither newly sampled training responses nor new teacher-distribution queries. It still incurs calibration, learner training, and export costs. When BF16 RL is already part of the model-development pipeline, the collected experience is an existing asset; when RL is run specifically to create this experience, its full cost must be included.

The central hypothesis is that historical RL experience can provide useful supervision for learning a model that performs well after low-bit export. We evaluate this hypothesis using the exported model's task performance under native serving. Curriculum scheduling and final-teacher distillation are optional ways to use or augment the replay data. The core formulation does not depend on establishing a benefit from chronological ordering, matching the original RL parameter path, or preserving every behavior of the final BF16 policy.

## 2. Problem formulation

Let \(\theta_0\) denote the checkpoint before BF16 RL, and let \(\theta_T\) denote the final BF16 checkpoint. The RL process generates a history

\[
\mathcal H=\{(x_i,y_i,r_i,k_i,g_i,s_i,m_i,\ell_i^{\mathrm{beh}})\}_{i=1}^{M},
\]

where \(x_i\) is a prompt, \(y_i\) its observed completion, \(r_i\) the logged outcome reward, \(k_i\) the source batch, \(g_i,s_i\) the group and sample identifiers, \(m_i\) the completion-loss mask, and \(\ell_i^{\mathrm{beh}}\) the stored behavior log probabilities. We retain

\[
\mathcal H^+=\{i:r_i=1\}.
\]

We call these trajectories *verifier-accepted*: an accepted final answer does not certify every reasoning step, and the logged verifier may differ from the desired correctness criterion. The core objective uses the completion tokens and masks; behavior log probabilities remain provenance and audit information.

The adaptation procedure takes an initialization, \(\mathcal H^+\), train-only calibration data, a target quantization configuration, and a fixed training budget. It returns learned shadow parameters \(\phi\), their quantization state \(c\), and an exported low-bit checkpoint. The state \(c\) includes the numerical scales, exclusions, layouts, and scaling rules required by the quantization graph. The empirical goal is useful task performance of that checkpoint when executed by the deployment runtime.

We use the same architecture for the BF16 source and replay learner. Compression in the pilot comes from precision rather than a smaller parameter count. Our primary instantiation initializes \(\phi\) from \(\theta_0\). Replay from \(\theta_T\) is a valid recovery variant of the same data-reuse formulation; superiority of one initialization is an empirical question.

## 3. Core method: quantization-aware trajectory replay

### 3.1. Construct the replay supervision

We freeze the logged history, select records with reward one, and preserve their prompt/completion token IDs, masks, source identifiers, and observed termination behavior. Natural EOS tokens are retained when observed. Length-capped records are treated as censored observations and receive no synthetic EOS. Prompt tokens are context, not prediction targets in the supervised loss.

Replay batches inherit the source-batch membership. In the pilot they are processed once in source/group/sample order, giving a reproducible reference schedule. Scheduling is a separate design choice: the use of historical RL supervision remains well defined under other fixed schedules. Empty accepted batches are skipped.

### 3.2. Learn through the target quantization graph

Let \(Q^D_{\phi,c}\) denote the policy implemented with QDQ in its forward pass. For a nonempty replay batch \(\mathcal H_k^+\), define the number of supervised completion tokens

\[
N_k=\sum_{i\in\mathcal H_k^+}\sum_{t=1}^{|y_i|}m_{it}.
\]

The core loss is

\[
\boxed{\mathcal L_k^{\mathrm{replay}}(\phi;c)
=-\frac{1}{N_k}\sum_{i\in\mathcal H_k^+}\sum_t
m_{it}\log Q^D_{\phi,c}(y_{it}\mid x_i,y_{i,<t}).}
\tag{1}
\]

All microbatches in an optimizer update share the denominator \(N_k\). The implementation accumulates these gradients before one update. This differs from averaging response-normalized losses, and from a global token average across batches with different \(N_k\). Source batching and normalization are held fixed in the matched BF16 replay control.

The learner maintains high-precision shadow parameters and applies vendor STE during backpropagation through simulated quantization. Global calibration buffers are frozen after initialization; format-specific dynamic block scaling remains active. The optimizer updates the shadow parameters, not packed four-bit values. This uses standard QAT machinery. The method specification concerns how previously collected RL experience supplies the adaptation supervision. [ModelOpt QAT/QAD guide](https://nvidia.github.io/Model-Optimizer/guides/quantization_aware_training_and_distillation.html)

The hard-target core uses no policy-gradient term, behavior-policy importance ratio, or teacher-KL term. It is an offline supervised replay procedure. Sampled behavior log probabilities and original GRPO advantages do not enter Equation (1).

### 3.3. Why this objective can support quantization adaptation

At fixed parameters, define the batch-averaged functional \(F_D=K^{-1}\sum_k\mathcal L_k^{\mathrm{replay}}\). Weighting each supervised token by \(m_{it}/(K N_k)\) induces an empirical prefix distribution \(d_{\mathcal H}\) and an empirical conditional target \(\nu_{\mathcal H}(a\mid h)\). The cross-entropy identity gives

\[
F_D(\phi)=\mathbb E_{h\sim d_{\mathcal H}}
\left[H(\nu_{\mathcal H}(\cdot\mid h))+
D_{\mathrm{KL}}(\nu_{\mathcal H}(\cdot\mid h)\|Q^D_{\phi,c}(\cdot\mid h))\right].
\tag{2}
\]

Thus, the replay objective fits accepted historical actions through the quantized forward. Its target is the empirical accepted-history distribution, which need not equal the final BF16 policy. The identity is exact for a fixed log and does not require independent samples; it does not itself establish generalization or optimizer convergence.

The role of the quantized forward can also be expressed exactly. At the same shadow parameters and prefix, let \(z\) be the BF16 logits, \(z+e\) the QDQ logits, \(p=\operatorname{softmax}(z)\), and \(q=\operatorname{softmax}(z+e)\). For a target distribution \(\nu\),

\[
\operatorname{CE}(\nu,q)-\operatorname{CE}(\nu,p)
=(p-\nu)^\top e+D_{\mathrm{KL}}(p\|q).
\tag{3}
\]

Equation (3) shows that the quantized task loss includes an interaction between prediction error and the logit perturbation. Training through QDQ exposes the adaptation objective to this interaction while fitting task behavior. It provides a rationale for quantization-aware replay, without implying that the optimizer minimizes numerical quantization error, that every quantized prediction improves, or that STE follows the exact gradient of a discrete quantizer. Proofs and the assumptions needed for sequence-level performance bounds appear in [the mathematical foundation](../QART_MATHEMATICAL_FOUNDATION.md).

### 3.4. Preserve the quantization state and evaluate the exported model

After adaptation we export the learned parameters together with the quantization state used in training. We evaluate the packed checkpoint through the native inference runtime. The quantization recipe is mixed: exclusions retain their specified precision, so the model is described by its actual configuration rather than as uniformly four-bit.

The primary quality measure is task accuracy from native student generation. QDQ teacher-forced loss and BF16-shadow accuracy are separate diagnostics. QDQ and native kernels may produce different probabilities, and success at loading or matching sparse top-k outputs does not establish equivalence. Independent re-quantization with fresh calibration is also a different pipeline from exporting the state used during adaptation.

### Algorithm 1. Core QART replay

```text
Inputs: fixed BF16 RL history H, initialization theta_init,
        target quantization recipe, train-only calibration data,
        fixed replay-batch schedule and optimizer budget
Select H+ using the logged reward == 1
Initialize shadow parameters phi <- theta_init and a fresh optimizer
Initialize quantization state c by calibration; freeze global calibration buffers
For each scheduled batch of accepted records, within the update budget:
    Count supervised completion tokens N; skip the batch if N == 0
    Compute masked completion NLL through QDQ, normalized by the same N
    Accumulate microbatch gradients using vendor STE; update phi once
Export the low-bit checkpoint from (phi, c), retaining required quantization state
Measure native-generation quality; record BF16-shadow quality separately
```

Calibration and evaluation use learner forward passes. The hard-target adaptation updates make no fresh training rollout or teacher-distribution query. The algorithm does not recalibrate the trained model implicitly at export.

## 4. Optional extensions

### 4.1. Scheduling and curriculum

Chronological replay is the reference implementation used by the current pilot. The motivation for retaining it is reproducibility and preserving source provenance. Whether it acts as a beneficial curriculum is a separate empirical question. Permuting whole batches leaves the batch-averaged functional unchanged while potentially changing the finite-step optimization path. Regrouping records can additionally change the normalization weights. No scheduling advantage is assumed in the core claim, and this paper revision does not authorize a schedule change or new run.

### 4.2. Final-teacher distillation

An optional extension uses the fixed final BF16 policy \(P_T\) on the same historical prefixes:

\[
\mathcal L_k^{+\mathrm{KL}}=\mathcal L_k^{\mathrm{replay}}
+\frac{\lambda}{N_k}\sum_{i,t}m_{it}
D_{\mathrm{KL}}(P_T(\cdot\mid h_{it})\|Q^D_{\phi,c}(\cdot\mid h_{it})).
\tag{4}
\]

The core method has \(\lambda=0\). For \(\lambda>0\), the teacher is frozen and its scoring cost is counted. At an individual prefix with an unconstrained student distribution, Equation (4) targets the mixture \((\nu_{\mathcal H}+\lambda P_T)/(1+\lambda)\). It does not require the optimum to equal the teacher, and it does not guarantee monotonic heldout-KL reduction. Teacher distillation supplements the use of historical task supervision; it is not required to define QART.

## 5. Current evidence and scope of the paper claim

The existing pilot uses Qwen2.5-Math-1.5B, one BF16 RL history of 50 GRPO updates with group size eight, and 1,845 accepted trajectories from 377 prompts. These contribute 868,424 completion tokens in 50 replay updates. QART starts from the pre-RL checkpoint and uses full shadow-weight training, learning rate \(10^{-6}\), five warmup steps, and NVFP4 QDQ. The 128 calibration records are train-only. The source RL train pool, Dev, and MATH500 remain separate; Dev/MATH500 examples are not replay or calibration data. Nine accepted records are length-censored, and the historical verifier has known limitations documented with the raw evidence.

Current results use the common full-reference/full-response parser, temperature one, four samples per question, context 4,096, and native vLLM 0.33 serving. Avg@4 estimates sampled pass@1 by averaging the four outcomes; it is not pass@4. Dev contains 256 questions/1,024 responses and MATH500 contains 500 questions/2,000 responses.

| Pipeline | Dev avg@4 | MATH500 avg@4 |
|---|---:|---:|
| Final RL BF16 | 62.99% | 47.90% |
| Final RL → PTQ NVFP4 | 51.86% | 38.25% |
| Matched BF16 replay-SFT → PTQ NVFP4 | 55.18% | 40.55% |
| **Core QART, native NVFP4** | **55.66%** | **43.35%** |
| Final-RL-init replay recovery QAT, native NVFP4 | 56.84% | 43.40% |

Core QART exceeds matched BF16 replay-SFT followed by PTQ by 2.80 MATH500 percentage points (exploratory paired prompt-bootstrap 95% interval: +0.45 to +5.20), and final RL followed by PTQ by 5.10 points (+2.70 to +7.55). Its result is close to the final-init recovery control; the from-origin minus recovery difference is −0.05 points (−2.40 to +2.35). This supports the feasibility of reusing BF16 RL experience for useful native low-bit adaptation in this setting, without establishing that restarting from the pre-RL checkpoint is preferable to recovery.

The matched BF16-SFT and QART shadow models score 46.15% and 48.40%, respectively. Their corresponding native scores are 40.55% and 43.35%. The 2.80-point native advantage therefore decomposes into a 2.25-point shadow-quality difference and a 0.55-point reduction in the observed quantization accuracy gap. The interval for the latter contains zero. Accordingly, the evidence establishes a within-pilot deployment-quality difference, not an isolated reduction in numerical quantization error.

The optional KL variant reaches 44.95% on MATH500, but its 1.60-point difference from core QART has an interval containing zero. It remains an extension rather than the headline result of the base method. No shuffled-order comparison has been performed. The study has one source training seed and 50 updates, and it does not isolate the value of RL-history data against every alternative QAT dataset. Native-model fidelity, convergence, scale-up, curriculum benefit, and overall cost dominance remain unestablished.

### Contribution statement supported at the present stage

1. A formulation and implementation for reusing verifier-accepted BF16 RL trajectories as task supervision during quantization-aware adaptation, with no new training rollouts or teacher-distribution queries in the hard-target core.
2. An explicit account of what the replay objective fits, how quantized task loss differs from BF16 task loss, and which assumptions would be needed for stronger behavior-preservation claims.
3. A native-serving pilot showing useful low-bit task quality and a gain over the matched BF16 replay-SFT→PTQ pipeline, with recovery, calibration, and uncertainty reported explicitly.

These are the present scope of the research, not a claim of firstness, a novel QAT gradient estimator, or a universal improvement over QAT/QAD. The mathematical identities are standard tools used to state and interpret the formulation precisely.

## 6. Evidence and editorial notes

- Canonical protocol, exact counts, all 14 exports, and intervals: [AVG4_SESSION_REPORT.md](../AVG4_SESSION_REPORT.md). The table above omits historical-runtime variants and optional BF16-shadow rows for focus; their measurements remain in that report.
- Mathematical derivations and assumptions: [QART_MATHEMATICAL_FOUNDATION.md](../QART_MATHEMATICAL_FOUNDATION.md).
- Current objective/code: `qart/sft_data.py`, `qart/sft_trainer.py`, `qart/policy.py`, `qat_train.py`; optional KL: `replay_kl.py`.
- Existing-data QAT/QAD is a direct comparator. The current matched BF16 replay control uses the same historical data, so the pilot tests quantized-forward adaptation conditional on this data; it does not isolate the causal value of choosing RL history as the data source.
- Marginal cost given an already-required BF16 RL run includes log preparation, calibration, replay, and export. A purpose-built source RL run, new teacher scoring, fresh rollouts, and evaluation are charged when applicable. No total-cost speedup is claimed from rollout reuse alone.
- Citations above were checked against primary sources on 2026-12-05. This is a focused positioning check, not a systematic novelty survey. No unverified numerical claim about those papers is used.
