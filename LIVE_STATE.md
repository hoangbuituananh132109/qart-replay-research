**LATEST2026-12-07: small-model-first per user, Qwen3-1.7B-Base before4B;8B deferred. Read company/SMALL_MODEL_PLAN.md and STUDY_LOCK. Considering rented RTX3090, no host rented/GPU launched/weights loaded/training begun. Existing private data/pins unchanged; tokenizer8B IDs must not be assumed valid for small models. CPU/runtime/resume assessment precedes training; actual GPU world-size resume remains NOT_TESTED. No extra2B branch automatically.**

**2026-12-05: previous8B handoff and private data snapshot retained. User confirmed Qwen3-8B-Base + DeepScaleR at that time; now deferred by latest decision. Historical1.5B source/evidence unchanged.**

**2026-12-05: offline company handoff source ready. Public repository: https://github.com/hoangbuituananh132109/qart-replay-research ; release tag handoff-2026-12-05. Read company/START_HERE.md and company/FIRST_TASK_CLAUDE.md. Agent helper is stdlib-only inventory/manifest verification/bounded report export. Model weights are not bundled; historical source is still Modal-bound and company training migration remains unverified. No new GPU/training/eval. Company reports stay local until manually transferred; never auto-publish them.**

**2026-12-05: paper framing rewritten, CPU/docs only. Read QART_METHOD_AND_MOTIVATION.md and paper/QART_MOTIVATION_AND_METHOD.md. Core is reuse of verifier-accepted BF16 RL trajectories for quantized-forward supervised adaptation and useful native low-bit quality. Chronology/curriculum and final-teacher KL are extensions; from-origin initialization is the pilot choice, not a proven advantage over recovery. Headline uses core MATH50043.35%, not optional-KL44.95%. No training/eval/source-data/runtime changes or GPU submission. Previous method prose remains at Git129303c; raw reports unchanged.**

**2026-12-05: CPU-only mathematical foundation COMPLETE. Read QART_MATHEMATICAL_FOUNDATION.md and runs/qart-math-20261205/SESSION_REPORT.md. Explicit proofs/assumptions and existing-evidence limits; eight NumPy/evidence checks PASS. No training-code changes, no new model eval or GPU job. Core is historical RL experience reused under quantized forward, not GRPO gradient replay or a universal claim over recovery QAT.**

**2026-12-05 COMPLETE: standard-parser Dev+MATH500 avg@4 for14existing exports,42,336responses, CC2048, native4k, no training. Independent audit PASS. Read AVG4_SESSION_REPORT.md and AVG4_LIVE_STATE.md. MATH500: RL→PTQ38.25%, matched SFT→PTQ40.55%, replay NVFP443.35%, recovery43.40%, replay+KL44.95%. These are sampled T1/full-gold/full-prediction parser scores, distinct from old greedy boxed-only scores. GPU and CPU apps stopped; containers[]. No next GPU job.**

**Saved-output/CPU-parser audit complete; read EVAL_OUTPUT_AUDIT_20261205.md. Cap/repetition does not explain most paired flips. Old scorer requires boxed answers;668 no-box outputs checked on CPU. Old primary scores preserved. New full-reference gold parsing also fixes loss of multiple boxed answers.**

**CPU-only KL loss/gradient and saved-evidence audit complete. Read KL_LOSS_GRADIENT_AUDIT.md. No loss-sign/mask/detach/normalization bug found;4 CPU tests PASS. Old SFT train full-vocab KL missing. Heldout +17.49% is inconclusive on32 prompts (16 improve/16 worsen); QDQ/native probability mismatch remains separate. User has NOT authorized more GPU. Container inventory empty.**

**COMPLETE: SFT+KL evaluation-only resume finished. Read KL_EVAL_RESUME_LIVE_STATE.md and KL_REPLAY_SESSION_REPORT.md. No GPU or training job running.**

**USER PAUSED: replay KL GPU stopped at user request. Train50steps saved; native eval unfinished. Read KL_REPLAY_LIVE_STATE.md. Do not resume until asked.**

**COMPLETE 2026-12-04: recovery QAT + fidelity diagnostics. Read RECOVERY_LIVE_STATE.md and RECOVERY_SESSION_REPORT.md. GPU off; no next run.**

# QART — trạng thái chuẩn để tiếp tục sau compact

**Research framing updated2026-12-04:** read
D:/Downloads/qart/QART_METHOD_AND_MOTIVATION.md before proposing next runs.
Core is reuse of BF16 RL trajectories for quantization adaptation; curriculum,
policy-gradient replay and KL are optional questions. Existing method is
reward-filtered QAT-SFT, not off-policy GRPO. GPU off; no new run launched.**

**COMPLETE: same-runtime BF16-SFT50steps and QAT QDQ-off eval.
MATH500: BF16-SFT347→PTQ294; QAT BF16347→NVFP4326. Dev216→187 vs221→201.
Full10-row table D:/Downloads/qart/MATCHED_RUNTIME_SESSION_REPORT.md.
Read MATCHED_RUNTIME_LIVE_STATE.md. All audits PASS; GPU stopped/containerlist[].**

**Newest task COMPLETE: matched GRPO BF16 and GRPO→PTQ NVFP4 eval.
MATH500347/500 (69.4%)→300/500 (60.0%); QAT-SFT326/500 (65.2%).
Full7-row Dev256/MATH500 table: D:/Downloads/qart/COMPARISON_GRPO_PTQ_REPORT.md.
Read GRPO_PTQ_LIVE_STATE.md. GPU stopped/containerlist[]. No next GPU run.**

**Newest task COMPLETE: chronological NVFP4-forward SFT from original checkpoint,
50 updates/1845 records. Native vLLM MATH-500 QAT65.2%, C0-PTQ58.4%,
BF16-SFT→PTQ60.8%, BF16-SFT→BF16 69.8%. GPU stopped/containerlist[].
Read QAT_LIVE_STATE.md and QAT_SESSION_REPORT.md first. No automatic next run.**

**Newest task COMPLETE: original-checkpoint NVFP4 PTQ + matched vLLM CC500.
MATH-500 BF16 317/500 (63.4%), NVFP4 292/500 (58.4%), delta -5pp. GPU stopped.
Read QUANT_LIVE_STATE.md and NVFP4_SESSION_REPORT.md first.**

**Previous result: chronological SFT COMPLETE; MATH-500 335/500 (67.0%), versus
original 324/500 and RL 347/500. GPU stopped. Read SFT_LIVE_STATE.md and
SFT_SESSION_REPORT.md first. The remaining text is the historical source RL
collector state, including its then-pending next steps.**

Updated2026-12-04 Asia/Bangkok. **COMPLETE; không còn GPU/container chạy.**

## Latest authorized task đã hoàn thành

User: smoke nhẹ rồi train RL BF16 Qwen2.5-Math-1.5B; lưu đủ rollout/logprob và
đúng thứ tự; theo dõi liên tục để tránh treo. Chỉ collector BF16 trong lượt này.
Chưa chạy chronological replay, SFT, PG parity hoặc FP4-QDQ/STE. Không tự mở GPU
hoặc tiếp tục phase khác chỉ vì đọc file này; hôm sau thảo luận thiết kế trước.

## Kết quả chính

- Source/optimizersteps50/50;400promptvisits;3200rollouts;1,878,344completiontokens.
- Dev256:199→209→215correct ở0/25/50 =77.73→81.64→83.98%, gain6.25pp.
- MATH500:324→347/500 =64.8→69.4%, gain23questions/4.6pp.
- PairedMATH500:42sai→đúng,19đúng→sai. Mộtseed, chưa chứng minh phương pháp quant.
- Mixed351/400=87.75%;0/8=23/400;8/8=26/400. Cap-hit72/3200=2.25%.
- GPU peakallocated31.40GiB/reserved35.54GiB. NoNaN/Inf/OOM.
- a03 wall6917.39s=115.29min; rollout3776.59s/update638.13s.
- Billing snapshot CPU/GPU account pippa5:5.5262USD
  metered (monthlycredit), gồm a01/a02/CPUprep. Snapshot có thể được reconcile;
  giữ raw billing JSON. Không suy billedcash0 thành không tốn credit.

## Runtime và nguồn chuẩn

- ProjectD:/Downloads/qart, localGit branchqart-bf16-collector; chưa publish.
- RunIDqart-bf16-s42-20261204-a03; pippa5/snowleopard132109.
- Appap-Bf0TPDmYJfvY3EGXZBcrtP STOPPED, taskta-01M8YN0DXQW8J2EECXQFXEVMHR.
- GPU UUID GPU-30313eb8-36e7-c396-52e1-cd0d5479a7bd; oneL40S.
- Imageim-LzqOAAh3huJm5pkifeEHjL, torch2.6.0+cu124/transformers4.51.3,
  CUDA12.4/driver620.70.06. Exact packages/nvidia-smi saved.
- NativeBF16 fullweights/gradients with FP32 master/Adam; noadapters/offload/OPD/SFT.
- G8,8prompt/update,64trajectories;response3072/prompt1024/native4096;T1,p1,k0;
  lr1e-6,warmup5,global completion-token mean inclzero-A,clip.2,gradnorm1.
- Source manifest1024train+256dev MATHlevel1–4, fixed once, never reshuffle.
  Math500 reportingonly; model/data exactrevisions in config+metadata.
- Scientific sourcecommitfe2a741, archiveprovenance/a03_code_snapshot.zip;
  9CPUtests PASS before GPU. Postrun JSONreceipt-only fix has10CPUtests PASS.

## Artifacts và replay contract

Cloud Volumeqart-bf16-20261204:/runs/qart-bf16-s42-20261204-a03.
Final model/data states: /data/runs/qart-bf16-s42-20261204-a03/checkpoints/step_0050.
Checkpoints0/10/25/50 retained;10/25/50 each21,612,478,242bytes inclmaster/Adam/RNG.
Do not delete training states or transfer/re-download model to local without need.

Local complete historyD:/Downloads/qart/local_runs/qart-bf16-s42-20261204-a03/ (~26MB):
rollouts/*.behavior.parquet and *.training_logp.parquet, SHA256, PENDING/UPDATED,
originaltokenIDs/masks/R/A/groupstats/behaviorLP/oldtrainingLP/order;metricsJSONL/CSV,
allraw eval outputs,source manifests,resourcesJSONL,report/summary/history_audit.
Weights remaincloud. Runtimehistory audit and independentall3200row audit PASS.
Use UPDATED as authoritative completedupdate; PENDING is retained historical marker.
Replay reads(source_step,group_id,sample_id), no retokenize/renormalize/shuffle.
Selected-tokenlogp isnot fullvocabularyteacher logits; fullKLnot recoverable from
selectedlogp alone. No replay parity/quant recovery claim yet.

## Attempt/error history — preserve labels

a01(318s) and a02(444s):smokePASS,zeroRLsteps,explicitlystoppedsystems attempts;
rawFAILED/KeyboardInterrupt kept with SYSTEMS_SUPERSEDED_BEFORE_RL disposition.
a03 removesEOSrows via upstreamDynamicCache.batch_select_indices; no customCUDA.

a03 finished cloudCOMPLETE+auditPASS but CLIexit1 on returnedTorchVersion subtype
requiringlocaltorch. NoGPUretry. Read persistedJSON to verify allresults, fixed
future return to read_json(report.json); local4tests/remote10testsPASS and readonly
statusRPC exit0. Rawconsole/report preserved, CLIENT_RECEIPT_DISPOSITION separate.

Read SESSION_REPORT.md and RUNBOOK.md; source cfg current. Original oldproject
Qwen3hybrid evidence/PROJECT_STATE.yaml remains untouched and is not this experiment.






