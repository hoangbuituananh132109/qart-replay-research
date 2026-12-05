# Standard-parser eval: Dev + MATH500 avg@4

Run: `qart-avg4-s42-20261205-a01`. No training or weight conversion. Same B200/vLLM0.33, native4k context, CC2048 across all14 exports.

Primary = sampled pass@1 estimated by4samples/question, temperature1.0/top_p1.0 and fixed distinct seeds.
Full-reference/full-response Math-Verify0.9.0; preserves multiple gold answers and accepts unboxed expressions.
Old greedy/boxed-only scores are a different protocol and are not mixed into this table.

| Bản | Dev đúng/1024 | Dev avg@4 | MATH đúng/2000 | MATH avg@4 | MATH bootstrap95% | MATH cap | Mean output |
|---|---:|---:|---:|---:|---:|---:|---:|
|C0 BF16|602|58.79%|869|43.45%|40.40–46.50%|27/2000|693.8|
|C0 → PTQ NVFP4|514|50.20%|710|35.50%|32.60–38.50%|31/2000|682.4|
|RL BF16 cuối|645|62.99%|958|47.90%|44.85–50.95%|32/2000|708.2|
|RL cuối → PTQ NVFP4|531|51.86%|765|38.25%|35.35–41.15%|41/2000|739.6|
|SFT BF16 (runtime cũ)|649|63.38%|918|45.90%|42.85–49.00%|42/2000|748.6|
|SFT BF16 cũ → PTQ|550|53.71%|796|39.80%|36.80–42.80%|34/2000|705.1|
|SFT BF16 (runtime khớp)|634|61.91%|923|46.15%|43.05–49.20%|35/2000|742.3|
|SFT BF16 khớp → PTQ|565|55.18%|811|40.55%|37.50–43.65%|35/2000|712.1|
|Replay QAT, BF16/QDQ off|651|63.57%|968|48.40%|45.30–51.50%|27/2000|722.7|
|Replay QAT NVFP4|570|55.66%|867|43.35%|40.30–46.35%|52/2000|777.4|
|Recovery QAT, BF16/QDQ off|671|65.53%|1003|50.15%|47.05–53.35%|33/2000|744.4|
|Recovery QAT NVFP4|582|56.84%|868|43.40%|40.25–46.60%|40/2000|725.5|
|Replay + KL, BF16/QDQ off|667|65.14%|996|49.80%|46.70–53.00%|34/2000|727.0|
|Replay + KL NVFP4|617|60.25%|899|44.95%|41.75–48.15%|47/2000|755.8|

Intervals bootstrap questions, keeping all4 correlated samples of each question together.
Pass@4 is supplementary and is not the primary avg@4. Correct counts are completed responses, not unique solved questions.

## Per-replicate MATH500 accuracy, capacity and format

| Bản | Four replicate scores | Pass@4 | No box/2000 | Parse empty/2000 | Max running | Max waiting |
|---|---|---:|---:|---:|---:|---:|
|C0 BF16|42.8%, 42.4%, 42.8%, 45.8%|74.8%|263|4|1996|8|
|C0 → PTQ NVFP4|36.4%, 35.2%, 33.6%, 36.8%|64.4%|374|9|1992|0|
|RL BF16 cuối|49.6%, 45.6%, 48.0%, 48.4%|79.2%|202|2|1998|0|
|RL cuối → PTQ NVFP4|38.0%, 38.0%, 37.6%, 39.4%|69.8%|361|8|1993|127|
|SFT BF16 (runtime cũ)|44.4%, 44.4%, 46.8%, 48.0%|75.4%|213|3|1996|0|
|SFT BF16 cũ → PTQ|41.8%, 37.0%, 41.2%, 39.2%|70.4%|326|8|1995|87|
|SFT BF16 (runtime khớp)|47.2%, 44.6%, 44.6%, 48.2%|76.4%|202|3|1997|0|
|SFT BF16 khớp → PTQ|42.0%, 38.6%, 39.2%, 42.4%|71.0%|297|6|1994|136|
|Replay QAT, BF16/QDQ off|47.4%, 48.4%, 47.4%, 50.4%|77.8%|189|5|1997|0|
|Replay QAT NVFP4|43.6%, 43.4%, 42.2%, 44.2%|72.0%|208|7|1996|0|
|Recovery QAT, BF16/QDQ off|50.2%, 48.8%, 49.8%, 51.8%|78.2%|168|2|1997|0|
|Recovery QAT NVFP4|44.8%, 40.8%, 42.8%, 45.2%|71.4%|241|7|1992|0|
|Replay + KL, BF16/QDQ off|49.2%, 47.2%, 50.0%, 52.8%|78.4%|168|6|1996|0|
|Replay + KL NVFP4|46.0%, 43.6%, 42.0%, 48.2%|71.6%|235|6|1994|41|

No repetition penalty, custom stopping, forced full-length output, prompt truncation or per-model tuning.
The generation GPU is released before bulk CPU scoring. Native-model weights and training rewards were unchanged.
Raw texts/token IDs, seeds, individual context budgets, server logs and scheduler/memory telemetry are preserved.

This remains a50-step, single-training-seed pilot. Avg@4 reduces sampled-evaluation uncertainty; it does not establish convergence or full-study superiority.

## Paired MATH500 differences (right minus left)

| Comparison | Difference, percentage points | Paired prompt-bootstrap95% |
|---|---:|---:|
|SFT BF16 khớp → PTQ → Replay QAT NVFP4|+2.80|+0.45 to +5.20|
|RL cuối → PTQ NVFP4 → Replay QAT NVFP4|+5.10|+2.70 to +7.55|
|Recovery QAT NVFP4 → Replay QAT NVFP4|-0.05|-2.40 to +2.35|
|Replay QAT NVFP4 → Replay + KL NVFP4|+1.60|-0.80 to +3.90|

These are exploratory within-pilot intervals, not confirmation across training seeds or a correction for multiple comparisons.

## Interpretation and evidence limits

CONFIRMED:14existing exports,42,336complete responses, identical prompts/seeds/serve controls, one physical B200, all contexts<=4096, zero optimizer steps. Independent audit PASS.

EXPLORATORY: replay NVFP4 exceeds RL→PTQ by5.10points and matched BF16-SFT→PTQ by2.80points on MATH500. Original-init replay and final-RL-init recovery have nearly identical point estimates. KL adds1.60points on MATH500 with an interval including zero; its Dev increase is4.59points (paired interval1.17–8.20).

Quantization-gap caution: matched BF16-SFT46.15→40.55 loses5.60points; replay shadow48.40→43.35 loses5.05points; KL shadow49.80→44.95 loses4.85points. The0.55point improvement in quantization gap over matched SFT has interval[-2.40,+3.55]; the0.20point KL gap change has interval[-2.85,+3.25]. Better native task score does not yet isolate reduced quantization error from a better underlying learned policy.

FAILED / INCOMPLETE: no unresolved generation/scoring failure. CPU preflight exposed loss of multi-answer gold in the old last-box-only extraction; fixed before GPU submission. Old training rewards and old score artifacts remain unchanged.

HIGHEST VERIFIED RUNG: R5 pilot with a complete matched evaluation. Full convergence, multiple training seeds, scale-up and broad behavioral fidelity remain unverified.

RECOMMENDED NEXT: discuss a converged BF16-RL run and frozen controls for the next study. No further training or GPU job is launched by this report.

## Compute, shutdown and provenance

GPU generation45.15minutes; CPU scoring193.32seconds. Observed peak running1998requests. Account compute snapshot delta$5.661795of credit, not an invoice or isolated per-function bill.
GPU app ap-JkbrTLIXyIUfIquca9firL stopped2026-12-05 11:02:38Bangkok before CPU scoring. CPU app ap-7Nob6pm58TOl3pYC6FY8zR stopped11:06:24. Final container inventory[]. Final GPU snapshot5MiB, utilization0.
Physical GPU GPU-1fc76f57-cf95-02fc-a76b-9c29164f1367; driver620.70.06, driver CUDA interface13.5; pinned torch2.14.0+cu130, transformers5.20.2, vLLM0.33.0, ModelOpt0.48.0, Math-Verify0.9.0.
Raw evidence and all28Parquet score files: local_runs/qart-avg4-s42-20261205-a01/ and Modal volume qart-bf16-20261204:/eval_runs/qart-avg4-s42-20261205-a01/. Model weights remain on Modal. Exact-source archive: provenance/avg4_exact_mounts_20261205_a01.zip.
Protocol: avg4_protocol_20261205.json. Integrity/paired audit: audit_avg4_results.py and independent_audit.json. Raw server/scheduler/resource logs, generation/scoring receipts and billing/shutdown snapshots are retained.
