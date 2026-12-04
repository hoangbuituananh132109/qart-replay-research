# QART — NVFP4 PTQ + vLLM CC500 COMPLETE, GPU stopped

2026-12-04 Asia/Bangkok. Latest user authorized quantizing original checkpoint,
evaluating with vLLM and CC500. All work is complete. No active GPU/container.

## Verified results

| Same B200 / stock vLLM 0.33.0 | BF16 checkpoint 0 | NVFP4 checkpoint 0 |
|---|---:|---:|
| Dev256 | 206/256 (80.47%) | 181/256 (70.70%) |
| MATH-500 | 317/500 (63.4%) | 292/500 (58.4%) |
| MATH-500 generation | 12.746s | 13.969s |
| Aggregate output tok/s | 23621 | 24212 |
| Mean generated tokens/request | 602.1 | 676.4 |
| TTFT p50/p95 seconds | .604/.710 | .614/.707 |
| TPOT p50/p95 ms | 19.918/24.500 | 20.996/25.099 |
| Observed max running/waiting | 500/0 | 499/0 |
| Model-associated load GiB | 2.97 | 1.14 |

Quant quality delta -5pp; paired41wrong-to-right,66right-to-wrong. NVFP4 generates
more tokens, so slightly higher TPS does not establish latency improvement.
This is short-prompt math evaluation with one burst, not saturation/long-context
or multi-seed proof. Old HF base64.8%, RL69.4%, SFT67% use another backend;
matched quantdelta must use new BF16-vLLM63.4%, not the old HF scores.

## Exact run and controls

- Run qart-ptq-c0-nvfp4-s42-20261204-a01; source qart-bf16-s42-20261204-a03/C0.
- Branch qart-nvfp4-base, scientific commit2937fcb; no publication.
- pippa5/snowleopard132109, Volume qart-bf16-20261204.
- GPU app ap-y7s7Gw89KEKGmpMNHGMnjQ; task ta-01M8ZGHQT1Q83RWKZF3QA25ZVR.
- One B200, UUID GPU-8fffc9fb-b83d-7834-c72c-cc351e4111ec.
- CPU gate v3 PASS:3tests, exact code/binding hashes, source C0 checksums,
  split leakage checks,128calibration records/78591tokens. Raw CPU failures kept.
- Runtime torch2.14.0+cu130, transformers5.20.2, vLLM0.33.0, ModelOpt0.48.0,
  math-verify0.9.0. ModelOpt reports HF version untested; real load/quant/export/
  native serving passed. No custom vLLM/kernel patches.
- ModelOpt NVFP4_DEFAULT_CFG, max calibration, first128unique train prompts,
  sample0/no reward filter, observed prompt+completion prefix<=2048. No test calib.
- Quant/export39.43s:load3.90/calib30.68/export4.85s; allocated peak3.494GiB.
  Export196packedU8weight matrices+196FP8blockscales,392F32,142BF16 tensors.
- NVFP4 engine confirms CutlassNvFp4LinearKernel, FLASHINFER attention. No Marlin.
- Both formats same original token IDs/verifier, greedy/naturalEOS, ceiling3072,
  native4096, TP1/max_num_seqs500/clientCC500/max_batched16384/util.96/chunked
  prefill/no prefix/no speculation/BF16 KV, normal CUDA graph/compile.
- All four evals complete, matched raw IDs and SHA audit PASS. Main CLI exit0.
- GPU job wall4.88min including quant/load/compile/eval. Account compute snapshot
  delta~USD0.698credit from before GPU to after shutdown, not per-job invoice.
- App stopped2026-12-04 10:16:27+07:00; containerlist[] verified. Watcher exited0.

## Evidence

- D:/Downloads/qart/NVFP4_SESSION_REPORT.md and local_runs/<run_id>/summary.json.
- Raw eval outputs/token IDs, timings, engine running/waiting metrics, server
  logs, quant config/dtypes/scales, resource trace, packages and GPU probe saved.
- Packed model remains private on Modal:
  /data/quant_runs/qart-ptq-c0-nvfp4-s42-20261204-a01/nvfp4_checkpoint.
- Original C0, source RL and SFT evidence unchanged; no weights downloaded local.
- Code archive /provenance/quant_a01_source.zip and CPU gate receipts preserved.
- Shutdown/billing proof local_runs/quant_shutdown_proof.json and quant_billing_*.

STOP. No automatic retry, no new RL/SFT/QAT, no quant of final RL/SFT checkpoints.
Next task must be discussed from this PTQ quality gap. Do not restart completed job.
