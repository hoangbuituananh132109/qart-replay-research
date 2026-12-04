# QART-RS — active SFT execution, read after compact

Latest user authorized: run correct-only SFT from original checkpoint in exact
rollout order, evaluate against BF16 RL, monitor continuously and stop GPU.

## State at write

- CPU tests17 PASS; source checkpoint0 hashes + frozen manifest preparation
  still being verified. No SFT GPU submitted yet.
- CPUgate appap-azZ4YZizQnisZMfqQtKghg; local execsession83877.
- Earlier CPU bootstrap appap-AbIjIRMyaqdDwExA0VtU7p failed importing local
  modal_app (not mounted); stopped explicitly. Fixed standalone binding. No GPU
  used by that attempt. Source/package/runtime unchanged.
- Source RL runqart-bf16-s42-20261204-a03 remains COMPLETE/immutable.
- Intended SFT runIDqart-rs-bf16-s42-20261204-a01, pippa5, single L40S.

## Locked protocol

Read SFT_RUN_PLAN.md, sft_config.json, qart/sft_data.py and qart/sft_trainer.py.
1845R1 records,868424completiontokens,377prompts; retain9correctcap-hit samples
and208correct records from8/8groups. No fabricatedEOS or advantage weighting.
Onepass source_step1–50; preserve(group_id,sample_id),20–51positive/batch,
oneoptimizerupdate/source batch. Completion-only tokenmean NLL; freshoptimizer
from exactRLcheckpoint0, fullBF16+FP32master/Adam,lr1e-6/warmup5,gradclip1.
No training generation/quantization/PGreplay. Evaldev25/50 andMath500final,
reuse existing initial64.8%/RL69.4% MATH500 anddev77.73%/83.98% baselines.
Internalwall1h,hardfunction4500s,estimatedbudget3USD; retries0,maxcontainers1.
Smoke two observedprefixes only; restore all initialBF16params/RNG and fresh
optimizer before scientificSFT. Checkpoints25/50 kept; referenceC0 instead ofcopy.
Globaldeadline + no-progress20min guard + scaledown2s.

## Immediate next actions

1. Poll CPUgate session83877; manifestmustPASS exact1845/868424/9/50.
2. Submit ONE modal_sft.py --action train --run-id qart-rs-bf16-s42-20261204-a01.
3. Start read-only watch_run.py on sameID; recordapp/task/sessions here.
4. Follow logs through50updates andeval; diagnose actualerrors promptly. Do not
   start an additionalrun or GPU merely because console has no newline.
5. Fetch/audit consumedrecords + learnerLP against frozenmanifest, report
   comparison, fetchbilling andshutdownproof. Keepweightscloud, smalllogs local.

CPUred checks were intentionally observed before implementation; logs under
local_runs/sft_cpu_red.log. Final CPUgate must use same code/binding as GPU submit.
Do not overwrite RL SESSION_REPORT.md or rawsourcehistory. SFT report separate.
