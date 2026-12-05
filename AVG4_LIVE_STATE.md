# Standard-parser avg@4 evaluation

State: COMPLETE. All14variants generated and scored; no GPU or CPU container running.
Read AVG4_SESSION_REPORT.md and
local_runs/qart-avg4-s42-20261205-a01/independent_audit.json.

Final:42,336responses,28Parquets; independent audit PASS for counts, seeds,
prompts, serve controls, same physical GPU, contexts<=4096, zero optimizer steps.
GPU45.15min; CPU scoring193.32s; account compute delta$5.661795credit.
GPU app stopped11:02:38Bangkok; CPU app stopped11:06:24; final containers[].
MATH500 avg@4: RL BF1647.90,RL→PTQ38.25,matched SFT→PTQ40.55,
replay NVFP443.35,recovery NVFP443.40,replay+KL NVFP444.95.
Do not mix these sampled full-parser scores with the old greedy boxed-only table.
No further training or GPU launch is authorized by completion of this task.

The following notes preserve the earlier progression:
Run intended: qart-avg4-s42-20261205-a01.
Read AVG4_EVAL_PLAN_20261205.md and avg4_protocol_20261205.json.
Authorization includes14existing exports, Dev+MATH500, avg@4 in native4k,
CC2048/maxseqs2048, no training, monitor to completion and shut GPU down.

CPU a01 stopped correctly on reference multi-answer parsing; no GPU used.
CPU a02 PASS:4tests; all756reference solutions;14sealed exports; exact pinned
packages and submission source hashes. Gate saved in
local_runs/avg4_gate_20261205.json. GPU log:
local_runs/avg4_gpu_20261205_a01.log. Preserve both CPU logs.
No training code or previous scores were changed.

Midpoint:7/14variants fully generated (21,168responses); matched_sft_ptq
currently active. One physical B200, GPU-1fc76f57-cf95-02fc-a76b-9c29164f1367,
app ap-JkbrTLIXyIUfIquca9firL. Local generation session96588;
read-only watch session91458. Logs local_runs/avg4_watch_20261205_a01.log.
No GPU failures/retries so far. Observed running up to1998MATH requests.
C0 Dev early audit:256/256questions have4distinct seeds and4distinct outputs.
Do not restart completed variants. CPU scoring has not run yet.

Generation COMPLETE: all14variants,42,336responses,2708.784742seconds.
Final GPU snapshot5MiB, utilization0. Modal app ap-JkbrTLIXyIUfIquca9firL
STOPPED at2026-12-05 11:02:38Bangkok; container list empty before CPU scoring.
Receipt local_runs/qart-avg4-s42-20261205-a01_generate_report.json.
CPU score session35440; CPU score watch separate; logs
local_runs/avg4_score_20261205_a01.log. Do not start any GPU again.
