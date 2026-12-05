# QART mathematical foundation — CPU-only session

Date: 2026-12-05, Asia/Bangkok. User authorized mathematical formulation, proofs under explicit assumptions, and connection to existing results; **no new GPU work**.

Delivered: `QART_MATHEMATICAL_FOUNDATION.md`. Contains the exact per-source-batch completion objective, empirical conditional/sequence KL projection, conditional positive-support success bound, local reward-gradient connection, exact BF16/quantized logit-loss decomposition, SFT+teacher-KL mixture-target identity, QDQ/native NLL transfer bound, conditional sequence reward bound with coverage, order/initialization counterexamples, and a claim/evidence/limitations ledger.

The document does not assert global convergence of STE/Adam, GRPO-gradient parity, superiority to recovery QAT, improved behavioral fidelity, or universal economic benefit. Chronology is preserved but its benefit remains unestablished. Frozen global calibration does not suppress vendor dynamic block scaling. Old verifier labels, censoring/horizon differences, finite-prefix coverage and deployment mismatch are explicit limitations.

Evidence anchor: `local_runs/qart-avg4-s42-20261205-a01/report.json` and `independent_audit.json`, not historical greedy scores. MATH500 native gain +2.80 pp over matched BF16-SFT→PTQ decomposes exactly into +2.25 pp BF16-shadow gain and +0.55 pp reduced accuracy gap. The gap-reduction interval includes zero. This supports within-pilot deployment quality, without isolating numerical quantization robustness.

Verification: `python check_qart_mathematics.py --output runs/qart-math-20261205/CPU_CHECKS.json`. Eight CPU algebra/finite-difference/counterexample/evidence checks PASS. Mathematical proofs are in the document; numerical checks are sanity checks, not proofs or new ML experiments. `CPU_CHECKS.json` preserves report/audit hashes and computed decomposition. `git diff --check` passed before completion.

No training source, optimizer, dataset, checkpoint, calibration state, parser or serving config changed. No Modal calls, rentals or GPU submissions were made. Compute/rate/topology/VRAM/eval for a new run: not applicable. This session's GPU cost: $0. Prior app shutdown remains documented in `AVG4_SESSION_REPORT.md`; no fresh cloud-inventory claim is made by this CPU-only session.

Next recommendation: use the bounded claims and exact current objective in the research discussion. No automatic experiment or expanded control matrix is authorized by this document.
