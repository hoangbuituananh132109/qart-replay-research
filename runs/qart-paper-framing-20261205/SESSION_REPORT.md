# QART paper motivation and core method — editorial session

Date: 2026-12-05, Asia/Bangkok. Scope: rewrite the paper's motivation and method using the existing mathematical formulation; RL trajectory reuse is central, curriculum and KL optional. **No additional GPU work.**

Artifacts: canonical Vietnamese framing `QART_METHOD_AND_MOTIVATION.md`, English paper draft `paper/QART_MOTIVATION_AND_METHOD.md`, and updated README/live-state pointers. Prior method prose is preserved in Git commit `129303c`; existing reports and raw evidence were not rewritten. One missing LaTeX backslash in the mathematical foundation was corrected, with no mathematical change.

The core is verifier-accepted historical BF16 RL completions, completion-only supervised loss through target QDQ, vendor STE, and export retaining the quantization state. Chronological ordering is the existing reference schedule; its curriculum benefit is unproven. Final-teacher KL is an extension with added teacher-scoring cost. From-origin initialization is the primary pilot choice; final-init recovery remains a valid comparator.

Primary evidence remains the standard-parser, temperature1, context4k, avg@4 run `qart-avg4-s42-20261205-a01`. Core NVFP4 MATH50043.35% versus matched BF16 replay-SFT→PTQ40.55% and final RL→PTQ38.25%; final-init recovery43.40% is reported explicitly. Optional-KL44.95% is not substituted for the base method. Better native task quality is not presented as an isolated reduction in numerical quantization error, a curriculum result, a novelty proof, or a cost-dominance result.

References were checked against primary sources: Replay, Don't Resample v2 (2611.24059v2), NVIDIA QAD v3 (2601.20088v3), and the ModelOpt QAT/QAD guide. No fabricated BibTeX, unverified paper-performance numbers, or systematic novelty claim was added.

Verification: reread the draft against the existing objective, math and current evaluation report; CPU `python check_qart_mathematics.py` checks existing algebra/evidence; `git diff --check`. No new unit tests are required for this prose revision. No training code, parser, dataset, optimizer, quantizer, calibration, checkpoint, or serving argument changed. No Modal call, model download or GPU submission. New GPU cost: $0; no fresh cloud-inventory claim.
