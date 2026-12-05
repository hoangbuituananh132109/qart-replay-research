# Saved evaluation outputs, repetition, scoring and the proposed longer eval

Date:2026-12-05, Asia/Bangkok. Scope: existing outputs plus CPU-only parsing.
No new model generation, GPU submission, checkpoint change or training occurred.

## Confirmed findings

Old native eval: vLLM0.33, greedy temperature0, seed42, max_tokens3072,
max_model_len4096, max_num_seqs500, natural EOS. The16384 value in the server
command is **max_num_batched_tokens**, not per-response output length.
Fourteen native variants x Dev256/MATH500 were inspected (10584 responses),
plus original HF C0/final-RL evals (1512 responses). All28 native Parquet
SHA-256 receipts, saved score totals, unique prompt IDs and streamed token
counts match. No saved API errors or duplicate/omitted questions were found.

MATH500:

| Variant | Existing boxed-only correct/500 | Hits3072 cap | Cap cases with repetition flag | Missing boxed answer | Extra matches under no-box parser sensitivity |
|---|---:|---:|---:|---:|---:|
| Original BF16 C0 |317|10|8|45|20|
| C0 PTQ NVFP4 |292|22|20|69|21|
| RL BF16 final |347|5|3|20|7|
| RL final -> PTQ NVFP4 |300|24|15|55|15|
| Old-runtime BF16 SFT |349|5|2|23|11|
| Old-runtime BF16 SFT -> PTQ |304|12|9|36|13|
| Matched BF16 SFT |347|8|7|23|9|
| Matched BF16 SFT -> PTQ |294|16|11|49|20|
| QAT replay learned BF16, QDQ off |347|8|6|23|8|
| QAT replay NVFP4 |326|13|10|26|5|
| Recovery QAT learned BF16 |351|8|7|17|5|
| Recovery QAT NVFP4 |321|10|9|29|8|
| Replay SFT+KL learned BF16, QDQ off |357|7|5|17|6|
| Replay SFT+KL NVFP4 |331|17|13|28|3|

Every MATH500 cap-hit response in this table was scored wrong. Repetition is
a descriptive heuristic: either an exact suffix period1..128 copied >=4times
covering >=128tokens, or duplicate32gram fraction>=30% with at least4copies
and response length>=256. It is not an LLM judge, reasoning-quality label,
complete repetition detector, or new stopping/scoring rule.

Manual examples confirm pathological loops:
- RL-PTQ math500-15 repeatedly writes the same complex-number expression.
- RL-PTQ math500-109 alternates equivalent sine/cosine substitutions.
- KL learned-BF16 math500-445 repeats the same tangent equation dozens of times.
- Unflagged capped outputs also include unbounded enumeration: replay
  math500-220 concerns a3-mile journey but continues calculating milk loss
  beyond mile27. So a missing repetition flag does not establish useful reasoning.
- Some uncapped outputs generate additional Problem/Solution pairs after an
  answer. Longer ceilings can prolong these behaviors instead of repairing them.

## How much of score disagreement is cap/repetition-related?

| MATH500 pair | Correctness flips | Either side capped | Neither capped nor repetition-flagged | Median common prefix before first divergence, among flips |
|---|---:|---:|---:|---:|
| C0 BF16 vs C0 PTQ |107|7|98|10tokens|
| RL BF16 vs RL PTQ |111|7|103|10tokens|
| Replay NVFP4 vs replay+KL NVFP4 |97|7|90|14tokens|
| Same C0 checkpoint: HF vs native BF16 |43|1|42|77tokens|
| Same final RL checkpoint: HF vs native BF16 |40|1|38|80.5tokens|

For the final RL checkpoint, HF and vLLM both score347/500, but20 questions
change wrong->right and20 change right->wrong. Equal aggregate score does not
show identical outputs. These are different runtimes/hardware/batching, not
repeated measurements of the same unchanged vLLM server. No same-server
repeated-eval variance was measured, so scheduling is not established as the
specific cause. vLLM documents that default serving is not guaranteed
reproducible: https://docs.vllm.ai/en/stable/usage/reproducibility/ .

The old/new trained replay arms have different weights. Their97 flips are
not themselves evidence of evaluator nondeterminism. Most disagreement is
not solely explained by responses ending at3072tokens.

## A scoring limitation: mathematical answers versus boxed formatting

The original `qart.core.verify_answer` explicitly rejects responses without
a complete boxed/fbox answer, then grades the last complete box. This was
consistent across arms and also used for RL rewards, but it mixes mathematical
correctness with compliance to the requested answer format. It should have
been qualified when interpreting the scores as mathematical capability.

Example: RL-PTQ math500-3 correctly ends with "the number ... is9" but receives
zero because the9 is not boxed. Another response gives42inches without a box.
Math-Verify supports plain expressions as well as LaTeX:
https://github.com/huggingface/Math-Verify .

CPU audit, no generation:668 no-box failures across14variants and both splits
were parsed with pinned math-verify0.9.0, latex2sympy2_extended1.11.0,
sympy1.14.0. Gold remains the original last boxed gold; predictions use the
library's LatexExtractionConfig+ExprExtractionConfig defaults on the full
saved response. No custom last-number heuristic or model-specific rule was
introduced. The raw parsed expressions, per-record text hashes, cap/loop flags
and errors are retained. All668 calls completed; no audit exceptions.

The last table column is **parser sensitivity**, not replacement primary
scores or proof that every extracted match is a valid final answer. A parser
can still select an intermediate expression, especially in a degenerate output.
Preserve original results and validate a standard full-response scoring protocol
before declaring new benchmark scores.

For scale of this sensitivity only:
- RL BF16347->354 and RL-PTQ300->315.
- Replay NVFP4326->331 and replay+KL331->334.
- Replay-versus-RL-PTQ difference26questions becomes16under this fallback.
- Replay+KL versus replay difference5 becomes3.

These are existing-response analyses, not new inference. They show that some
apparent quantization/recovery benefit includes improved answer formatting;
the current data do not isolate pure mathematical reasoning improvement.
Both points can be scientifically relevant, but must be separated.

## Why simply requesting16k is not a neutral change here

Exact saved checkpoint config has max_position_embeddings4096,
rope_parameters={rope_theta:10000,rope_type:default}, no rope_scaling.
The pinned public checkpoint is Qwen/Qwen2.5-Math-1.5B revision
4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2.

Context includes prompt+completion. The longest saved MATH500 prompt is814
tokens; Dev max863. A16,384-output allowance would require at least17,247
total tokens across these fixtures. Changing just vLLM max_model_len or an
allow-long-context environment variable does not validate RoPE extrapolation.
Do not silently extend this4k model and attribute any change to QAT or KL.

For this model, a clean maximal native-context allowance is
`max_tokens = 4096 - len(prompt_token_ids)` per question, natural EOS retained.
That is a separate eval protocol from the old common3072ceiling. A16k-output
test can be labeled as context extrapolation and matched across all compared
arms, or used when the next experiment selects a native long-context model.
No context-extension implementation or run is authorized by this audit.

## Proposed avg@4 protocol, not executed

User's requested avg@4 is a useful next measure of sampled pass@1:

    avg@4 = sum(correct(question i, sample j), i=1..N, j=1..4) / (4*N)

It is different from pass@4, which counts whether any of the4 samples succeeds.
Four identical greedy decodes are not four independent policy samples.

Suggested fixed protocol for discussion:
- temperature1.0/top_p1.0/no top-k truncation, matching the original RL
  collection sampling distribution;4distinct pre-fixed per-question seeds,
  identical seed map and decoding settings across all compared checkpoints.
- Same prompts, tokenizer, pinned vLLM/GPU family, scorer and context policy.
  Report each replicate score, avg@4, prompt-cluster uncertainty, natural-EOS
  lengths, cap rates, repetition flags and no-box/parse failures.
- Keep the old greedy scores as a separate table. Do not compare one arm's
  new sampled avg@4 with another arm's old greedy result.
- Load each model once and generate all4replicates during that load session;
  no ignore_eos/forced full-length output or repetition-penalty tuning.
- Include a small repeated-greedy control on frozen prompts during the same
  load session to measure actual repeatability. Batch-invariant mode is a
  possible tool, but its exact NVFP4 backend compatibility is not verified;
  do not promise a universal environment-variable fix.
- Freeze a standard full-response answer parser before new generation, and
  preserve boxed-format compliance as a separate metric.

Avg@4 measures a different estimand and can reduce sampling uncertainty;
it does not guarantee a higher score, eliminate runtime differences, or make
outputs beyond this model's native context scientifically neutral.

## Artifacts and next decision

Sources/scripts:
- `audit_eval_outputs.py`
- `modal_eval_format_audit.py` (CPU function only; no GPU/model volume)
- `local_runs/eval_output_audit_20261205.json` (all variants, paired flips, excerpts)
- `local_runs/eval_output_integrity_20261205.json` (28Parquet integrity PASS)
- `local_runs/eval_format_audit_cpu_20261205.json` (all668 parser records)
- `local_runs/eval_format_audit_cpu_20261205.log`

CPU app ap-AjZlEm4AuiJTR3cy9nIDcJ completed; parsing took33.11seconds.
No GPU was started. Before another inference run, decide the context-validity
track and freeze the scoring protocol. Do not retrain to remedy an evaluation
definition problem. Existing scientific scores and training verifier unchanged.
