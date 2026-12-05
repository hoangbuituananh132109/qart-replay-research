# QART offline company handoff

2026-12-05, Asia/Bangkok. User requests code publication and gradual delegation
of local execution to Claude/DeepSeek on an offline company machine. User explicitly
requests a **public repository**. No company access or new GPU experiment.

Source repository: https://github.com/hoangbuituananh132109/qart-replay-research
Release tag: `handoff-2026-12-05`.

Added agent contracts, Vietnamese START_HERE/first-task prompt, a Python-stdlib
inventory/report/manifest utility, and five tests. Root collector requirements are
distinguished from matched QAT/runtime packages. Modal hardcoded paths and gates
are documented; no claim that the current trainer runs unchanged at the company.

Verification before source commit: five handoff tests PASS; eight existing
mathematics/evidence checks PASS; bounded real reference report is11,899bytes;
local inventory smoke report is1,042bytes. Tests cover no spawned process by
default, aggregate-count preservation, omission of raw outputs/weights, credential
redaction, immutable report directories, tampering/traversal, and broken-run logs.
No real model forward/backward or GPU allocation was performed.

The offline ZIP is built from the exact committed source plus a whitelisted set
of personally generated research assets: fixed train/dev/MATH500, full original
3200rollouts/logprobs, replay/calibration manifests, and current reference scores.
Dev/MATH500 reconstructed from saved scored rows match the original prepared-data
byte SHA-256 exactly. The release build receipt records source commit, file count,
dataset/history audits and archive SHA-256; HANDOFF_MANIFEST covers every payload
file. No weights/optimizer/RNG tensor files are bundled.

Common credential-pattern scan before push:123working files and188historical Git
blobs scanned, zero findings; values were never printed. Full original evidence
remains local/Modal. Company report export has no network uploader, omits bulky
raw data and limits the report ZIP to512KiB. Redaction covers common credential
patterns; the company agent reviews the generated report before user transfer.

Next company task: read instructions, verify ZIP, inventory existing environment
and operator-provided model paths, then return the small report plus an assessment
of required path/API migration. No training in that first task. Research framing,
trajectory order/masks and current evaluation protocol remain fixed.
