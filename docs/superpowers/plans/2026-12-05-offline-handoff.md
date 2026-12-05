# QART Offline Handoff Implementation Plan

> For agentic workers: execute this bounded packaging plan inline with verification; do not dispatch agents or start training.

**Goal:** Publish the existing QART source and a self-contained offline handoff ZIP, with a small text-report interface for the company agent.

**Architecture:** Keep historical training/serving code unchanged. Add a standard-library-only inventory/report/verification CLI, agent instructions, and a verified artifact build using the locally saved history. GitHub stores source; a public release stores the personally generated research code/data ZIP without weights. Company reports remain local.

**Tech stack:** Python stdlib for company tooling/tests; existing NumPy/PyArrow only for local asset verification; Git/GitHub CLI for publishing.

## Global constraints

- No GPU submission, model download, company access, or modification of the research objective.
- Inspect the installed company environment first; offline modes and local artifact paths; no automatic installation/download.
- Core: accepted RL history + completion-only QDQ/STE replay. Curriculum and KL optional. Preserve masks/order/source hashes.
- Code is currently Modal-bound; mark the company training adapter as pending, never claim end-to-end company training has passed.
- Reports omit weights/full trajectories and secrets; compact report archive <=512 KiB.
- Public repository under the authenticated account, as explicitly requested by the user; scan tracked source/history before push; verify remote commit and release assets after publishing.

## Tasks

- [ ] Add failing stdlib tests for environment inventory, bounded/redacted report export, immutable output folders, and manifest path/hash validation.
- [ ] Implement `company/offline_handoff.py`; run `python -m unittest discover -s tests -p test_offline_handoff.py -v`.
- [ ] Add `AGENTS.md`, `CLAUDE.md`, `company/START_HERE.md`, and a copyable first-task prompt. Document Modal coupling, environment baselines, missing model assets, exact science, and report workflow.
- [ ] Build the transfer ZIP from Git-tracked source plus a whitelisted local asset set. Reconstruct Dev/MATH500 only if byte hashes match the original source metadata. Include data/history/calibration and current reference scores; no weights/optimizer states.
- [ ] Verify ZIP hashes, source revision, history counts, secret scan, and source-only tests. Commit, create public GitHub repository, push code and publish one release.
- [ ] Read remote metadata and compare commit/release asset hashes; give the user repository/release/ZIP links and the first company command. Leave all training stopped.
