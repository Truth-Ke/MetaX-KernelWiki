---
id: commit-tileops-metax-ca35eb6dedd7
repo: tileops-metax
sha: ca35eb6dedd750f057dd08b50933945922dba185
parents: ["0c447818aed0523ac2f55dad4737e3d1a0ddecbe"]
branch: "dev"
date: '2026-10-26T22:46:08'
title: "[Perf][Ops] Decide call-tensor staging in the plan, keyed by each tensor's alignment (#2778)"
url: https://github.com/MetaX-MACA/TileOPs-Metax/commit/ca35eb6dedd750f057dd08b50933945922dba185
source_category: upstream-code
chips: [c500]
chips_disposition: family
chips_evidence: ["repo-family: tileops-metax"]
tags: ["maca", "optimization-guide"]
classification: ["kernel-optimization"]
inclusion_reason: "kernel-related: kernel-optimization"
notes_mode: none
body_contract: derived
changed_paths: ["src/tileops/_ops/_signature_codegen.py", "src/tileops/_ops/op_base.py"]
changed_files_count: 2
changed_paths_complete: true
captured_at: '2026-11-30'
---

# [Perf][Ops] Decide call-tensor staging in the plan, keyed by each tensor's alignment (#2778)

- Repository: `MetaX-MACA/TileOPs-Metax`
- Commit: [`ca35eb6dedd7`](https://github.com/MetaX-MACA/TileOPs-Metax/commit/ca35eb6dedd750f057dd08b50933945922dba185) on branch `dev`
- Author date: `2026-10-26T22:46:08+08:00`
- Classification: `kernel-optimization`
- Inclusion reason: kernel-related: kernel-optimization
- Chip provenance: `family`

## Changed paths

2 path(s), complete list (no truncation).
- `src/tileops/_ops/_signature_codegen.py`
- `src/tileops/_ops/op_base.py`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
