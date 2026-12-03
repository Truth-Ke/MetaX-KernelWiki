---
id: commit-tileops-metax-e050efb18edc
repo: tileops-metax
sha: e050efb18edc5c7a4fcf947d35fa1569baae3cdc
parents: ["364cb2a639496be51907d3d55afd47703cc50864"]
branch: "dev"
date: '2026-11-05T14:01:11'
title: "[Perf][foundry][Elementwise] Run unary launches held in L2 as one wave when the body is a few single instructions (#2829)"
url: https://github.com/MetaX-MACA/TileOPs-Metax/commit/e050efb18edc5c7a4fcf947d35fa1569baae3cdc
source_category: upstream-code
chips: [c500]
chips_disposition: family
chips_evidence: ["repo-family: tileops-metax"]
tags: ["maca", "optimization-guide"]
classification: ["kernel-optimization"]
inclusion_reason: "kernel-related: kernel-optimization"
notes_mode: none
body_contract: derived
changed_paths: ["src/tileops/_kernels/elementwise/_base.py", "src/tileops/_kernels/elementwise/_op_body.py", "src/tileops/_kernels/elementwise/_policy.py", "src/tileops/_kernels/elementwise/activations.py", "tests/ops/test_activation.py", "tests/ops/test_logical.py", "workloads/elementwise.py"]
changed_files_count: 7
changed_paths_complete: true
captured_at: '2026-11-30'
---

# [Perf][foundry][Elementwise] Run unary launches held in L2 as one wave when the body is a few single instructions (#2829)

- Repository: `MetaX-MACA/TileOPs-Metax`
- Commit: [`e050efb18edc`](https://github.com/MetaX-MACA/TileOPs-Metax/commit/e050efb18edc5c7a4fcf947d35fa1569baae3cdc) on branch `dev`
- Author date: `2026-11-05T14:01:11+08:00`
- Classification: `kernel-optimization`
- Inclusion reason: kernel-related: kernel-optimization
- Chip provenance: `family`

## Changed paths

7 path(s), complete list (no truncation).
- `src/tileops/_kernels/elementwise/_base.py`
- `src/tileops/_kernels/elementwise/_op_body.py`
- `src/tileops/_kernels/elementwise/_policy.py`
- `src/tileops/_kernels/elementwise/activations.py`
- `tests/ops/test_activation.py`
- `tests/ops/test_logical.py`
- `workloads/elementwise.py`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
