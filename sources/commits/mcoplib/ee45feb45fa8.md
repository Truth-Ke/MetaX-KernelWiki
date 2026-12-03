---
id: commit-mcoplib-ee45feb45fa8
repo: mcoplib
sha: ee45feb45fa8b310399050902fb548f92de4187c
parents: ["fc72432c71b37304bf3faabcc5eb89242f248304"]
branch: "main"
date: '2026-04-22T17:48:58'
title: "update topk_softmax optimize"
url: https://github.com/MetaX-MACA/mcoplib/commit/ee45feb45fa8b310399050902fb548f92de4187c
source_category: upstream-code
chips: [c500, c550]
chips_disposition: family
chips_evidence: ["repo-family: mcoplib"]
tags: ["maca", "optimization-guide"]
classification: ["kernel-optimization"]
inclusion_reason: "kernel-related: kernel-optimization"
notes_mode: none
body_contract: derived
changed_paths: ["op/vllm/moe/topk_softmax_kernels.cu"]
changed_files_count: 1
changed_paths_complete: true
captured_at: '2026-11-30'
---

# update topk_softmax optimize

- Repository: `MetaX-MACA/mcoplib`
- Commit: [`ee45feb45fa8`](https://github.com/MetaX-MACA/mcoplib/commit/ee45feb45fa8b310399050902fb548f92de4187c) on branch `main`
- Author date: `2026-04-22T17:48:58+08:00`
- Classification: `kernel-optimization`
- Inclusion reason: kernel-related: kernel-optimization
- Chip provenance: `family`

## Changed paths

1 path(s), complete list (no truncation).
- `op/vllm/moe/topk_softmax_kernels.cu`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
