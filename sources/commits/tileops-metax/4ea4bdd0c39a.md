---
id: commit-tileops-metax-4ea4bdd0c39a
repo: tileops-metax
sha: 4ea4bdd0c39ab2a8b0638e6265ffe52e732b44f5
parents: ["a59b027fc0df380c8a7ebcdda74bc57d093bb753"]
branch: "dev"
date: '2026-10-27T13:52:30'
title: "[Perf][foundry][Attention] Score the first warpgroup's causal diagonal tile at 64 keys in the D128 dense program (#2783)"
url: https://github.com/MetaX-MACA/TileOPs-Metax/commit/4ea4bdd0c39ab2a8b0638e6265ffe52e732b44f5
source_category: upstream-code
chips: [c500]
chips_disposition: family
chips_evidence: ["repo-family: tileops-metax"]
tags: ["maca", "optimization-guide"]
classification: ["kernel-optimization"]
inclusion_reason: "kernel-related: kernel-optimization"
notes_mode: none
body_contract: derived
changed_paths: ["src/tileops/_kernels/attention/gqa/dense.py", "tests/ops/test_gqa.py"]
changed_files_count: 2
changed_paths_complete: true
captured_at: '2026-11-30'
---

# [Perf][foundry][Attention] Score the first warpgroup's causal diagonal tile at 64 keys in the D128 dense program (#2783)

- Repository: `MetaX-MACA/TileOPs-Metax`
- Commit: [`4ea4bdd0c39a`](https://github.com/MetaX-MACA/TileOPs-Metax/commit/4ea4bdd0c39ab2a8b0638e6265ffe52e732b44f5) on branch `dev`
- Author date: `2026-10-27T13:52:30+08:00`
- Classification: `kernel-optimization`
- Inclusion reason: kernel-related: kernel-optimization
- Chip provenance: `family`

## Changed paths

2 path(s), complete list (no truncation).
- `src/tileops/_kernels/attention/gqa/dense.py`
- `tests/ops/test_gqa.py`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
