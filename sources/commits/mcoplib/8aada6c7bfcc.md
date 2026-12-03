---
id: commit-mcoplib-8aada6c7bfcc
repo: mcoplib
sha: 8aada6c7bfcc4b2348f60d6fcbd171845797c17f
parents: ["0e7e645845f8aa660be0f176ea2c718102535411"]
branch: "main"
date: '2026-01-30T17:12:49'
title: "bugfix for glm moe acc error"
url: https://github.com/MetaX-MACA/mcoplib/commit/8aada6c7bfcc4b2348f60d6fcbd171845797c17f
source_category: upstream-code
chips: [c500, c550]
chips_disposition: family
chips_evidence: ["repo-family: mcoplib"]
tags: ["maca", "debugging"]
classification: ["correctness-fix"]
inclusion_reason: "kernel-related: correctness-fix"
notes_mode: none
body_contract: derived
changed_paths: ["kernel/fused_moe_gate.cuh", "op/moe_fused_gate_opt.cu"]
changed_files_count: 2
changed_paths_complete: true
captured_at: '2026-11-30'
---

# bugfix for glm moe acc error

- Repository: `MetaX-MACA/mcoplib`
- Commit: [`8aada6c7bfcc`](https://github.com/MetaX-MACA/mcoplib/commit/8aada6c7bfcc4b2348f60d6fcbd171845797c17f) on branch `main`
- Author date: `2026-01-30T17:12:49+08:00`
- Classification: `correctness-fix`
- Inclusion reason: kernel-related: correctness-fix
- Chip provenance: `family`

## Changed paths

2 path(s), complete list (no truncation).
- `kernel/fused_moe_gate.cuh`
- `op/moe_fused_gate_opt.cu`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
