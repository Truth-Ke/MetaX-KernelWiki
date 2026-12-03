---
id: commit-mcoplib-ffedb5c11a1c
repo: mcoplib
sha: ffedb5c11a1c02bba94de41cc61cdc20200c3999
parents: ["74deb608248c3b72f8070a4f1713b41f30be373e"]
branch: "main"
date: '2026-06-11T11:06:33'
title: "bugfix for kernel trap topk op"
url: https://github.com/MetaX-MACA/mcoplib/commit/ffedb5c11a1c02bba94de41cc61cdc20200c3999
source_category: upstream-code
chips: [c500, c550]
chips_disposition: family
chips_evidence: ["repo-family: mcoplib"]
tags: ["maca", "debugging"]
classification: ["correctness-fix"]
inclusion_reason: "kernel-related: correctness-fix"
notes_mode: none
body_contract: derived
changed_paths: ["op/sglang/csrc/elementwise/topk.cu"]
changed_files_count: 1
changed_paths_complete: true
captured_at: '2026-11-30'
---

# bugfix for kernel trap topk op

- Repository: `MetaX-MACA/mcoplib`
- Commit: [`ffedb5c11a1c`](https://github.com/MetaX-MACA/mcoplib/commit/ffedb5c11a1c02bba94de41cc61cdc20200c3999) on branch `main`
- Author date: `2026-06-11T11:06:33+08:00`
- Classification: `correctness-fix`
- Inclusion reason: kernel-related: correctness-fix
- Chip provenance: `family`

## Changed paths

1 path(s), complete list (no truncation).
- `op/sglang/csrc/elementwise/topk.cu`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
