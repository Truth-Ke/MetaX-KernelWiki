---
id: commit-mcoplib-b239d1ad3bcd
repo: mcoplib
sha: b239d1ad3bcd373826ff8d469b8b388230497157
parents: ["2c1786829cdbfddc9ad58d4113b3df6e9f41b763"]
branch: "main"
date: '2025-12-26T15:56:35'
title: "fixfor lora moe model error"
url: https://github.com/MetaX-MACA/mcoplib/commit/b239d1ad3bcd373826ff8d469b8b388230497157
source_category: upstream-code
chips: [c500, c550]
chips_disposition: family
chips_evidence: ["repo-family: mcoplib"]
tags: ["maca", "debugging"]
classification: ["correctness-fix"]
inclusion_reason: "kernel-related: correctness-fix"
notes_mode: none
body_contract: derived
changed_paths: ["op/vllm/moe/moe_lora_align_sum_kernels.cu"]
changed_files_count: 1
changed_paths_complete: true
captured_at: '2026-11-30'
---

# fixfor lora moe model error

- Repository: `MetaX-MACA/mcoplib`
- Commit: [`b239d1ad3bcd`](https://github.com/MetaX-MACA/mcoplib/commit/b239d1ad3bcd373826ff8d469b8b388230497157) on branch `main`
- Author date: `2025-12-26T15:56:35+08:00`
- Classification: `correctness-fix`
- Inclusion reason: kernel-related: correctness-fix
- Chip provenance: `family`

## Changed paths

1 path(s), complete list (no truncation).
- `op/vllm/moe/moe_lora_align_sum_kernels.cu`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
