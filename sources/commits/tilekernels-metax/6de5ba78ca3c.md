---
id: commit-tilekernels-metax-6de5ba78ca3c
repo: tilekernels-metax
sha: 6de5ba78ca3c32e961b5b6d6fa302491701b8ed1
parents: ["ce6e9104401b7c3bde80cb83f9ea549955d20f64"]
branch: "dev"
date: '2026-04-29T15:15:06'
title: "[MetaXGPU][test] fix precision issue in swiglu_forward_and_per_token_cast_kernel.py (#3)"
url: https://github.com/MetaX-MACA/TileKernels-Metax/commit/6de5ba78ca3c32e961b5b6d6fa302491701b8ed1
source_category: upstream-code
chips: [unknown]
chips_disposition: unknown
chips_evidence: []
tags: ["maca", "tilelang", "porting", "debugging"]
classification: ["correctness-fix", "hardware-adaptation"]
inclusion_reason: "kernel-related: correctness-fix, hardware-adaptation"
notes_mode: none
body_contract: derived
changed_paths: ["tile_kernels/moe/get_fused_mapping_kernel.py", "tile_kernels/quant/swiglu_forward_and_per_token_cast_kernel.py"]
changed_files_count: 2
changed_paths_complete: true
captured_at: '2026-11-30'
---

# [MetaXGPU][test] fix precision issue in swiglu_forward_and_per_token_cast_kernel.py (#3)

- Repository: `MetaX-MACA/TileKernels-Metax`
- Commit: [`6de5ba78ca3c`](https://github.com/MetaX-MACA/TileKernels-Metax/commit/6de5ba78ca3c32e961b5b6d6fa302491701b8ed1) on branch `dev`
- Author date: `2026-04-29T15:15:06+08:00`
- Classification: `correctness-fix, hardware-adaptation`
- Inclusion reason: kernel-related: correctness-fix, hardware-adaptation
- Chip provenance: `unknown`

## Changed paths

2 path(s), complete list (no truncation).
- `tile_kernels/moe/get_fused_mapping_kernel.py`
- `tile_kernels/quant/swiglu_forward_and_per_token_cast_kernel.py`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
