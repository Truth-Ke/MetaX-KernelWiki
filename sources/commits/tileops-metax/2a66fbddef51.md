---
id: commit-tileops-metax-2a66fbddef51
repo: tileops-metax
sha: 2a66fbddef51ff212e789a33a235c6f4ef960142
parents: ["db40038df3c30354bea695c1e765ba650238e5f5"]
branch: "dev"
date: '2026-11-02T13:21:39'
title: "[Perf][foundry][Attention] Overlap the WS decode softmax with its matrix products where a CTA streams alone (#2817)"
url: https://github.com/MetaX-MACA/TileOPs-Metax/commit/2a66fbddef51ff212e789a33a235c6f4ef960142
source_category: upstream-code
chips: [c500]
chips_disposition: family
chips_evidence: ["repo-family: tileops-metax"]
tags: ["maca", "optimization-guide"]
classification: ["kernel-optimization"]
inclusion_reason: "kernel-related: kernel-optimization"
notes_mode: none
body_contract: derived
changed_paths: ["src/tileops/_kernels/attention/gqa/decode_ws.py", "tests/kernels/test_gqa_decode_ws.py", "tests/ops/test_gqa.py"]
changed_files_count: 3
changed_paths_complete: true
captured_at: '2026-11-30'
---

# [Perf][foundry][Attention] Overlap the WS decode softmax with its matrix products where a CTA streams alone (#2817)

- Repository: `MetaX-MACA/TileOPs-Metax`
- Commit: [`2a66fbddef51`](https://github.com/MetaX-MACA/TileOPs-Metax/commit/2a66fbddef51ff212e789a33a235c6f4ef960142) on branch `dev`
- Author date: `2026-11-02T13:21:39+08:00`
- Classification: `kernel-optimization`
- Inclusion reason: kernel-related: kernel-optimization
- Chip provenance: `family`

## Changed paths

3 path(s), complete list (no truncation).
- `src/tileops/_kernels/attention/gqa/decode_ws.py`
- `tests/kernels/test_gqa_decode_ws.py`
- `tests/ops/test_gqa.py`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
