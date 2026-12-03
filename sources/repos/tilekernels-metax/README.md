---
id: repo-tilekernels-readme
repo: MetaX-MACA/TileKernels-Metax
repo_sha: 0266ab740980de7dc03a828b8259cd73d100c2eb
title: TileKernels-Metax README
source_category: repo-doc
chips: [unknown]
tags: [tilelang, moe, gating, quantization, fp8, fp4, transpose, engram, mhc]
url: https://github.com/MetaX-MACA/TileKernels-Metax/blob/0266ab740980de7dc03a828b8259cd73d100c2eb/README.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/TileKernels-Metax/README.md
---

# TileKernels-Metax README

TileLang kernel library focused on MoE gating/routing, FP8/FP4 quantization, transpose,
Engram and mHC.

README claims NVIDIA SM90/SM100 and CUDA 13.1. MetaX evidence is partial: dual MetaX
copyright, "Modified by MetaX" headers on 9 files, a MetaXGPU mHC commit, vector-width
switch when target.kind=="maca", and warp_size=64 in Engram/fused mapping. No mxcc,
mctlass, USE_MACA or CI evidence.

Treat as algorithm/TileLang reference plus ported fragments, not a validated MACA path.
