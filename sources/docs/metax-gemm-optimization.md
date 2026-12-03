---
id: doc-metax-gemm-optimization
title: MACA GEMM optimization notes
source_category: guide
chips: [c500]
tags: [maca, gemm, optimization-guide, mma, shared-memory-tiling, double-buffering, split-k, swizzling]
url: local:metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/optimize/gemm-optimization.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/optimize/gemm-optimization.md
---

# MACA GEMM optimization notes

Source: `metax_kernelopt_wiki/wiki/optimize/gemm-optimization.md`.

Covers MMA instruction mapping, memory optimization, split-K and McSim. It does **not**
contain the GEMM case-study numbers; those live in `doc-mcoplib-c500-optimization-guide`
(and the C600 guide for C600-U). Treat them as source-reported until reproduced on the
target chip/SDK.

Use with `wiki/kernels/grouped-gemm.md`, `technique-shared-memory-tiling`,
`technique-double-buffering` and `technique-split-k`.
