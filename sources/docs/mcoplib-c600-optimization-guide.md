---
id: doc-mcoplib-c600-optimization-guide
title: mcoplib C600 optimization guide
source_category: official-doc
chips: [c600u]
tags: [maca, optimization-guide, fp8, quantization, vectorized-loads, benchmark-suite]
url: https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/Skills/optimized-cuda-kernels/references/c600-optimization-guide.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/mcoplib/Skills/optimized-cuda-kernels/references/c600-optimization-guide.md
---

# mcoplib C600 optimization guide

Pinned at mcoplib `39511c53`. This is **not** a C550 specification.

The inventory records C600-U cases (QK-RMSNorm 285->929 GB/s, MoE SwiGLU 101->593 GB/s,
store KV 10->569/331->940 GB/s, reshape/cache 210->647 GB/s, scale quant 974->1092 GB/s)
and parameters such as 128 KB/AP and 2 MB L2. These are C600-U claims only.

Do not copy C600-U numbers into C500/C550 pages.
