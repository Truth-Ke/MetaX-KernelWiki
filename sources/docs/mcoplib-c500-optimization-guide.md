---
id: doc-mcoplib-c500-optimization-guide
title: mcoplib C500 optimization guide
source_category: official-doc
chips: [c500]
tags: [maca, optimization-guide, vectorized-loads, shared-memory-tiling, double-buffering, swizzling, benchmark-suite]
url: https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/Skills/optimized-cuda-kernels/references/c500-optimization-guide.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/mcoplib/Skills/optimized-cuda-kernels/references/c500-optimization-guide.md
---

# mcoplib C500 optimization guide

Pinned at mcoplib `39511c53`:
`Skills/optimized-cuda-kernels/references/c500-optimization-guide.md`.

## Claims recorded by the inventory

- Contains GEMM/attention/quantization case studies with exact shapes and before/after
  bandwidth numbers (e.g. QK-RMSNorm, MoE SwiGLU quant, KV-cache writes).
- Internal inconsistencies: shared memory 64 KB vs 164 KB; HBM bandwidth 1.55 TB/s vs
  2.0 TB/s. Treat these as `source-reported/conflict`, not verified facts.
- Case numbers are useful hypotheses and benchmark targets, not proof on C550.

See `wiki/hardware/c500.md` for the runtime-verified values and the conflict list.
