---
id: doc-metax-kernel-optimization
title: MACA kernel optimization checklist
source_category: guide
chips: [c500]
tags: [maca, optimization-guide, occupancy-tuning, vectorized-loads, coalescing, shared-memory-tiling, bank-conflict-avoidance, thread-coarsening]
url: local:metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md
---

# MACA kernel optimization checklist

Source: `metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md`.

Covers occupancy, thread coarsening, vectorized access, bank conflicts, DivModFast,
unconditional loads for pooling, host-side scale precomputation and template
specialization.

Key constraints recorded there:

- Occupancy formula `min(floor(2048/mtreg), floor(800/streg))`.
- Recommended >=8 active warps/AP (25% occupancy).
- GVM buffer <=12 normal, 13-16 congested, >=17 severe.
- BSM has 16 entries and two channels; `sts` cannot issue on consecutive cycles.
- Block size >=512 recommended for elementwise kernels (128 gives only 2 warps).

These are source-reported/experience claims; re-measure before treating as hard limits.
