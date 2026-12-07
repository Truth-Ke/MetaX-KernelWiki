---
id: kernel-transpose
title: Standalone tiled 2D transpose
type: kernel
chips: [c500]
tags: [maca, swizzling, cuda-cpp]
confidence: source-reported
reproducibility: snippet
kernel_types: [transpose]
languages: [cuda-cpp]
dtypes: [bf16]
related: [template-kernel-archetypes, technique-swizzling]
sources: [sdk-maca-3-8-2-6]
variants: []
correctness_status: verified
benchmark_status: benchmarked
hardware_validation: verified-on-chip
contracts:
  - contract_id: transpose-2d-bf16
    operator: transpose
    operator_aliases: [transpose 2d, transpose-2d]
    routes: [cuda-cpp]
    semantics: Materialize y[c,r] = x[r,c] in a separate contiguous output.
    match: {layout: row-major, dtype: bf16, rank: 2, mutation: none}
    fields:
      reference: Compare the complete output with x.T.copy() bit for bit.
    pending: [input_shape, vector_alignment]
    boundary: Out-of-place BF16, contiguous 2D. Partial or unaligned tiles use a bounds-checked path.
---
# Standalone tiled 2D transpose

Load rows into a shared tile, synchronize, then exchange row and column indexing
on store. Pad or swizzle the tile so contiguous global writes avoid shared-bank
conflicts. Guard reads and writes independently on partial tiles. A rectangular
input has a different output row stride. A one-row or one-column case is a copy.

Round-6 `transpose-2d/run_001` at metax-eval commit
`2b6e7d508b1be7a29ac9dfcdab5bc0fc6f289560` checked five workloads bit for bit.
Its fast path uses 64×64 tiles and aligned 16-byte vectors. Its fallback uses a
padded tile. See [archetype](../templates/kernel-archetypes.md#transpose-and-layout).
