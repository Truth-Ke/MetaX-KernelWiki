---
id: kernel-gather-scatter
title: Row gather and standalone scatter-add
type: kernel
chips: [c500]
tags: [maca, atomic, cuda-cpp]
confidence: source-reported
reproducibility: snippet
kernel_types: [reduction]
languages: [cuda-cpp]
dtypes: [fp32]
related: [template-kernel-archetypes, pattern-atomic-contention]
sources: [sdk-maca-3-8-2-6]
variants: []
correctness_status: verified
benchmark_status: benchmarked
hardware_validation: verified-on-chip
contracts:
  - contract_id: scatter-add-rows-fp32
    operator: scatter-add
    operator_aliases: [scatter add, index add, scatter_add_rows]
    routes: [cuda-cpp]
    semantics: Zero out[C,D], then add src[T,D] into destination rows selected by int32 idx[T].
    match: {layout: row-major, dtype: fp32, index_dtype: int32, duplicate_indices: allowed}
    fields:
      reference: "np.add.at(out, idx, src) on a freshly zeroed out."
    pending: [output_rows, determinism]
    boundary: Indices lie in [0,C). Accumulation uses FP32. Atomic ordering can vary with duplicates.
---
# Row gather and standalone scatter-add

For gather, assign adjacent lanes to adjacent columns of the selected source
row. For scatter-add, zero the destination first. Use atomics for the general
duplicate case. If a small destination fits in shared memory, combine there
before flushing global atomics. For a single hot row, reduce the whole segment
directly. Use a fixed reduction order if the caller needs bitwise repeatability.

Cover duplicates, a single hot index, untouched output rows and an odd column
count. Compare with `np.add.at` using the contract's tolerance. Round-8
`scatter-add-rows-fp32/run_001` verifies the standalone hybrid dispatch.
See [archetype](../templates/kernel-archetypes.md#gather-and-scatter).

## Worked template

The [FP32 scatter-add template](../../artifacts/templates/standalone-scatter-add/README.md)
was rebuilt on C500, passed the independent reference and KDA benchmark
evidence check, and measured 1.44× on its main workload against its task
baseline. See the [replay record](../../artifacts/templates/standalone-scatter-add/replay-c500/benchmark.json).
