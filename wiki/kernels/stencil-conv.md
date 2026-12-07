---
id: kernel-stencil-conv
title: Standalone direct Conv2d stencil
type: kernel
chips: [c500]
tags: [maca, shared-memory-tiling, cuda-cpp]
confidence: source-reported
reproducibility: snippet
kernel_types: [convolution]
languages: [cuda-cpp]
dtypes: [fp32]
related: [template-kernel-archetypes, technique-shared-memory-tiling, api-mctlass-conv]
sources: [sdk-maca-3-8-2-6]
variants: []
correctness_status: verified
benchmark_status: benchmarked
hardware_validation: verified-on-chip
contracts:
  - contract_id: conv2d-direct-nchw-3x3
    operator: conv2d
    operator_aliases: [convolution, stencil, direct conv]
    routes: [cuda-cpp]
    semantics: NCHW 3x3 cross-correlation, FP32 accumulation, bias, and zero padding.
    match: {layout: NCHW, dtype: fp32, stride: 1, dilation: 1, groups: 1, padding: 1, bias: required}
    fields:
      reference: Shift the input for each weight tap, sum input channels, and add bias.
    pending: [input_shape, output_tile]
    boundary: Contiguous FP32 only. The measured instance has 3x3 weights, stride 1, dilation 1 and groups 1.
---
# Standalone direct Conv2d stencil

Tile the output spatial plane. Cooperatively load the output tile plus its
one-cell halo into shared memory. Use zero for out-of-range loads and guard output
stores on tail tiles. Every thread reaches the tile barrier before valid threads
consume the tile. Reuse input values across neighboring outputs and include the
bias after the FP32 channel sum.

Test a border output and a non-multiple of the tile dimensions. Use asymmetric
weights and nonzero bias so a flipped filter, missing padding, or omitted bias
fails independently. Round-8 `conv2d-3x3-fp32/run_001` measured the tiled path
against the task's scalar SIMT baseline. See [archetype](../templates/kernel-archetypes.md#stencil-and-direct-convolution).

## Worked template

The [FP32 NCHW 3x3 template](../../artifacts/templates/standalone-stencil-conv/README.md)
was rebuilt on C500, passed the independent reference and KDA benchmark
evidence check, and measured 8.36× on its main workload against its task
baseline. See the [replay record](../../artifacts/templates/standalone-stencil-conv/replay-c500/benchmark.json).
