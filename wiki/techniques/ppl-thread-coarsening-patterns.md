---
id: technique-ppl-thread-coarsening-patterns
title: PPL/Torch thread coarsening (thread_capacity ladder, channel/VPT semantics)
type: technique
chips: [c500]
tags: [maca, thread-coarsening, vectorized-loads, reduction, normalization, softmax, optimization-guide]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Per-thread work and vector alignment can be chosen on the host; the reduction/layout semantics are known."
  - "The chosen coarsening is checked against a reference for element coverage and 64-lane reduction/scan masks."
related:
  - technique-thread-coarsening
  - technique-vectorized-loads
  - technique-row-wise-norm-softmax-specialization
  - technique-vpt-row-norm-softmax-dispatch
  - technique-data-movement-operator-patterns
  - kernel-layernorm
  - kernel-rmsnorm
sources:
  - doc-metax-kernelopt-wiki-operator-notes
  - doc-metax-kernelopt-wiki-torch-pages
  - doc-metax-kernel-optimization
evidence_basis: "Local metax_kernelopt_wiki operator pages and Torch notes (Markdown with inline excerpts); design points only, no compile, test, occupancy measurement, or performance."
---

# PPL/Torch thread coarsening (thread_capacity ladder, channel/VPT semantics)

`thread_capacity` byte ladders, channel-dimension coarsening, and VPT are
source-page design variants, not measured optima. Before writing a kernel,
decide whether VPT means independent rows or reduction-dimension elements.

## `thread_capacity` byte ladder and host selection

Concat `opt_16` writes `thread_capacity = 16 / sizeof(T)` and exposes variants:

| Variant | `sizeof(T)` | Alignment | `top_idx` alignment | Use |
|---|---:|---|---|---|
| `opt_1` | any | none | none | general fallback |
| `opt_8` | <=8 | 8 B | 4X | most cases |
| `opt_16` | <=16 | 16 B | 4X | source's preferred path |
| `nhwc16_nopadding_*_int8_opt` | int8 | NHWC 16 ch | no padding | int8 inference |
| `sm_multi_input_padding_opt` | any | unaligned | multi-input + padding | shared-memory staging |

For `sizeof(T)=1` (int8), `opt_16` handles 16 elements/thread; sizeof 2 (half)
handles 8; sizeof 4 (float) handles 4. Host must check pointer alignment and
`sizeof(T)` before selecting; the source warns of possible negative
performance otherwise. `SwishQuant_int8_opt_16` similarly processes 16 int8s
per thread (`index *= 16`, two uint64 reads `ip[0]`, `ip[1]`).

## Channel-dimension coarsening and occupancy trade-off

Resize int8 NHWC: `blockChannel = blockDim.x << 4` (16 channels/thread),
`cid = (threadIdx.x + blockIdx.x*blockDim.x) << 4`, and
`blockWC = blockChannel * blockWidth`. Variant matrix: bilinear NHWC int8
`sm_opt` 16 channels/thread; bilinear NCHW float float4; bilinear NHWC float
float4; nearest NHWC int8 `opt_8x` 8 elements/thread; nearest NCHW float
float4; bilinear NCHW int8 `opt_4x` 4 elements/thread. The source says
`channels_per_piece` controls coarsening and trades against occupancy
(`:92`), and claims 16 channels/thread reduces thread launches ~16x (`:115`);
no performance/occupancy measurement is provided.

## Softmax row-VPT vs LayerNorm reduction-VPT

- **Softmax (row coarsening).** `SoftmaxThreadImpl_opt` declares
  `val[VPT*reduce_size]`, `max_val_t[VPT]`, `sum_val_t[VPT]`; outer loop
  `j<VPT` indexes independent `outer_line` instances (each with its own
  max/sum), inner `i<reduce_size` strides by `outer_stride`. VPT increases the
  number of rows held per thread, not the reduction length. The excerpt's
  `copy_convert<VPT, T, compute_t>(&input[index], &val[i * VPT])` writes a
  VPT-element block base; adding `+j` would overflow. The actual anomaly is that
  it is called repeatedly inside the `j` loop while `index` ignores `j`.
- **LayerNorm (reduction-dimension coarsening).**
  `LayernormForward_fp16_Mutiples_VPT` holds `inputLocal[VPT]` and accumulates
  VPT elements of one row into local sum/sum^2, then calls
  `BlockDoubleReduceSum<float>(loc.x, loc.y)`. VPT increases per-thread work
  along the reduction dimension and changes the partial-sum tree, register
  use, and occupancy.

Always state which semantics a VPT implementation uses: row-parallelism affects
outer parallelism and registers; reduction-VPT affects reduction depth,
synchronization, and 64-lane reduction correctness.

## Reduce thresholds and Torch index coarsening

- **Reduce:** `operator-reduce.md:95` says large data (>=32M) uses
  `ELEMENT_PER_THREAD = 16`; no threshold derivation, small-data setting, or
  measurement is given.
- **Torch IndexKernel:** `torch-index-scatter.md:38-65` shows `nv = nt * vt`,
  `idx = nv * blockIdx.x + tid`, `#pragma unroll` loop `for (i < vt)` computes
  `offsets[3]` (`NARGS=3`) under `if (idx < n)`, and ends each iteration with
  `idx += nt`. Note `:54` says "DivModFast-style division/modulo" but `:55-56`
  actually uses `linear_idx / size0` and `linear_idx % size0`; this is a
  comment/code mismatch.

## Tension with existing guidance and evidence boundary

The source's 16 B/thread ladder is a design point with no scan or measurement.
Public `technique-thread-coarsening` records the older guidance of 2-4
elements per thread or 32+ B/thread and says 16 B/thread reached only ~50-70%
of peak. Keep both; choose 16 B vs 32+ B by A/B on the target shape. Coarsening
reduces block count, changes partial-sum trees, and affects registers/occupancy;
for 64-lane reductions/scans, re-check masks, active lanes, and determinism.
All source material is Markdown with paths, hashes, and line ranges only; no
compiled artifact, test, or performance number.
