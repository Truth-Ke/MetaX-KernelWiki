---
id: technique-row-wise-norm-softmax-specialization
title: Row-wise normalization and softmax specialization (VPT, double reduce, uneven lanes)
type: technique
chips: [c500]
tags: [maca, normalization, rmsnorm, layernorm, softmax, reduction, wave-reduction, optimization-guide]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Rows are independent and row lengths are small-to-medium enough for one CTA or one warp."
  - "The numeric range has been checked for single-pass variance cancellation; masked rows have an all-false handling rule."
related:
  - technique-vpt-row-norm-softmax-dispatch
  - technique-ppl-thread-coarsening-patterns
  - kernel-layernorm
  - kernel-rmsnorm
  - technique-wave-reduction
  - pattern-reduction-bottleneck
sources:
  - doc-metax-kernelopt-wiki-operator-notes
  - doc-metax-kernelopt-wiki-torch-pages
evidence_basis: "General patterns extracted from local PPL/Torch normalization and softmax Markdown excerpts; no compilation, test, or measured performance. Specific kernel names/thresholds are isolated in technique-vpt-row-norm-softmax-dispatch."
---

# Row-wise normalization and softmax specialization

Three reusable ideas for row-wise normalization/softmax: distinguish the two
meanings of VPT, reduce memory traffic/synchronization with single-pass double
reduction or single-CTA fast paths, and assign non-divisible dimensions with
non-overlapping uneven lane loads.

## Two meanings of VPT

- **Softmax: VPT independent rows.** Each thread holds `max_val_t[VPT]`,
  `sum_val_t[VPT]`, and `val[VPT*reduce_size]`; outer `j<VPT` indexes
  independent `outer_line` instances and inner `i<reduce_size` strides by
  `outer_stride` along the same reduction row. VPT increases instances per
  thread, not the reduction length.
- **LayerNorm: VPT elements along the reduction dimension.** Each thread holds
  `inputLocal[VPT]` and serially accumulates VPT elements of one row into local
  `sum(x)`/`sum(x^2)`, then joins the block reduction.

Both raise per-thread work and lower thread count, but change different
parallelism, register use, and reduction-tree shape. The source softmax excerpt
`operator-softmax.md:40` writes `val[i * VPT]` as a VPT-element block base;
adding `+j` would overflow, and the real anomaly is that the call is inside the
`j` loop while `index` ignores `j`; treat it as a non-compilable excerpt.

## Single-pass double reduction and cancellation caution

LayerNorm accumulates `sum(x)` and `sum(x^2)` in one loop and reduces both with
one `BlockDoubleReduceSum`, then computes:

```text
mu = sum(x) / n
rsigma = rsqrt(sum(x^2)/n - mu^2 + eps)
```

This reads the input once, but `E[x^2] - E[x]^2` suffers catastrophic
cancellation when the mean is much larger than the variance, the data has a
large offset, or rows are long. The source also gives a `pass1` two-pass
variant (first pass computes mean/variance) as a comparison. On offset-sensitive
data use two passes, higher-precision accumulation, or compare against an fp64
reference. FusedAddLayerNorm fuses Add+LayerNorm into two outputs and performs
`input_0 + input_1` in registers to avoid an intermediate global write (source
description; code excerpt is pseudocode).

## Small-N single CTA / single-wave fast path

The implementation chooses among multiple versions by row length N: a tiny-N
version, a version skipping mean/rstd outputs, a small-N single-CTA/single-wave
fast path, and a general multi-block version. The exact host dispatch order,
kernel names, and thresholds are in `technique-vpt-row-norm-softmax-dispatch`.

The single-CTA/single-wave path covers an entire row in one block, avoiding
cross-block synchronization, global intermediate statistics, and doing the
reduction in registers. It requires the whole row to fit the block's
thread/register/shared resources; otherwise fall back to the multi-block
version. The threshold is an implementation choice, not a universal hardware
constant; recalibrate for the target resources.

## Dimension-specialized warp softmax and uneven lane assignment

When `dim` does not divide the warp/group width, fixed `ceil(dim/width)` leaves
lanes idle or overflows. The source dispatches by dimension (for example
`dim=32/49/64/128`) plus an arbitrary-dimension double variant with
`element_count` and an optional `mask` pointer (default `nullptr`, the masked
softmax path).

General pattern: partition elements into fixed-width groups and map contiguous
ranges or a prefix sum to lanes so each lane gets `floor(dim/S)` or
`ceil(dim/S)` elements, covering `[0, dim)` without overlap. The mapping varies
with warp/group width, per-thread iteration count, and instances per warp. The
MACA 64-lane `dim=49` arithmetic is kept in
`technique-vpt-row-norm-softmax-dispatch`; do not generalize it to every warp
width.

## Limits and validation

- Fit: independent rows with small/medium length that can use one CTA or warp.
- Counterexamples: treating softmax row-VPT as reduction coarsening; using
  single-pass variance on mean>>variance or offset data without validation;
  uneven assignment missing/duplicating elements; forcing single-CTA when the
  row does not fit; ignoring all-masked/all-`-inf` rows in masked softmax.
- Validate `N = 255/256/257/1023/1024/1025`, `dim = 31/32/33/49/64/65/128`,
  compare 1-pass vs 2-pass on offset/long rows against an fp64 reference, and
  check out-of-bounds sentinels and NaN rows.
- Source is local Markdown with paths/hashes/line ranges only; no compile or
  measurement.
