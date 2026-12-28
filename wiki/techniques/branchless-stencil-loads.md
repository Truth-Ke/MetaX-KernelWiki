---
id: technique-branchless-stencil-loads
title: Branchless boundary loads for pooling and stencil reductions
type: technique
chips: [c500]
tags: [maca, optimization-guide, vectorized-loads, copy, layout, activation, reduction]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The boundary reduction has an identity value, or a replacement sample is provably inside the legal window and cannot change the result."
  - "The boundary semantics match the reference implementation (identity padding, zero padding, or excluded out-of-range points)."
related:
  - technique-vectorized-loads
  - kernel-stencil-conv
  - pattern-vector-access-boundary-fault
  - technique-stride-and-empty-state-contract
sources:
  - doc-metax-kernelopt-wiki-operator-notes
  - doc-metax-kernel-optimization
evidence_basis: "Local source-repo Markdown description of PPL max pooling (metax_kernelopt_wiki/wiki/operators/operator-pooling.md); static reading only, no compile or C500 run. The source itself states that max/avg methods were not systematically compared."
---

# Branchless boundary loads for pooling and stencil reductions

Replace per-sample bounds predicates and conditional loads with unconditional
loads when the replacement value cannot change the reduction result. This
removes control-dependent memory access in favor of data-dependent reduction,
but it is only valid for reductions with an identity element (or, for max
pooling, a value already inside the sampling window).

## Pattern

The source max-pooling example starts with a per-sample bounds check selecting
`load` or `min_val`; it changes the loop to unconditional `load + max` by
replacing out-of-bounds samples with the center value. In the float4 NHWC
example the accumulator is initialized to `HALF_MIN` and the center coordinates
are clamped:

```text
center_h = clamp(in_h + 1, 0, in_height - 1)
center_w = clamp(in_w + 1, 0, in_width - 1)
```

The kernel-size loop then performs only a load and a max. The center point is
inside the legal sampling window, so replacing an out-of-range sample with it
does not change max.

## Preconditions and specialization

- Make geometry compile-time visible by templating `kernel_h/kernel_w`,
  `stride_h/stride_w`, and `pad_h/pad_w`; the source specializes combinations
  such as `<3,3,1,1,1,1>`, `<3,3,2,2,0,0>`, and `<2,2,2,2,0,0>`.
- The source's `restricted=true` means the kernel center is guaranteed inside
  the input. If the center itself can be out of bounds, choose the reference
  fill value first (identity or zero) instead of blindly using the center.
- The edge-free case `kernel_size=2 && stride=2 && output_size*2 == input_size
  && padding=0` removes all edge branches and allows vectorized row reads and
  writes.
- The host selects variants from shape features: `quad` (square kernel),
  `no_edge`, and `restricted`; large images use one row per thread (TL) and
  small images one tile per thread (TI).

## Limits and counterexamples

- Only max/min-style reductions with a safe replacement qualify. For average
  pooling, out-of-range samples must be excluded from the denominator or
  zeroed before accumulation; replacing them with the center value pollutes
  the mean. The source average-pooling path uses DivModFast, shared memory,
  vectorization, and `*inv_9` for the 3x3 stride-1 case, not center padding.
- Convolution must preserve its zero-padding semantics; do not use edge
  clamping or center values as a substitute.
- The source explicitly says the max/avg trade-off was not systematically
  compared. The "compiler interleaves lds/max/arrive" statement is source
  documentation, not a measured result here.
- Non-aligned float4 NHWC paths still need alignment and tail handling; see
  `technique-vectorized-loads`.
