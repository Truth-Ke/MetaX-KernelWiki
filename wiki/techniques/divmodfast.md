---
id: technique-divmodfast
title: DivModFast constant integer division (host precompute, umulhi, shift)
type: technique
chips: [c500]
tags: [maca, optimization-guide, fast-math, copy, layout]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The divisor is fixed for a kernel launch (tensor width, inner_dim, channel count) and the index is a non-negative 32-bit integer."
  - "The target has a working `__umulhi` with 32-bit unsigned multiply semantics."
related:
  - technique-data-movement-operator-patterns
  - technique-host-device-geometry-parity
  - technique-vectorized-loads
sources:
  - doc-metax-kernel-optimization
  - doc-metax-kernelopt-wiki-operator-optimization
  - doc-metax-kernelopt-wiki-operator-notes
evidence_basis: "Local metax_kernelopt_wiki Markdown (kernel-optimization.md, operator-optimization.md, operator pages); documentation and inline excerpts only, no assembly count, compile, or runtime measurement."
---

# DivModFast constant integer division (host precompute, umulhi, shift)

When the divisor is fixed for a kernel launch, replace runtime `/` and `%`
with a host-precomputed multiplier plus one high multiply and shift on device.

## Algorithm and invariants

The source gives the following structure (references the Granlund-Montgomery
`divcnst-pldi94` algorithm):

```text
constructor:
  d_ = (d == 0) ? 1 : d
  l_ = ceil(log2(d_))                 // smallest l_ with (1U << l_) >= d_
  m_ = ((2^32) * ((1 << l_) - d_)) / d_ + 1   // compute in 64-bit, truncate to uint32

div(idx):
  tm = __umulhi(m_, idx)
  return (tm + idx) >> l_

mod(idx):
  return idx - d_ * div(idx)

divmod(idx, quo, rem):
  quo = div(idx)
  rem = idx - quo * d_
```

Assumptions: divisor is a compile-time/launch-time constant, index is a
non-negative 32-bit integer, and `__umulhi` matches the expected 32-bit
multiply semantics. The source does not provide a complete boundary proof for
these assumptions.

## Host precomputation and chained coordinate decoding

Construct `DivModFast(divisor)` on the host and pass it by value as a kernel
parameter (`operator-optimization.md:62`). Source examples:

- One-dimensional to two-dimensional: Concat `opt_16` calls
  `num_elems_inner_fast.divmod(gstart, outer_idx, inner_idx)` and derives
  `top_idx` from the coordinates.
- Chained multi-dimensional: Transpose naive uses `idx / w` and `idx % w`
  (~20 instructions each in the source note); `middle_trans_opt` chains two
  DivModFast instances (`stride0`, `stride1`) to decode `out_inner`,
  `out_height`, `out_width`.
- Three/four dimensions: Pooling float4 NHWC uses `channels_mod`,
  `outwidth_mod`, and `outheight_mod` to decode `c_idx`, `w_idx`, `h_idx`,
  `b_idx` from `t_idx`; Resize uses `blocky_fast.divmod(blockIdx.z, n, by)` for
  batch and row block.
- Other pages (Gather, Reformat, Slice, Split/Expand) use DivModFast for
  coordinate decoding. The Softmax example still uses direct `%`/`/` and is a
  counterexample reminder.

Each distinct divisor needs its own DivModFast parameter; passing three uint32
values increases kernel parameter space (not discussed in the source) but
avoids rebuilding on device.

## Instruction-count claims and conflict

There is no assembly count, only prose estimates that disagree:

- `SUMMARY.md:44`: host-precomputed multiplier, **3 instructions** on device
  replacing ~20 division instructions.
- `kernel-optimization.md:103,425`: fast division ~**5 instructions**;
  ~20 division + ~20 modulo to ~5 (one high multiply plus shift).
- `operator-concat.md:44`: comment says **~5 instructions vs ~20**.

Treat these as order-of-magnitude claims, not measured performance; actual
cost depends on inlining, constant propagation, `__umulhi` lowering, and
register pressure.

## Limits and counterexamples

- **Do not use an approximate reciprocal for exact integer division.** The
  source records a MACA counterexample `int oy = i * __builtin_mxc_rcpf(out_width)`
  where `110 * rcpf(55) = 1` instead of 2. The integer DivModFast path is the
  recommended exact route for coordinate decoding.
- Undiscussed boundaries: `d == 0` is guarded to 1; no coverage for negative
  divisors, `d == 1` fast path, `d > 2^31`, `l_` beyond 32-bit shift, `idx < 0`,
  or overflow in `tm + idx`. Do not reuse the uint32 version for 64-bit
  indices without re-proving the bounds.
- All source evidence is Markdown documentation; no source implementation
  file, compiled artifact, or measurement is included.
