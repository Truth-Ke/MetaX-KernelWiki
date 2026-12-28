---
id: technique-ppl-int8-packed-elementwise-patterns
title: PPL packed int8 elementwise patterns (uint64 8x, float4, zero-point)
type: technique
chips: [c500]
tags: [maca, quantization, elementwise, activation, vectorized-loads, optimization-guide]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The tensor is contiguous and the pointer is 8 B aligned for uint64 or 16 B aligned for float4."
  - "The quantization scale convention and zero-point are known on the host; tail elements have a scalar or masked path."
related:
  - technique-vectorized-loads
  - technique-divmodfast
  - technique-data-movement-operator-patterns
  - kernel-activation
  - kernel-quantization
sources:
  - doc-metax-kernelopt-wiki-operator-notes
  - doc-metax-kernel-optimization
evidence_basis: "Local metax_kernelopt_wiki operator-activations/reformat/arithmetic Markdown excerpts; no PPL .cu source file, compilation, test, or measured performance."
---

# PPL packed int8 elementwise patterns (uint64 8x, float4, zero-point)

Supplement to `technique-vectorized-loads`. Int8 unary elementwise kernels in
the source use packed uint64/float4 reads and writes, host-precomputed scales,
a `zero_point == 0` fast path, and a scalar tail.

## General pattern: uint64 8x int8 and float4

1. Read one `uint64_t` (8 int8s) per thread, `#pragma unroll 8`, extract each
   byte with `in_val & 0xFF` and shift right 8 bits.
2. Convert each int8 with `_int82float(in_int8, inScale, 0.0)`, apply the
   activation, convert back with `_float2int8(out_f, outScale, 0.0)`, OR the
   result into the packed word at `i*8`, then write one `uint64_t`.
3. Float uses `float4` (4 floats = 16 B) and unrolls four times.

Reformat's CvtType path uses the same unpack loop: one uint64 load, extract low
byte, convert, `out_val |= (...) << (i*8)`, one uint64 store.

Alignment: uint64 requires 8 B; float4 requires 16 B. Main paths handle
multiples of 8/16; tails must use a scalar/masked path (the excerpts omit the
complete tail implementation).

## Quantization conversion and zero_point

Source formulas:

```text
_int82float(data_in, step, zeroPoint) = (data_in - zeroPoint) * step
_float2int8(data_in, step, zeroPoint) = data_in / step + zeroPoint, clamped to [-128, 127]
```

When `zero_point == 0`, the source claims float conversion does not change the
ReLU decision and can be specialized to sign-bit logic (int8 < 0 -> 0, else
scale by step), eliminating int8<->float conversion and claiming ~6x ReLU
speedup (`operator-activations.md:119-127`). This is a document claim with no
artifact and is not a measured result.

The source says the division in `_int82float` may be replaced by
`__builtin_mxc_rcpf` reciprocal multiply and reports no observed precision
issue (`:161-168`). That is a floating-point quantization approximation
followed by int8 rounding; it is different from exact integer coordinate
division, where `kernel-optimization.md:427` records `110 * rcpf(55) = 1`
instead of 2. Do not transfer one domain's conclusion to the other; regress by
range.

## 16x int8 and tail patterns (Swish / GELU / LeakyReLU)

- **Swish** (`:55-96`): `SwishQuant_int8_opt_16` multiplies `index *= 16` and
  reads `ip[0]`, `ip[1]` (two uint64 = 16 int8) per thread; each element
  computes `out = __builtin_mxc_rcpf(__builtin_expf(-x) + 1.0) * x`, then
  writes two uint64s. Source claims ~50% improvement, ~50% of a comparison
  baseline, and `__builtin_expf`/`__builtin_mxc_rcpf` error ~1e-8 erased after
  int8 conversion; all are source claims, unverified.
- **GELU** (`:221-250`): `block_size = block_dim_x << 4` (16 elements/thread),
  `thread_offset = threadIdx.x << 4`; one `float4` register holds 16 int8s
  loaded through `int8_t*`; `#pragma unroll 16` computes
  `x*0.5*(1+erf(x/sqrt(2)))`, divides by `out_scale` (`div_scale =
  1.0/out_scale`, source comment says host-precomputed), rounds, clamps to
  `[-128,127]`, and writes one float4. Non-last blocks use the main path; the
  last block (`blockIdx.x == gridDim_x - 1`) uses a strided tail loop
  `for (i = threadIdx.x; i < block_size; i += block_dim_x)` (body omitted in
  the excerpt).
- **LeakyReLU** (`:181-201,204-210`): main path splits
  `disc = num_elems / 4`, `remainder = num_elems % 4`; first `disc` float4s use
  the vector path and the tail is scalar. A separate FP16 kernel
  `leakyrelu_opt_fp16` exists. The excerpt's `if (index > disc) return;` and
  tail handling are incomplete; check boundaries in the full kernel.

## Host scale precomputation and Arithmetic counterexample

Arithmetic (`:33-79`) recommends host-precomputed `s0 = in_scale0 / out_scale`
and `s1 = in_scale1 / out_scale` passed as kernel parameters to remove device
division. For `one_scalar`, host copies `input[0]` with `cudaMemcpy` as the
scalar parameter; `first_shorter` splits into two kernels to remove a
direction branch (source claims ~2-4x, no artifact); host initializes
DivModFast. Counterexample: optimized `one_broadcast_float4_opt` still uses `%`
and `/` for `inner_idx`/`outer_idx`, and its `first_shorter` parameter is not
shown in the excerpt.

## Evidence boundary and validation

- Only Markdown excerpts exist; the source workspace has no PPL `.cu` files.
  GELU's `block_offset` is undefined in the visible excerpt and its tail loop
  body is `...`; Swish omits `out1`; LeakyReLU's tail is only a comment. These
  are not directly compilable complete kernels.
- Unverified numbers: ~6x, ~50%, 50% of baseline, error ~1e-8, and 2-4x are
  document claims; do not report them as measured performance.
- Validate alignment offsets 0/4/8/12, lengths `8w-1`, `8w`, `8w+1`,
  zero_point zero/nonzero, positive/negative saturation boundaries, rcpf paths
  on large/small values, packed int8 endianness, and clamp behavior.
