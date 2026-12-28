---
id: technique-data-movement-operator-patterns
title: Index and layout operator patterns (coordinates, thread capacity, SMEM transforms)
type: technique
chips: [c500]
tags: [maca, optimization-guide, copy, layout, transpose, shared-memory-tiling, swizzling, vectorized-loads, quantization, elementwise]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The operator has a regular coordinate/stride relationship or a fast aligned path plus an explicit fallback for small-channel and unaligned cases."
  - "Shared-memory transforms have bank/padding and out-of-range write semantics checked against the reference."
related:
  - technique-divmodfast
  - technique-vectorized-loads
  - technique-thread-coarsening
  - technique-shared-memory-tiling
  - technique-swizzling
  - kernel-transpose
  - kernel-gather-scatter
sources:
  - doc-metax-kernelopt-wiki-operator-notes
  - doc-metax-kernel-optimization
evidence_basis: "Synthesis of local metax_kernelopt_wiki operator pages (concat, slice, gather, resize, reformat, transpose, split/expand, activations, arithmetic); Markdown excerpts only, no compile/test/performance artifacts."
---

# Index and layout operator patterns (coordinates, thread capacity, SMEM transforms)

Common patterns across data-movement and indexing operators: an aligned main
path (`float4`/`uint64`/`thread_capacity` ladder), chained DivModFast
coordinate decoding, shared-memory layout transforms, and explicit fallbacks
for small channels, unaligned pointers, and tails. Do not treat one page's
aligned specialization as a universal guarantee.

## Coordinates, grid mapping, and precomputed offsets

- **Chained DivModFast / thread capacity.** Concat `opt_16` uses
  `thread_capacity = 16 / sizeof(T)`, `tmp[16]`, `gstart = gid *
  thread_capacity`, then `num_elems_inner_fast.divmod(gstart, outer_idx,
  inner_idx)` to derive `top_idx` from `inner_idx`, `outer_idx`,
  `top_axis_width`, `axis_offset`, and `concat_size`. Host alignment selects
  `opt_1` (fallback, no requirement), `opt_8` (`sizeof(T)<=8`, 8 B pointer
  alignment, `top_idx` 4X alignment), or `opt_16` (`sizeof(T)<=16`, 16 B,
  `top_idx` 4X alignment). The source warns that an unmet alignment may cause
  a negative performance result. For int8 `opt_16` handles 16 elements/thread,
  half 8, float 4.
- **3D grid and stride specialization.** Slice puts batch on `blockIdx.z` and
  indexes it directly; float2/float4 reads and writes are vectorized. For
  `stride=2`, `src_wdt = dst_wdt*2 + start_w` removes a runtime stride
  multiply and parameter.
- **Offset precomputation in two kernels.** GatherND computes `piece_offsets`
  first (`gather_nd_offset_opt`), then gathers with the precomputed offsets
  (`gather_nd_opt`). Gather stages indices in `sm_indices[1024]` (four per
  thread, `threadIdx.x << 2`) and input in `sm_input[256]` as float4; NHWC int8
  has 16/8-channel aligned variants and an unaligned byte-copy fallback
  (`kernel_copy_unalign`).
- **Shared-memory transpose.** Transpose uses `share_val[DIM][DIM+1]` (the
  extra column avoids bank conflicts), strides over `n_outer` with
  `gridDim.z`, writes zero for out-of-range values, handles row/column shifts
  with `shift_rows`/`shift_cols`, and uses two DivModFast instances plus
  thread coarsening/float4 in `middle_trans_opt`.
- **Shared-memory staging/caching.** Split uses `sm_buffer[512*VPT]` with
  `__launch_bounds__(512)`. FusedSplit combines Split+Sigmoid+Mul to avoid an
  intermediate global write. Expand caches one `inner_dim` in
  `sm_cache[MAX_INNER_DIM]` and broadcasts it to `expand_size`.

## Shared memory, format conversion, and fallback paths

- **Resize tile gate.** Resize caches an input tile in `sm_buffer[4096]` float
  only when `iTileHeight * iTileWidth * channels * sizeof(T) < 16KB`; larger
  images read global memory directly. `blockChannel = blockDim.x << 4`
  (16 channels/thread), `cid = (threadIdx.x + blockIdx.x*blockDim.x) << 4`,
  and `blocky_fast.divmod(blockIdx.z, n, by)` decodes block coordinates;
  `transform_mode` covers `half_pixel` and `align_corners`. Variants include
  bilinear NHWC int8 16 ch/thread, nearest NHWC int8 `opt_8x` 8/thread,
  bilinear NCHW int8 `opt_4x` 4/thread, and float4 for float.
- **Single-pass format+type conversion.** Reformat's 97 kernels split into
  CvtType 20, CvtTypeTensor 30, CvtFormatType 26, and Reformat 21.
  `INT4B->FLOAT32` unpacks 4-bit values from uint64; `INT8->FLOAT16` expands
  uint64 (8x int8) to float4; `FLOAT32->FLOAT16` uses float4 to half4.
  CvtFormatType/Reformat combine layout and type conversion in one pass (for
  example NCHW_fp32 to NHWC_fp16); layout changes use shared-memory tiling.
- **Small-channel and unaligned fallbacks.** For channel < 16 the float4
  alignment is impossible; dedicated paths (`small_channel_cvtformat`,
  `unalign_sc`, byte-copy) preserve correctness instead of adding predicates
  to the aligned main path.

## Packed elementwise, broadcast, and tail handling

- **uint64 8x int8 / float4.** Int8 unary activations read one `uint64_t`
  (8 int8s), `#pragma unroll 8` unpack via `& 0xFF` and right shifts, convert
  with `_int82float`, apply the activation, convert back with `_float2int8`,
  shift/OR into the packed result, and write one `uint64_t`. Float uses float4
  (4 elements). Main paths usually handle multiples of 8/16; tails are handled
  separately.
- **zero_point == 0 fast path.** The source claims skipping int8<->float
  conversion and using the sign bit for ReLU when `zero_point == 0` (~6x in
  the document; unverified).
- **GELU 16x int8 and last-block tail.** `block_dim_x << 4` gives 16
  elements/thread; float4 registers hold 16 int8s loaded as `int8_t*`,
  `#pragma unroll 16`, and `div_scale = 1.0/out_scale`. The last block
  (`blockIdx.x == gridDim_x - 1`) uses a strided tail loop over
  `threadIdx.x < block_size` with step `block_dim_x`. Other operators use a
  final-block/index boundary for tails.
- **Broadcast/arithmetic counterexample.** Arithmetic's
  `one_broadcast_float4_opt` uses float4 reads/writes but still computes
  `inner_idx/outer_idx` with `%` and `/`, and its `first_shorter` parameter is
  not shown in the excerpt; this is a candidate for DivModFast or a split
  kernel (see `technique-divmodfast`).

## Source inconsistencies and validation

- Slice's naive signature has `start_h`, while the optimized float2 excerpt
  lists only `start_w` and uses `dst_hgt` in the row index; verify `start_h`
  handling against the full implementation.
- Reformat says small channel < 16 cannot align float4 without giving the full
  layout/threshold. Arithmetic's excerpt does not match its `first_shorter`
  parameter and does not use DivModFast. Transpose's comment that "DIM+1 must
  not be divisible by 32" needs bank-mapping verification for DIM=8/16/32.
  Gather's `sm_input[256]` float4 (4 KB) plus `sm_indices[1024]` (4 KB) is an
  estimated ~8 KB; the source gives no explicit budget.
- Validate pointer alignment offsets 0/4/8/12, lengths `V*w-1`, `V*w`, `V*w+1`,
  unaligned/small-channel fallbacks, batch on `blockIdx.z`, stride=2
  specialization, and tails against a reference implementation.
