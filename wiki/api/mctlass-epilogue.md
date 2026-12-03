---
id: api-mctlass-epilogue
title: mcTlass epilogue
type: api
api_kind: base-template
api_name: mctlass::epilogue::thread::LinearCombination
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; other SDK versions unverified"
chips: [c500, c550]
dtypes: [fp16, bf16, fp32, int8]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, epilogue, epilogue-fusion, tensorop-layout, api-contract]
confidence: verified
evidence_basis: "Every line of all 76 public epilogue files (25,439 lines: s08 38 files/12,722 lines, s09 38/12,717) and all 143 installed-SDK epilogue files (39,023 lines) was read; 56 of the 76 shared files are byte-identical by sha256/cmp (s08 32/38, s09 24/38), 20 differ, and 67 files are SDK-only. All claims are header-derived; no epilogue kernel was compiled or run."
reproducibility: snippet
constraints:
  - "LinearCombination applies alpha/beta scaling and a type conversion; bias/activation need a different functor."
  - "Count is elements per OutputOp call. In the shared-memory Epilogue path it must equal OutputTileIterator::kElementsPerAccess or the reinterpret_cast fragments disagree. In the MACA direct-store kernels it is the N-vector width of one store (4 for the scale kernels unless a specialization rebuilds the functor with Count=2)."
  - "Scale is the fifth template parameter. OnlyAlphaPerChannelScaling is implemented only by LinearCombinationRelu/Relu0 (3-arg operator) and by MacaLinearCombinationScale; base LinearCombination silently treats it as Default."
  - "is_source_needed() is not 'beta != 0' in general: NoBetaScaling always returns true, OnlyAlphaScaling/Nothing always false; a null source with NoBetaScaling is a fault even when beta==0."
  - "The MACA direct-store epilogue writes to ptr_C; ptr_D is never passed to it (maca_gemm_universal.h:485-491). D must alias C or be ignored."
  - "An unmatched Maca* specialization compiles and does nothing: every Maca* primary template has an empty operator(). There is no runtime selection error."
  - "MacaLinearCombinationScale is the quantized MCTlassEx variant; it is not the Base LinearCombination and has no is_source_needed()/set_k_partition()."
  - "Public 2.20.2 LinearCombination/Generic/Relu have no FragmentSource or NumericLoading overlay. SDK fused-group code that calls the one-argument operator()(FragmentSource) cannot be ported to public 2.20.2 as-is."
  - "MacaEpilogueDirectStore's vector-cast paths require OutputOp::kCount == 4, although the header only asserts kCount >= 2. kCount 2 or 3 reads and writes out of bounds in every non-permuted path."
  - "EpilogueWithReduction's reduction output is block-local to the threadblock tile and is indexed without threadblock_offset.column(); multi-block-N launches collide. PermuteD addressing uses thread_start_column_, which operator++ never advances."
  - "PredicatedTileIteratorAffineRankN Rank==2 must be built with Params(Layout); Params(extent, layout) leaves rank2_inc_col/row uninitialized. Rank==2 with a null pointer also keeps an enabled mask."
related: [api-mctlass-ex-linear-combination-scale, api-mctlass-device-gemm, technique-epilogue-fusion, technique-fine-grained-quantization]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, doc-mcoplib-gemm-tn-configure, repo-flashmla-readme, repo-flashattn-readme, repo-mcflashinfer-readme]
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass epilogue

Two epilogue stacks exist in the same tree:

- the inherited CUTLASS-style stack (`thread::LinearCombination` + `threadblock::Epilogue` /
  `EpilogueDirectStore` + `warp::*` iterators), and
- the MACA-specific direct-store stack (`threadblock::Maca*` + cute tensors +
  `__builtin_mxc_stg_*_predicator`), which is what `frontend_op` actually dispatches to.

They share the functor concept (`OutputOp`) but not the store path. The `Count`/`Scale`
contracts below are identical in both trees; the store-width meaning of `Count` differs.
The public snapshot (2.20.2, commit `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`) has 76
epilogue files, 25,439 lines, and no `Maca*` epilogue kernels. The installed SDK
(MCTLASS 2.10.0 inside MACA 3.8.2.6) has 143 files, 39,023 lines, 67 of them SDK-only.
Unless labelled `public`, line numbers are SDK 2.10.0. This page reports header reading
only; none of the kernels below was compiled or run.

### Scope of the public inherited stack

The public 76-file set is covered by two full reads: s08 (38 `thread/`, `threadblock/`
and `warp/` files, 12,722 lines; 32 byte-identical to SDK 2.10.0, 6 differ) and s09
(the remaining 38, 12,717 lines; 24 identical, 14 differ). The public tree contains the
inherited CUTLASS-style stack and a public `MacaEpilogueDirectStore` engine, but no
in-tree consumer of that engine or of its `Default*DirectStore` adapters, and no code
that references the SDK-only 64-lane types (`MacaRowArrangement`,
`OutputTileOptimalMacaThreadMap`, `TensorOpMacaPolicy`,
`FragmentIteratorMacaTensorOp`). Those types, the `FragmentSource` overlay and the
SDK fp64 direct-store path are SDK additions, not public behavior. The public
`MacaEpilogueDirectStore` is therefore an unwired engine; the live MACA paths are the
SDK-only `Maca*` families described below.

## Coverage matrix

Method: every line of every file in both trees was read (public 76/76, SDK 143/143).
The 56 files marked `identical` were additionally compared byte-for-byte and match;
their SDK content is therefore covered by the public read. The 20 `diff` files were read
in full in both versions. `PUB`/`SDK` are line counts (`wc -l`).

Totals: 76 public files / 25,439 lines; 143 SDK files / 39,023 lines; 67 SDK-only files
/ 12,401 lines; 56 identical + 20 differing shared files.

### `thread/` (29 SDK files; 22 shared, 7 SDK-only)

| File | PUB | SDK | Status |
|---|---:|---:|---|
| activation.h | 667 | 866 | diff |
| conversion_op.h | 132 | 132 | identical |
| linear_combination.h | 251 | 273 | diff |
| linear_combination_bias_elementwise.h | 257 | 257 | identical |
| linear_combination_bias_relu.h | 466 | 466 | identical |
| linear_combination_clamp.h | 693 | 693 | identical |
| linear_combination_dgelu.h | 250 | 250 | identical |
| linear_combination_drelu.h | 452 | 452 | identical |
| linear_combination_exp.h | - | 70 | SDK-only |
| linear_combination_gelu.h | 70 | 70 | identical |
| linear_combination_generic.h | 207 | 228 | diff |
| linear_combination_hardswish.h | 69 | 69 | identical |
| linear_combination_leaky_relu.h | 229 | 229 | diff |
| linear_combination_params.h | 75 | 75 | identical |
| linear_combination_planar_complex.h | 237 | 237 | identical |
| linear_combination_relu.h | 570 | 612 | diff |
| linear_combination_relu0.h | 541 | 541 | identical |
| linear_combination_relu_backward.h | - | 221 | SDK-only |
| linear_combination_residual_block.h | 169 | 169 | identical |
| linear_combination_sigmoid.h | 70 | 70 | identical |
| linear_combination_silu.h | 69 | 69 | identical |
| linear_combination_sine.h | - | 70 | SDK-only |
| linear_combination_softplus.h | - | 70 | SDK-only |
| linear_combination_squareplus.h | - | 72 | SDK-only |
| linear_combination_with_elementwise.h | 234 | 234 | identical |
| maca_linear_combination_moe.h | - | 106 | SDK-only |
| maca_linear_combination_scale.h | - | 311 | SDK-only |
| reduction_op.h | 97 | 97 | identical |
| scale_type.h | 62 | 101 | diff |

### `threadblock/` root (42 SDK files; 39 shared, 3 SDK-only)

| File | PUB | SDK | Status |
|---|---:|---:|---|
| default_epilogue_complex_tensor_op.h | 255 | 255 | identical |
| default_epilogue_complex_tensor_op_blas3.h | 264 | 264 | identical |
| default_epilogue_direct_store.h | 94 | 94 | identical |
| default_epilogue_planar_complex.h | 241 | 241 | identical |
| default_epilogue_simt.h | 321 | 321 | identical |
| default_epilogue_tensor_op.h | 673 | 769 | diff |
| default_epilogue_tensor_op_blas3.h | 175 | 175 | identical |
| default_epilogue_volta_tensor_op.h | 337 | 337 | identical |
| default_epilogue_with_broadcast.h | 183 | 183 | identical |
| default_epilogue_with_reduction.h | 177 | 177 | identical |
| default_epilogue_wmma_tensor_op.h | 165 | 165 | identical |
| default_thread_map_simt.h | 127 | 127 | identical |
| default_thread_map_tensor_op.h | 208 | 266 | diff |
| default_thread_map_volta_tensor_op.h | 228 | 228 | identical |
| default_thread_map_wmma_tensor_op.h | 113 | 113 | identical |
| direct_store_epilogue_iterator.h | 142 | 142 | identical |
| epilogue.h | 592 | 592 | diff |
| epilogue_base.h | 240 | 240 | identical |
| epilogue_direct_store.h | 959 | 1027 | diff |
| epilogue_gemm_k_reduction.h | 213 | 213 | identical |
| epilogue_planar_complex.h | 441 | 441 | identical |
| epilogue_smem_accumulator.h | 230 | 230 | identical |
| epilogue_visitor_with_softmax.h | 513 | 513 | identical |
| epilogue_with_broadcast.h | 886 | 886 | diff |
| epilogue_with_reduction.h | 825 | 825 | diff |
| epilogue_with_visitor.h | 411 | 411 | identical |
| epilogue_workspace.h | 197 | 197 | identical |
| interleaved_epilogue.h | 367 | 367 | identical |
| maca_default_epilogue_direct_store.h | - | 46 | SDK-only |
| maca_default_epilogue_tensor_op.h | - | 219 | SDK-only |
| maca_epilogue_direct_store.h | - | 27 | SDK-only |
| output_iterator_parameter.h | 92 | 92 | identical |
| output_tile_thread_map.h | 730 | 1145 | diff |
| predicated_tile_iterator.h | 1281 | 1281 | identical |
| predicated_tile_iterator_affine.h | 616 | 616 | diff |
| predicated_tile_iterator_affine_layout_params.h | 156 | 156 | diff |
| predicated_tile_iterator_blas3.h | 635 | 635 | identical |
| predicated_tile_iterator_params.h | 391 | 391 | diff |
| predicated_tile_iterator_predicates.h | 309 | 309 | identical |
| predicated_tile_iterator_strided_dgrad.h | 480 | 480 | identical |
| shared_load_iterator.h | 218 | 218 | identical |
| shared_load_iterator_mixed.h | 573 | 573 | identical |

### `threadblock/maca_epilogue_direct_store/` (16 SDK files, all SDK-only)

| File | SDK | Status |
|---|---:|---|
| maca_epilogue_direct_store_base.h | 83 | SDK-only |
| maca_epilogue_direct_store_a16_tn_16x64x128.h | 362 | SDK-only |
| maca_epilogue_direct_store_i8_tn_128x128x128.h | 282 | SDK-only |
| maca_epilogue_direct_store_i8_tn_128x128x256.h | 291 | SDK-only |
| maca_epilogue_direct_store_i8_tn_16x128x256.h | 292 | SDK-only |
| maca_epilogue_direct_store_i8_tn_32x128x256.h | 292 | SDK-only |
| maca_epilogue_direct_store_i8_tn_64x128x256_32x64x256.h | 286 | SDK-only |
| maca_epilogue_direct_store_i8_tn_64x128x256_64x32x256.h | 295 | SDK-only |
| maca_epilogue_direct_store_i8_tn_m16m32m64x64x256.h | 320 | SDK-only |
| maca_epilogue_direct_store_i8_tn_m16m32m64x96x256.h | 435 | SDK-only |
| maca_epilogue_direct_store_i8_tn_m16m32x32x256.h | 323 | SDK-only |
| maca_epilogue_direct_store_i8_tt_128x256x128.h | 272 | SDK-only |
| maca_epilogue_direct_store_i8_tt_32x128x128.h | 339 | SDK-only |
| maca_epilogue_direct_store_i8_tt_32x512x128.h | 303 | SDK-only |
| maca_epilogue_direct_store_i8_tt_32x64x128.h | 301 | SDK-only |
| maca_epilogue_direct_store_kernel.h | 14 | SDK-only |

### `threadblock/maca_group_epilogue_direct_store/` (21 SDK files, all SDK-only)

| File | SDK | Status |
|---|---:|---|
| maca_group_epilogue_direct_store_base.h | 95 | SDK-only |
| maca_group_epilogue_direct_store_bf16_and_fp16_nn_128x128x128.h | 178 | SDK-only |
| maca_group_epilogue_direct_store_bf16_nt_128x256x64.h | 168 | SDK-only |
| maca_group_epilogue_direct_store_bf16_tt_256x256x64.h | 167 | SDK-only |
| maca_group_epilogue_direct_store_fp16_and_bf16_nt_128x128x128.h | 182 | SDK-only |
| maca_group_epilogue_direct_store_fp16_and_bf16_tn_128x128x128.h | 183 | SDK-only |
| maca_group_epilogue_direct_store_fp16_and_bf16_tt_128x128x128.h | 189 | SDK-only |
| maca_group_epilogue_direct_store_fp32_nn_128x128x32.h | 170 | SDK-only |
| maca_group_epilogue_direct_store_fp32_nt_128x128x32.h | 159 | SDK-only |
| maca_group_epilogue_direct_store_fp32_tn_128x128x32.h | 162 | SDK-only |
| maca_group_epilogue_direct_store_fp32_tt_128x64x64.h | 151 | SDK-only |
| maca_group_epilogue_direct_store_i8_nn_256x128x128.h | 164 | SDK-only |
| maca_group_epilogue_direct_store_i8_nt_256x128x128.h | 164 | SDK-only |
| maca_group_epilogue_direct_store_i8_tn_128x128x128.h | 163 | SDK-only |
| maca_group_epilogue_direct_store_i8_tt_128x256x128.h | 157 | SDK-only |
| maca_group_epilogue_direct_store_kernel.h | 18 | SDK-only |
| maca_group_epilogue_direct_store_tf32_nt_128x128x32.h | 155 | SDK-only |
| maca_group_epilogue_direct_store_tf32_tn_128x128x32.h | 155 | SDK-only |
| maca_group_epilogue_direct_store_tf32_tn_64x128x64.h | 147 | SDK-only |
| maca_group_epilogue_direct_store_tf32_tn_64x128x64_64x64x64.h | 205 | SDK-only |
| maca_group_epilogue_direct_store_tf32_tt_32x32x128.h | 143 | SDK-only |

### `threadblock/maca_masked_group_epilogue_direct_store/` (3 SDK files, all SDK-only)

| File | SDK | Status |
|---|---:|---|
| maca_masked_group_epilogue_direct_store_base.h | 89 | SDK-only |
| maca_masked_group_epilogue_direct_store_i8_tn_128x128x256.h | 306 | SDK-only |
| maca_masked_group_epilogue_direct_store_kernel.h | 0 | SDK-only |

### `threadblock/maca_contiguous_group_epilogue/` (5 SDK files, all SDK-only)

| File | SDK | Status |
|---|---:|---|
| maca_contiguous_group_epilogue_base.h | 95 | SDK-only |
| maca_contiguous_group_epilogue_i8_tn_128x128x256.h | 243 | SDK-only |
| maca_contiguous_group_epilogue_i8_tn_m16m32m64x128x256.h | 237 | SDK-only |
| maca_contiguous_group_epilogue_kernel.h | 3 | SDK-only |
| maca_contiguous_group_epilogue_w8a16_tt_128x128x64.h | 170 | SDK-only |

### `threadblock/maca_moe_epilogue_direct_store/` (12 SDK files, all SDK-only)

| File | SDK | Status |
|---|---:|---|
| maca_moe_epilogue_direct_store_base.h | 90 | SDK-only |
| maca_moe_epilogue_direct_store_i8_tn_128x128_1stage.h | 266 | SDK-only |
| maca_moe_epilogue_direct_store_i8_tn_128x128x128_2stage.h | 230 | SDK-only |
| maca_moe_epilogue_direct_store_i8_tn_128x128x256_m4.h | 225 | SDK-only |
| maca_moe_epilogue_direct_store_i8_tn_16x128_1stage.h | 208 | SDK-only |
| maca_moe_epilogue_direct_store_i8_tn_16x256x64.h | 220 | SDK-only |
| maca_moe_epilogue_direct_store_i8_tn_16x64x256_2stage.h | 248 | SDK-only |
| maca_moe_epilogue_direct_store_i8_tn_32x128_1stage.h | 217 | SDK-only |
| maca_moe_epilogue_direct_store_i8_tn_64x128_1stage.h | 214 | SDK-only |
| maca_moe_epilogue_direct_store_kernel.h | 10 | SDK-only |
| maca_moe_epilogue_direct_store_w4a16_tn_128x128x128.h | 176 | SDK-only |
| maca_moe_epilogue_direct_store_w4a16_tn_16x128x128.h | 177 | SDK-only |

### `warp/` (15 SDK files, all shared)

| File | PUB | SDK | Status |
|---|---:|---:|---|
| fragment_iterator_complex_tensor_op.h | 187 | 187 | identical |
| fragment_iterator_gaussian_complex_tensor_op.h | 194 | 194 | identical |
| fragment_iterator_simt.h | 164 | 164 | identical |
| fragment_iterator_tensor_op.h | 277 | 385 | diff |
| fragment_iterator_volta_tensor_op.h | 269 | 269 | identical |
| fragment_iterator_wmma_tensor_op.h | 165 | 165 | identical |
| simt_policy.h | 107 | 107 | identical |
| tensor_op_policy.h | 148 | 243 | diff |
| tile_iterator_simt.h | 496 | 497 | diff |
| tile_iterator_tensor_op.h | 746 | 765 | diff |
| tile_iterator_tensor_op_mixed.h | 803 | 803 | identical |
| tile_iterator_volta_tensor_op.h | 430 | 430 | identical |
| tile_iterator_wmma_tensor_op.h | 232 | 232 | identical |
| volta_tensor_op_policy.h | 195 | 195 | identical |
| wmma_tensor_op_policy.h | 101 | 101 | identical |

## Public/SDK diff detail (20 files)

| File | SDK change | Key anchors |
|---|---|---|
| `thread/activation.h` | Adds `ReLuBackward` 151-185, `Sine` 394-429, `Exponential` 433-469, `Squareplus` 473-510, `Softplus` 514-550 (scalar + Array specializations) | 151, 394, 433, 473, 514 |
| `thread/linear_combination.h` | Adds `FragmentSource = Array<void*,4>` :79 and 1-arg `operator()(FragmentSource)` :245-263 | 79, 245-263 |
| `thread/linear_combination_generic.h` | Adds `FragmentSource` :82 and 1-arg operator :204-221 | 82, 204-221 |
| `thread/linear_combination_leaky_relu.h` | Comment/whitespace only (`printf` -> `//TLASS_PRINTF`); **no** FragmentSource path | - |
| `thread/linear_combination_relu.h` | Adds `FragmentSource` :93, 1-arg op :291-309; int specialization :345, :583-601 | 93, 291-309, 345, 583-601 |
| `thread/scale_type.h` | Adds `ScaleBiasKind` 63-87 and `ScaleBlockwiseKind` 90-94 | 63-87, 90-94 |
| `threadblock/default_epilogue_tensor_op.h` | Adds `DefaultMacaEpilogueTensorOp` :406-488 | 406-488 |
| `threadblock/default_thread_map_tensor_op.h` | Adds `DefaultMacaThreadMapTensorOp` :115-160, `kWarpSize=64` :131 | 115-160 |
| `threadblock/epilogue.h` | Adds `!(...GemmShape<16,16,32>...)` clause to the special accumulator-shuffle condition :241 | 240-246 |
| `threadblock/epilogue_direct_store.h` | Adds `double`/fp64 path: `tid_n_fp64` :517, :539, selection :559-560, function :644-703 | 517, 539, 559-560, 644-703 |
| `threadblock/epilogue_with_broadcast.h` | Comment-only (`printf` -> `//TLASS_PRINTF`); 32-lane defects unchanged | - |
| `threadblock/epilogue_with_reduction.h` | Comment-only; 32-lane defects unchanged | - |
| `threadblock/output_tile_thread_map.h` | Adds `MacaRowArrangement` 276-351 and `OutputTileOptimalMacaThreadMap` 369-684 (`kWarpSize=64` :374) | 276-351, 369-684 |
| `threadblock/predicated_tile_iterator_affine.h` | Comment-only; rank-2 uninitialized-stride defects unchanged | - |
| `threadblock/predicated_tile_iterator_affine_layout_params.h` | Comment-only | - |
| `threadblock/predicated_tile_iterator_params.h` | Comment-only; `advance_column` formula unchanged | - |
| `warp/fragment_iterator_tensor_op.h` | Adds `FragmentIteratorMacaTensorOp` :186-271 (forward :175), EPA=4 | 175, 186-271 |
| `warp/tensor_op_policy.h` | Adds `TensorOpMacaPolicy`: forward :151, row-major 160-192 (EPA=4 :172, rows=16 :173), interleaved 202-235 (EPA=2 :212, rows=16 :213) | 151, 160-192, 202-235 |
| `warp/tile_iterator_simt.h` | Adds only `using OperatorShape = typename Operator::Shape;` :77 | 77 |
| `warp/tile_iterator_tensor_op.h` | Adds int32 16x16x32 `TensorOpMacaPolicy` selection :80-87, ctor branch :167-174, store branch :230-236; rest whitespace/comments | 80-87, 167-174, 230-236 |

The 20 differing files split as s08 6 + s09 14; 56 of 76 are byte-identical. Six of
the 20 are comment/whitespace or `printf` only (`epilogue_with_reduction.h`,
`predicated_tile_iterator_affine.h`, `predicated_tile_iterator_params.h`,
`epilogue_with_broadcast.h`, `thread/linear_combination_leaky_relu.h`,
`threadblock/predicated_tile_iterator_affine_layout_params.h`). The behavior-changing SDK additions are the
`FragmentSource`/`NumericLoading` overlay, the SDK-only 64-lane epilogue layer
(`MacaRowArrangement`, `OutputTileOptimalMacaThreadMap`, `DefaultMacaEpilogueTensorOp`,
`DefaultMacaThreadMapTensorOp`, `TensorOpMacaPolicy`, `FragmentIteratorMacaTensorOp`),
`ScaleBiasKind`/`ScaleBlockwiseKind`, the fp64 direct-store path, and the int32
16x16x32 tensor-op layout fix. Consequences for authoring against public 2.20.2:

- public inherited activation epilogues cannot consume the SDK fused-group
  `operator()(FragmentSource)` protocol; the public generic header has no
  `FragmentSource` member at all;
- public int32 16x16x32 tensor-op epilogue addresses use the 16x8 `TensorOpPolicy`
  mapping, which is the wrong m16n8k16 mapping for that shape; only SDK 2.10.0
  selects `TensorOpMacaPolicy`;
- the 64-lane `Maca*` thread maps are absent from public; do not attach SDK line
  numbers for them to public code.

## Selection chain and no-op paths

### Plain GEMM

`frontend_op/gemm_config.h:96-98` builds `DefaultMacaEpilogueDirectStoreAdapter`
(`maca_default_epilogue_direct_store.h:23-39`), which instantiates
`MacaEpilogueNormalDirectStore`. The primary template
(`maca_epilogue_direct_store_base.h:28-79`) has an **empty `operator()`** (:67-78).
Selection is purely compile-time: each device specialization partial-specializes on
`Shape_::kM/kN/kK`, `WarpMmaOperator_::ElementA/B`, `LayoutA/B` via `std::enable_if`.
There is no runtime check. An unmatched shape/dtype/layout compiles and stores nothing.

`kMacaEpilogueReduceTag` is consumed by the kernel, not by the epilogue: the GEMM kernel
sizes its `StoreVector output[]` argument as `base * kWaveNum` when the tag is true and
`base` when false (`gemm/kernel/maca_gemm_universal.h:73-76`,
`maca_contiguous_grouped_gemm.h:75`, `maca_gemm_moe.h:71`). A tag that disagrees with the
actual accumulator layout feeds the epilogue the wrong number of vectors.

### Grouped / masked / contiguous / MoE

`maca_default_epilogue_tensor_op.h` contains four family adapters (PartitionsK template
arguments at :63, :99, :141, :179): normal/grouped, MoE, masked-grouped, contiguous.
Each forwards the shape, WarpMma, PartitionsK and output functor to its `Maca*` family.
The families' primary templates are all empty:

| Family primary | File:lines of empty `operator()` | SDK default adapter |
|---|---|---|
| `MacaEpilogueNormalDirectStore` | `maca_epilogue_direct_store_base.h:67-78` | `maca_default_epilogue_direct_store.h:23-39` |
| `MacaGroupGemmEpilogueDirectStore` | `maca_group_epilogue_direct_store_base.h:76-90` | `maca_default_epilogue_tensor_op.h` (grouped adapter) |
| `MacaMaskedGroupGemmEpilogueDirectStore` | `maca_masked_group_epilogue_direct_store_base.h:76-84` | same file (masked adapter) |
| `MacaMoeGemmEpilogueDirectStore` | `maca_moe_epilogue_direct_store_base.h:72-85` | same file (MoE adapter) |
| `MacaContiguousGroupGemmEpilogueDirectStore` | `maca_contiguous_group_epilogue_base.h:76-90` | same file (contiguous adapter) |

### Empty-primary and no-op inventory

1. Unmatched `Maca*` specialization -> empty primary `operator()` -> output untouched, no error.
2. `MacaLinearCombinationScale` with `FuseScale == NoScaleAsBs` (-1) -> every overload early-returns `convert(accumulator)`, dropping scale, bias and azp (:57, :153-157, :203-207, :249-253, :280-284).
3. `MacaLinearCombinationScale` digit decode treats only 0/1 as valid flags; any other digit is "neither per-tensor nor per-channel" (:48-57).
4. Group family: 15 of 19 specializations contain zero `output_op(` calls, so alpha/beta/bias/activation are ignored and only `Caddr` is written.
5. `LinearCombinationWithElementwise` ignores its `tensor` argument in both operators (`linear_combination_with_elementwise.h:182-204`, :208-225).
6. `LinearCombinationScale`'s `NormalScale` template parameter is never read (`maca_linear_combination_scale.h:26-36`).
7. `LinearCombination` `Nothing`/`OnlyAlphaScaling` suppress the source load; `NoBetaScaling` forces it even when `beta==0`.
8. `NumericLoading::load_source` has no return for fragment sizes outside {1,2,4,8,12,16} (`mctlass/functional.h:3366-3381`).
9. `TileIteratorSimt::store()` is a no-op unless `__MACA_ARCH__` is defined, and gates on `__lane_id() < 32` (`warp/tile_iterator_simt.h:223-228`).
10. `TileIteratorTensorOp::store_with_pointer_offset` is a no-op unless `__MACA_ARCH__` is defined (`warp/tile_iterator_tensor_op.h:227-309`).
11. `DirectStoreEpilogueIterator` has no `store()`/`load()`, and `EpilogueWorkspace` / `EpilogueWithVisitor` / `EpilogueSmemAccumulator` have no non-epilogue in-tree consumer.

## Inherited epilogue stack (public 2.20.2)

### Class hierarchy and engines

- `EpilogueBase<Shape, WarpShape, PartitionsK, AccumulatorFragmentIterator,
  WarpTileIterator, Padding, FragmentsPerIteration=1>` (`public: epilogue_base.h:100-232`)
  owns `SharedStorage` and `warp_tile_iterator_`. Logical `Shape` rows =
  `WarpCount::kM * WarpTileIterator::Shape::kRow * WarpCount::kK`, columns =
  `WarpCount::kN * WarpTileIterator::Shape::kColumn` (`:157-160`); `StorageShape`
  adds `Padding` and multiplies rows by `kFragmentsPerIteration` (`:163-166`).
  There is no barrier: every warp writes its own SMEM region.
- `EpilogueWithReduction` (`epilogue_with_reduction.h:76-99`) and
  `EpilogueWithVisitor` (`epilogue_with_visitor.h:154-352`) derive from it and add a
  `SharedLoadIterator`. Both hard-code `#pragma unroll 1` because mxcc rejects a
  parenthesized unroll predicate; the `IterationsUnroll` parameters are dead
  (`epilogue.h:129-130, :348, :470`; visitor `:164-165, :265-267`).
- Standalone engines: `EpiloguePlanarComplex` (`epilogue_planar_complex.h:82-433`;
  `static_assert(kPartitionsK == 1)` at `:355`), `InterleavedEpilogue`
  (`interleaved_epilogue.h:92-359`; empty `SharedStorage` at `:145`, no split-K
  reduction, no barrier), `EpilogueSmemAccumulator`
  (`epilogue_smem_accumulator.h:73-221`; no `SharedStorage`, no barrier,
  `kOutputIterations = FragmentAccumulator::kElements / OutputOp::kCount` at
  `:156, :206` with no divisibility assert), and `EpilogueGemmKReduction`
  (`epilogue_gemm_k_reduction.h:79-205`; warp-shuffle reducer).
- Builders: `DefaultEpilogueComplexTensorOp`/`...Blas3` and `DefaultEpilogueSimt`
  (plain, strided-dgrad, AffineRankN) target inherited `Epilogue`;
  `DefaultEpilogueWmmaTensorOp` targets `Epilogue` but its WMMA iterators are
  `__MACA__`-gated; `DefaultEpilogueWithBroadcastTensorOp/Volta` target
  `EpilogueWithBroadcast`; `DefaultEpilogueDirectStore`/`DefaultMacaEpilogueDirectStore`
  target the direct-store engines. `DefaultEpilogueTensorOp/Volta` and `Epilogue`
  itself are outside s08; their consumers are in s09.
- Warp layer: `FragmentIterator*` + `TileIterator*` + policy (`SimtPolicy`,
  `TensorOpPolicy`, `VoltaTensorOpPolicy`, `WmmaTensorOpPolicy`). Volta has only
  half/float; `WmmaTensorOpPolicy` exists only under `MCTLASS_ARCH_WMMA_ENABLED`.

### Cross-functor semantics

- `LinearCombinationGenericParams` defaults `alpha=1, beta=0`
  (`activation.h:63-92`); pointer constructors defer the load to the device
  constructor (`linear_combination_generic.h:99-106`).
- `LinearCombinationGeneric` applies the Scale table and then
  `activation(intermediate, params_)` unless `skip_elementwise_` is set for a
  non-final split-K partition (`:132-200`). It has no `uniform` input and, in
  public, no `FragmentSource`.
- Clamp: the generic path clamps to `numeric_limits<ElementOutput>`; the int
  specialization does not clamp; `uniform` is dead in every overload
  (`linear_combination_clamp.h:189, :407, :603`).
  `FastLinearCombinationClamp`'s `1 << (sizeof_bits-1)` is UB/sign-wrong for
  int32 (`:637, :676`).
- `LinearCombinationRelu0::set_k_partition` asserts `k_partition == 0`
  (`:170, :383`), so split-K is unsupported. Its 3-arg per-channel operator
  applies per-channel scale only under `OnlyAlphaPerChannelScaling`, otherwise
  `alpha_`, always adds bias, and has no source path (`:259-288`).
- `LinearCombinationResidualBlock` defaults `beta=1` (unlike other functors),
  hard-codes `is_source_needed()==true`, and documents split-K as valid only for
  `Identity` activation.
- `EpilogueWithReduction` calls the column reduction only when
  `output_op.participates_in_reduction()` (`epilogue_with_reduction.h:332-334`);
  DGelu/WithElementwise clear participation for non-final partitions.
- `kIsHeavy`: GELU_taylor, DGelu, WithElementwise, ResidualBlock true; ReLu,
  HardSwish, Sigmoid, SiLu, GELU, Convert false; detected by
  `IsEpilogueFunctorHeavy` (`epilogue_base.h:84-95`). `LinearCombinationBiasRelu`
  is the only functor writing both Z and packed T (`ElementT = uint1b_t`,
  `kStoreZ = true`; `linear_combination_bias_relu.h:225, :240-243`).

### Fragment layout contracts

- `PredicatedTileIterator::Fragment` element count =
  `Iterations::kColumn*kRow*kGroup*kCluster*EPA`
  (`predicated_tile_iterator.h:101-107`); the mask covers columns only.
- `EpilogueWithReduction` requires
  `SharedLoadIterator::Fragment::kElements == OutputTileIterator::Fragment::kElements`
  (`epilogue_with_reduction.h:256-257`), reinterpret-casts both to access-type
  arrays of EPA (`:662-682`), and uses
  `ReductionFragment = Array<ElementAccumulator, Iterations::kColumn*EPA>`
  (`:143-145`).
- `EpilogueWithVisitor` computes
  `kAccumulatorFragmentCount = AccumulatorTile::kElements / (Visitor::kIterations * EPA)`
  (`epilogue_with_visitor.h:317`) with no equivalent static_assert.
- `EpilogueSmemAccumulator` loads scale only when `PerChannelScale`, but passes
  the possibly-uninitialized scale fragment unconditionally
  (`epilogue_smem_accumulator.h:124-125, :160-161`).
- Warp fragments: Simt iterators use `kElementsPerIteration`; tensor-op uses
  `OperatorCount::kColumn*EPA`; the complex iterator uses `complex<...>`; Volta
  and WMMA shapes come from their policies.

### Public output/source iterators

| Iterator | Public lines | Contract / defect |
|---|---|---|
| `PredicatedTileIterator` | `predicated_tile_iterator.h:70-710` | Column-only mask; null pointer or ScatterD without indices clears the mask (`:261-266`); `store()` gated on `threadIdx.x < kThreads` (`:466-469`); PermuteD addresses use `thread_start_column_`, which `operator++` never advances (`:415-426, :644-689`); downsample/upsample shadow `byte_offset` and hard-code `sizeof(float)` (`:505, :579`) |
| `InterleavedPredicatedTileIterator` | `:718-968` | One AccessType per call; stores early-return for `__lane_id() >= 32` (`:906`); no null-pointer mask clear |
| `InterleavedConvPredicatedTileIterator` | `:976-1273` | 4-D extents n/h/w/c; stores early-return for lane >= 32 (`:1204`) |
| `PredicatedTileIteratorAffineRankN` | `:73-608` | Rank==2 must use `Params(Layout)`; the extent ctor leaves `rank2_inc_col/row` unset (`:154-194` vs `:205-206`); null-pointer clear only for Rank>2 (`:348-351`) |
| `PredicatedTileIteratorPredicates` | `:68-301` | Predicate-only: no pointer, no load/store, no null handling |
| `DirectStoreEpilogueIterator` | `:65-134` | Descriptor only (pointer/stride/extent); no load/store/mask/`operator++`; `indices` unused |
| `SharedLoadIteratorMixed` | `:67-565` | Primary incomplete; three specializations (`:88, :252, :413`); the int32 bodies hard-code `kLoadsPerAccess = 4/2` and require `ThreadMap::kElementsPerAccess` 16/8 with no static_assert |
| Warp tile iterators | `tile_iterator_simt.h:72-247`; `tile_iterator_tensor_op.h:69-321`; `tile_iterator_tensor_op_mixed.h:61-362` | Simt store is MACA-only and lane<32; public TensorOp int32 accepts any operator shape and uses the 16x8 mapping, its ctor `else` never advances `pointer_` (`:163-176`), and its store is MACA-only (`:227-309`); mixed drops lanes >= 32 in the 64x64x32 float store (`:332-336`) |

### Public `MacaEpilogueDirectStore` invariants

- Every vector-cast path requires `OutputOp::kCount == 4`; the header only has
  `static_assert(OutputOp::kCount >= 2)` (`epilogue_direct_store.h:507-508`).
  The casts are at `:616-632` (plain load/store), `:684-695` (source-not-needed
  store), `:773-781` (permB 16-element store) and `:841-848` (permA four
  4-element stores). kCount 2 or 3 reads/writes out of bounds.
- The permutation paths assume a 32-bit accumulator: `perm_src`/`perm_dst` are
  `Array<int,4>` (`:724, :749-771, :822`) with no static_assert.
- Permuted paths have no row/column guards (`:734-781, :813-848`), and
  `compute_source_not_needed_with_smem_permA_` (`:853-950`) is never called and
  needs SMEM the class never allocates.
- The output op is called even when the guard is false and the source fragment
  was never initialized (`:616-627, :684-690`).
- No in-tree consumer: `MacaEpilogueDirectStore` appears at its definition and
  constructor (`public: :382, :522`) and is named by the adapter at
  `threadblock/default_epilogue_direct_store.h:72-86`; that adapter and the
  `:52-66` variant have no caller.

### SDK-only fp64 direct-store path

SDK `epilogue_direct_store.h` selects `compute_source_not_needed_with_fp64_` only
for `ElementOutput == double` (`SDK: :559-560`), adds `tid_n_fp64` (`:517, :539`)
and the body (`:644-703`). It guards only the base column `nL` (and the row `mL`) but
writes `output_fragment[0..3]` to `nL, nL+4, nL+8, nL+12` (`:669-701`), i.e. up to 12
columns of tail overflow. Public has no fp64 path.

### Predicated iterator parameter defaults

- `OutputTileThreadMapDesc()` and `InterleavedPredicatedTileIteratorDesc()` leave
  every member indeterminate (`predicated_tile_iterator_params.h:124, :267`), yet
  the `Params` default constructors call `initialize(0, desc)` (`:233, :322`),
  which reads those members. Default construction is undefined behavior.
- `advance_column` subtracts `... * warp_size / 16` (`:312-315`), dimensionally
  correct only for 16-bit elements.
- Affine RankN layout params: the `(extent, layout)` ctor leaves
  `rank2_inc_col/row` unset; the `(layout, delta)` ctor leaves the divmods unset;
  for Rank==2 the divmod fill-loop bound is zero
  (`predicated_tile_iterator_affine_layout_params.h:82-148`).
- BLAS3 requires `AccessType::kElements == 1` and Symmetric/Hermitian
  (`predicated_tile_iterator_blas3.h:111, :197-198`); its symmetric store
  `const_cast`s the caller's fragment (`:524-529`), and `store()` is
  thread-count gated while `load()` is not (`:561`).

### Thread-map lane widths and the softmax visitor

- Public `OutputTileOptimalThreadMap` is 32-lane (`output_tile_thread_map.h:291`);
  the interleaved maps are 64-lane (`:618, :679`). SDK
  `OutputTileOptimalMacaThreadMap` is 64-lane (`SDK: :369-684, :374`).
  `initial_offset` still uses `__shfl_sync(0xffffffff, ...)` in both widths
  (`:397, :518`; SDK `:481, :601`).
- `__shfl_sync_host` is self-recursive in both copies (`:426-444, :549-567`;
  SDK `:510-527, :631-649`).
- `EpilogueVisitorSoftmax` has no in-tree consumer: `set_k_partition` is empty
  (`:249`), both warp reductions use 32-bit masks (`:437, :448`),
  `ptr_Max_`/`ptr_Sum_` default to null yet `end_row` forms addresses and issues
  predicated stores (`:233-234, :388-401`), masked lanes use `-infinity_` with a
  finite default 10000.0f (`:204, :424-430`), and a half `ElementSum` can
  overflow (`:375-379`).

## Per-specialization semantics (all header-derived; runtime unverified)

### A. `MacaEpilogueNormalDirectStore` - 14 specializations (SDK `maca_epilogue_direct_store/`)

All use `MacaLinearCombinationScale`. `FragmentOutput = OutputOp::FragmentBias`;
store width is `sizeof(FragmentBias) = kCount * sizeof(ElementBias)`, where
`ElementBias` is the frontend's `ElementOutput_` (bf16/half in the usual
instantiations), so the byte width depends on the instantiation. Count is 4 by default,
2 where a specialization rebuilds the functor. No specialization loads or applies
alpha/beta: the
`Cptr` argument is the output base, not a source tensor. `scale_a` is indexed
`batch*M + row`, `scale_b` `batch*N + col`; bias and azp have no batch offset; the
output base is `Cptr + batch*M*N` (or `bidz*M*N`).

| File (suffix) | M,N,K | A/B; layouts | tag | output_op call | Count / store | scale/bias/azp handling |
|---|---|---|---|---:|---|---|
| `a16_tn_16x64x128` | 16,64,128 | bf16/x; RM/CM | true | 4-arg at 259-262, 266-269, 273-276, 285-305 | Count=4; sizeof(FragmentBias) | 4-wave SMEM reduction 225-250; scale_a/b per-tensor/per-channel 167-202; bias 180-183; azp 148-158 |
| `i8_tn_128x128x128` | 128,128,128 | int8/int8; RM/CM | false | 4-arg at 232-245, 252-265 | Count=4; sizeof(FragmentBias) | `cp_async_zfill` scale_a 142-151; per-row/col scales; bias 211-214; azp 192-203; base `batch*M*N` 223; store 271 |
| `i8_tn_128x128x256` | 128,128,256 | int8/int8; RM/CM | false | 4-arg at 241-274 | Count=4; sizeof(FragmentBias) | larger SMEM staging; `cp_async_fenc` 140/170; scales/bias/azp as 128x128; base `batch*M*N` 232; store 280 |
| `i8_tn_16x128x256` | 16,128,256 | int8/int8; RM/CM | true | `InnerOutputOp` kCount=2; 4-arg 232-268 | Count=2; sizeof(FragmentBias) | `InnerOutputOp` rebuild 63-73; `StoreVector = __NATIVE_VECTOR__(2,int32)` :73; kRowNum=4 :98; scale_a/b/bias/azp 160-214 |
| `i8_tn_32x128x256` | 32,128,256 | int8/int8; RM/CM | true | `InnerOutputOp` kCount=2; 4-arg 232-268 | Count=2; sizeof(FragmentBias) | same structure as 16x128; kRowNum=8 :98 |
| `i8_tn_64x128x256_32x64x256` | 64,128,256 + warp 32,64,256 | int8/int8; RM/CM | true | direct `OutputOp`; 4-arg 226-262 | Count=4; sizeof(FragmentBias) | kElementNumC=32 :94; kRowNum=8 :95; scales/bias/azp 173-209; base `bidz*M*N` 271 |
| `i8_tn_64x128x256_64x32x256` | 64,128,256 + warp 64,32,256 | int8/int8; RM/CM | true | `InnerOutputOp`; 4-arg 235-270 | Count=2; sizeof(FragmentBias) | `InnerOutputOp` 66-76; kRowNum=16 :101; 4-arg calls; base `bidz*M*N` 280 |
| `i8_tn_m16m32m64x64x256` | 16/32/64,64,256 | int8/int8; RM/CM | true | direct `OutputOp`; 4-arg 256-292 | Count=4; sizeof(FragmentBias) | SMEM reduction 206-234; kElementNumC=8 :89; scales/bias/azp 147-201; base `bidz*M*N` 301 |
| `i8_tn_m16m32m64x96x256` | 16/32/64,96,256 | int8/int8; RM/CM | true | direct `OutputOp`; 4-arg 330-343 and 351-... | Count=4; sizeof(FragmentBias) | splits N into 64+32: two STS/LDS rounds 244-305; `LdsType_2` typo `;;` :68; `InnerOutputOp` alias :76 unused; base `bidz*M*N` |
| `i8_tn_m16m32x32x256` | 16/32,32,256 | int8/int8; RM/CM | true | `InnerOutputOp` kCount=2; 4-arg 260-296 | Count=2; sizeof(FragmentBias) | `kCount=2` :64; `LdsType=__NATIVE_VECTOR__(2,int32)` :81; SMEM reduce 213-241; store 314 |
| `i8_tt_128x256x128` | 128,256,128 | int8/int8; RM/RM | false | 6-arg (with azp) at 228-258 | Count=4; sizeof(FragmentBias) | direct per-element stores; scales/bias/azp 161-200; base `bidz*M*N` 206; store 263 |
| `i8_tt_32x128x128` | 32,128,128 | int8/int8; RM/RM | true | 6-arg with azp at 287-313 | two vectors, `sizeof(FragmentOutput)*2` at 330/332 | in-place SMEM reduce 205-255; base `bidz*M*N` 319 |
| `i8_tt_32x512x128` | 32,512,128 | int8/int8; RM/RM | false | 6-arg with azp at 219-285 | two `out[2]`, store `sizeof(FragmentOutput)*2` 294 | base `bidz*M*N` 114; no SMEM reduce |
| `i8_tt_32x64x128` | 32,64,128 | int8/int8; RM/RM | true | 6-arg with azp at 267-286 | Count=4; sizeof(FragmentBias) | `kWaveNum=2` :66 (assumes 128 threads); `__builtin_mxc_barrier_inst` 208/224; base `bidz*M*N` 119; store 293 |

Call-arity note: every `output_op(...)` call site in this directory syntactically passes
the six-parameter overload `(accumulator, scale_n, scale_m, bias, azp_adj, azp)`
(`maca_linear_combination_scale.h:145-151` and `:195-201`); that class has no
four-argument overload. The `4-arg` labels in the table above are shorthand for the
four live operands when no azp mode is selected -- the azp pair is still passed, as a
zero/default placeholder, and is read only under `is_azp`/`is_azp_pertorken`
(`:153-170`, `:203-216`). For the `InnerOutputOp` rows the call goes through the
specialization-local rebuild of the same functor (`Count=2`), which has the same
six-parameter arity.

### B. `MacaGroupGemmEpilogueDirectStore` - 19 specializations (SDK `maca_group_epilogue_direct_store/`)

Only the four fp16/bf16 `_128x128x128` `nn/nt/tn/tt` files call `output_op`. They use the
1-arg `FragmentSource` form with `fragment_arg[0]=&accum`, `[1]=&gC(row,col)`,
`[2]=&stg_flag` (tt uses `&sav_mask`), then store the returned `FragmentOutput`.
All other 15 convert `output[]` and store to `Caddr`; `Daddr` is unused and alpha/beta/
bias/activation are silently dropped.

| File (suffix) | M,N,K | layouts (A/B) | fused output_op? | store / notes |
|---|---|---|---:|---|
| `bf16_and_fp16_nn_128x128x128` | 128,128,128 | CM/CM | yes, 1-arg 163 | `__builtin_mxc_stg_b64_predicator` 165-170; `void **Caddr` signature :94-95; unused ReLuBackward alias :58-59 |
| `fp16_and_bf16_nt_128x128x128` | 128,128,128 | CM/RM | yes, 1-arg 166 | `stg_b64_predicator` 168-173; `void *Caddr` :98-99; alias :59 |
| `fp16_and_bf16_tn_128x128x128` | 128,128,128 | RM/CM | yes, 1-arg 171 | `maca_global_store` 173-175; `void *Caddr` :99-100; alias :62-63 |
| `fp16_and_bf16_tt_128x128x128` | 128,128,128 | RM/RM | yes, 1-arg 177 (arg[2]=`&sav_mask`) | `maca_global_store` 179; `void *Caddr` :101-102; alias :62-64 |
| `bf16_nt_128x256x64` | 128,256,64 | CM/RM | no | `NumericArrayConverter` 137; `maca_global_store<sizeof(FragmentOutput)>` 158 |
| `bf16_tt_256x256x64` | 256,256,64 | RM/RM | no | `stg_b32_predicator` 151; colC derived from a 4-wave range that spans only 128 of 256 columns (assumes 8 waves) |
| `fp32_nn_128x128x32` | 128,128,32 | CM/CM | no | `stg_b128_predicator` 156 |
| `fp32_nt_128x128x32` | 128,128,32 | CM/RM | no | `stg_b32_predicator` 141 |
| `fp32_tn_128x128x32` | 128,128,32 | RM/CM | no | `stg_b128_predicator` 146 |
| `fp32_tt_128x64x64` | 128,64,64 | RM/RM | no | `stg_b128_predicator` 135 |
| `i8_nn_256x128x128` | 256,128,128 | CM/CM | no | `stg_b64_predicator` 153; two-row/col packed store |
| `i8_nt_256x128x128` | 256,128,128 | CM/RM | no | `stg_b64_predicator` 153; body mirrors i8_nn |
| `i8_tn_128x128x128` | 128,128,128 | RM/CM | no | `stg_b64_predicator` 153 |
| `i8_tt_128x256x128` | 128,256,128 | RM/RM | no | `stg_b64_predicator` 147-149 |
| `tf32_nt_128x128x32` | 128,128,32 | CM/RM | no | `stg_b128_predicator` 142; `stg_data` indices 1/2 swapped 138-141 |
| `tf32_tn_128x128x32` | 128,128,32 | RM/CM | no | `stg_b128_predicator` 142 |
| `tf32_tn_64x128x64` | 64,128,64 | RM/CM | no | `stg_b64_predicator` 135 |
| `tf32_tn_64x128x64_64x64x64` | 64,128,64 + 64,64,64 | RM/CM | no | two paths: 128x64 at 100-149, 64x64 at 149-205 (`local_tile` Int<64>,Int<64> :172) |
| `tf32_tt_32x32x128` | 32,32,128 | RM/RM | no | `stg_b32_predicator` 128; only a partial value set is written; `Daddr` never used |

### C. `MacaMaskedGroupGemmEpilogueDirectStore` - 1 specialization

`maca_masked_group_epilogue_direct_store_i8_tn_128x128x256.h` (128,128,256, int8,
RM/CM, tag=false). Signature `(output_op, Cptr, M, N, K, lda, ldb, mask_value, output,
smem, iter)`. It returns when `bidy > mask_value/kTileM` (:134), sets `M = mask_value`
(:136), and indexes `scale_a` with a packed layout:
`(batch*M_orig + bidy*kTileM + total_block_m*iter + ldg_offset) * (lda/sizeof(Compute)) + K/sizeof(Compute)`
with `total_block_m = 640` (:82, :161-164). Output base is `batch*M_orig*N` (:290);
`output_op` is the 6-arg scale/azp form (:245-277); store at :296. `Daddr` is unused.

### D. `MacaContiguousGroupGemmEpilogueDirectStore` - 3 specializations

| File (suffix) | M,N,K | A/B; layouts | tag | output_op | notes |
|---|---|---|---:|---|---|
| `i8_tn_128x128x256` | 128,128,256 | int8/int8; RM/CM | false | 3-arg scale-only 205-225 | `cp_async_zfill`/`fenc` staging 134-186; `m_start`/`batch_B`; early return when row/col limit <= 0; no bias/azp; store 232 |
| `i8_tn_m16m32m64x128x256` | 16/32/64,128,256 | int8/int8; RM/CM | true | 3-arg via `InnerOutputOp` 190-217 | constructs `InnerOutputOp(scale_a, scale_b, nullptr, nullptr, nullptr)` :184 (bias/azp null by design); `StoreVector` Count :68; store 228 |
| `w8a16_tt_128x128x64` | 128,128,64 | bf16/int8; RM/RM | false | none (direct bias add) | reads `output_op.bias_` with `batch_B*N` offset whenever `!no_fuse` 113-114; never reads `scale_a_`/`scale_b_`; `Caddr` lacks the batch offset 119; store 152 |

The w8a16 kernel is the outlier: the contiguous frontend default is `FuseScale =
ScaleAvBv` and its 2-arg `epilogueParams` leaves `bias = nullptr`
(`frontend_op/mctlass_contiguous_grouped_gemm.h:33-34`, :97-104), so the default
scale-only call plus this bias-only kernel can dereference a null bias pointer
(header-verified; runtime unverified).

### E. `MacaMoeGemmEpilogueDirectStore` - 10 specializations

All ten hard-code `using Tc = maca_bfloat16` (e.g. m4 :106, 16x64x256_2stage :104,
both w4a16 :108), so `ElementOutput_` is ignored and output is always bf16. They use
`MacaLinearCombinationMoe` as a parameter holder: `MUL_WEIGHTS` (compile-time bool),
`moe_weights_`, `scale_a_`, `scale_b_` are read directly by the kernel, not through an
operator. Routing uses `rowC >> topk_bits` when `IsTopkLog2`, else `rowC / topk`
(e.g. m4 :148-150). Guards: `bidx*kTileM >= num_tokens_post_padded` (e.g. m4 :119) and
`rowC < num_valid_tokens` per store (m4 :214). `Caddr = (Tc*)Cptr + bidy*kTileN`.

| File (suffix) | tag | store | scale handling |
|---|---:|---|---|
| `i8_tn_128x128_1stage` | false | `stg_b64_predicator` 232/249 | MUL_WEIGHTS 145-154; scale_a per token 166-174; scale_b `group_idx*N` 181 |
| `i8_tn_128x128x128_2stage` | false | `stg_b64_predicator` 213 | MUL_WEIGHTS 137-146; scale_a 158-166; scale_b 171; no SMEM |
| `i8_tn_128x128x256_m4` | true | `stg_b64_predicator` 208 | MUL_WEIGHTS 132-141; scale_a 153-161; scale_b 166 |
| `i8_tn_16x128_1stage` | false | `stg_b32_predicator` 192 | MUL_WEIGHTS 141-150; scale_a 162-170; scale_b 126 |
| `i8_tn_16x256x64` | false | `stg_b64_predicator` 204 | MUL_WEIGHTS 142-151; scale_a 163-171; scale_b 127 |
| `i8_tn_16x64x256_2stage` | false | `stg_b64_predicator` 233 | SMEM LDS, kWaveNum=4; MUL_WEIGHTS 158-167; scale_a 178-186; scale_b 193 |
| `i8_tn_32x128_1stage` | false | `stg_b32_predicator` 201 | MUL_WEIGHTS 145-154; scale_a 166-174; scale_b 126 |
| `i8_tn_64x128_1stage` | false | `stg_b32_predicator` 198 | MUL_WEIGHTS 144-153; scale_a 165-173; scale_b 126 |
| `w4a16_tn_128x128x128` | false | `stg_b32_predicator` 160 | MUL_WEIGHTS 130-139; never reads `scale_a_`/`scale_b_` |
| `w4a16_tn_16x128x128` | false | `stg_b32_predicator` 161 | MUL_WEIGHTS 130-139; never reads `scale_a_`/`scale_b_` |

`MacaLinearCombinationMoe` constructor bug: `MacaLinearCombinationMoe(const void*)`
assigns the member `moe_weights_` from itself instead of from the parameter
(`thread/maca_linear_combination_moe.h:86-91`), so the weights pointer passed by the
caller is lost.

## Functor contract: LinearCombination

### Template

```cpp
template <
  typename ElementOutput_,                       // load/store type
  int Count,                                     // elements per OutputOp call
  typename ElementAccumulator_ = ElementOutput_,
  typename ElementCompute_     = ElementOutput_,
  ScaleType::Kind Scale        = ScaleType::Default,   // 5th parameter
  FloatRoundStyle Round        = FloatRoundStyle::round_to_nearest
>
class LinearCombination;
```
`public: epilogue/thread/linear_combination.h:57-67`; SDK identical. `Count` is exposed
as `kCount` (:74) and also as `kScale` (:75). The header comment says "usually
128/sizeof_bits<ElementOutput_>, but 64 or 32 sometimes" (:59-61).

### Params and the non-MACA branch

`Params` (`public: :85-144`) derives from `LinearCombinationParams`, which stores
alpha/beta as `uint64_t[2]` (`linear_combination_params.h:45-67`). The pointer forms
defer the load to the device constructor (:158-162).

The public `Params(ParamsBase const&)` non-MACA branch is ill-formed and wrong:
`memcpy(alpha, base.alpha_data, ...)` passes a scalar where a pointer is required
(`public: :140`), and the next line copies `beta` from `base.alpha_data`, not
`base.beta_data` (`public: :141`; SDK `:142`). Only the `__MACA_ARCH__`
`reinterpret_cast` branch (:136-138) is usable on MACA; do not compile that
constructor for a host-only CUTLASS build.

### Scale modes and `is_source_needed()`

| Kind | Value | `is_source_needed()` | Arithmetic in source overload |
|---|---|---|---|
| `Default` | 0 | `beta != 0` | `alpha*acc + beta*src` |
| `NoBetaScaling` | 1 | **always true** | `src + alpha*acc` (:209-210) |
| `OnlyAlphaScaling` | 2 | **always false** | `alpha*acc` |
| `OnlyAlphaPerChannelScaling` | 3 | `beta != 0` (not special-cased) | falls into the `else` branch: **beta is applied** |
| `Nothing` | 4 | **always false** | `acc` (:200-201, :232-233) |

Verified at `public: epilogue/thread/linear_combination.h:164-174` and `:200-216`
(SDK one line lower from `:79`: `:165-175`, `:201-217`). `set_k_partition(partition,
count)` sets `beta_=1` for every partition except the first (`:176-182`) and does not
adjust alpha.

### SDK FragmentSource / NumericLoading overlay

SDK `LinearCombination` adds `using FragmentSource = Array<void*, 4>` (`SDK: :79`) and
a one-argument `operator()(FragmentSource const&)` (`:245-263`):

- `fragment_arg[0]` -> `FragmentAccumulator*`;
- `fragment_arg[1]` -> byte address of the source;
- `fragment_arg[2]` -> `bool*` predicate;
- `fragment_arg[3]` is not read although the comment says "2 3 threshold".

If `is_source_needed()`, it calls `NumericLoading<FragmentOutput, ElementOutput,
FragmentSource>` (`mctlass/functional.h:3222-3387`), which issues
`__builtin_mxc_ldg_b{8,16,32,64,96,128}_predicator` plus `__builtin_mxc_arrive(64)`.
`load_source` (`:3366-3381`) only handles `sizeof(source_type)` in {1,2,4,8,12,16}; other
sizes fall off the end with no return (undefined result). This is why the live fused
group path uses Count=4 bf16 (8-byte fragment).

The same overlay exists on `LinearCombinationGeneric` (`SDK: :82`, `:204-221`),
`LinearCombinationRelu` (`SDK: :93`, `:291-309`; int specialization `:345`, `:583-601`)
and the SDK-only `LinearCombinationReLuBackward` (`:78`, `:201-215`). It is not on
`LinearCombinationClamp`, `LinearCombinationRelu0`, the DGelu/DRelu functors or the base
`Convert`, so a FragmentSource call against those does not compile. None of these
functors has `FragmentSource` in public 2.20.2 (the public
`linear_combination_generic.h` has neither the member nor the one-argument operator),
which is why the SDK fused-group protocol cannot be ported to public as-is.

## Other `thread/` functors (corrected contracts and quirks)

| Functor | Locator | Contract / quirk |
|---|---|---|
| `Convert` | `conversion_op.h:53-59` | `is_source_needed()` constexpr false; source parameter unused |
| `Identity` | `activation.h:55-60` | no `kIsHeavy` member; using it with `LinearCombinationBiasElementwise` fails to compile (`linear_combination_bias_elementwise.h:89` reads `ElementwiseOp::kIsHeavy`) |
| `LeakyReLU` | `activation.h:189-265` | scalar `(value, Params)` overload has no `return` (`public: :178-181`; SDK `:217-219`); array overload does return (`:259-260`). `Params` field is `leaky_alpha`, and `LinearCombinationLeakyRelu` stores the slope there |
| `GELU_taylor` | `activation.h:562-621` | exposes `using Params` but has no `(value, Params)` overload in scalar or array form; callers that pass Params do not compile |
| `HardSwish` | `activation.h:397-466` | `LinearCombinationHardSwish` alias omits `IsHeavy=true` (`linear_combination_hardswish.h:63-64`), unlike GELU/Silu/Sigmoid |
| `LinearCombinationClamp` | `linear_combination_clamp.h:68-78` | generic path clamps to output limits (:220-223, :261-264); `<int,float>` specialization (guard :279, class :286-302) converts float->int->output with **no clamp**; enabled on MACA when `__CUDACC_VER_MAJOR__ >= 10.2` |
| `FastLinearCombinationClamp` | `:494-511` | int output only; `1 << (sizeof_bits<ElementOutput>-1)` at :637 and :676 is UB for int32 / wrong sign |
| `LinearCombinationBiasElementwise` | `linear_combination_bias_elementwise.h:56-66` | Z=elementwise(alpha*acc+beta*C+V), T=alpha*acc+beta*C+V; `is_source_needed()` plain beta!=0 (:174-176); `set_k_partition` also sets `skip_elementwise_` (:179-188) |
| `LinearCombinationBiasRelu` | `linear_combination_bias_relu.h:208-216` | T is packed `uint1b_t`; f16 hack zeroes values in (-1e-5,1e-5) at :381 and :427; `ArrayMaximum<half_t,N>` vectorizes with `N/2` at :87 and :122, dropping an odd tail element |
| `LinearCombinationRelu` | `linear_combination_relu.h:69-78` | supports `OnlyAlphaPerChannelScaling`; 3-arg `(acc, scale, bias)` :259-288; NaN threshold trick :179-184; SDK FragmentSource :291-309 / :583-601 |
| `LinearCombinationRelu0` | `linear_combination_relu0.h:72-82` | `set_k_partition` asserts `k_partition == 0` in both specializations (:169-171, :382-384); split-K unsupported; `Nothing` branch applies ReLU explicitly (:196-200) |
| `LinearCombinationLeakyRelu` | `linear_combination_leaky_relu.h:53-61` | `beta_bias` applied to source; constructor stores slope into a field named `leaky_alpha_recip_` (:122) though `LeakyReLU` treats it as slope |
| `LinearCombinationDGelu` | `linear_combination_dgelu.h:60-69` | `participates_in_reduction()` :160-162; non-final partitions set threshold NaN and clear participation :166-178; `threshold_` (:137, :148, :174) is stored but never read by `operator()` |
| `LinearCombinationDRelu` | `linear_combination_drelu.h:57-66` | participation protocol; gate `tensor <= threshold_` :198-204; source path unconditionally applies `beta_` (:194) with no Scale branch |
| `LinearCombinationDReluConditionalBits` | `:247-254` | T is packed predicate bits; ORs a mask built in `set_k_partition` (:346-360) |
| `LinearCombinationWithElementwise` | `linear_combination_with_elementwise.h:60-69` | **ignores its `tensor` argument** in both operators (:182-204, :208-225) |
| `LinearCombinationResidualBlock` | `linear_combination_residual_block.h:49-54` | `is_source_needed()` hard-coded true (:120); `kStoreT=false` (:80) |
| `LinearCombinationPlanarComplex` | `linear_combination_planar_complex.h:58-66` | complex alpha/beta; `is_source_needed()` ignores Scale because the class has no Scale parameter (:139-141) |

Aliases (public and SDK): `LinearCombinationGELU` (`linear_combination_gelu.h:63-64`),
`LinearCombinationSigmoid` (`:63-64`), `LinearCombinationSilu` (`:63-64`),
`LinearCombinationHardSwish` (`:63-64`). SDK-only:
`LinearCombinationExponential` (`linear_combination_exp.h:63-64` — **not**
`LinearCombinationExp`), `LinearCombinationSine` (`:63-64`),
`LinearCombinationSoftplus` (`:63-64`), `LinearCombinationSquareplus` (`:65-66`).

SDK `activation.h` grows from 667 to 866 lines and adds `ReLuBackward` (151-185), `Sine`
(394-429), `Exponential` (433-469), `Squareplus` (473-510), `Softplus` (514-550).

`LinearCombinationReLuBackward` (`SDK: linear_combination_relu_backward.h:63-216`) is
special: it computes `intermediate = gate(source>0) ? alpha*acc : 0` (:186-193, with
`relu_backward` at `mctlass/functional.h:259-264`). Beta is computed away: the beta
multiply is commented out at :189 and :190 uses the converted source directly.
`is_source_needed()` still honours beta/Scale for load selection, but beta never scales
the source. `skip_elementwise_` returns the converted source (:193); `threshold` is
unused; the FragmentSource comment at :78 says "0 accum, 1 offset, 2 maks, 3 threshold".

## Vendored third-tree epilogue copies

Tree census (sha256, f4a/A4a): flashattn `8f27984` is 179/179
byte-identical to McFlashInfer `4d23f89`; FlashMLA `b246af19` is 173/179 (the
six differing files are comment-only); versus public `3d125cdd` the slice is
7/179 identical, 144 different, 28 absent. Cite the tree actually read; never
mix these with public/SDK locators.

### FlashMLA `csrc/mctlass` @ `b246af19`

Every locator in this subsection is the vendored mcTlass snapshot as checked
out under FlashMLA `csrc/mctlass` at
`b246af19465084b1a97d4de480c3ea0c1b356e4c`; flashattn `8f27984` is
code-identical for these files. This copy is neither public 2.20.2 nor SDK
2.10.0; do not transplant these line numbers. It is dormant vendor code at the
pin: no non-vendor header includes these epilogue paths. All findings are
header-derived; there is no run record.

#### Warp-width contract and store guards

| Item | Locators (FlashMLA `b246af19`) | Finding |
|---|---|---|
| Block thread count | `threadblock/epilogue.h:181`; `gemm/kernel/gemm_universal.h:106` (FlashMLA `b246af19` = flashattn `8f27984`); `threadblock/epilogue_base_streamk.h:72` | `Epilogue` and the plain GEMM launch at `64 * WarpCount::kCount`; the stream-K base uses `32 * WarpCount::kCount`. |
| 32-wide detail classes | `threadblock/epilogue_with_broadcast.h:320,331,1150,1161`; `threadblock/epilogue_with_reduction.h:194,203`; `threadblock/epilogue_workspace.h:83,187` | `BroadcastDetail`, `ReductionDetail` and `EpilogueWorkspace` are 32-lane (the workspace also stores with stride `kWarpSize`). |
| Thread-map widths in one tree | `threadblock/default_thread_map_tensor_op.h:74` vs `:125,174`; `threadblock/output_tile_thread_map.h:201,226,291,397,518` vs `:618,679,637`; `:426-444` | `RowArrangement`/`OutputTileOptimalThreadMap` and the non-interleaved tensor-op map are 32-wide; interleaved maps are 64-wide and their `Delta` uses `(kWarpSize/2)*EPA`; the 32-wide `initial_offset` still broadcasts with mask `0xffffffff`; `__shfl_sync_host` is self-recursive. |
| Stream-K peer/workspace sizing | `threadblock/epilogue_base_streamk.h:94-99,130-183`; `threadblock/epilogue_streamk_with_broadcast.h:290,432`; `threadblock/interleaved_epilogue.h:284` | peer stride, `BlockStriped` and workspace bytes derive from the 32-based `kBlockThreads`. A 64-thread launch would read/write twice the intended footprint. |
| Store guards vs loads | stores: `threadblock/predicated_tile_iterator.h:456,952,1266`; `threadblock/predicated_tile_iterator_affine.h:552`; `threadblock/predicated_tile_iterator_blas3.h:561`; `threadblock/predicated_tile_iterator_strided_dgrad.h:415`; `warp/tile_iterator_simt.h:222-228`; `warp/tile_iterator_tensor_op_mixed.h:331-338`. Loads: `threadblock/predicated_tile_iterator_affine.h:368-462`; `threadblock/predicated_tile_iterator_blas3.h:264-319`; `threadblock/predicated_tile_iterator_strided_dgrad.h:290-346` | Stores are gated by `threadIdx.x < kThreads` or `__lane_id() < 32`; the matching loads carry no thread gate. With a 64-thread launch and a 32-thread map, upper-half lanes load with coordinates beyond the intended warp (in-bounds in the common case) and then drop the store. Effect on results inferred. |
| 64-lane accumulator exchange | `threadblock/epilogue.h:434-464`; `threadblock/epilogue_with_broadcast.h:436-489`; `threadblock/epilogue_planar_complex.h:268-306`; `threadblock/epilogue.h:67-109` | width-64 `shfl_down/up(..., 32)` exchange between lane halves; broadcast uses `lane_delta = 2*(lane%4) + lane/16*16 - lane` plus `+1/+32/+33` indices; planar-complex splits float 32x32x32 on `__lane_id() < 32`. The free `shfl_*_sync` templates are silent no-ops outside int32/float/half. |

Pairing the launch width with a thread map is selected outside this slice
(`default_epilogue_*` + mma core), so the concrete mismatch is open.

#### Direct-store epilogue

The vendored `threadblock/epilogue_direct_store.h` is a 374-line scalar-store
engine, not the public/SDK 959/1027-line engine and not
`MacaEpilogueDirectStore`; the `Count == 4` constraint does not apply here.

- No shared memory: `SharedStorage {}` `:128`; `kFragmentsPerIteration = 1`,
  `kSmemTiles = 1`, `kSmemPointerOffset = 0` `:122-125`; the access width is
  `OutputTileIterator::kElementsPerAccess` `:96`.
- Stores go element by element through
  `destination_iterator.pointer + (row)*stride` `:282-288,354-361`; the only
  guards are `nL < extent.column()` `:257,341` and per-row
  `mL+i < extent.row()` `:268,283,356`. No lower/threadblock-range predicate is
  applied.
- Lane geometry is hard-coded `quad = ((lane_idx >> 4) << 2)`,
  `lane_in_quad = lane_idx & 0x7`, `tid_m = quad`, `tid_n = lane_in_quad`
  `:179-185`; the `lane>>2`/`lane&3` alternative is commented out.
  `kAccumBlockN=4`, `kThreadsM=16`, `kThreadsN=2` `:215-217`.
- `warp_offset` is assigned `:170` and never read (declaration `:147`);
  `warp_id_mn = warp_idx % (WarpCount::kM * WarpShape::kN)` `:171` mixes a warp
  count with a warp-shape dimension (likely `WarpCount::kN`), misassigning
  `warp_m`/`warp_n` whenever `kN != 1`. `static_assert(kCount >= 2)` `:142`
  does not protect a four-element vector cast, but the vector paths are
  commented out and the live loop uses `OutputOp::kCount`.

#### Reachability inside this tree

- `epilogue/collective/collective_builder.hpp:76` has the SM90 builder include
  commented out and the primary template always `static_assert`s `:66-67`, so
  the 606/679-line `sm90_epilogue_tma_warpspecialized*` files are present but
  unreachable. The collective epilogue tree is CUTLASS-3 scaffolding, not a
  MACA path.
- WMMA policy and iterator use different gates:
  `warp/wmma_tensor_op_policy.h:43` requires `MCTLASS_ARCH_WMMA_ENABLED`, while
  `warp/tile_iterator_wmma_tensor_op.h:38` requires `__MACA__`; the pair may be
  uncompilable together depending on `arch/wmma.h` (outside this slice).
- Volta tensor-op paths are shipped but broken: the float
  `load_with_pointer_offset` is `assert(0)` (`warp/tile_iterator_volta_tensor_op.h:419`);
  the half load references `Detail::kTileDelta` `:230`, which the `Detail`
  struct `:104-110` does not define.
- `warp/tile_iterator_tensor_op.h:215-290`: the store body is entirely under
  `#if defined(__MACA_ARCH__)` and hard-codes MACA lane maps, including
  `threadIdx.x % 64` in the float 16x8x8 and default paths `:248,269`; off MACA
  it is a no-op. `warp/tile_iterator_simt.h:43,223-227` and the WMMA headers are
  likewise MACA-gated.

### McFlashInfer `3rdparty/mcTlass` @ `4d23f89` (CuTe-era collective epilogue)

Every locator in this subsection is
`McFlashInfer/3rdparty/mcTlass/include/mctlass/...` at
`4d23f89fab846c48f40dc096a90fcb2b3ea3e006`. This is the CuTe/CUTLASS-3-era
vendor artifact; flashattn `8f27984` is byte-identical for these files.
Header/compile-probe evidence; runtime verdicts inferred.

**The SM90 collective epilogue is dead at three independent points (two direct
epilogue gates and the GEMM collective-builder gate).**

1. `epilogue/collective/collective_builder.hpp:76` comments out the only include
   of `builders/sm90_builder.inl`; the primary `CollectiveBuilder` static_asserts
   at `:48-68`.
2. `gemm/kernel/gemm_universal.hpp:69-73` comments all four `sm90_gemm_tma*`
   kernel includes with `// TODO(qili)`.
3. The GEMM collective-builder gate: `gemm/collective/builders/sm90_gmma_builder.inl:40-41`
   defines `MCTLASS_SM90_COLLECTIVE_BUILDER_SUPPORTED` only for
   `__CUDACC_VER_MAJOR__ >= 12`, which mxcc does not define (xcore1000 probe);
   every SM90 builder specialization then hits the unsupported-toolkit
   static_assert at `:435-437,529-531,623-625,708-710,793-795`.

Points 1-2 disable the epilogue directly; point 3 disables the GEMM collective
builder that would instantiate it.

Nineteen epilogue files are absent from public/SDK. The collective/thread-level
set is twelve: the nine under `epilogue/collective/` (including
`builders/sm90_builder.inl`), `epilogue/dispatch_policy.hpp`,
`epilogue/thread/detail.hpp`, and
`epilogue/thread/linear_combination_tensor_broadcast.hpp`. Seven
`epilogue/threadblock/` files are also absent: `epilogue_base_streamk.h`,
`epilogue_depthwise.h`, `epilogue_streamk_with_broadcast.h`,
`predicated_tile_iterator_direct_conv.h`,
`predicated_tile_iterator_row_broadcast.h`,
`shared_load_iterator_pitch_liner.h`, and
`default_epilogue_tensor_op_row_broadcast.h`. If enabled, the
contract read from `epilogue/collective/builders/sm90_builder.inl` is:
EpilogueTileAuto 128x16 cooperative `:90` / 64x32 warp-specialized `:93`;
NoSmem `FragmentSize=1` `:247`; TMA `FragmentSize=4` `:298` with C stages=1 and
D stages=2 `:304-306`; the adapter uses zero-stage `PipelineTransactionAsync<0>`
and `PipelineTmaStore<1>` (`epilogue/collective/detail.hpp:103-107`). The bias
elementwise path loads bias with an unpredicated per-subtile gmem copy
(`sm90_epilogue_tma_warpspecialized_bias_elementwise.hpp:427-428,526`) while
only the TMA store is bounds-clipped, so a partial-M tile may over-read the
bias tensor; inherited CUTLASS pattern, unconfirmed (open).

**Vendor interface extensions** required by that collective: `FragmentSource`
and the element aliases in `epilogue/thread/linear_combination.h:71-96`;
`FragmentSource/ElementBias/FragmentBias/ActivationFunctor/kScale/kIsSingleSource`
in `linear_combination_bias_elementwise.h:86,95-100`; `kIsSingleSource` and
`StoreT_/ElementVector_` in `linear_combination_bias_relu.h:214-215,236`;
`kIsHeavy` on `Identity` (`activation.h:87-101`), which makes
`LinearCombinationBiasElementwise`'s `kIsHeavy = ElementwiseOp::kIsHeavy`
`:102` work with the default activation. These aliases are absent from public
2.20.2/SDK, so collective epilogue code cannot be ported back as-is.

**Compile-probe failures (mxcc 1.0.0, xcore1000).**
`mctlass::platform::numeric_limits<half_t>` is undefined: the half
specialization sits in the global `::platform` namespace of `mctlass/half.h`
`:634-698` (the enclosing `mctlass` namespace closes at `:575`), so
`LinearCombinationClamp<half_t,8,float,float>` fails at
`epilogue/thread/linear_combination_clamp.h:262-266`,
`LinearCombinationRelu<half_t,8,int,float>` fails at
`linear_combination_relu.h:450,495` (also `:543`), and `relu0.h:421,466,514`
fails likewise; `int8_t` output with an int accumulator compiles. The MACA
clamp int specialization `:294-481` performs no clamp (direct float->int), and
`FastLinearCombinationClamp` clamps to `±2^(bits-1)` but is documented valid
only for K<=256 signed / K<=128 unsigned int8 (`:492-495,637-642`).

## Line-level defects and quirks missed by the earlier structural scan

All anchors are header lines; none were runtime-tested.

| # | Path:line | Tree | Defect / quirk | Effect |
|---|---|---|---|---|
| 1 | `thread/linear_combination_bias_elementwise.h:89` | both | `kIsHeavy = ElementwiseOp::kIsHeavy` | `Identity` has no such member; that combination fails to compile |
| 2 | `thread/linear_combination_bias_relu.h:87`, `:122` | both | `ArrayMaximum<half_t,N>` uses `N/2` vectors | odd `ElementsPerAccess` drops the last element of the max/ReLU reduction |
| 3 | `thread/linear_combination_bias_relu.h:381`, `:427` | both | f16 values in (-1e-5, 1e-5) forced to zero | silent numeric difference vs CUDA |
| 4 | `thread/linear_combination_clamp.h:279`, `:286-302` | both | int specialization guarded by `__MACA_ARCH__ && __CUDACC_VER_MAJOR__>=10.2`; no clamp in body | int output can exceed `numeric_limits<ElementOutput>` without saturation |
| 5 | `thread/linear_combination_clamp.h:637`, `:676` | both | `1 << (sizeof_bits-1)` | UB/unsigned sign error for 32-bit output |
| 6 | `thread/linear_combination_dgelu.h:137`, `:148`, `:174` | both | `threshold_` written, never read in `operator()` | Params.threshold has no effect |
| 7 | `thread/linear_combination_drelu.h:194` | both | source path always `beta_ * source` | Scale is not honored on the source path |
| 8 | `thread/linear_combination_relu0.h:169-171`, `:382-384` | both | `assert(k_partition == 0)` | split-K with Relu0 aborts in debug/assert builds |
| 9 | `thread/linear_combination.h:140-141` | public | scalar `memcpy(alpha, ...)`; beta copied from `alpha_data` | host-side ParamsBase constructor is ill-formed and uses the wrong beta |
| 10 | `thread/linear_combination_relu_backward.h:189-193` | SDK | beta multiply commented out; source returned directly | beta is silently ignored in the ReLU-backward epilogue |
| 11 | `thread/maca_linear_combination_moe.h:86-91` | SDK | ctor assigns `moe_weights_` from itself | caller's weights pointer is lost |
| 12 | `thread/maca_linear_combination_scale.h:26-36` | SDK | `NormalScale` template parameter never read | configuration knob is dead |
| 13 | `thread/maca_linear_combination_scale.h:39` | SDK | `ElementOutput` alias TODO = Accumulator | the real store type is `ElementBias`/`FragmentBias` |
| 14 | `threadblock/epilogue.h:67-109` | both | global `shfl_down_sync/shfl_up_sync` templates are no-ops except int32/float/half | accumulator shuffle silently does nothing for other types |
| 15 | `threadblock/epilogue.h:240-246` | both | special accumulator-shuffle condition; SDK adds a 16x16x32 exclusion at :241 | accumulator layout differs for int32 16x16x32 |
| 16 | `threadblock/epilogue.h:345-348`, `:468-469` | both | `#pragma unroll 1` with mxcc comments | compile-time only; loop not unrolled |
| 17 | `threadblock/epilogue_direct_store.h:172-174` | both | `warp_id_mn = warp_idx % (WarpCount::kM * WarpShape::kN)` | mixes warp count with warp shape; wrong warp_n for non-square warp tiles |
| 18 | `threadblock/epilogue_direct_store.h:180-186` | both | `quad = ((lane_idx>>4)<<2)`, `lane_in_quad = lane_idx & 7`, `tid_m=quad`, `tid_n=lane_in_quad` | lanes 0-7/8-15/16-23/24-31 alias; only a subset of rows is addressed (store guard is column-only :258/:342) |
| 19 | `threadblock/epilogue_direct_store.h:535-538` | SDK | Maca ctor repeats the `WarpCount::kM * WarpShape::kN` mix and uses `tid_m=(lane&0xf)+...`, `tid_n=((lane>>4)<<2)+...` | same aliasing risk in the MACA direct-store path |
| 20 | `threadblock/epilogue_direct_store.h` public: `:702-783`, `:787-851`; SDK: `:770-849`, `:855-917` | both | permB/permA permuted stores have no row/column bounds guards | out-of-range stores for non-multiple tiles |
| 21 | `threadblock/epilogue_direct_store.h` public: `:854-950`; SDK: `:922-1018` | both | `compute_source_not_needed_with_smem_permA_` is never called | dead code requiring unallocated SMEM |
| 22 | `threadblock/epilogue_with_broadcast.h:285`, `:402`, `:420-428` | both | `kWarpSize=32`; `lane_delta` can be negative (lane 63 -> -9); `+32/+33` shuffle indices | 64-lane wave reads wrong broadcast lanes |
| 23 | `threadblock/epilogue_with_broadcast.h:493-494` | both | `broadcast_ptr += thread_initial_column` ignores `threadblock_offset.column()` | wrong column base for non-zero threadblock offsets |
| 24 | `threadblock/epilogue_with_reduction.h:189`, `:192`, `:413` | both | `kOobCheck=false`; `kWarpSize=32`; `reduction_output_ptr[column_idx]` block-local | dead OOB branch; 64-lane collisions; output indexed without threadblock column offset |
| 25 | `threadblock/epilogue_with_visitor.h:164-165` | both | `IterationsUnroll = (true || ...)` | unroll toggle is always true; documented binary-size control is dead |
| 26 | `threadblock/epilogue_workspace.h:83`, `:187` | both | `kWarpSize=32`; `pointer[i*kWarpSize]` | lanes 32-63 overwrite lanes 0-31 |
| 27 | `threadblock/interleaved_epilogue.h:61-63` | both | global `shfl_sync` template no-op except int32 | non-int32 shuffles silently do nothing |
| 28 | `threadblock/interleaved_epilogue.h:238-239`, `:277-278`, `:301-302` | both | `set_iteration_index(iter)` called before load/store | requires the interleaved iterator; other iterators lack the method |
| 29 | `threadblock/output_tile_thread_map.h` public: `:426-436`, `:549-559`; SDK: `:510-527`, `:631-649` | both | `__shfl_sync_host` calls itself | infinite recursion if ever instantiated on host |
| 30 | `threadblock/predicated_tile_iterator.h:505`, `:579` | both | downsample/upsample shadow `byte_offset` and hard-code `sizeof(float)` | wrong byte offset for non-float elements |
| 31 | `threadblock/predicated_tile_iterator.h:906`, `:1204` | both | interleaved store early-returns when `__lane_id() >= 32` | loads and stores disagree on active lanes |
| 32 | `threadblock/predicated_tile_iterator.h:261-266` | both | null output pointer or ScatterD without indices clears the mask | silent no-op store instead of an error |
| 33 | `threadblock/predicated_tile_iterator.h:466-469` | both | `store()` gated on `threadIdx.x < kThreads` | over-provisioned threadblocks silently drop stores |
| 34 | `threadblock/predicated_tile_iterator_affine.h:144-145`, `:154-194`, `:205-206` | both | `Params(extent, layout)` leaves `rank2_inc_col/row` uninitialized; only `Params(layout)` sets them | Rank==2 affine load/store uses garbage strides (:445, :450, :537, :542) |
| 35 | `threadblock/predicated_tile_iterator_affine.h:316-351` | both | null-pointer mask clear is inside `if (Layout::kRank > 2)` | Rank==2 with null pointer does not clear the mask |
| 36 | `threadblock/predicated_tile_iterator_blas3.h:73`, `:111`, `:197` | both | default `BlasMode::kGemm`; static_asserts require `AccessType::kElements==1` and Symmetric/Hermitian | default template argument is unusable |
| 37 | `threadblock/predicated_tile_iterator_params.h:312-315` | both | `advance_column = stride - iterations*EPA*bits*warp_size/16` | formula differs from the non-interleaved iterator; wrong stride for non-16-bit elements |
| 38 | `warp/fragment_iterator_simt.h:144-155` | both | `index_offset` parameter unused | caller's offset silently ignored |
| 39 | `warp/fragment_iterator_volta_tensor_op.h:140`, `:232`; `warp/tile_iterator_volta_tensor_op.h:217-219`, `:230`, `:414` | both | fragment iterator ignores `index_offset`; tile iterator float load casts away const and calls `assert(0)`; half load uses undefined `Detail::kTileDelta` | offset discarded; float path aborts; half path may not compile. Earlier row conflated the two files |
| 40 | `warp/fragment_iterator_wmma_tensor_op.h:47-48`, `:163`; `warp/tile_iterator_wmma_tensor_op.h:38` | both | `#error` unless `__MACA__` | WMMA epilogue iterators are unusable outside MACA |
| 41 | `warp/tile_iterator_simt.h` public: `:223-228`; SDK: `:224-229` | both | `store()` body entirely under `#if defined(__MACA_ARCH__)`; `__lane_id() < 32` | no-op off MACA; half the wave never stores |
| 42 | `warp/tile_iterator_tensor_op.h` public: `:163-176`; SDK: `:175-188` | both | final ctor `else` computes lane mapping but never advances `pointer_` | m16n8k8/other-shape stores write at the unoffset base |
| 43 | `warp/tile_iterator_tensor_op.h:227-309` | both | store body entirely under `#if defined(__MACA_ARCH__)` | no-op off MACA |
| 44 | `warp/tile_iterator_tensor_op.h:231-246` (public) / `:250-265` (SDK) | both | complex/half store branch is not shape-gated and uses `__lane_id()` | applies to any OperatorShape of those element types; only the adjacent int32 branch is SDK-added |
| 45 | `warp/tensor_op_policy.h:151`, `:160-192`, `:202-235` | SDK | `TensorOpMacaPolicy`: row-major EPA=4/rows=16, interleaved EPA=2/rows=16 | earlier page cited `:139-190`, which is off by one declaration block |
| 46 | `threadblock/epilogue_direct_store.h` public: `:507-508`, `:616-632`, `:684-695`, `:773-781`, `:841-848`; SDK: `:507-508`, `:620-635`, `:752-763`, `:848-849`, `:909-916` | both | `static_assert(kCount >= 2)` but every vector cast assumes four elements | kCount 2/3 reads and writes out of bounds in plain and permuted paths |
| 47 | `threadblock/epilogue_direct_store.h` public: `:724`, `:749-771`, `:822`, `:734-781`, `:813-848`, `:853-950`; SDK: `:792`, `:817-839`, `:890`, `:802-849`, `:881-916`, `:922-1018` | both | permutation paths assume `Array<int,4>` (32-bit accumulator), have no row/column guards, and the SMEM permA helper is never called | 32-bit-only and unguarded stores; dead helper needs unallocated SMEM |
| 48 | `threadblock/predicated_tile_iterator_params.h:124`, `:233`, `:267`, `:322` | both | default descriptor members are indeterminate but the default `Params` ctor calls `initialize` on them | undefined behavior when a Params object is default-constructed |
| 49 | `threadblock/epilogue.h:129-130`, `:348`, `:470`; `epilogue_with_visitor.h:164-165` | both | `IterationsUnroll` is dead; loops are hard-coded `#pragma unroll 1` | binary-size toggle has no effect |
| 50 | `threadblock/epilogue_with_broadcast.h:402`, `:420-428` | both | `lane_delta = 2*(lane%4) + lane/16*16 - lane` is negative for many lanes; `+32/+33` shuffle indices | wrong broadcast lanes on 32- and 64-lane waves |
| 51 | `threadblock/epilogue_workspace.h:83`, `:187` | both | `kWarpSize=32`; store steps by `pointer[i*kWarpSize]` | lanes 32-63 overlap/overwrite the next 32-lane region |
| 52 | `warp/tile_iterator_tensor_op_mixed.h:332-336` | both | 64x64x32 float m16n8k16 store returns early for `__lane_id() >= 32` | half the wave does not store |
| 53 | `threadblock/epilogue_visitor_with_softmax.h:249`, `:437`, `:448`, `:233-234`, `:388-401`, `:424-430` | both | empty `set_k_partition`; 32-bit shuffle masks; null `ptr_Max_`/`ptr_Sum_` still address-formed; finite `-10000` mask floor | split-K unsupported; upper wave excluded; null store path; boundary values differ from -inf |
| 54 | `threadblock/output_tile_thread_map.h` public: `:426-444`, `:549-567`; SDK: `:510-527`, `:631-649` | both | `__shfl_sync_host(unsigned long)` calls itself with `unsigned int` arguments | infinite recursion if a host path instantiates it |
| 55 | `warp/tile_iterator_tensor_op.h:148`, `:163-176`, `:218`, `:227-309` | public | int32 accepts any operator shape and uses the 16x8 mapping; ctor `else` never advances `pointer_`; store is `__MACA_ARCH__`-only | wrong layout for public int32 16x16x32; dead ctor branch; no-op off MACA |
| 56 | `threadblock/shared_load_iterator_mixed.h:295`, `:456` | both | int32 specializations hard-code `kLoadsPerAccess` 4/2 without an EPA static_assert | mismatched ThreadMap over/under-indexes the fragment |
| 57 | `warp/tile_iterator_simt.h:43` | both | defines global macro `MCTLASS_SIMT_EPILOGUE_USE_SCALAR_STORES 1` with no `#undef` | macro leaks into every later include |
| 58 | `threadblock/interleaved_epilogue.h:350-355`, `:316` | FlashMLA b246af19 = flashattn 8f27984 | source-needed selection inverted: `!is_source_needed()` calls the `SourceAspectNeeded` path (loads C), while a needed source calls `SourceAspectNotNeeded` (never loads); the 3-arg overload defaults to `SourceAspectNotNeeded`. `unified()` and `reduce()` in the same file are correct, as is public CUTLASS 2.10/2.11. Reachable via `DefaultInterleavedEpilogueTensorOp` (`default_epilogue_tensor_op.h:757,791,837`) used by `gemm/kernel/default_gemm.h:488,554` | C addend dropped whenever `beta != 0` on an interleaved layout; runtime impact inferred |
| 59 | `threadblock/interleaved_epilogue.h:59-68`, `:327-348` | FlashMLA b246af19 | free `shfl_sync` primary template returns `var`; only int32 calls `__shfl_sync`; the accumulator remap uses it with `cur_lane_id = __lane_id() & 31` `:329` | for float/half accumulators the remap is a within-thread permutation; correct only for the s8/int32 case named at `:333`, with no static_assert |
| 60 | `threadblock/epilogue_smem_accumulator.h:94-95,124-125,141-142,160-161` | FlashMLA b246af19 | `PerChannelScale` gates the scale load but `scale_frag_ptr` is indexed unconditionally | other scale modes pass an uninitialized scale fragment to the output op |
| 61 | `thread/activation.h:201-205` | FlashMLA b246af19 | `LeakyReLU::operator()(value, Params)` calls the two-arg overload without returning | undefined result for the `Params` overload |
| 62 | `threadblock/epilogue_with_reduction.h:191,696-735,778-817` | FlashMLA b246af19 | `kOobCheck = false` makes the `fetch` branch true for every row | out-of-extent rows fold into the column reduction on partial-M tiles |
| 63 | `threadblock/epilogue_with_reduction.h:397,415` | FlashMLA b246af19 | `output_column_idx` is computed at `:397` but the store uses `reduction_output_ptr[column_idx]` | reduction vector is tile-local when `threadblock_offset.column() != 0`; multi-block-N collides |
| 64 | `threadblock/epilogue_gemm_k_reduction.h:144,164-166` | FlashMLA b246af19 | reduction uses only `__shfl_xor_sync(..., 1)` and `(..., 2)`; the guard stride is `i*32` | 4-lane groups only; no width-64 adaptation |
| 65 | `threadblock/epilogue_with_visitor.h:165,267,317` | FlashMLA b246af19 | `IterationsUnroll = (true || ...)` while the loop is `#pragma unroll 1`; `kAccumulatorFragmentCount` divides by `Visitor::kIterations` | unroll control is dead; a visitor with `kIterations > 1` silently shrinks the visited fragment count |
| 66 | `threadblock/epilogue_workspace.h:83,97,100,165,186-188` | FlashMLA b246af19 | 32-wide `kWarpAccesses`/`kThreadblockAccesses` (`:97,100`) indexed by a 64-lane `lane_idx` and `warp_idx*kWarpAccesses`; raw 128b stores with no predication | upper-half lanes overlap the next 32-lane span; the last warp overruns a full-tile-only contract |
| 67 | `thread/linear_combination_bias_relu.h:37,86-109,183-193,352-356,385-389,431-434` | FlashMLA b246af19 | MACA-only specializations: `__hmax2`, `__hlt` predicate, int64 all-ones NaN threshold, and f16 values in (-1e-5,1e-5) forced to zero | rounding/saturation differ from the CUDA fallbacks |
| 68 | `thread/linear_combination_clamp.h:632-636` | FlashMLA b246af19 | `kClamp = 1 << (sizeof_bits<ElementOutput>-1)`, then clamp to `[-kClamp, kClamp-1]` | UB/sign error for 32-bit output |
| 69 | `thread/linear_combination_params.h:59-65` | FlashMLA b246af19 | MACA branch type-puns `alpha`/`beta` into `alpha_data`/`beta_data` with `reinterpret_cast` | alpha/beta storage is type-punned only on MACA |
| 70 | `thread/linear_combination.h:296,319` | McFlashInfer 4d23f89 | scalar overloads multiply the raw source/accumulator while the array path converts through `NumericConverter` | rounding differs when `ElementCompute` differs from the source/accumulator type |
| 71 | `thread/linear_combination_bias_elementwise.h:72,76,96` | McFlashInfer 4d23f89 | `ElementOutput = ElementC_` while `ElementZ` is the stored type and `FragmentOutput = FragmentZ` | output alias and store type disagree |
| 72 | `thread/linear_combination_dgelu.h:137,148,174,200-209` | McFlashInfer 4d23f89 | `threshold_` is stored and set to NaN by `set_k_partition`, but neither operator reads it | threshold has no effect; only `participates_in_reduction_` takes effect |
| 73 | `thread/linear_combination_with_elementwise.h:137,182-224` | McFlashInfer 4d23f89 | the elementwise `tensor` argument and `threshold_` are never read in either operator | functor is a plain linear combination |
| 74 | `thread/linear_combination_tensor_broadcast.hpp:62,65,142` | McFlashInfer 4d23f89 | uses `cute::is_same_v` without including cute; no in-tree file includes this header; xcore1000 probe fails with undeclared `cute` | dead file; unusable as written |

## Invariants

1. `Count` in the SMEM `Epilogue` path must equal `OutputTileIterator::kElementsPerAccess`
   (both sides are reinterpret-cast, `epilogue.h:541-557`). In direct-store kernels
   `Count` is the store's N width: `FragmentOutput = Array<ElementBias,kCount>` and the
   store writes `sizeof(FragmentOutput)` bytes at `(row, col)`.
2. `Scale` is compile-time state. `Nothing`/`OnlyAlphaScaling` disable the source load
   even if `beta != 0`; `NoBetaScaling` forces a source load even if `beta == 0`.
3. In the FragmentSource path, `sizeof(FragmentOutput)` must be in {1,2,4,8,12,16} bytes.
4. `MacaLinearCombinationScale` requires non-null `scale_n`/`scale_m` whenever
   `FuseScale != NoScaleAsBs`; `no_fuse` is the only pass-through path and also drops
   bias and azp.
5. A `Maca*` primary `operator()` is empty; an unmatched specialization produces no
   output and no error.
6. `kMacaEpilogueReduceTag` must match the kernel's `StoreVector` sizing; a wrong tag
   feeds the epilogue the wrong number of accumulator vectors.
7. The kernel passes `ptr_C`, never `ptr_D`, to the direct-store epilogue
   (`maca_gemm_universal.h:485-491`); treat C and D as aliased.
8. Group kernels: `Daddr` is only meaningful in the four fused fp16/bf16 nn/nt/tn/tt
   specializations; elsewhere only `Caddr` is written.
9. Public `MacaEpilogueDirectStore` requires `OutputOp::kCount == 4` despite its
   `kCount >= 2` assert; the vector casts reinterpret an `Array<ElementOutput,kCount>`
   as a four-element access type (`epilogue_direct_store.h:507-508, :616-632`).
10. `EpilogueWithReduction`'s reduction vector is block-local: it writes
    `reduction_output_ptr[column_idx]` without `threadblock_offset.column()`
    (`epilogue_with_reduction.h:413`). Multi-block-N launches collide.
11. `PredicatedTileIterator` PermuteD addressing depends on `thread_start_column_`,
    but `operator++` only advances `thread_start_row_`
    (`predicated_tile_iterator.h:415-426, :644-689`), so permuted addresses go stale
    after the first iteration.
12. `PredicatedTileIteratorAffineRankN` Rank==2 must be constructed with
    `Params(Layout)`; the `(extent, layout)` constructor leaves
    `rank2_inc_col/row` unset (`predicated_tile_iterator_affine.h:154-194,
    :205-206`), and a Rank==2 null pointer does not clear the mask (`:348-351`).
13. `SharedLoadIteratorMixed` int32 specializations silently require
    `ThreadMap::kElementsPerAccess` of 16 or 8
    (`shared_load_iterator_mixed.h:295, :456`); a mismatched map corrupts the
    fragment.

## Failure modes

- **Wrong Count**: partial stores / wrong column span, or a compile failure in the SMEM
  path (`Array<T,N>` has no converting constructor).
- **Wrong Scale**: `OnlyAlphaPerChannelScaling` on base `LinearCombination` silently
  applies beta; `Nothing` on a functor expecting the source drops it.
- **Null source with NoBetaScaling**: device fault even when beta==0.
- **Unmatched Maca specialization**: empty `operator()` -> output buffer untouched.
- **Group kernels without output_op**: alpha/beta/bias/activation ignored for 15/19
  specializations; `Daddr` not written by any of them.
- **MoE**: output always bf16 (`Tc = maca_bfloat16`); w4a16 ignores both scales.
- **w8a16 contiguous**: bias-only with `batch_B*N` offset while `Caddr` omits the batch
  offset; default `ScaleAvBv` + null-bias params risks a null load.
- **D != C**: direct-store path writes C.
- **MacaEpilogueDirectStore with kCount 2 or 3**: every plain and permuted vector
  cast reinterprets the fragment as four elements, reading and writing out of
  bounds; the header's `kCount >= 2` assert does not catch it.
- **Public int32 16x16x32 tensor-op epilogue**: public selects the 16x8
  `TensorOpPolicy` mapping (`tile_iterator_tensor_op.h:148, :218`); only SDK
  2.10.0 has the `TensorOpMacaPolicy` layout for this shape.
- **SDK fused-group functor called against public 2.20.2**: public
  `LinearCombination`/`Generic`/`Relu` have no `FragmentSource` overload, so the
  one-argument call does not compile.
- **EpilogueWithReduction with more than one N threadblock**: the block-local
  reduction output collides between blocks.
- **PredicatedTileIterator with PermuteD**: addresses after the first iteration
  use a stale `thread_start_column_`.
- **32-lane assumptions** in inherited paths: `EpilogueWithBroadcast` (:285),
  `EpilogueWithReduction` (:192), `EpilogueWorkspace` (:83),
  `OutputTileOptimalThreadMap` (:201, :226, :291) all assume 32 lanes; the MACA wave is
  64. Header-only; the live frontend avoids these paths.
- **ParamsBase non-MACA memcpy branch**: ill-formed and copies beta from alpha_data
  (`public: linear_combination.h:140-141`).

## MACA vs public/CUTLASS boundary

- Public 2.20.2 and SDK 2.10.0 `thread/` differ only in the 6 files listed above; 16 of
  22 public `thread/` files are byte-identical. Overall 56 of 76 public files are
  byte-identical; the SDK adds 67 files, including 62 `maca*` files and the
  FragmentSource overlay. The s08 subset alone is 32 identical / 6 differing; the
  s08 differences are `activation.h`, `linear_combination_generic.h`,
  `epilogue_with_reduction.h` (printf/whitespace), `predicated_tile_iterator_affine.h`
  (comment), `tile_iterator_simt.h` (one alias) and `tile_iterator_tensor_op.h`
  (Maca policy). The s09 subset is 24 / 14; its behavioral additions are the 64-lane
  Maca layer, `FragmentSource` on base/Relu, `ScaleBiasKind`/`ScaleBlockwiseKind`
  and the fp64 direct-store path.
- The 64-lane MACA variants (`MacaRowArrangement`, `OutputTileOptimalMacaThreadMap`,
  `TensorOpMacaPolicy`, `FragmentIteratorMacaTensorOp`) are SDK-only. Public's
  non-interleaved `OutputTileOptimalThreadMap` is 32-lane (`:291`), but
  `InterleavedOutputTileThreadMap` / `InterleavedConvOutputTileThreadMap` already use
  `kWarpSize=64` (`public: output_tile_thread_map.h:618`, `:679`), and
  `DefaultInterleavedEpilogueTensorOp` wires them into `InterleavedEpilogue`
  (`public: default_epilogue_tensor_op.h:596-618`). The public tree is mixed-width.
  No public header references the four SDK-only types (grep), so they cannot be
  reached from public code.
- Public int32 16x16x32 tensor-op epilogues use the 16x8 `TensorOpPolicy` mapping;
  SDK 2.10.0 selects `TensorOpMacaPolicy` for exactly that shape (`SDK: :80-87`).
  This is a layout-correctness difference, not only a performance difference.
- Public `MacaEpilogueDirectStore` and both `Default*DirectStore` adapters are
  unwired: the class has no in-tree consumer and the adapters have no caller. The
  live MACA direct-store path is the SDK-only `Maca*` family, not this engine.
- `Epilogue`, `EpilogueDirectStore`, `EpilogueWithBroadcast`, `EpilogueWithReduction`,
  `EpilogueWithVisitor`, `InterleavedEpilogue`, `EpiloguePlanarComplex`,
  `EpilogueWorkspace`, `EpilogueGemmKReduction` are inherited and are not what
  `frontend_op` dispatches to. `EpilogueWorkspace`, `EpilogueWithVisitor` and
  `EpilogueSmemAccumulator` have no in-tree non-epilogue consumer.
- The live path is `gemm_config.h -> DefaultMacaEpilogueDirectStoreAdapter ->
  MacaEpilogueNormalDirectStore` for plain GEMM, and the group/moe/masked/contiguous
  `Maca*` families for their frontends. `MacaDefaultEpilogueTensorOp` is the SDK glue
  that maps a TensorOp Mma to those families.
- Verified only by header reading: runtime behaviour of the predicator builtins, the
  `__MACA__`/`__MACA_ARCH__`/`__CUDACC_VER_MAJOR__` combinations, `cp_async_zfill`
  destination addressing (possible missing `+ lane` in masked/contiguous i8 kernels),
  and whether every specialization is reachable from a public frontend entry point.

## Evidence locators

- `/opt/maca/include/mctlass/epilogue/thread/linear_combination.h:57-67`, `:79`,
  `:165-175`, `:176-182`, `:245-263`.
- `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/epilogue/thread/linear_combination.h:132-143`.
- `/opt/maca/include/mctlass/epilogue/thread/scale_type.h:48-94`.
- `/opt/maca/include/mctlass/epilogue/thread/maca_linear_combination_scale.h` (whole file, 311 lines).
- `/opt/maca/include/mctlass/epilogue/thread/maca_linear_combination_moe.h:86-91`.
- `/opt/maca/include/mctlass/epilogue/thread/activation.h:55-60`, `:151-185`, `:189-265`,
  `:394-429`, `:433-469`, `:473-510`, `:514-550`, `:562-621`.
- `/opt/maca/include/mctlass/functional.h:259-264`, `:3222-3387`.
- `/opt/maca/include/mctlass/epilogue/threadblock/epilogue.h:118-131`, `:240-269`, `:455-531`.
- `/opt/maca/include/mctlass/epilogue/threadblock/epilogue_direct_store.h:172-186`,
  `:258`, `:342`, `:534-537`, `:702-950`.
- `/opt/maca/include/mctlass/epilogue/threadblock/output_tile_thread_map.h`
  (SDK): `RowArrangement` 191-266, `MacaRowArrangement` 276-351,
  `OutputTileOptimalMacaThreadMap` 369-684, `OutputTileOptimalThreadMap`
  702-1020, interleaved maps 1030-1145; `__shfl_sync_host` 510-527, 631-649,
  842-860, 964-982.
- `/opt/maca/include/mctlass/epilogue/threadblock/predicated_tile_iterator.h:70-107`,
  `:232-270`, `:379-469`, `:505`, `:579`, `:906`, `:1204`.
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_epilogue_direct_store/maca_epilogue_direct_store_base.h:67-78`.
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_group_epilogue_direct_store/maca_group_epilogue_direct_store_base.h:76-90`.
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_masked_group_epilogue_direct_store/maca_masked_group_epilogue_direct_store_base.h:76-84`.
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_moe_epilogue_direct_store/maca_moe_epilogue_direct_store_base.h:72-85`.
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_contiguous_group_epilogue/maca_contiguous_group_epilogue_base.h:76-90`.
- `/opt/maca/include/mctlass/gemm/kernel/maca_gemm_universal.h:73-76`, `:485-491`.
- `/opt/maca/include/mctlass/frontend_op/gemm_config.h:96-106`.
- `/opt/maca/include/mctlass/frontend_op/mctlass_contiguous_grouped_gemm.h:33-34`, `:97-104`.
- Public inherited stack: `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/epilogue/`
  - `threadblock/epilogue_base.h:84-95, 100-232`; `epilogue_with_reduction.h:143-145,
    189, 192, 256-257, 413`; `epilogue_with_visitor.h:164-165, 317`;
    `interleaved_epilogue.h:59-68, 145`; `epilogue_planar_complex.h:355`;
    `epilogue_smem_accumulator.h:124-125, 156, 160-161`;
    `epilogue_gemm_k_reduction.h:125-128, 163-167`.
  - `threadblock/epilogue_direct_store.h:382, 507-508, 522, 616-632, 684-695,
    724, 749-781, 813-848, 853-950`; `threadblock/default_epilogue_direct_store.h:52-86`.
  - `threadblock/predicated_tile_iterator.h:101-107, 261-266, 415-426, 466-469,
    505, 579, 644-689, 906, 1204`; `predicated_tile_iterator_params.h:124, 233,
    267, 312-315, 322`; `predicated_tile_iterator_affine_layout_params.h:82-148`;
    `predicated_tile_iterator_blas3.h:111, 197-198, 524-529, 561`.
  - `threadblock/output_tile_thread_map.h:291, 397, 426-444, 518, 549-567, 618, 679`;
    `threadblock/epilogue_visitor_with_softmax.h:204, 233-234, 249, 375-379,
    388-401, 424-430, 437, 448`.
  - `warp/tile_iterator_tensor_op.h:148, 163-176, 218, 227-309, 231-246`;
    `warp/tile_iterator_tensor_op_mixed.h:332-336`; `warp/tile_iterator_simt.h:43,
    223-228`; `warp/tile_iterator_volta_tensor_op.h:217-219, 230, 414`;
    `warp/fragment_iterator_volta_tensor_op.h:140, 232`;
    `threadblock/shared_load_iterator_mixed.h:295, 456`.
- SDK-only fp64 direct-store: `/opt/maca/include/mctlass/epilogue/threadblock/epilogue_direct_store.h:517, 539, 559-560, 644-703`.

## Verbatim anchor

`public`/SDK `epilogue/thread/linear_combination.h` (SDK lines 165-175):

```cpp
  MCTLASS_HOST_DEVICE
  bool is_source_needed() const {
    if (Scale == ScaleType::NoBetaScaling) return true;

    if (Scale == ScaleType::OnlyAlphaScaling) return false;

    if (Scale == ScaleType::Nothing) return false;

    return beta_ != ElementCompute(0);
  }
```

SDK `threadblock/epilogue_direct_store.h:548-563` (the live store-path dispatch):

```cpp
    if (!output_op.is_source_needed()) {
      if ((platform::is_same<layout::MacaRowMajorTensorOpMultiplicandCongruous4x4Perm<
            sizeof_bits<half_t>::value, int(128 / sizeof(half_t))>, LayoutB>::value) ||
          ...
```
(abridged; see the file for the full condition.)

## Related

`api-mctlass-ex-linear-combination-scale`, `api-mctlass-device-gemm`,
`technique-epilogue-fusion`, `technique-fine-grained-quantization`.
