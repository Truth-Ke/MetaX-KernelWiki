---
id: api-mctlass-ex-contiguous-grouped-gemm
title: MCTlassEx contiguous grouped GEMM
type: api
api_kind: ex-api
api_name: mctlassContiguousGroupedGemm / MacaContiguousGemmGroupedAdapter / ContinuousGroupedGEMM
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTlassEx; verify the contiguous-grouped entry points per SDK"
chips: [c500, c550]
dtypes: [int8, fp8, bf16]
languages: [mctlass-cpp, python]
tags: [mctlass, mctlass-ex, grouped-gemm, contiguous-grouped-gemm, kernel-selection, api-contract]
confidence: verified
evidence_basis: "Installed SDK 3.8.2.6 frontend_op header, gemm kernel/device/threadblock headers and the prebuilt mctlassEx 0.1.1 pybind are the primary evidence. No C500/C550 numeric run for this API is recorded. Deep2 c06 re-read the only in-tree C++ consumer at mcoplib 39511c53: the .cu is 80 lines, fixes no CTA, and its extension target was removed; the historical target at 04c43a8 lacked $MACA_PATH/include and the mctlassEx link. SGLang is a live Python consumer at pin 5e6ce8f9 via ContinuousGroupedGEMM; that path is source-read only."
reproducibility: snippet
aliases: [ContinuousGroupedGEMM, mctlass_contiguous_group_gemm, mctlassContiguousGroupedGemm]
constraints:
  - "Problem is segmented by seg_indptr: the I8 kernel uses batchsize+1 cumulative ends with seg_indptr[0]==0; the bf16 x int8 W8A16 specialization instead uses batchsize entries (cumulative ends, no leading zero)."
  - "Only the I8 kernel uses weight_indices[e] to select the B expert of segment e; the W8A16 specialization ignores weight_indices and uses batch_id."
  - "Index-level consequence differs by branch: I8 reads weight_indices[batch_id], so pointer aliasing seg_indptr would expose seg_indptr[batch_id] (0 only for batch 0 by the leading-zero convention; cumulative row offsets for later batches, potentially out of [0,E_B)); W8A16 ignores weight_indices and uses batch_id. The old Wiki note \"expert 0 for every segment\" is not supported by this index derivation; field type still needs SDK header check."
  - "m_num_tiles_indptr must be [0]=0 then the prefix sum of ceil((seg_indptr[i+1]-seg_indptr[i])/block_size_m), computed with the same block_size_m as the selected kernel (m_num_tiles_indptr helper)."
  - "get_blocksize_m returns -1 for unsupported dtype/layout; it computes gemm_m = M/batchsize, so batchsize==0 divides by zero."
  - "Only five threadblock shapes have a real mainloop: i8 TN 16/32/64/128 x128x256 and w8a16 TT 128x128x64. Any other instantiation compiles to the empty primary Mma and empty epilogue, so C is untouched."
  - "lda/ldb/ldc/ldd in Arguments are overwritten with K,K,N,N by run_w8a8/run_w8a16; custom strides are silently ignored."
  - "A uint8 B operand is reinterpreted as int8_t by run_w8a16; weight values above 127 are read with the wrong sign."
  - "NormalScale is dead in this SDK (declared '(not use now)' at :35); only FuseScale changes behavior."
  - "The 18-argument contiguousGroupedArguments constructor initializes weight_indices from seg_indptr (:153); use the 15-argument field-wise constructor."
  - "Python ContinuousGroupedGEMM builds self.config only inside get_blocksize_m; calling __call__ or compute_m_num_tiles_indptr first raises AttributeError."
  - "Consumer (mcoplib `39511c53`): `grouped_gemm_mctlass_int8_cuda.cu:33-43` instantiates the i8 TNT config and launches at :78. The .cu fixes no CTA; `gemm_i8_tnt_kernel_selector` picks 16/32/64/128x128x256 at run time. The frontend passes `Stages=4` and AlignmentA/B=16 as template arguments; each per-shape threadblock shadows the stage count (2/2/2/4, w8a16 1)."
  - "The consumer exports `get_blocksize_m`, which returns -1 on an unsupported pair; pybind passes that through. The launcher never calls `can_implement` and discards the returned `Status`."
  - "Both mcoplib mctlass targets were removed in `f325795`. At `04c43a8` they were registered (`setup.py:632-636`, `CMakeLists.txt:608-666`) but added neither `$MACA_PATH/include` nor `mctlassEx`, unlike `sgl_kernel`."
  - "Consumer reachability (SGLang `5e6ce8f9`): `ContinuousGroupedGEMM` is live in `ep_moe_kernels.grouped_gemm_triton`. The W4A8 branch (`ep_moe_kernels.py:3041-3073`) is not env-gated; the INT8 branch (`:3083-3097`) is gated by `ENABLE_MACA_SGLANG_GROUPED_GEMM_MCTLASS_INT8` (default 1). Both call `get_blocksize_m` -> `compute_m_num_tiles_indptr` -> `gemm([M,N,K], A, B, C, scale_a, scale_b, None, seg_indptr, weight_indices, m_num_tiles_indptr)`."
  - "The SGLang W4A8 branch feeds a `quint4x2` B whose last dim is K/2 while the call names K as the activation K. This contradicts the SDK `get_gemm_compute_type` rule (static, type-only: bf16 x {int8,uint8}; no 4-bit flavor). Whether the deployed wheel frontend handles pack factor outside the SDK header is inferred/open."
related: [kernel-grouped-gemm, kernel-moe, kernel-mctlass-integration, api-mctlass-ex-masked-grouped-gemm, api-mctlass-ex-scaled-gemm, technique-persistent-kernels]
sources: [sdk-maca-3-8-2-6, doc-mcoplib-gemm-tn-configure, commit-mcoplib-f325795aac1e, repo-mctlass-readme-mx, repo-vllm-metax-release-notes, repo-sglang-mctlass]
version_sensitive: vs-mctlassex-0.1.1
notes: "C550 package-scope is family-inherited (same XCORE 1.0); no C550 test exists, so do not present it as verified."
---

# MCTlassEx contiguous grouped GEMM

Contiguous grouped GEMM handles a ragged set of segments that are contiguous in
the A/C buffers. It is **not** masked grouped GEMM and it is **not** the MoE
`mctlassMoeGemm` API, nor the array-of-pointers `MacaGemmGrouped` API (which
takes per-problem pointer arrays and is what `gemm_group_config.h` configures).
The public snapshot `3d125cdd` has no `mctlass_contiguous_grouped_gemm.h`; all
line numbers below are the installed SDK unless marked `public`.

## C++ surface

`mctlass_ex.h` includes this frontend directly (`mctlass/mctlass_ex.h:5`), so
`mctlassContiguousGroupedGemm` is the public C++ entry point in the SDK:

```cpp
// frontend_op/mctlass_contiguous_grouped_gemm.h:16-37
template <
  typename ElementA_, typename LayoutA_,
  typename ElementB_, typename LayoutB_,
  typename ElementC_, typename LayoutC_,
  typename ElementCompute_,
  typename ArchTag_ = mctlass::arch::Sm80,
  scaleType::ScaleBiasKind FuseScale = scaleType::ScaleAvBv,
  scaleType::Kind NormalScale = scaleType::Nothing    // (not use now)
>
class mctlassContiguousGroupedGemm;
```

`NormalScale` is never read; only `FuseScale` reaches the epilogue
(`:34-35, :48`). `ElementAccumulator` is fixed to `int32_t` (`:50`).

Key nested types:

- `gemmDataType` (`:52-60`): NOT_SUPPORTED, I8, FP16, BF16, FP32, FP64,
  WQUANT8_ABF16. `gemmLayoutType` (`:63-73`): TTT/TTN/TNT/TNN/NTT/NTN/NNT/NNN.
- `gemmKernel` (`:75-82`): NOT_SUPPORTED, I8_TN_16/32/64/128X128X256,
  W8A16_TT_128X128X64.
- `epilogueParams` (`:89-105`): `{scale_a, scale_b, bias}`; `quantscaleParams`
  (`:107-118`): `{pack_factor, group_size, scale_b_quant}`.
- `contiguousGroupedArguments` (`:120-171`): ptr_A/B/C/D, seg_indptr,
  weight_indices, m_num_tiles_indptr, batchsize, M, N, K, batch_stride_A..D,
  lda..ldd. Three constructors; the 18-argument one is defective (below).
- `Arguments` (`:173-192`): mode (default `kGroupedContiguous`), epilogue,
  scale params, base args.

## Line-level map

Prefixes: `F` = `/opt/maca/include/mctlass/frontend_op/`,
`K` = `/opt/maca/include/mctlass/gemm/kernel/`,
`D` = `/opt/maca/include/mctlass/gemm/device/`,
`T` = `/opt/maca/include/mctlass/gemm/threadblock/`,
`E` = `/opt/maca/include/mctlass/epilogue/threadblock/`,
`PY` = `/opt/conda/lib/python3.12/site-packages/mctlassEx/`.

| Symbol | path:line-line | Role |
|---|---|---|
| `mctlassContiguousGroupedGemm` | `F/mctlass_contiguous_grouped_gemm.h:16-37` | class + dead `NormalScale` |
| dtype/layout/kernel enums | `F/mctlass_contiguous_grouped_gemm.h:52-82` | 7 dtype tags, 8 layouts, 5 kernels |
| `epilogueParams` / `quantscaleParams` | `F/mctlass_contiguous_grouped_gemm.h:89-118` | scale_a/scale_b/bias, pack_factor/group_size/scale_b_quant |
| `contiguousGroupedArguments` | `F/mctlass_contiguous_grouped_gemm.h:120-171` | field set; 18-arg ctor bug at :153 |
| `Arguments` | `F/mctlass_contiguous_grouped_gemm.h:173-192` | mode + params + base args |
| `get_gemm_compute_type` | `F/mctlass_contiguous_grouped_gemm.h:195-218` | static, type-only (no pack factor) |
| `get_gemm_layout_type` | `F/mctlass_contiguous_grouped_gemm.h:220-252` | 3-letter layout code |
| `is_gemm_supported` | `F/mctlass_contiguous_grouped_gemm.h:254-263` | I8/W8A16 + TTT/NNN/TNT/TNN |
| i8 selector | `F/mctlass_contiguous_grouped_gemm.h:265-278` | `gemm_m = M/batchsize`; 16/32/64(K<4096)/128 |
| w8a16 selector | `F/mctlass_contiguous_grouped_gemm.h:280-283` | always 128x128x64 |
| `gemm_kernel_selector` | `F/mctlass_contiguous_grouped_gemm.h:285-298` | I8 only TNT, W8A16 only TTT |
| `get_blocksize_m` | `F/mctlass_contiguous_grouped_gemm.h:330-353` | `-1` unsupported; 16/32/64/128/128 |
| `compute_m_num_tiles_indptr` | `F/mctlass_contiguous_grouped_gemm.h:355-362` | `<<<1,1>>>` helper launch |
| helper kernel | `F/utils_device_kernel.hpp:3-17` | one thread: `[0]=0`, prefix of `ceil(m/block)` |
| `run_w8a8` | `F/mctlass_contiguous_grouped_gemm.h:369-552` | 4 shape branches; no trailing return |
| `run_w8a16` | `F/mctlass_contiguous_grouped_gemm.h:554-617` | 1 branch; `{0,0,scale_b_quant}`; no trailing return |
| `operator()` | `F/mctlass_contiguous_grouped_gemm.h:618-632` | bf16 x {int8,uint8} -> run_w8a16; int8 x int8 -> run_w8a8; else kErrorInvalidDataType |
| `gemmContiguousGroupedConfig` | `F/gemm_config.h:353-398` | wraps `MacaDefaultGemmContiguousGrouped::GemmKernel` in `MacaContiguousGemmGroupedAdapter` |
| default kernel | `K/maca_default_gemm_contiguous_grouped.h:34-86,134-204` | MapArguments + DefaultGemmKernel + `MacaContiguousGemmGrouped<...,kInternalTranspose>` |
| default epilogue wrapper | `E/maca_default_epilogue_tensor_op.h:187-219` | `MacaContiguousGroupedDefaultEpilogueTensorOp` |
| default grouped Mma | `T/maca_default_contiguous_grouped_mma.h:119-164` | TensorOp, row-major C assert, `DefaulMacaContiguousGroupedMma` (sic) |
| contiguous kernel | `K/maca_contiguous_grouped_gemm.h:26-364` | same-element-type kernel (int8) |
| its batch lookup | `K/maca_contiguous_grouped_gemm.h:310-332` | m_num_tiles_indptr linear walk, seg/weight offsets |
| its epilogue call | `K/maca_contiguous_grouped_gemm.h:350-362` | output_op, ptr_C, batch_id, batch_B, m_start |
| W8A16 kernel spec | `K/maca_contiguous_grouped_gemm.h:365-721` | different A/B element types, QuantScaleParams |
| its batch lookup | `K/maca_contiguous_grouped_gemm.h:661-687` | seg_indptr entries are cumulative ends; `batch_B=batch_id` |
| device base | `D/maca_contiguous_grouped_gemm_base.h:32-35` | `MacaContiguousGroupedGemmBase<BaseKernel>` |
| grid init | `D/maca_contiguous_grouped_gemm_base.h:189-204` | `grid_x=ceil(M/kTileM)+batchsize-1`, `grid_y=ceil(N/kTileN)`, z=1 |
| `update` | `D/maca_contiguous_grouped_gemm_base.h:207` | returns kSuccess, does nothing |
| adapter | `D/maca_contiguous_grouped_gemm_adapter.h:12-13` | `MacaContiguousGemmGroupedAdapter<GemmKernel>` |
| adapter blocksize | `D/maca_contiguous_grouped_gemm_adapter.h:68-70` | returns `ThreadblockShape::kM`, not the selector |
| Mma primary (empty) | `T/maca_contiguous_grouped_mma_multistage.h:58-123` | empty `operator()` |
| i8 16x128x256 | `T/maca_contiguous_grouped_mma_multistage/maca_contiguous_grouped_mma_multistage_i8_tn_16x128x256.h:53-436` | real mainloop |
| i8 32x128x256 | `.../maca_contiguous_grouped_mma_multistage_i8_tn_32x128x256.h:53-408` | real mainloop |
| i8 64x128x256 | `.../maca_contiguous_grouped_mma_multistage_i8_tn_64x128x256.h:53-478` | real mainloop |
| i8 128x128x256 | `.../maca_contiguous_grouped_mma_multistage_i8_tn_128x128x256.h:53-640` | real mainloop |
| w8a16 TT 128x128x64 | `.../maca_contiguous_grouped_mma_multistage_w8a16_tt_128x128x64.h:50-427` | bf16 x int8 with per-N dequant |
| per-shape include list | `.../maca_contiguous_grouped_mma_multistage_kernel.h:1-6` | includes all five |
| epilogue primary (empty) | `E/maca_contiguous_group_epilogue/maca_contiguous_group_epilogue_base.h:38-91` | empty `operator()` |
| epilogue i8 128 | `E/maca_contiguous_group_epilogue/maca_contiguous_group_epilogue_i8_tn_128x128x256.h:32-239` | per-row A + per-column B scale, direct store |
| epilogue i8 16/32/64 | `.../maca_contiguous_group_epilogue_i8_tn_m16m32m64x128x256.h:32-233` | same, reduce-tag layout |
| epilogue w8a16 | `.../maca_contiguous_group_epilogue_w8a16_tt_128x128x64.h:30-166` | bias add + f32->bf16 store |
| dead mcoplib consumer | `mcoplib/op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu:1-80` | only in-tree C++ call site; unbuilt at HEAD |

## Mechanism

### Frontend selection

1. `get_gemm_compute_type()` is **static** and type-only (`:195-218`): if
   `ElementA != ElementB` it returns `GEMM_WQUANT8_ABF16` only for
   bf16 x {int8,uint8}, else NOT_SUPPORTED; if equal it maps int8 -> I8,
   half -> FP16, bf16 -> BF16, float -> FP32, double -> FP64. Unlike
   `mctlassGemmScale` (`mctlass_gemm_scale.h:220-249`), it does **not** consult
   `pack_factor`, so contiguous has no int4 flavor.
2. `is_gemm_supported()` accepts only I8 or WQUANT8_ABF16 and layouts
   TTT/NNN/TNT/TNN (`:254-263`). The selector then narrows further: I8 only
   TNT (A RowMajor, B ColumnMajor, C RowMajor), W8A16 only TTT.
3. `get_blocksize_m(batchsize, M, N, K)` (`:330-353`) returns `-1` when
   `is_gemm_supported` fails or the selector returns NOT_SUPPORTED; otherwise
   `gemm_m = M/batchsize` and `<=16 -> 16`, `<=32 -> 32`,
   `<=64 && K<4096 -> 64`, else 128 (W8A16 always 128).

### Exact specializations selected

All five configs pass `Stages=4` as the `gemmContiguousGroupedConfig` template
argument, use `InstructionShape = GemmShape<16,16,16>`, `AlignmentA=16`,
`AlignmentB=16`, and
`EpilogueOutputOp = MacaLinearCombinationScale<int32_t,4,float,bf16,kScale>`
(W8A16: `float` accumulator). The per-shape threadblock classes shadow the
stage count with 2/2/2/4 (w8a16 1), as listed below.

| Frontend kernel | Config site | ThreadblockShape; WarpShape | Selected threadblock class | Selected epilogue |
|---|---|---|---|---|
| `I8_TN_16X128X256` | `:428-468` | 16x128x256; 16x32x256 | `MacaContiguousGroupedMmaMultistage<16x128x256,...>` -> `..._i8_tn_16x128x256.h:53-69` | `..._i8_tn_m16m32m64x128x256.h:32-48` |
| `I8_TN_32X128X256` | `:469-509` | 32x128x256; 32x32x256 | `..._i8_tn_32x128x256.h:53-69` | same m16m32m64 file |
| `I8_TN_64X128X256` | `:510-550` | 64x128x256; 64x32x256 | `..._i8_tn_64x128x256.h:53-69` | same m16m32m64 file |
| `I8_TN_128X128X256` | `:387-427` | 128x128x256; 64x64x256 | `..._i8_tn_128x128x256.h:53-69` | `..._i8_tn_128x128x256.h:32-47` |
| `W8A16_TT_128X128X64` | `:573-616` | 128x128x64; 32x128x64 | `..._w8a16_tt_128x128x64.h:50-66` | `..._w8a16_tt_128x128x64.h:30-45` |

Every specialization condition requires the iterator layouts
(RowMajor A / ColumnMajor B for i8, RowMajor A / RowMajor B for w8a16) and the
element pair (int8/int8 or bf16/int8), not just the threadblock shape.

Per-shape constants (each class shadows the frontend `Stages`):

| File | Constants | kStages | accum access | kSmemSize | MMA_M x MMA_N | K tile |
|---|---|---|---|---|---|---|
| i8 16x128 | `:98-123` | 2 | 2 | 20480 | 1 x 2 | 256 |
| i8 32x128 | `:98-123` | 2 | 2 | 24576 | 2 x 2 | 256 |
| i8 64x128 | `:98-123` | 2 | 2 | 32768 | 4 x 2 | 256 |
| i8 128x128 | `:102-128` | base 4 | 4 | 65536 | 4 x 4 | 256 |
| w8a16 128x128x64 | `:108-137` | 1 | 8 | 24576 | 2 x 8 | 64 |

The i8 kernels stage with `__builtin_mxc_ldg_b128_bsm_predicator` /
`BUILTIN_MMA_16X16X16_I8`; the w8a16 kernel loads B into registers, expands
each int8 with `__builtin_mxc_sbfe(..., 8)` and multiplies by the bf16
per-N scale before `__builtin_mxc_mma_16x16x16bf16`.

### Device launch and kernel indexing

`MacaContiguousGroupedGemmBase::initialize` (`D/..._base.h:189-204`) sets

```
grid_x = ceil(M / TileM) + batchsize - 1
grid_y = ceil(N / TileN)
grid_z = 1
```

and builds `BaseKernel::Params(args, workspace)`. This is the standard
sufficient bound for `sum_i ceil(seg_rows_i / TileM)`. `run()`
(`:210-224`) launches `Kernel<BaseKernel>` with 0 dynamic shared memory; the
kernel allocates `__shared__ int8_t smem_data[kSmemSize]` statically.

`MacaContiguousGemmGrouped::operator()` (`K/maca_contiguous_grouped_gemm.h:304-363`)
then, per block:

```
bidy = blockIdx.x; bidx = blockIdx.y; bidz = blockIdx.z
batch_id = first i with bidy < m_num_tiles_indptr[i+1]      // :311-316
if (batch_id < 0) return;                                   // :317-319
bidy -= m_num_tiles_indptr[batch_id]                        // :322-324
m_start = seg_indptr[batch_id]
gemm_M  = seg_indptr[batch_id+1] - m_start
batch_B = weight_indices[batch_id]
ptr_A  += m_start * K
ptr_B  += batch_B * N * K
ptr_C  += m_start * N
```

`bidx` is the N tile, `bidy` the within-segment M tile, `bidz` is passed
through but unused. The Mma is called with
`(ptr_A, ptr_B, gemm_M, gemm_N, gemm_K, output, smem_data, tid, bidx, bidy, bidz)`
and the epilogue with `(output_op, ptr_C, batch_id, batch_B, m_start, gemm_M,
gemm_N, output, smem_data, tid, bidx, bidy, bidz)`.

The W8A16 specialization (`:655-720`) differs in three ways:

1. It reconstructs tiles from `seg_indptr` directly: for `i` in
   `[0,batchsize)`, `cur_rows = seg_indptr[i]`,
   `cur_tiles = ceil((cur_rows - prev_rows)/TileM)`, select the segment where
   `bidy < cur_tiles + prev_tiles`, then subtract `prev_tiles`. This treats
   `seg_indptr[i]` as the **cumulative end** of segment i and never reads
   `seg_indptr[batchsize]` — a batchsize-entry convention, not the
   batchsize+1 convention of the int8 kernel.
2. `m_start = batch_id == 0 ? 0 : seg_indptr[batch_id-1]`,
   `gemm_M = seg_indptr[batch_id] - m_start`, and `batch_B = batch_id`
   (weight_indices is ignored).
3. `m_num_tiles_indptr` is not used at all. The Mma also receives
   `params.scale_params.scale_b_quant` and `batch_B`.

### Epilogue / scale contract

The i8 epilogue (`E/..._i8_tn_128x128x256.h:98-238`) and the m16m32m64 variant
(`:103-232`) apply `MacaLinearCombinationScale` with the 3-argument
`operator()(accum, scale_n, scale_m)` overload, which computes
`scale_n * scale_m * accum` and ignores bias. The scale traits are derived from
the enum value (`maca_linear_combination_scale.h:45-57`,
`scale_type.h:63-86`):

| `FuseScale` | value | `is_a_pertensor` | `is_b_pertensor` | `if_bias` |
|---|---|---|---|---|
| `ScaleAsBs` | 0 | true | true | 0 |
| `ScaleAvBs` | 1 | false | true | 0 |
| `ScaleAsBv` | 10 | true | false | 0 |
| `ScaleAvBv` (default) | 11 | false | false | 0 |

With the default `ScaleAvBv`, `scale_a` is per-row (`m_start + bidy*TileM +
ldg_offset`, `:140-143`) and `scale_b` is per-column
(`batch_B*N + stg_col + bidx*TileN`, `:150-156`). `is_*_pertensor` selects a
per-group scalar instead (`scale_a[batch_A]`, `scale_b[batch_B]`).

The w8a16 epilogue (`:92-165`) ignores `scale_a`/`scale_b` entirely (the Mma
already applied `scale_b_quant`), adds a per-N bias loaded unconditionally when
`!no_fuse` (`:109-118`) and converts f32 -> bf16 with
`__builtin_mxc_stg_b128_predicator` (`:152-160`). Because `no_fuse` is false
for the default `ScaleAvBv` and the frontend forwards
`args.epilogue_params.bias` (default `nullptr`, `:597`), a default-constructed
w8a16 call dereferences a null bias base.

## Tensor contract

| Tensor | Requirement | Evidence |
|---|---|---|
| A | `(M_total, K)` int8, RowMajor; element offset `m_start*K`; row stride forced to K | frontend `:421-424`, kernel `:330` |
| B | `(E, N, K)` int8; i8 kernels read `(N,K)` stride `(K,1)` (K-contiguous); w8a16 reads `(N,K)` stride `(1,N)` (N-contiguous); expert offset `batch_B*N*K` | kernel `:331` vs w8a16 `:187-190, :686` |
| C | `(M_total, N)` bf16, RowMajor; offset `m_start*N` | kernel `:332`, `:687` |
| seg_indptr | int32; i8: `E+1` cumulative ends with `[0]=0`; w8a16: `E` cumulative ends | kernel `:311-326` vs `:664-681` |
| weight_indices | int32 `[E]`, value in `[0, E_B)`; ignored by w8a16 | kernel `:329` vs `:684` |
| m_num_tiles_indptr | int32 `[E+1]`: `[0]=0`, `[i+1]=[i]+ceil((seg[i+1]-seg[i])/block_m)` | `utils_device_kernel.hpp:8-15` |
| scale_a | fp32, per-row (`ScaleAvBv`) or per-group scalar (`ScaleAs*`) | epilogue `:137-149` |
| scale_b | fp32, per-column (`*Bv`) or per-group scalar (`*Bs`); w8a16: bf16 per-column `scale_b_quant` | epilogue `:150-162`, w8a16 Mma `:201-205` |
| lda..ldd | **ignored**: the frontend writes K,K,N,N | frontend `:421-424`, `:610-613` |
| batch_stride_A..D | **ignored**: never copied into the kernel Arguments | kernel `:87-170` |

`m_num_tiles_indptr` must be produced with the same `block_size_m` returned by
`get_blocksize_m`; the helper's one thread (`<<<1,1>>>`, `:355-362`) does not
read the kernel selection.

## Invariants and wrong-argument behavior

1. `seg_indptr[0] == 0` for the i8 kernel, else `m_start` shifts the A/C base
   and segment 0 starts mid-tensor. The w8a16 kernel requires the opposite
   convention (no leading zero); feeding it the i8 table labels each segment
   with the next segment's expert and drops the last segment.
2. `M` passed to the kernel must equal the total rows to be computed
   (`seg_indptr[E]` in the i8 convention): the grid is sized from `M`; a
   smaller `M` skips tiles, a larger `M` only adds no-op blocks.
3. `K % 256 == 0` for the i8 kernels and `K % 64 == 0` for w8a16. The
   steady-state loads are unpredicated and the last K tile is always executed;
   a ragged K over-reads past the row and accumulates out-of-range data instead
   of zero-filling.
4. `batchsize >= 1`; `M/batchsize` is computed without a zero check.
5. Only TNT/i8 and TTT/w8a16 pass the selector. Other supported layouts fall
   to `GEMM_NOT_SUPPORTED`, so `run_w8a8`/`run_w8a16` return
   `kErrorInvalidProblem` — a returned status, not a trap.
6. Any other threadblock instantiation (for example 128x128x128) compiles
   against the empty primary Mma and empty primary epilogue and performs no MMA
   and no store: C is left untouched. Cross-element-type instantiations use a
   float `StoreVector` (`K/...:425`) and an unmatched shape there is a compile
   error rather than a no-op.
7. A `uint8` B is reinterpreted as `int8_t`; the frontend hard-codes
   `int8_t` for B in the w8a16 `gemmContiguousGroupedConfig` (`:581`).

## Failure modes

- **Silent no-op kernels**: unmatched shape/layout threadblock instantiations
  as above; the device `update()` is a stub returning `kSuccess`
  (`D/..._base.h:207`), so `update(args); run()` reuses stale params.
- **Missing return**: `run_w8a8` ends at `:551-552` and `run_w8a16` at
  `:616-617` without a `return` after the if/else chain — latent UB, but the
  selector only produces values that are handled, so it is unreachable through
  the frontend.
- **Contract mismatch in w8a16 B**: the selection tag is `LayoutB = RowMajor`,
  but the w8a16 Mma builds `mB` with `make_stride(Int<1>{}, N)`
  (`..._w8a16_tt_128x128x64.h:187-190`), i.e. B is read N-contiguous and
  K-strided — the opposite of the i8 kernels and of the Python
  `stride()[-1]==1 => "T"` convention. No in-tree caller instantiates this
  path, but a K-contiguous B would be read transposed.
- **Status ignored**: `get_blocksize_m` can return `-1`; the mcoplib wrapper
  exports it as-is and `grouped_gemm_mctlass_kernel_int8` never consumes it
  (only the Python caller can), and the launcher discards the `Status`
  returned by `mctlass_op(arguments, NULL, stream)`. By contrast, the sibling
  `moe_fused_w4a16_cuda.cu:41-46` query op converts a non-success
  `gemm_kernel_mnk` status into `TORCH_CHECK` (commit `ef4153a`, 2026-07-10;
  diff re-read; the root `04c43a8` had the printf guard).
- **Constructor defect**: the 18-argument `contiguousGroupedArguments` ctor
  sets `weight_indices(seg_indptr)` (`:153`). For the I8 branch,
  `weight_indices` is read at `batch_id`, so pointer aliasing would expose
  `seg_indptr[batch_id]` — 0 only for batch 0 by the leading-zero convention,
  cumulative row offsets for later batches and potentially out of
  `[0, E_B)`; the W8A16 branch ignores `weight_indices` and uses `batch_id`.
  The mcoplib consumer uses the 15-argument ctor (`:160-171`), which is
  correct. Field type still needs SDK header verification.
- **Stride ignoring**: `lda/ldb/ldc/ldd` and `batch_stride_A..D` are dead.
- **Null/wild scales**: the i8 epilogue always dereferences `scale_a`/`scale_b`
  under `!no_fuse`; the w8a16 epilogue always dereferences `bias_`.
- **Python**: `ContinuousGroupedGEMM.__init__` sets only `_mctlass_op`;
  `_update_config` does `self.config[k] = v` without creating `self.config`
  (`PY/ContinuousGroupedGEMM.py:10-12`). `get_blocksize_m` creates it
  (`:45-46`); `__call__` (`:93`) and `compute_m_num_tiles_indptr` (`:77`) do
  not, so the first call in that order raises `AttributeError`.
- **Dead Python knobs**: `use_fp8` is defaulted (`:13-14`) and never read;
  `is_blockwise` + non-bf16 C falls through and returns `None` silently;
  `is_blockwise` + bf16 always calls the *fp8* symbol
  `mctlass_fp8_blockwise_contiguous_group_gemm` (`:120-125`) with no dtype
  check; the int8 branch requires A int8, B int8/quint4x2, C bf16 (`:128-131`);
  `n_group` is passed only on the blockwise path; `get_gemm_type` returns an
  unset `self.layout` (`:37-38`).
- **Dead C++ knobs**: `NormalScale` is never read; `GatherA/GatherB/ScatterD`
  and `AccumulatorsInRowMajor` are fixed to `false`; `SharedMemoryClear` and
  `PermuteDLayout` reach the default kernel but are unused by the per-shape
  Mmas; `quantscaleParams.pack_factor/group_size` are passed as `{0,0,...}`
  by the contiguous frontend (`:598`).
- **Array path only**: `gemm_group_config.h` (Activation-parameterized
  `GemmGroupConfig`) is consumed by `mctlass_gemm_activation.h` and
  `mctlass_splitk_parallel_gemm.h`, not by this API; it points at
  `device::MacaGemmGrouped`. That API has its own hazards:
  `MacaGemmGrouped::Arguments` scans `host_problem_sizes` without a null check
  (`K/maca_gemm_grouped.h:158-171`), `MacaGemmGroupedBase::initialize` indexes
  `host_problem_sizes[0]` (`D/maca_gemm_grouped_base.h:286-310`), `update` is a
  stub (`:328`) and `run` has its launch-error check commented out (`:347-357`).

## Unbuilt/dead at pinned mcoplib HEAD

- **Both mcoplib mcTlass extension targets were removed at HEAD.** Commit
  history (source-reported, not re-opened here) says `f325795` (2026-10-08)
  dropped `sgl_grouped_gemm_mctlass_int8` and `sgl_moe_fused_w4a16`. At
  `39511c53` (2026-11-23, re-read) both sources remain but there is no target,
  no `$MACA_PATH/include` and no `mctlassEx` link. The same omissions apply to
  the `04c43a8` registration (historical locators source-reported).
- `op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu` (80 lines, not 97) is
  the only in-tree C++ consumer. It instantiates
  `mctlassContiguousGroupedGemm<int8_t,RowMajor,int8_t,ColumnMajor,
  maca_bfloat16,RowMajor,float,Sm80,ScaleAvBv>` at `:33-43`, defines
  `get_block_size_m` at `:45-50` around the frontend's static
  `get_blocksize_m`, and launches through `mctlass_op(arguments, NULL, stream)`
  at `:78` (stream at `:77`); pybind exports it at
  `grouped_gemm_mctlass_int8.cpp:4-10`. The `.cu` fixes no CTA: the frontend
  selector chooses 16/32/64/128x128x256 at run time from M/batchsize. Every
  branch passes the frontend `Stages=4` argument and AlignmentA/B=16; the
  per-shape stage counts are 2/2/2/4 (w8a16 1). The i8 kernels assume K%256.
  Epilogue params are `{scale_a, scale_b}` (nullptr bias default). The
  caller's `lda/ldb/ldc/ldd` are overwritten with `K,K,N,N`.
- **Build history.** At `04c43a8`, `setup.py:632-636` registered
  `mcoplib.sgl_grouped_gemm_mctlass_int8` and
  `mcoplib.sgl_moe_fused_w4a16`, and `CMakeLists.txt:638-666` defined the
  contiguous target under `BUILD_SGLANG_SUBMODULE`. Unlike `sgl_kernel`
  (`CMakeLists.txt:565,569`), it added neither `$MACA_PATH/include` nor the
  `mctlassEx` link, so it may never have compiled. Commit `f325795`
  (2026-10-08) removed both target names; at HEAD `39511c53` (2026-11-23)
  neither `CMakeLists.txt` nor `setup.py` contains "mctlass",
  `setup.py:838-841` registers only `sgl_kernel` and `sgl_grouped_gemm_cuda`,
  and `CMakeLists.txt` builds only `sgl_grouped_gemm_cuda`. The file is
  **unbuilt**.
- `op/sglang/include/gemm_tn_configure.h` has zero includers; it is the masked
  configuration, and the explicit contiguous instantiation in the `.cu` above is
  not wired into any target either.
- No `vLLM-metax` call site exists for `ContinuousGroupedGEMM` or
  `mctlass_contiguous_group_gemm`.
- The Python wrapper and the blockwise `mctlass_fp8_blockwise_*` entry points
  exist only in the prebuilt `mctlassEx` wheel; their kernel bodies are not in
  the installed header set (`grep -ri blockwise /opt/maca/include/mctlass`
  hits only `epilogue/thread/scale_type.h`).

## Consumer reachability (SGLang, pinned `5e6ce8f9`)

SGLang is a live Python consumer of `ContinuousGroupedGEMM` from
`ep_moe_kernels.grouped_gemm_triton`. This does not change the mcoplib
reachability above: the in-tree C++ consumer is still unbuilt.

**W4A8 branch (`ep_moe_kernels.py:3041-3073`), not env-gated.**

- Guards: A is 2-D; B is 3-D; `scale_b` is `(batch,N,1)` fp32; C is bf16
  `(M,N)`; `seg_indptr` and `weight_indices` are present; `M==0` returns early.
  If `scale_a` is None, A is bf16 and is quantized in-call by
  `scaled_int8_quant`; otherwise A is int8 with a `(M,1)` fp32 `scale_a`.
- Sequence: `b_int4 = b.view(quint4x2)` -> `get_blocksize_m(a_quant_val,
  b_int4, c, a_quant_scale, scale_b)` -> `compute_m_num_tiles_indptr(
  a_quant_val, b_int4, c, seg_indptr, m_num_tiles_indptr, blocksize_m)` ->
  `gemm([M,N,K], a_quant_val, b_int4, c, a_quant_scale, scale_b, None,
  seg_indptr, weight_indices, m_num_tiles_indptr)` (`:3059-3073`).

**INT8 branch (`ep_moe_kernels.py:3074-3124`), env-gated.**

- Entered when B is int8. It asserts B 3-D and `scale_b` 3-D, quantizes A if
  `scale_a` is None, then branches on
  `enable_maca_sglang_grouped_gemm_mctlass_int8` (parsed at `:33-35`, default
  1).
- Inside the gate it casts `seg_indptr`, `weight_indices` and
  `m_num_tiles_indptr` to int32 and runs the same
  `get_blocksize_m` -> `compute_m_num_tiles_indptr` -> `gemm([M,N,K], A, B, C,
  scale_a, scale_b, None, seg_indptr, weight_indices, m_num_tiles_indptr)`
  sequence (`:3094-3097`). Outside the gate it launches the Triton kernel
  (`:3098-3124`). The in-branch `scale_a`/`scale_b` None fallbacks
  (`:3084-3087`) allocate CPU tensors and are dead in practice;
  `scale_b.dim()` at `:3075` dereferences before them.

**Contradiction with the "no int4 flavor" note (inferred/open).** The SDK
frontend's `get_gemm_compute_type` is static and type-only: it accepts int8 or
bf16 x {int8,uint8} and has no 4-bit branch (`:195-218`), which is why this
page says contiguous has no int4 flavor (`:143-148`). SGLang nevertheless
passes a `quint4x2` B with the activation K while B's last dim is K/2. Either
the deployed wheel frontend consults pack factor/pybind state outside the SDK
header, or the path is unproven. Do not claim contiguous int4 support from
this source alone; no run record exists.

## MACA vs public/CUTLASS boundary

- Public `3d125cdd` has no `frontend_op/`, no `maca_*` file and no
  `mctlass_contiguous_grouped_gemm.h`; the frontend, the Maca threadblock
  kernels, the Maca direct-store epilogues and `MacaContiguousGemmGrouped` are
  SDK-only.
- The CUTLASS-derived scaffolding that the SDK includes alongside it is
  inherited and not used by this path: `gemm/device/gemm_grouped.h`,
  `gemm/kernel/default_gemm_grouped.h` and `gemm/device/base_grouped.h` are
  byte-identical to public, and `gemm/kernel/gemm_grouped.h` differs only in
  whitespace.
- MACA-specific: `__builtin_mxc_ldg_b128_bsm*`, `arrive_gvmcnt` /
  `arrive_bsmcnt` / `__builtin_mxc_barrier_inst`, `BUILTIN_MMA_16X16X16_I8`,
  `__builtin_mxc_mma_16x16x16bf16`, `__builtin_mxc_sbfe`, direct-store
  epilogues, and the one-thread `compute_m_num_tiles_indptr_kernel`.
- Arch: the SDK `arch.h` defines only Sm50..Sm86 (no Sm90+); the default
  template argument is `Sm80`, `MacaDefaultContiguousGroupedGemm` and
  `MacaDefaultMaskedGemm` are specialized only for `arch::Sm80`, and every
  per-shape threadblock sets `ArchTag = arch::Sm80`.
- Verification is header reading only. The `mctlassEx` wheel is a prebuilt
  binary; whether it instantiates these exact SDK templates is **unverified**.

## Evidence locators

- `/opt/maca/include/mctlass/frontend_op/mctlass_contiguous_grouped_gemm.h:16-37,52-82,89-118,120-171,173-192,195-298,330-362,369-552,554-617,618-632`
- `/opt/maca/include/mctlass/frontend_op/utils_device_kernel.hpp:3-17`
- `/opt/maca/include/mctlass/frontend_op/gemm_config.h:353-398`
- `/opt/maca/include/mctlass/frontend_op/gemm_group_config.h:36-72,108-170,206-268,304-366,402-464,500-562,598-660,696-758,794-855`
- `/opt/maca/include/mctlass/frontend_op/mctlass_gemm_scale.h:19-39,41,220-249,297-648,1072-1122,2401-2426`
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm_contiguous_grouped.h:34-86,134-204`
- `/opt/maca/include/mctlass/gemm/kernel/maca_contiguous_grouped_gemm.h:26-33,87-170,177-267,287-300,304-363,365-378,432-518,655-721`
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm_grouped.h:35-89,139-210`
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_group_gemm.h:115-189`
- `/opt/maca/include/mctlass/gemm/kernel/maca_gemm_grouped.h:27-33,74-195,300-306,317-392`
- `/opt/maca/include/mctlass/gemm/device/maca_contiguous_grouped_gemm_base.h:82-204,207,210-238`
- `/opt/maca/include/mctlass/gemm/device/maca_contiguous_grouped_gemm_adapter.h:12-70,132-166`
- `/opt/maca/include/mctlass/gemm/device/maca_gemm_grouped_base.h:286-360`
- `/opt/maca/include/mctlass/gemm/device/maca_gemm_grouped.h:21-138,194-331`
- `/opt/maca/include/mctlass/gemm/threadblock/maca_contiguous_grouped_mma_multistage.h:58-123`
- `/opt/maca/include/mctlass/gemm/threadblock/maca_contiguous_grouped_mma_multistage/maca_contiguous_grouped_mma_multistage_i8_tn_{16,32,64,128}x128x256.h` and `..._w8a16_tt_128x128x64.h` (spec lines in the per-shape table)
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_contiguous_group_epilogue/` (base `:38-91`, 128 `:32-239`, m16m32m64 `:32-233`, w8a16 `:30-166`)
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_default_epilogue_tensor_op.h:187-219`
- `/opt/maca/include/mctlass/epilogue/thread/maca_linear_combination_scale.h:45-57,140-193,241-267`
- `/opt/conda/lib/python3.12/site-packages/mctlassEx/ContinuousGroupedGEMM.py:5-131`
- SGLang `5e6ce8f9`: `python/sglang/kernels/ops/moe/ep_moe_kernels.py:33-35,3041-3073,3074-3124`;
  live caller `python/sglang/srt/layers/moe/ep_moe/layer.py:130`.
- mcoplib consumer:
  `https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu`

## Verbatim anchor

`/opt/maca/include/mctlass/gemm/kernel/maca_contiguous_grouped_gemm.h:310-332` —
the tile-to-segment walk and the three base offsets:

```cpp
    int batch_id = -1;
    for (int i = 0; i < params.batchsize; ++i) {
      if (bidy < params.m_num_tiles_indptr[i + 1]) {
        batch_id = i;
        break;
      }
    }
    if (batch_id < 0) {
      return;
    }

    // get current pointer and gemm_size
    if (batch_id > 0) {
      bidy = bidy - params.m_num_tiles_indptr[batch_id];
    }
    int m_start = params.seg_indptr[batch_id];
    int gemm_M = params.seg_indptr[batch_id + 1] - m_start;
    int gemm_N = params.N;
    int gemm_K = params.K;
    int batch_B = params.weight_indices[batch_id];
    ElementA *ptr_A = const_cast<ElementA*>(params.ptr_A) + m_start * params.K;
    ElementB *ptr_B = const_cast<ElementB*>(params.ptr_B) + batch_B * params.N * params.K;
    ElementC *ptr_C = const_cast<ElementC*>(params.ptr_C) + m_start * params.N;
```

## Evidence

- `sdk-maca-3-8-2-6` — headers and package.
- `doc-mcoplib-gemm-tn-configure` — mcoplib template context.
- `repo-sglang-mctlass` — live `ContinuousGroupedGEMM` consumer in
  `ep_moe_kernels.grouped_gemm_triton` (W4A8 and gated INT8 branches); source
  read only, no run.
- `repo-vllm-metax-release-notes` — grouped/masked GEMM release timeline
  (0.24.0/0.29.0 only).

## Related

`api-mctlass-ex-masked-grouped-gemm`, `api-mctlass-ex-scaled-gemm`,
`kernel-grouped-gemm`, `technique-persistent-kernels`.
