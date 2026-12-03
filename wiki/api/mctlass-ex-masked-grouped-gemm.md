---
id: api-mctlass-ex-masked-grouped-gemm
title: MCTlassEx masked grouped GEMM
type: api
api_kind: ex-api
api_name: MacaDefaultMaskedGroupedGemm / MacaMaskedGroupedGemmAdapter / MaskedGroupedGEMM
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTlassEx; the Python arch==80/86 test transposes scales, it does not select a kernel"
chips: [c500, c550]
dtypes: [int8, fp8, bf16, int4]
languages: [mctlass-cpp, python]
tags: [mctlass, mctlass-ex, grouped-gemm, masked-grouped-gemm, int8, fp8, kernel-selection, api-contract]
confidence: verified
evidence_basis: "Installed SDK 3.8.2.6 masked kernel/device headers and the prebuilt mctlassEx 0.1.1 pybind are the primary evidence. The wheel's kernel instantiations are binary-only, so header-verified behavior is not proof of the shipped dispatch. The mcoplib masked configuration is unbuilt at HEAD; SGLang is a live Python consumer of the masked API via MaskedGroupedGEMM, while SGLang's direct entrypoint branches are dead at the pin."
reproducibility: snippet
aliases: [MaskedGroupedGEMM, masked_group_gemm, MacaMaskedGroupedGemm]
constraints:
  - "Masked means a fixed per-group MxNxK GEMM bounded by a row count: mask[g] (int32) is the number of valid rows of group g, not a seg_indptr table. A/B/C are (n_group, M, K)/(n_group, N, K)/(n_group, M, N)."
  - "The only masked threadblock mainloop with a body is i8 TN 128x128x256 (A RowMajor, B ColumnMajor, A/B int8, C RowMajor bf16). Any other shape, layout or dtype selects the empty MacaMaskedGroupedMmaMultistage primary, so the kernel compiles and writes nothing."
  - "MacaMaskedGroupedGemm::operator() walks ceil(mask/640) 640-row chunks, but the unrolled MMA_REPEAT/MMA_10_REPEAT sequence has exactly 60 slots; mask > 38400 rows is silently truncated."
  - "There is no masked frontend_op header. mctlass_ex.h includes only gemm_scale, moe and contiguous_grouped frontends; the masked surface is gemm/kernel + gemm/device plus the prebuilt mctlassEx pybind."
  - "Python non-blockwise dispatch requires A int8, B int8/quint4x2 and C bf16; every other combination returns None. Blockwise requires C bf16 and config['scale_a']/['scale_b'] (KeyError otherwise)."
  - "The type_b/type_a == 'fp8' test in MaskedGroupedGEMM.py:102 is unreachable (dtype_to_string returns float8_e4m3fn for torch FP8), so mctlass_fp8_blockwise_masked_group_gemm is never called by this wrapper."
  - "avg_mask, num_blocks and signal have no member in the SDK MacaMaskedGroupedGemm::Arguments/Params; they exist only on the pybind/C-API surface."
  - "The SDK per-shape masked Mma fuses scale/bias/store itself; the kernel-level Epilogue object is constructed but never called (the epilogue call is commented out)."
  - "Consumer reachability (SGLang `5e6ce8f9`): live direct call in `deep_gemm.py:496-616` (`_run_masked_int8_int4_gemm`: bf16 A bitcast to int8, w13/w2 `quint4x2`, `A_packed=True`, `scale_b` only, optional SBO). Dead at the pin: `entrypoint.py:168-213` clamp/overlap branches (their only caller, `_run_masked_gemm_mx`, is never dispatched; the clamp block is commented at `deep_gemm.py:1328-1330`) and `ep_moe_kernels.py:2841-2868` (imported, never called). `ep_moe_kernels.py:30-31` imports both masked/contiguous classes and mcoplib unconditionally at module load."
related: [kernel-grouped-gemm, kernel-moe, api-mctlass-ex-contiguous-grouped-gemm, api-mctlass-ex-linear-combination-scale, technique-fine-grained-quantization]
sources: [sdk-maca-3-8-2-6, doc-mcoplib-gemm-tn-configure, doc-mcoplib-code-structure, repo-vllm-metax-release-notes, repo-mctlass-readme-mx, repo-sglang-mctlass]
version_sensitive: vs-mctlassex-0.1.1
notes: "C550 package-scope is family-inherited (same XCORE 1.0 / xcore1000); no C550 test exists, so do not present it as verified. C600/xcore1500 code is compiled but untested."
contracts:
  - contract_id: masked-grouped-gemm-api
    operator: masked-grouped-gemm
    operator_aliases: [masked_group_gemm, moe-masked-gemm]
    api: mctlassEx.MaskedGroupedGEMM
    semantics: "fixed [M,N,K] GEMM per group tile; mask[g] is the per-group valid-row count and disabled rows are neither computed nor stored"
    match:
      grouping: masked
      layout: row-major C, row-major A, column-major B
      dtype: [int8, fp8, bf16, int4]
      mask: required
    fields:
      gemm_shapes: "fixed [M,N,K]; n_group defaults to 1 and is a C-side parameter, not a Python argument of get_kernel_mn"
      mask: "int32[n_group]; mask[g] in [0, M]; the kernel reads it on device, never validates it"
      scales: "blockwise: config scale_a/scale_b with 1D/1D or 1D/2D flags; int8: optional pointers, packed A scale lives in the last 4 bytes of each A row"
    pending: [mask_dtype, n_group_derivation_for_int8, unpacked_scale_a_addressing, blockwise_kernel_headers, num_blocks_signal_semantics]
    boundary: "Masked grouped GEMM only. Contiguous grouped GEMM is seg_indptr-based and the array-of-pointers MacaGemmGrouped is a different API. Unsupported Python dtype combinations return None without launching; unsupported C++ shapes compile to a no-op."
    evidence: [sdk-maca-3-8-2-6, doc-mcoplib-gemm-tn-configure, repo-vllm-metax-release-notes]
---

# MCTlassEx masked grouped GEMM

Masked grouped GEMM computes a fixed `M×N×K` GEMM per group and uses a per-group
row count `mask[g]` to bound the valid rows. It is not the ragged `seg_indptr`
problem of `mctlassContiguousGroupedGemm`, and it is not `mctlassMoeGemm`. The
public snapshot `3d125cdd` contains no masked file at all; everything below is
the installed SDK (`/opt/maca`, MCTLASS 2.10.0 headers) plus the prebuilt
`mctlassEx 0.1.1` wheel.

## C++ surface

`MacaDefaultMaskedGroupedGemm` has 24 template parameters (forward declaration
at `gemm/kernel/maca_default_gemm_masked_grouped.h:37-91`); the only
specialization fixes both complex transforms to `kNone` and requires a
non-complex accumulator (`:141-165`):

```cpp
// gemm/kernel/maca_default_gemm_masked_grouped.h:37-91 (declaration)
template <
  typename ElementA_, typename LayoutA_, ComplexTransform TransformA, int kAlignmentA,
  typename ElementB_, typename LayoutB_, ComplexTransform TransformB, int kAlignmentB,
  typename ElementC_, typename LayoutC_, typename ElementAccumulator,
  typename OperatorClass, typename ArchTag, typename ThreadblockShape,
  typename WarpShape, typename InstructionShape, typename EpilogueOutputOp,
  typename ThreadblockSwizzle, int Stages,
  GroupScheduleMode GroupScheduleMode_ = GroupScheduleMode::kDeviceOnly,
  typename Operator = typename device::DefaultGemmConfiguration<...>::Operator,
  SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone,
  typename PermuteDLayout = layout::NoPermute, typename Enable = void>
struct MacaDefaultMaskedGroupedGemm;

// gemm/kernel/maca_gemm_masked_grouped.h:23-28
template <typename Mma_, typename Epilogue_, typename ThreadblockSwizzle_>
struct MacaMaskedGroupedGemm;
```

`kInternalTranspose = is_same<LayoutC, ColumnMajor>` (`:167`); the
specialization maps A/B through `kernel::detail::MapArguments`
(`:169-178`), builds
`kernel::MacaDefaultMaskedGemm<..., SplitKSerial=true, GatherA=false,
GatherB=false, ScatterD=false, PermuteDLayout>::GemmKernel`
(`:181-204`) and wraps it as
`MacaMaskedGroupedGemm<Mma, Epilogue, ThreadblockSwizzle>` (`:207-209`).
`MacaDefaultMaskedGemm` (`maca_default_masked_grouped_gemm.h:155-182`) is in
turn specialized only for `arch::OpClassTensorOp, arch::Sm80` and
`static_assert`s a row-major `LayoutC` (`:161-163`).

Device layer: `MacaMaskedGroupedGemmAdapter<GemmKernel_>`
(`gemm/device/maca_masked_grouped_gemm_adapter.h:21-22`) forwards to
`MacaMaskedGroupedGemmBase<GemmKernel>` (`maca_masked_grouped_gemm_base.h:34-35`).

## Line-level map

All paths are SDK `/opt/maca/include`; prefixes used below:
`PY` = `/opt/conda/lib/python3.12/site-packages/mctlassEx/`,
`EX` = `mctlassEx/mctlassEx.h`, `K` = `mctlass/gemm/kernel/`,
`D` = `mctlass/gemm/device/`, `T` = `mctlass/gemm/threadblock/`,
`E` = `mctlass/epilogue/threadblock/`. None of these files exists in public
`3d125cdd`.

| Symbol | path:line-line | Role |
|---|---|---|
| `MaskedGroupedGEMM` | `PY/MaskedGroupedGEMM.py:5-138` | Python wrapper; one `mctlassExInternalHandleWrapper` |
| `_update_config` defaults | `PY/MaskedGroupedGEMM.py:10-37` | A_packed/B_packed/use_fp8/is_scale_*_1d/is_blockwise/n_group/avg_mask/single_batch_overlap/num_blocks/scale_*_layout |
| `get_kernel_mn` | `PY/MaskedGroupedGEMM.py:56-61` | caches M/N/K, calls `mctlass_masked_group_gemm_get_kernel_mn(A,B,C,M,N,K,avg_mask,single_batch_overlap)` |
| `__call__` | `PY/MaskedGroupedGEMM.py:63-138` | layout strings from last stride, dtype branch, scale transpose, dispatch |
| blockwise branch | `PY/MaskedGroupedGEMM.py:90-114` | C bf16 only; arch 80/86 transposes non-k-major scales; `fp8` sub-test unreachable; else generic blockwise |
| int8 branch | `PY/MaskedGroupedGEMM.py:115-138` | A int8 + B int8/quint4x2 + C bf16; packed flags null a scale; signal only if single_batch_overlap |
| masked C enums | `EX:48-52, 82-92, 100-124` | masked algo, dtypes, epilogue types incl. BLOCKWISE1D1D=100 / 1D2D=101 |
| desc attributes | `EX:141-166` | scale/type pointers, SINGLE_BATCH_OVERLAP=16, SIGNAL=17, SPLIT_K=18, A/B_SCALE_ORDER=20/21, NUM_BLOCKS=22 |
| `mctlassExMaskedGroupGemmGetBlocksizeMN` | `EX:258-266` | C API: layouts + n_group + avg_mask -> blocksize_m/n |
| `mctlassExMaskedGroupGemmBasic` | `EX:268-282` | C API: desc + A/B/C layouts + mask + avg_mask + n_group + algo + workspace + stream |
| `MacaDefaultMaskedGroupedGemm` decl | `K/maca_default_gemm_masked_grouped.h:37-91` | 24-parameter kernel config |
| its real-valued spec | `K/maca_default_gemm_masked_grouped.h:141-210` | MapArguments + MacaDefaultMaskedGemm + MacaMaskedGroupedGemm |
| `MacaMaskedGroupedGemm` | `K/maca_gemm_masked_grouped.h:23-28` | kernel: Mma/Epilogue/Swizzle |
| kernel `Arguments` | `K/maca_gemm_masked_grouped.h:80-144` | mode, problem_size, batch_count, epilogue, A/B/C/D, lda, ldb, mask (no ldc/ldd, no scale) |
| kernel `Params` | `K/maca_gemm_masked_grouped.h:151-243` | iterators params, mask, semaphore=workspace; default ctor `mask(mask)` at :197 |
| `can_implement` | `K/maca_gemm_masked_grouped.h:261-308` | alignment from problem_size only; kAlignmentC=kAlignmentA |
| `operator()` | `K/maca_gemm_masked_grouped.h:321-415` | mask load, bidy guard, 640-row chunk loop, 60 unrolled MMA repeats |
| `MacaMaskedGroupedGemmBase` | `D/maca_masked_grouped_gemm_base.h:34-35` | device base |
| grid computation | `D/maca_masked_grouped_gemm_base.h:71-93` | ThreadblockSwizzle tiled shape + split-K rounding |
| `run()` grid | `D/maca_masked_grouped_gemm_base.h:302-361` | `m = problem_size.n(); n = problem_size.m(); m = 640;` (:310-312), grid `(ceil(n/kTileN), 5, batchsize)` (:336) |
| `MacaMaskedGroupedGemmAdapter` | `D/maca_masked_grouped_gemm_adapter.h:21-22` | adapter |
| `kInternalTranspose` | `D/maca_masked_grouped_gemm_adapter.h:27-28` | true for **RowMajor** C (opposite of the dense/contiguous convention) |
| `to_underlying_arguments` | `D/maca_masked_grouped_gemm_adapter.h:95-102` | `args.transposed_problem()` when true |
| masked Mma primary | `T/maca_masked_grouped_mma_multistage.h:49-112` | **empty** `operator()`, no MMA |
| masked Mma i8 TN 128x128x256 | `T/maca_masked_grouped_mma_multistage/maca_masked_grouped_mma_multistage_i8_tn_128x128x256.h:53-745` | only real masked mainloop + fused epilogue |
| default grouped Mma | `T/maca_default_masked_grouped_mma.h:119-164` | TensorOp, row-major C assert, `DefaulMacaMaskedGroupedMma` (sic) |
| masked epilogue primary | `E/maca_masked_group_epilogue_direct_store/maca_masked_group_epilogue_direct_store_base.h:76-90` | empty `operator()` |
| masked epilogue i8 | `E/maca_masked_group_epilogue_direct_store/maca_masked_group_epilogue_direct_store_i8_tn_128x128x256.h:31-306` | shape-gated, different signature, never called by the kernel |
| epilogue wrapper | `E/maca_default_epilogue_tensor_op.h:149-181` | `MacaMaskedGroupedDefaultEpilogueTensorOp` -> masked direct store |
| dead mcoplib config | `mcoplib/op/sglang/include/gemm_tn_configure.h:20-95` | builds exactly this config; zero includers at HEAD |

## Mechanism

### Call chain

```
MaskedGroupedGEMM.__call__
  -> mctlass_masked_group_gemm            (pybind, signature in
     mctlassExIn.cpython-312-x86_64-linux-gnu.so:
     A,B,C,optional scale_a,optional scale_b,mask,stream,avg_mask,optional signal,num_blocks)
  -> mctlassExMaskedGroupGemmBasic        (C API, EX:268-282)
  -> MacaMaskedGroupedGemmAdapter<GemmKernel>
  -> MacaMaskedGroupedGemmBase<GemmKernel> (grid/launch)
  -> kernel::MacaMaskedGroupedGemm<Mma,Epilogue,GemmBatchedIdentityThreadblockSwizzle>
  -> threadblock::MacaMaskedGroupedMmaMultistage<128x128x256,...> (per-shape, fused store)
```

The pybind -> `mctlassExMaskedGroupGemmBasic` hop is **inferred** from the
exported symbol name and argument shape; the wheel is binary-only, so the
exact internal call path and the kernel it instantiates are unverified.

Because `kInternalTranspose` is true for a row-major C, every adapter entry
point calls `Arguments::transposed_problem()` (`maca_gemm_masked_grouped.h:135-143`):
`problem_size.m/n`, `ptr_A/ptr_B` and `lda/ldb` are swapped; `mask` is not
touched. The kernel then re-swaps when it calls the Mma
(`problem_size.n()` as `M`, `problem_size.m()` as `N`, `ldb` as `A` stride,
`lda` as `B` stride, `maca_gemm_masked_grouped.h:356-366`). Net effect for the
usual row-major-C call: A is the `(n_group, M, K)` activation and B is the
`(n_group, N, K)` weight, exactly as the Python arguments are named.

### Mask semantics (kernel-level)

`maca_gemm_masked_grouped.h:321-415`:

1. `batch = blockIdx.z`; `mask_value` is loaded with one predicated 32-bit load
   `params.mask + batch` (`:341-347`). There is no host-side mask validation.
2. `if (bidy > (mask_value / Mma::kTileM)) return;` (`:349`) — a block whose
   128-row tile is beyond the group's valid rows returns without writing.
3. `total_block_m = 640`; `num_iter = ceil(mask_value / 640)` (`:350-351`).
   Each iteration computes one 640-row chunk; `mask_value - 640*iter` is passed
   as the effective M.
4. The body is `MMA_REPEAT(0..9)` plus `MMA_10_REPEAT(1..5)` (`:400-414`),
   i.e. 10 + 5x10 = 60 hard unrolled iterations. `MMA_REPEAT(i)` returns when
   `iter >= num_iter` (`:353-355`). Therefore `mask_value > 60*640 = 38400`
   silently drops rows; `mask_value <= 0` returns immediately.
5. Per iteration the offsets are `ptr_B + 640*ldb*iter`,
   `ptr_C + 640*problem_size.m()*iter` and the Mma's `Aptr`/`Cptr` both advance
   by 640 rows; the last chunk is bounded by `mask_value - 640*iter`.

So a mask value is a row **count**, and grid.y is fixed at
`ceil(640/128) = 5`; it is not derived from the mask. The C-side
`mctlassExMaskedGroupGemmGetBlocksizeMN` result (`blocksize_m`,
`blocksize_n`) does not feed the launch in these headers.

### The only implemented threadblock kernel

`MacaMaskedGroupedMmaMultistage<BlockShape,...>` is specialized when
`BlockShape == 128x128x256`, `IteratorA::Layout == RowMajor`,
`IteratorB::Layout == ColumnMajor`, and both iterator elements are `int8_t`
(`T/.../maca_masked_grouped_mma_multistage_i8_tn_128x128x256.h:53-69`).
Constants (`:100-127`): tile 128x128x256, `kStage=4`, 256 threads, 4 warps of
64, `kWaveM=2`, `kWaveN=2`, `kABSize=32768`, `kLdgNum=8` (2 chunks/stage),
`kLdsNumPerK=4`, `MMA_M=MMA_N=4`, `kSmemSize=65536` (64 KiB static shared) and
`total_block_m=640`.

Pipeline: the prologue issues 8 x 16-byte A chunks and 8 x 16-byte B chunks
per thread (two per stage) into four shared stages and loads the stage-0/1
fragments; the main loop runs `ceil(K/256)-1` tiles of
`ldg -> lds -> 16x MMA_16x16x16_I8` per stage with `arrive_gvmcnt` /
`arrive_bsmcnt` / `__builtin_mxc_barrier_inst()` barriers, then a drained final
tile. The accumulator is `AccumType accum[4][4]` (4 x 4 int4 vectors = 64 int32) and is packed as
`output[i][j] = accum[i/4][j][i%4]` for `i<16`, `j<4` (`:701-709`) — 16 x 4
int32 per thread, matching `MacaMaskedGroupedGemm::kAccumVecSize = 16`.

### Fused epilogue (inside the Mma)

The per-shape Mma does the epilogue itself (`:644-744`):

- A row scale is copied to shared at `fuse_smem + wave*64` from
  `scale_a + (batch*M_orig + bidy*128 + 640*iter + ldg_offset)*(lda/4) + K/4`
  in **float** units (`:686-692`). This is the packed convention: for
  `lda = K+4` bytes the scale sits in the last 4 bytes of the A row.
- B is a per-column scale loaded at
  `scale_b + batch*N + stg_col + bidx*128`, `stg_col = (tid%16)*4 +
  (wave%2)*64` (`:693-698`), i.e. `scale_b` is `[n_group][N]` fp32.
- `out[i] = output_op(accum_i, v_scale_b, frag_scale_a[i], v_bias, v_azp_adj,
  s_azp[i])` (`:725-732`). `v_bias` and `v_azp_adj` are declared but never
  loaded (`:680-685`); `mctlass::Array` has no user-provided default ctor here
  (the `Array(){}` at `mctlass/array.h:354` is inside `#if 0`), so
  default-initialization leaves the fragment uninitialized, and the 6-argument
  `MacaLinearCombinationScale::operator()` (which always converts and adds
  `bias`, `epilogue/thread/maca_linear_combination_scale.h:142-193`) reads
  uninitialized values. This is a header-level defect.
- C is stored directly: `c_ptr = C + batch*M_orig*N`, `mC = (M,N)` stride
  `(N,1)`, tile `(bidy,bidx)`, rows `stg_row[i] = lane/16*16 + (wave/2)*64 +
  (i%4)*4 + i/4`, column `stg_col`, predicated on `row < row_limit` and
  `col < col_limit` (`:736-744`).

Consequently the kernel-level `Epilogue` object (`maca_gemm_masked_grouped.h:393-398`)
and its `MacaMaskedGroupGemmEpilogueDirectStore` are dead in this path: the
separate-store call is commented out at `:367-376`.

## Tensor contract

| Tensor | Header-verified requirement | Evidence |
|---|---|---|
| A | `(n_group, M, K)` int8; read as `M x lda` with `a_ptr = A + batch*M*lda` | threadblock `:207-214` |
| B | `(n_group, N, K)` int8; `b_ptr = B + batch*N*ldb`, read as `(N, ldb)` stride `(ldb,1)` | threadblock `:210, :216-218` |
| C | `(n_group, M, N)` bf16, row-major; `c_ptr = C + batch*M_orig*N` | threadblock `:736-739` |
| mask | `int32[n_group]`; `mask[g]` in `[0, M]` | kernel `:341-351` |
| scale_a | fp32, row-addressed with `lda/4` stride and `+K/4` offset (packed A) | threadblock `:686-692` |
| scale_b | fp32 `[n_group][N]`, contiguous in N | threadblock `:693-698` |
| lda/ldb | byte strides of int8 rows; `K` unpacked, `K+4` packed | kernel call `:363-364`, threadblock `:207-210` |

The Python-level `a_scales (n_group, M, 1)` form is not what the visible
kernel's addressing computes; how the pybind maps an unpacked scale tensor onto
this formula is **unverified** (binary only). `n_group` is likewise not passed
by the Python int8 call (`MaskedGroupedGEMM.py:128-137`); it must be derived in
the pybind from tensor shapes, which cannot be checked here.

## Python dispatch and dead branches

- Layouts are three characters from `A.stride()[-1]==1` etc.
  (`MaskedGroupedGEMM.py:74-77`); they are computed but never passed to any
  backend call.
- Blockwise (`:90-114`): gated only on `type_c == "bfloat16"`. A blockwise call
  with a non-bf16 C falls out of the whole `if/elif` and returns `None`
  silently. Missing `scale_a`/`scale_b` keys raise `KeyError` before launch.
- `type_b == "fp8" and type_a == "fp8"` (`:102`) is dead through
  `MaskedGroupedGEMM.__call__`: `dtype_to_string` (`:51-54`) returns
  `float8_e4m3fn` for torch FP8, not `fp8`. The pybind method itself is
  exposed on `mctlassExInternalHandleWrapper`, but every fp8 blockwise call
  through this wrapper takes `mctlass_blockwise_masked_group_gemm`
  (`:109-113`), so `mctlass_fp8_blockwise_masked_group_gemm` is unreachable
  from `__call__`.
- Int8 (`:115-138`): requires A int8, B int8 **or quint4x2**, C bf16.
  `A_packed`/`B_packed` replace the corresponding scale with `None`;
  `single_batch_overlap` forwards `config["signal"]`, otherwise `None`;
  `num_blocks` is forwarded last. `avg_mask` is forwarded separately.
- `use_fp8` is defaulted (`:18-19`) and never read. `get_kernel_mn` does not
  pass `n_group` (`:61`). `check_shape` is a TODO returning `True` (`:39-41`).
  `get_gemm_type` returns `self.layout` (`:48-49`), but `layout` is a local of
  `__call__`, so calling it raises `AttributeError`.
- `get_kernel_mn` returns the pybind result of
  `mctlass_masked_group_gemm_get_kernel_mn(A,B,C,M,N,K,avg_mask,sbo)`; the
  prebuilt symbol mangles to `(Tensor const&, Tensor const&, Tensor&, int,
  int, int, int, bool)`. Mapping it to `mctlassExMaskedGroupGemmGetBlocksizeMN`
  (which also takes `n_group` and fills two ints) is **unverified**.

## Invariants and wrong-argument behavior

1. `mask` must be int32 with at least `n_group` entries, and `mask[g] <= M`.
   A bad mask yields wrong output with no error; a mask above 38400 rows is
   truncated to 60 chunks.
2. A/B/C must cover `n_group` groups at the row strides above. `n_group` must
   satisfy the kernel's grid.y/z <= 65535 check
   (`D/maca_masked_grouped_gemm_base.h:101-120`); otherwise
   `kErrorInvalidProblem`.
3. `K` should be a multiple of 256. The per-shape predicates test only the
   first byte of a 16-byte chunk (`current_k, K, MACA_ICMP_SLT`) and the loop
   runs `ceil(K/256)` tiles, so a ragged K over-reads and accumulates data
   past K rather than zero-filling.
4. Only `A RowMajor + B ColumnMajor + C RowMajor`, A/B int8, C bf16, and
   threadblock 128x128x256 are implemented. Any other C++ instantiation
   compiles against the empty primary Mma (`T/maca_masked_grouped_mma_multistage.h:107-111`)
   and writes nothing — a silent no-op, not a compile error.
5. `MacaMaskedGroupedGemm::can_implement` checks only operand alignment derived
   from `problem_size` (`:270-307`), not the launch grid; the base adds the
   grid.y/z bound. Neither validates `mask`, `n_group`, or scale pointers.
6. Mixing packed and separate scales is silent: the kernel has one scale_a
   address formula (packed); a separate tensor is only supported if the pybind
   compensates (unverified).

## Failure modes

- **Compiles but does nothing**: any masked threadblock shape other than
  128x128x256, any A/B layout other than TN, or any non-int8 element pair.
  `MacaMaskedGroupedMmaMultistage`'s primary `operator()` has an empty body and
  `MacaMaskedGroupGemmEpilogueDirectStore`'s primary `operator()` is empty too.
- **Silent early returns**: `bidy` beyond `mask/128`; `iter >= num_iter`;
  `row_limit <= 0 || col_limit <= 0` (`:224-226`); the Mma's own bidy guard
  duplicates the kernel's (`:199`).
- **Truncation**: 60 x 640 rows maximum.
- **Dead parameters in the header path**: `avg_mask`, `num_blocks`, `signal`,
  `single_batch_overlap`, `is_scale_*_1d`, `A_packed`/`B_packed`,
  `scale_a_layout`/`scale_b_layout` (they reach the pybind/C API, not
  `MacaMaskedGroupedGemm::Arguments`). `GroupScheduleMode_` is dropped
  entirely; `GatherA/B` and `ScatterD` are hard-coded `false`; `Operator`,
  `SharedMemoryClear` and `PermuteDLayout` are forwarded (`:181-204`).
- **Python**: blockwise + non-bf16 C -> `None`; missing scale keys -> `KeyError`;
  non-matching dtype -> `None`; `get_gemm_type()` -> `AttributeError`;
  `check_shape()` always true.
- **Defects**: uninitialized `v_bias`/`v_azp_adj` in the fused epilogue;
  `Params()` self-initializes `mask(mask)` (`:197`); kernel epilogue never
  invoked; `mask` is not swapped by `transposed_problem()` (it is symmetric, so
  harmless).
- **Arch/SDK guards**: the SDK `arch.h` defines only Sm50..Sm86; the masked
  threadblock hardcodes `arch::Sm80` and the default kernel specialization is
  `arch::Sm80` only. The Python `arch == 80 or arch == 86` test only chooses
  whether to transpose non-k-major scales.

## MACA vs public/CUTLASS boundary

- Public `3d125cdd` has **no** `maca_*masked*`, `maca_*contiguous*`, or any
  `frontend_op/` file. It has only the CUTLASS-derived array-of-pointers
  grouped scaffolding (`gemm/device/gemm_grouped.h`,
  `gemm/kernel/gemm_grouped.h`, `gemm/kernel/default_gemm_grouped.h`,
  `gemm/device/base_grouped.h`), which is not used by this API.
- Inherited CUTLASS names in the masked path: `MapArguments`,
  `DefaultGemmConfiguration`, `GemmBatchedIdentityThreadblockSwizzle`,
  `MacaMmaBase`, `Kernel<GemmKernel>`.
- MACA-specific: the `maca_*` threadblock, the `__builtin_mxc_ldg_b128_bsm*`
  staging, `__builtin_mxc_barrier_inst`, `BUILTIN_MMA_16X16X16_I8`, the 640-row
  chunking, and the fused scale/store epilogue.
- The blockwise masked kernels are **not in the installed header set**
  (`grep -ri blockwise /opt/maca/include/mctlass` hits only
  `epilogue/thread/scale_type.h`); their implementation lives in the prebuilt
  `mctlassEx` binary, or elsewhere. `MCTLASS_EX_EPILOGUE_TYPE_BLOCKWISE1D1D/1D2D`
  (`EX:121-122`) is the only header trace.
- All claims here are from header reading. No C500/C550 numeric run and no
  local compilation of these headers is recorded.

## Unbuilt/dead at pinned mcoplib HEAD

- `mcoplib` `39511c53` (2026-11-23) contains
  `op/sglang/include/gemm_tn_configure.h` (95 lines), which includes
  `maca_masked_grouped_gemm_adapter.h` and builds the 128x128x256
  `MacaLinearCombinationScale<int32_t,4,float,bf16,ScaleAvBv>` config
  (`:20-23, :68-95`). `grep -rl gemm_tn_configure` over the repo returns
  nothing: **zero includers, dead**.
- The masked Python API has no direct consumer in `mcoplib` or `vLLM-metax`
  at the cited pins. vLLM reaches it indirectly:
  `vllm_metax/model_executor/layers/fused_moe/experts/batched_w4a8_deep_gemm_moe.py:15`
  imports `m_grouped_gemm_int8_int4_bf16_nt_masked` from `deep_gemm` and calls
  it with `backend="mctlassEx"` at `:119-126` and `:146-153`. The installed lab
  deep_gemm (`0.2.0+maca0.4.10.4`) does not export that int8xint4 symbol; it
  only exposes `m_grouped_gemm_int8_int8_bf16_nt_masked`, whose mctlassEx
  backend calls `mctlassExHandleWrapper().mctlass_masked_group_gemm`
  (`int8_gemm.py:36-91`). vLLM pins `deep_gemm==0.5.0+maca...`
  (`requirements/maca_private.txt:38`), so the indirect reachability is
  unverified. The live direct consumer is SGLang's Python call below; mcoplib
  contributes only the unbuilt configuration above.

## Consumer reachability (SGLang, pinned `5e6ce8f9`)

SGLang is a Python consumer of `MaskedGroupedGEMM`; the earlier "no consumer"
statement covered only mcoplib and vLLM-MetaX and is corrected here.

**Live.**

- `deep_gemm.py:496-616` `_run_masked_int8_int4_gemm`, reached from `run()` at
  `:411-419` when `use_int4_w4a8` and the expert layout is masked. It requires
  SiLU and MACA, hidden bf16, w13/w2 `quint4x2`, and both scales non-None. Up
  GEMM: `gemm([max_tokens, gateup_width, w13.shape[-1]*2],
  hidden.view(int8), w13, gateup_out, masked_m, A_packed=True,
  scale_b=w13_scale)`. Down GEMM after `silu_and_mul_masked` (mcoplib,
  `ep_moe_kernels.py:3384-3400`) uses the same shape rule:
  `[max_tokens, output_width, w2.shape[-1]*2]` with
  `down_input.view(int8), A_packed=True, scale_b=w2_scale` (`:577-585`); it
  asserts `w2.shape[2]*2 == gateup_width//2` (`:553-557`). The optional SBO
  variant (`:586-608`) adds `signal`, `single_batch_overlap=True` and
  `num_blocks` (env `MX_MASKED_INT8_INT4_GEMM_NUM_BLOCKS`, else the SM count),
  records `start_event`, and sets `meta_overlap_args` `block_m=128`,
  `threshold=ceil(output_width/128)` (`:610-613`).
- Scale_a is omitted on both live calls because bf16 A is bitcast to int8, and
  the up GEMM asks for K = packed-weight bytes*2 while B's last dim is K/2; the
  down GEMM does the same on the mcoplib padded bf16 buffer
  (`deep_gemm.py:539-550,577-608`; `ep_moe_kernels.py:3384-3400`).

**Dead at the pin.**

- `entrypoint.py:168-187` (clamp branch) calls
  `mctlassExHandleWrapper().mctlass_masked_group_gemm(lhs_data, rhs_data, out,
  lhs_scales, rhs_scales, masked_m, stream)` (7 args, returns None), and
  `:194-213` (overlap branch) calls `MaskedGroupedGEMM()` with
  `A_packed=True, B_packed=False, scale_b=rhs[1], signal,
  single_batch_overlap=True, num_blocks`. Their only caller family is
  `_run_masked_gemm_mx` (`deep_gemm.py:1269-1348`), which no dispatch site
  reaches: `run()` at `:403-441` calls `_run_masked_int8_gemm`,
  `_run_masked_gemm_mx_fp4` or `_run_masked_gemm`. The clamp call is also
  commented out at `deep_gemm.py:1328-1330`.
- `ep_moe_kernels.py:2841-2868` `m_grouped_gemm_nt_masked` is imported by
  `srt/layers/moe/ep_moe/layer.py:10` but has no in-repo call site. It
  quantizes A, concatenates int8 values with packed fp32 scale bytes on K
  (`:2855-2858`), and calls
  `MaskedGroupedGEMM()([m,n,k], A_packed, b, c, masked_m,
  scale_b=scale_b, A_packed=True, B_packed=False)`.

**Two `A_packed=True` layouts.** (a) int8 values plus packed scale bytes
concatenated on K (`ep_moe_kernels.py:2855-2858`). (b) a bf16 carrier bitcast
to int8, or the mcoplib padded bf16 buffer bitcast to int8, with K =
packed-weight bytes*2 (`deep_gemm.py:539-550,577-608`). The call shapes are
verified; the exact byte interpretation is defined inside the pybind/C++ and
remains an open question.

**Import trap.** `ep_moe_kernels.py:30-31` imports `MaskedGroupedGEMM`,
`ContinuousGroupedGEMM` and `mcoplib` unconditionally at module load, with no
platform gate; module-scope importers include
`srt/layers/moe/token_dispatcher/deepep.py:45`,
`srt/layers/moe/ep_moe/layer.py:8` and
`srt/layers/moe/cutlass_w4a8_moe.py:25`.

## Evidence locators

- `/opt/maca/include/mctlassEx/mctlassEx.h:48-52,82-92,100-124,141-166,258-282`
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm_masked_grouped.h:37-91,141-210`
- `/opt/maca/include/mctlass/gemm/kernel/maca_masked_grouped.h:23-28,80-144,151-243,261-308,321-415`
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_masked_grouped_gemm.h:155-182`
- `/opt/maca/include/mctlass/gemm/device/maca_masked_grouped_gemm_base.h:71-93,225-283,302-361`
- `/opt/maca/include/mctlass/gemm/device/maca_masked_grouped_gemm_adapter.h:21-28,95-102`
- `/opt/maca/include/mctlass/gemm/threadblock/maca_masked_grouped_mma_multistage.h:49-112`
- `/opt/maca/include/mctlass/gemm/threadblock/maca_masked_grouped_mma_multistage/maca_masked_grouped_mma_multistage_i8_tn_128x128x256.h:53-69,100-127,147-153,189-226,295-298,644-744`
- `/opt/maca/include/mctlass/gemm/threadblock/maca_default_masked_grouped_mma.h:119-164`
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_masked_group_epilogue_direct_store/maca_masked_group_epilogue_direct_store_base.h:76-90`
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_masked_group_epilogue_direct_store/maca_masked_group_epilogue_direct_store_i8_tn_128x128x256.h:31-46,97-110`
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_default_epilogue_tensor_op.h:149-181`
- `/opt/maca/include/mctlass/epilogue/thread/maca_linear_combination_scale.h:45-57,140-193`
- `/opt/conda/lib/python3.12/site-packages/mctlassEx/MaskedGroupedGEMM.py:5-138`
- SGLang `5e6ce8f9`: `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:403-441,496-616,1269-1348,1328-1330`;
  `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:168-213`;
  `python/sglang/kernels/ops/moe/ep_moe_kernels.py:30-31,2841-2868,3384-3400`.
- mcoplib dead config:
  `https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/op/sglang/include/gemm_tn_configure.h`

## Verbatim anchor

`/opt/maca/include/mctlass/gemm/kernel/maca_gemm_masked_grouped.h:349-366` — the
mask guard, the 640-row chunking, and the two pointer offsets:

```cpp
        if (bidy > (mask_value / Mma::kTileM)) return;
        constexpr int total_block_m = 640;
        int num_iter = (mask_value + total_block_m - 1) / total_block_m;

        #define MMA_REPEAT(i)\
        iter = i;\
        if (iter >= num_iter) return;\
        mma(output_op, ptr_B + (total_block_m * params.ldb) * iter,\
            ptr_A,\
            ptr_C + (total_block_m * params.problem_size.m()) * iter,\
            params.problem_size.n(),\
            params.problem_size.m(),\
            params.problem_size.k(),\
            params.ldb,\
            params.lda,\
            params.mask,\
            mask_value - total_block_m * iter,\
            output, smem_data);
```

## Evidence

- `sdk-maca-3-8-2-6` — headers and Python package.
- `doc-mcoplib-gemm-tn-configure` — template configuration and dead-code status.
- `repo-sglang-mctlass` — live masked consumer `deep_gemm.py:496-616`;
  dead `entrypoint.py`/`ep_moe_kernels.py` branches; unconditional
  mctlassEx+mcoplib import at `ep_moe_kernels.py:30-31`.
- `repo-vllm-metax-release-notes` — only 0.24.0/0.29.0 changes; no masked-GEMM
  feature map.

## Related

`api-mctlass-ex-contiguous-grouped-gemm`, `api-mctlass-ex-linear-combination-scale`,
`kernel-grouped-gemm`, `kernel-moe`.
