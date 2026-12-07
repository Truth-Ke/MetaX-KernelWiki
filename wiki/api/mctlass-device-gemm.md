---
id: api-mctlass-device-gemm
title: mcTlass device GEMM
type: api
api_kind: base-template
api_name: mctlass::gemm::device::Gemm
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; other SDK versions unverified; verify per SDK"
chips: [c500, c550]
dtypes: [fp32, fp16, bf16, int8, int4]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, device-gemm, template-programming, api-contract]
confidence: verified
evidence_basis: "Every assigned public and SDK device header was read line by line; all 19 public device headers are md5-identical to their SDK copies. Statements are header-derived (no compile, launch, or benchmark). Three vendored copies were read over the same 92 gemm/device+kernel paths and are labeled separately: flashattn at pin 8f27984 (42,804 lines; deep3 reader A2), FlashMLA at pin b246af19 (42,785 lines; deep3 reader F2), and McFlashInfer at pin 4d23f89 (42,804 lines; deep3 reader I1b). Locators in each vendored-copy subsection belong only to that tree."
reproducibility: snippet
constraints:
  - "Template parameters decide dtype, layout, tile and epilogue; there is no runtime dtype dispatch at this layer."
  - "device::Gemm has a compile-time SplitKSerial flag; GemmUniversal instead takes the split mode at runtime through GemmUniversalMode."
  - "Workspace is non-zero only for split-K or grouped-precompute paths; the byte formula differs between classic serial split-K, universal serial split-K, universal parallel split-K, and GemmSplitKParallel."
  - "The Gemm/GemmArray/GemmBatched/GemmComplex/SparseGemm/GemmSplitKParallel/GemmUniversal/GemmLayernormMainloopFusion wrappers default to arch::OpClassSimt + arch::Sm70; the BLAS3 RankK/Rank2K/Symm/Trmm wrappers default to arch::OpClassTensorOp + arch::Sm80. ArchTag_ is a template tag, not a MetaX chip."
  - "Kernel-level epilogues require LayoutC = RowMajor (or AffineRankN<2>); ColumnMajor device wrappers transpose A/B and switch the underlying kernel to RowMajor."
  - "Every SDK-only Maca* device class has different (often reduced) contracts: MacaGemmUniversalBase returns workspace 0, ignores the runtime mode and ptr_D, and launches with its own grid, not the swizzle grid."
related: [lang-mctlass, api-mctlass-device-gemm, api-mctlass-threadblock-mma, api-mctlass-warp-mma, api-mctlass-arch-mma, api-mctlass-epilogue]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, repo-flashattn-readme, repo-flashmla-readme, repo-mcflashinfer-readme, doc-mcoplib-code-structure, exp-c500-mctlass-base-gemm-mismatch]
aliases: [MacaGemmUniversal, MacaGemmUniversalBase, MacaGemmUniversalAdapter, GemmUniversalAdapter, GemmSplitKParallel]
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass device GEMM

`mctlass::gemm::device::*` is the host-facing layer: it maps template parameters to a
kernel type, converts `Arguments` to kernel `Params`, allocates nothing (the caller owns
workspace), and launches. Two families exist in this tree:

1. **Classic wrappers** (`device::Gemm`, `GemmBatched`, `GemmArray`, `GemmComplex`,
   `SparseGemm`, `GemmSplitKParallel`, BLAS-3 wrappers) that name a kernel at compile time
   and expose a `Status`-returning member API.
2. **Universal wrappers** (`device::GemmUniversal`, `GemmUniversalAdapter`,
   `GemmLayernormMainloopFusion`, and the SDK-only `MacaGemmUniversal*`) that wrap
   `GemmUniversalBase<GemmKernel>` and take `GemmUniversalMode` at runtime.

The installed SDK adds a parallel set of `Maca*` device classes that do **not** derive from
the classic wrappers and do **not** share their behavior (see the MACA section below).

## Line-level map

Paths are abbreviated:
`D/` = `include/mctlass/gemm/device/`, `K/` = `include/mctlass/gemm/kernel/`.
`public` = `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/...`,
`SDK` = `/opt/maca/include/mctlass/...`. For the 19 public device headers, public and SDK
copies are md5-identical, so one line number is valid in both trees; this is marked
`both`. SDK-only files are marked `SDK`.

### Classic device wrappers

| Class / member | Locator | Tree | Role |
|---|---|---|---|
| `device::Gemm` primary | `D/gemm.h:169-233` | both | Template head; 23 params (6 required, 17 defaulted) |
| `Gemm::kAlignmentC/kSplitKSerial/kTransformA/B` | `D/gemm.h:258-261` | both | `kAlignmentC = EpilogueOutputOp::kCount`; transforms forced `kNone` |
| `Gemm::GemmKernel` | `D/gemm.h:264-289` | both | `kernel::DefaultGemm<...>`; `SharedMemoryClearOption::kNone` and `GatherA/B/ScatterD/PermuteDLayout` forwarded |
| `Gemm::Arguments` | `D/gemm.h:292-347` | both | problem, A/B/C/D `TensorRef`, epilogue params, `split_k_slices`, gather/scatter `int const*` |
| `Gemm::can_implement` | `D/gemm.h:360-379` | both | rejects `split_k_slices>1` when `!kSplitKSerial`; delegates to `GemmKernel::can_implement(problem, A, B, C, D)` |
| `Gemm::get_workspace_size` | `D/gemm.h:382-400` | both | `sizeof(int)*tiled_m*tiled_n` iff serial split-K with slices>1 |
| `Gemm::initialize` | `D/gemm.h:403-451` | both | computes grid, zero-fills semaphores, fills `Params` |
| `Gemm::update` | `D/gemm.h:454-470` | both | resets pointers/output op/semaphore; no grid recompute |
| `Gemm::run` / `operator()` | `D/gemm.h:473-519` | both | sets 64 KiB smem attribute if needed, launches, returns launch error |
| `Gemm<..., ColumnMajor>` partial spec | `D/gemm.h:525-576` | both | output-layout transpose facade |
| Same spec, `UnderlyingOperator` | `D/gemm.h:605-629` | both | A↔B, layouts transposed, `LayoutC=RowMajor`, alignments swapped |
| Same spec, `to_underlying_arguments` | `D/gemm.h:699-712` | both | swaps m/n, A/B refs and gather pointers |
| `Gemm<...,ColumnMajor>::Arguments()` | `D/gemm.h:660` | both | Empty default ctor: `split_k_slices` is indeterminate, unlike the primary ctor which sets it to 1 (`:316`). |
| `GemmArray` | `D/gemm_array.h:167-220` | both | per-batch pointer arrays; default swizzle `GemmBatchedIdentityThreadblockSwizzle` (`:203`) |
| `GemmArray::GemmKernel` | `D/gemm_array.h:249-271` | both | `DefaultGemm<...>::GemmKernel` then `kernel::GemmArray<Mma,Epilogue,Swizzle>` |
| `GemmArray::can_implement` | `D/gemm_array.h:344-363` | both | only `layout_?.stride(0) % kAlignment?`; `kErrorMisalignedOperand` |
| `GemmArray::get_workspace_size` | `D/gemm_array.h:366-368` | both | returns 0 |
| `GemmArray::update` | `D/gemm_array.h:401-426` | both | **broken call order** at `:405-408` (see Failure modes) |
| `GemmArray<...,ColumnMajor>::UnderlyingOperator` | `D/gemm_array.h:563-581` | both | swaps A/B and alignments but **omits the trailing `Operator_`**, so the underlying row-major wrapper uses `DefaultGemmConfiguration<...>::Operator` instead of the caller's operator |
| `GemmBatched` | `D/gemm_batched.h:167-220` | both | strided batches; default swizzle at `:203` |
| `GemmBatched::GemmKernel` | `D/gemm_batched.h:249-271` | both | `kernel::GemmBatched<Mma,Epilogue,Swizzle>` |
| `GemmBatched::can_implement` | `D/gemm_batched.h:339-358` | both | `TensorRef_aligned` on A/B/C/D plus `stride_? % kAlignment?` |
| `GemmBatched::get_workspace_size` / `update` | `D/gemm_batched.h:360-363`, `:396-404` | both | 0 bytes; `update` resets data pointers only (strides stay) |
| `GemmBatched<...,ColumnMajor>::UnderlyingOperator` | `D/gemm_batched.h:541-559` | both | swaps A/B and alignments but **stops after `kAlignmentA` and does not forward `Operator_`**; same silent operator replacement as `GemmArray` |
| `GemmComplex` | `D/gemm_complex.h:170-220` | both | `TransformA/B`, `Operator_=OpMultiplyAddComplex`, `SplitKSerial`; alignment fixed 1 (`:247-248`) |
| `GemmComplex::GemmKernel` | `D/gemm_complex.h:252-272` | both | `kernel::DefaultGemmComplex<...>` |
| `GemmComplex::can_implement` | `D/gemm_complex.h:333-340` | both | only the `!kSplitKSerial && slices>1` test; no alignment or kernel check |
| `GemmComplex::get_workspace_size` | `D/gemm_complex.h:343-359` | both | `sizeof(int)*m*n` only for serial split-K |
| `GemmComplex::update` | `D/gemm_complex.h:410-425` | both | resets A/B/C/D pointers and the semaphore but **not `output_op`**; a new epilogue passed to `update` is ignored (`Gemm::update` does refresh it at `D/gemm.h:466`) |
| `SparseGemm` | `D/gemm_sparse.h:167-222` | both | sparse A (`ref_E`); `SplitKSerial` supported |
| `SparseGemm::GemmKernel` | `D/gemm_sparse.h:255-275` | both | `kernel::DefaultSparseGemm<...>`; `kAlignmentE = 128/sizeof_bits<ElementE>` (`:281`) |
| `SparseGemm::can_implement` | `D/gemm_sparse.h:349-369` | both | split-K test + `GemmKernel::can_implement(problem,A,B,C,D,E)` |
| `SparseGemm::initialize` / `run` | `D/gemm_sparse.h:393-450`, `:473-487` | both | smem attribute set in `initialize` at `:438-447`; `run` never sets it |
| `GemmSplitKParallel` | `D/gemm_splitk_parallel.h:64-130` | both | GEMM + separate reduction kernel; `ConvertScaledOp` default `:102-107`, `ReductionOp=ReduceAdd` `:109-111`, swizzle `GemmSplitKHorizontalThreadblockSwizzle` `:113-114` |
| `GemmSplitKParallel::GemmKernel` | `D/gemm_splitk_parallel.h:154-173` | both | `DefaultGemmSplitKParallel<...>` with `ElementAccumulator` as C type |
| `GemmSplitKParallel::ReductionKernel` | `D/gemm_splitk_parallel.h:176-180` | both | `reduction::kernel::ReduceSplitK<MatrixShape<4, 32*kCount>,...>` |
| `GemmSplitKParallel::can_implement` | `D/gemm_splitk_parallel.h:252-257` | both | **`// TODO`; always `kSuccess`** |
| `GemmSplitKParallel::get_workspace_size` | `D/gemm_splitk_parallel.h:260-271` | both | `sizeof(ElementAccumulator)*M*N*grid.k()` |
| `GemmSplitKParallel::initialize` | `D/gemm_splitk_parallel.h:274-317` | both | workspace required (`:285-287`), RowMajor view leading dim N, `partition_stride=M*N` |
| `GemmSplitKParallel::run` | `D/gemm_splitk_parallel.h:337-387` | both | GEMM launch `:363`, reduction launch `:375-378` |
| `GemmSplitKParallel<...,ColumnMajor>` | `D/gemm_splitk_parallel.h:450-455` | both | swaps A/B; **alignments not swapped** at `:495-496` |
| `GemmLayernormMainloopFusion` | `D/gemm_layernorm_mainloop_fusion.h:62-121` | both | extra `ElementScaleBias_/LayoutScaleBias_` params (`:71-74`) |
| `GemmLayernormMainloopFusion` base | `D/gemm_layernorm_mainloop_fusion.h:122-147` | both | `GemmUniversalBase<DefaultGemmLayernormMainloopFusion<...>::GemmKernel>` |
| `Gemv` | `D/gemv.h:59-60` | both | wraps a supplied `GemvKernel`; no template parameters |
| `Gemv::can_implement` / `get_workspace_size` | `D/gemv.h:97-106` | both | delegate; workspace 0 |
| `Gemv::get_grid_shape` | `D/gemv.h:109-111` | both | `batch_count % 65565` (sic; not 65535) |
| `Gemv::run` | `D/gemv.h:127` | both | calls `get_grid_shape(params_)`; instantiates only when `GemvKernel::Params` is the same type as `GemvKernel::Arguments`. `initialize` accepts and discards both workspace and stream (`:114-117`). |
| `Rank2K` | `D/rank_2k.h:57-121` | both | required `FillMode FillModeC` (`:71`); defaults TensorOp/Sm80 (`:75-77`) |
| `Rank2K` static assert | `D/rank_2k.h:152-153` | both | `LayoutA` must equal `LayoutB` |
| `Rank2K::can_implement` | `D/rank_2k.h:194-211` | both | `batch_count>1` rejected unless `kSplitKSerial`; then fill-mode test |
| `Rank2K` split-K/workspace | `D/rank_2k.h:214-232`, `:245-265` | both | uses `args.batch_count` as split count |
| `Rank2K<...,ColumnMajor>` | `D/rank_2k.h:400-539` | both | swaps A/B, `InvertFillMode`, `RowMajor` output; `to_underlying_arguments = transposed_problem()` (`:476-478`) |
| `Rank2KGrouped` | `D/rank_2k_grouped.h:49-55` | both | `BaseGrouped<Rank2Kkernel_>` plus `kFillModeC`, `kBlasMode` |
| `RankK` | `D/rank_k.h:57-110` | both | required `FillMode FillModeC`; defaults TensorOp/Sm80 |
| `RankK::can_implement` | `D/rank_k.h:171-188` | both | same batch/split test, then fill mode |
| `RankK<...,ColumnMajor>` | `D/rank_k.h:369-502` | both | `to_underlying_arguments` returns args unchanged (`:439-441`) |
| `Symm` | `D/symm.h:57-121` | both | required `SideModeA`, `FillModeA`; epilogue defaults to `ScaleType::OnlyAlphaScaling` (`:93-99`) |
| `Symm` kernel-element swap | `D/symm.h:127-132` | both | A/B kernel types swapped when `SideModeA==kRight` |
| `Symm::initialize` | `D/symm.h:242-298` | both | uses `args.swapped_matrices()` for right side (`:277-287`); no smem attribute |
| `Symm::update` | `D/symm.h:301-318` | both | **does not swap** for right side |
| `Symm::run` | `D/symm.h:320-345` | both | smem attribute set here (`:330-338`) |
| `Symm<...,ColumnMajor>` | `D/symm.h:458-594` | both | transposed layouts, inverted side/fill, `RowMajor` kernel |
| `Trmm` | `D/trmm.h:201-267` | both | required `SideModeA`, `FillModeA`, `DiagTypeA`; epilogue `OnlyAlphaScaling` (`:239-245`) |
| `Trmm` kernel element/alignment/transform swap | `D/trmm.h:273-279`, `:298-300`, `:306-309` | both | conditional on `SideModeA==kRight` |
| `Trmm::initialize` / `update` | `D/trmm.h:400-456`, `:459-476` | both | `initialize` uses `swapped_matrices()` at `:435-445`; `update` does not |
| `Trmm<...,ColumnMajor>` | `D/trmm.h:612-750` | both | inverted side/fill (`:644-648`) and transposed layouts |

### Universal device wrappers, grouped, and split-K

| Class / member | Locator | Tree | Role |
|---|---|---|---|
| `GemmUniversal` | `D/gemm_universal.h:64-131` | both | 24 template params (6 required + 18 defaulted); no `SplitKSerial` template parameter |
| `GemmUniversal` class | `D/gemm_universal.h:132-213` | both | derives `GemmUniversalBase<DefaultGemmUniversal<...>::GemmKernel>` (`:133-161`) |
| `GemmUniversal` `Base` alias | `D/gemm_universal.h:181-209` | both | same kernel again for `Arguments`/`GemmKernel` extraction |
| `GemmUniversal<...,ColumnMajor>` | `D/gemm_universal.h:217-407` | both | `UnderlyingOperator = ...::Base` (`:301-326`); `to_underlying_arguments = args.transposed_problem()` (`:344-346`) |
| `GemmUniversalBase<GemmKernel_>` | `D/gemm_universal_base.h:64-65` | both | common device body |
| Types extracted from kernel | `D/gemm_universal_base.h:68-93` | both | `ThreadblockShape = GemmKernel::Mma::Shape`; `ElementAccumulator = Mma::Policy::Operator::ElementC`; `Arguments = GemmKernel::Arguments` |
| `get_grid_shape_` | `D/gemm_universal_base.h:103-125` | both | swizzle tiled shape; `kAlignK` split-K rounding (`:117-123`) |
| `GemmUniversalBase::can_implement` | `D/gemm_universal_base.h:133-152` | both | grid.y/z ≤ 65535, then `GemmKernel::can_implement(args)` |
| `GemmUniversalBase::get_workspace_size` | `D/gemm_universal_base.h:155-187` | both | mode-dependent (see table below) + `GemmKernel::get_extra_workspace_size` (`:184`) |
| `GemmUniversalBase::get_grid_shape` | `D/gemm_universal_base.h:190-207` | both | swizzle grid |
| `GemmUniversalBase::maximum_active_blocks` | `D/gemm_universal_base.h:210-278` | both | occupancy using `sizeof(GemmKernel::SharedStorage)` |
| `GemmUniversalBase::initialize` | `D/gemm_universal_base.h:281-338` | both | workspace check, memset only in `kGemm` mode, `Params(args,grid,gemm_k_size,workspace)`, smem attribute |
| `GemmUniversalBase::update` | `D/gemm_universal_base.h:341-354` | both | workspace check + `params_.update` |
| `GemmUniversalBase::run` | `D/gemm_universal_base.h:357-392` | both | launches with `params_.grid_tiled_shape` |
| `GemmUniversalAdapter` | `D/gemm_universal_adapter.h:51-52` | both | wraps a prebuilt kernel; no `GemmUniversal` template |
| `GemmUniversalAdapter::kInternalTranspose` | `D/gemm_universal_adapter.h:57-58` | both | true iff kernel `LayoutC` is **RowMajor** |
| `GemmUniversalAdapter::MapArguments` | `D/gemm_universal_adapter.h:75-86` | both | uses kernel `kTransformA/B` |
| `GemmUniversalAdapter::kStages` | `D/gemm_universal_adapter.h:107` | both | `GemmKernel::Mma::kStages` |
| `GemmUniversalAdapter` I/O | `D/gemm_universal_adapter.h:126-161` | both | transpose only if `kInternalTranspose`; `initialize` forwards stream |
| `GemmGrouped` | `D/gemm_grouped.h:49-53` | both | `BaseGrouped<GemmKernel_>` alias |
| `BaseGrouped` | `D/base_grouped.h:65-66` | both | grouped device body |
| `BaseGrouped` types | `D/base_grouped.h:69-109` | both | `Arguments = BaseKernel::Arguments`; `ProblemInfo` |
| `BaseGrouped::group_tile_count` | `D/base_grouped.h:119-127`, `:185-192` | both | sums per-problem tile counts; returns -1 on null host sizes |
| `BaseGrouped::precompute` | `D/base_grouped.h:145-153` | both | host `host_precompute` then H2D copy |
| `BaseGrouped::can_implement` | `D/base_grouped.h:173-176` | both | delegates only |
| `BaseGrouped::get_workspace_size` | `D/base_grouped.h:195-203` | both | `ProblemVisitor::get_workspace_size` iff `kRequiresPrecomputation`, else 0 |
| `BaseGrouped::get_grid_shape` | `D/base_grouped.h:206-209` | both | `threadblock_count` |
| `BaseGrouped::maximum_active_blocks` | `D/base_grouped.h:212-254` | both | occupancy; smem attribute if `> 64 KiB` |
| `BaseGrouped::sort_problems` | `D/base_grouped.h:258-285` | both | stable sort by descending K |
| `BaseGrouped::sufficient` | `D/base_grouped.h:288-346` | both | one-wave heuristic |
| `BaseGrouped::initialize/update/run` | `D/base_grouped.h:350-450` | both | precompute path; `run` no-ops when `problem_count==0` (`:421-423`) |

### SDK-only MACA device classes

| Class / member | Locator | Tree | Role |
|---|---|---|---|
| `MacaGemmUniversal` | `D/maca_gemm_universal.h:35-106` | SDK | adds `bool IsGroupWiseQuant=false` (`:87`) and `bool KernelType=true` (`:105`) |
| `MacaGemmUniversal` class | `D/maca_gemm_universal.h:107-137` | SDK | `MacaGemmUniversalBase<MacaDefaultGemmUniversal<...>::GemmKernel>` |
| `MacaGemmUniversal` `Base` | `D/maca_gemm_universal.h:158-187` | SDK | duplicate kernel instantiation |
| `MacaGemmUniversal<...,ColumnMajor>` | `D/maca_gemm_universal.h:196-253` | SDK | partial spec omits `KernelType` |
| Same spec, `UnderlyingOperator` | `D/maca_gemm_universal.h:282-308` | SDK | A↔B, alignments swapped, `IsGroupWiseQuant` forwarded |
| `MacaGemmUniversalAdapter` | `D/maca_gemm_universal_adapter.h:24` | SDK | wraps a prebuilt kernel |
| MACA adapter `kInternalTranspose` | `D/maca_gemm_universal_adapter.h:29-30` | SDK | true iff kernel `LayoutC` is **ColumnMajor** (opposite of public) |
| MACA adapter `MapArguments` | `D/maca_gemm_universal_adapter.h:47-58` | SDK | transforms hard-wired to `kNone`; no `kTransformA/B` aliases |
| `MacaGemmTwoTileUniversalAdapter` | `D/maca_gemm_universal_adapter.h:167-318` | SDK | big+small kernel pair; static asserts at `:174-182` |
| `MacaGemmUniversalBase` | `D/maca_gemm_universal_base.h:37-38` | SDK | universal body |
| Accumulator hard-coded | `D/maca_gemm_universal_base.h:57` | SDK | `using ElementAccumulator = int32_t;` |
| Operator recomputed | `D/maca_gemm_universal_base.h:68-69` | SDK | `DefaultGemmConfiguration<...,int32_t>::Operator` |
| `MacaGemmUniversalBase::get_workspace_size` | `D/maca_gemm_universal_base.h:131-138` | SDK | **always returns 0** |
| `maximum_active_blocks` | `D/maca_gemm_universal_base.h:161-230` | SDK | occupancy with hard-coded `smem_size = 8` (`:167`) |
| `initialize` | `D/maca_gemm_universal_base.h:233-291` | SDK | `Params(args,grid,gemm_k_size,workspace)`; smem size 0 (`:277`) |
| `run` | `D/maca_gemm_universal_base.h:310-402` | SDK | own grid (`:324-327`), AP swizzle for 128x128 i8 TN (`:330-377`), smem 0 (`:381`) |
| `MacaGemmTwoTileUniversalBase` | `D/maca_gemm_universal_base.h:428-429` | SDK | two-tile body; accumulator int32 (`:458`), `kBlockRatio`/`kApNum` (`:472-473`) |
| Two-tile initialize/run | `D/maca_gemm_universal_base.h:638-707`, `:726-790` | SDK | partial `params2_` copy (`:680-690`); dual launch (`:772-777`) |
| `MacaGemmGrouped` | `D/maca_gemm_grouped.h:21-90` | SDK | adds `IsGroupWiseQuant` (`:73`) but never forwards it |
| `MacaGemmGrouped<...,ColumnMajor>` | `D/maca_gemm_grouped.h:194-199` | SDK | swaps A/B at `:229-255` |
| `MacaGemmGroupedBase` | `D/maca_gemm_grouped_base.h:32-33` | SDK | grouped body |
| Stubbed grouped helpers | `D/maca_gemm_grouped_base.h:82-86`, `:102-104`, `:127` | SDK | `group_tile_count`→1, `precompute`→success, `problem_tile_count`→1 |
| Grouped workspace/grid/occupancy | `D/maca_gemm_grouped_base.h:140`, `:143`, `:146-184` | SDK | workspace 0; grid = threadblock_count; occupancy real |
| Grouped `initialize` | `D/maca_gemm_grouped_base.h:278-325` | SDK | grid from `host_problem_sizes[0]`, `same_m`/`same_n`; 2-tile tf32 tweak (`:312-320`) |
| Grouped `update` / `run` | `D/maca_gemm_grouped_base.h:328`, `:331-360` | SDK | `update` no-op; `run` has **no error check** (`:347-357` commented) |
| `MacaGemmGroupedAdapter` | `D/maca_gemm_grouped_adapter.h:12-13` | SDK | forwards to base, including **private** helpers (`:41-61`) |
| `MacaBaseMoe` | `D/maca_base_moe.h:35-36` | SDK | MOE body |
| MOE workspace/grid | `D/maca_base_moe.h:96-98`, `:101-115` | SDK | workspace 0; grid from `moe_params.EM` and `problem_size.batch()` |
| MOE initialize/update/run | `D/maca_base_moe.h:163-172`, `:175-178`, `:181-187` | SDK | caches grid; `run` has no error check |
| `MacaGemmMoeAdapter` | `D/maca_gemm_moe_adapter.h:12-13` | SDK | forwarding adapter |
| `MacaContiguousGroupedGemmBase` | `D/maca_contiguous_grouped_gemm_base.h:32-33` | SDK | contiguous grouped body |
| Contiguous stubs | `D/maca_contiguous_grouped_gemm_base.h:146-149`, `:181-186` | SDK | `maximum_active_blocks` and `sufficient` return -1, "not implemented" |
| Contiguous initialize/update/run | `D/maca_contiguous_grouped_gemm_base.h:189-204`, `:207`, `:210-224` | SDK | grid from `args.M/N/batchsize` (`:197-199`); update no-op; no error check |
| `MacaContiguousGemmGroupedAdapter` | `D/maca_contiguous_grouped_gemm_adapter.h:12-13` | SDK | forwarding adapter; `get_blocksize_m` returns tile M (`:68-70`) |
| `MacaMaskedGroupedGemmBase` | `D/maca_masked_grouped_gemm_base.h:34-35` | SDK | masked grouped body |
| Masked accumulator | `D/maca_masked_grouped_gemm_base.h:54` | SDK | `ElementAccumulator = GemmKernel::ElementC` |
| Masked workspace/occupancy | `D/maca_masked_grouped_gemm_base.h:123-130`, `:153-222` | SDK | workspace 0; occupancy with `smem_size = 8` |
| Masked initialize/run | `D/maca_masked_grouped_gemm_base.h:225-283`, `:302-361` | SDK | `run` hard-codes `m = 640` (`:312`); `printf` on launch error (`:355`) |
| `MacaMaskedGroupedGemmAdapter` | `D/maca_masked_grouped_gemm_adapter.h:22` | SDK | `kInternalTranspose` = RowMajor (`:27-28`); `kAlignmentC = kAlignmentA` (`:69`) |

### Kernel types that define the actual launch contract

| Kernel | Locator | Tree | Role |
|---|---|---|---|
| `kernel::Gemm` | `K/gemm.h:59-59` | both | classic GEMM kernel; `kThreadCount = 64*WarpCount` (`:70`); gather/scatter pointers (`:89-91`); real semaphore split-K (`:303-374`) |
| `kernel::Gemm::Params` | `K/gemm.h:73-137` | both | `gemm_k_size` from `total_k_iterations/grid.k` (`:130-133`) |
| `kernel::Gemm::can_implement` | `K/gemm.h:154-200` | both | `TensorRef_aligned` on A/B/C/D; interleaved 32/64 alignment overrides |
| `kernel::GemmUniversal` | `K/gemm_universal.h:60-66` | both | universal kernel; `get_extra_workspace_size` 0 (`:469-473`) |
| `kernel::GemmUniversal::can_implement` | `K/gemm_universal.h:387-463` | both | problem-size-only alignment tests (A: k or m; B: n or k; C: n or m) |
| `kernel::GemmUniversal::operator()` | `K/gemm_universal.h:477-693` | both | mode dispatch; serial split-K semaphore (`:608-692`) |
| **MACA `GemmUniversal` specialization** | `K/gemm_universal.h:698-1370` | both | matched by MACA smem-iterator layout traits (`:705-742`) |
| MACA `Mma` construction | `K/gemm_universal.h:1241` | both | six-argument `Mma(..., problem_size_k, ptr_A, ptr_B)` |
| MACA semaphore removal | `K/gemm_universal.h:1284`, `:1291`, `:1341`, `:1354-1368` | both | fetch/wait/release all commented out |
| `kernel::GemmGrouped` | `K/gemm_grouped.h:58-65` | both | persistent problem-visitor loop |
| `kernel::GemmGrouped::can_implement` | `K/gemm_grouped.h:311-317` | both | **always `kSuccess`** |
| `kernel::GemmSplitKParallel` | `K/gemm_splitk_parallel.h:50-55` | both | `kThreadCount = 32*WarpCount` (`:64`), 32-wide warp indices (`:190-191`) |
| `kernel::MacaGemmUniversal` | `K/maca_gemm_universal.h:27-33` | SDK | MACA universal kernel; two overloads `:439-492`, `:495-545`; writes `ptr_C` only |
| MACA mixed-dtype specialization | `K/maca_gemm_universal.h:548-557` | SDK | `enable_if<A element != B element>`; adds `QuantScaleParams` (`:624`) |
| `kernel::MacaGemm` | `K/maca_gemm.h:22-28` | SDK | Params + SharedStorage only, **no `operator()`** |
| `kernel::MacaGemmGrouped` | `K/maca_gemm_grouped.h:27-34` | SDK | Mma/Epilogue driver over `problem_sizes` arrays (`:317-392`) |
| `kernel::MacaMaskedGroupedGemm` | `K/maca_gemm_masked_grouped.h:23-28` | SDK | mask-driven, `m`-block hard-coded 640 (`:350`) |
| `kernel::MacaGemmMoe` | `K/maca_gemm_moe.h:26-32` | SDK | MOE kernel; `can_implement` always success (`:194-198`) |

## Mechanism

### device::Gemm (classic)

Template head at `D/gemm.h:169-233`. Required: `ElementA_`, `LayoutA_`, `ElementB_`,
`LayoutB_`, `ElementC_`, `LayoutC_`. Defaults: `ElementAccumulator_ = ElementC_` (`:183`),
`OperatorClass_ = arch::OpClassSimt` (`:185`), `ArchTag_ = arch::Sm70` (`:187`), then
`ThreadblockShape_`, `WarpShape_`, `InstructionShape_`, `EpilogueOutputOp_` from
`DefaultGemmConfiguration` (`:189-203`), `ThreadblockSwizzle_ =
threadblock::GemmIdentityThreadblockSwizzle<>` (`:205-206`), `Stages`, `AlignmentA`,
`AlignmentB` from the configuration (`:208-218`), `SplitKSerial=false` (`:220`),
`Operator_` from the configuration (`:222-224`), and `GatherA/GatherB/ScatterD=false`,
`PermuteDLayout=layout::NoPermute` (`:226-232`).

`Gemm::GemmKernel` (`:264-289`) is
`kernel::DefaultGemm<ElementA,LayoutA,kAlignmentA, ElementB,LayoutB,kAlignmentB,
ElementC,LayoutC,ElementAccumulator,OperatorClass,ArchTag,ThreadblockShape,WarpShape,
InstructionShape,EpilogueOutputOp,ThreadblockSwizzle,kStages,kSplitKSerial,Operator,
SharedMemoryClearOption::kNone,GatherA,GatherB,ScatterD,PermuteDLayout>::GemmKernel`.
Note `kAlignmentC = EpilogueOutputOp::kCount` (`:258`) and both complex transforms are
hard-coded `kNone` (`:260-261`) — `device::Gemm` is the real-valued wrapper.

Lifecycle:

- `can_implement(args)` (`:360-379`): first rejects `split_k_slices>1` when
  `!kSplitKSerial`; then `GemmKernel::can_implement(problem_size, A, B, C, D)`
  (`K/gemm.h:154-200`), which applies `TensorRef_aligned` to all four operands with
  iterator access widths (interleaved 32/64 overrides).
- `get_workspace_size(args)` (`:382-400`): builds the swizzle tiled shape and returns
  `sizeof(int)*tiled_m*tiled_n` iff `kSplitKSerial && split_k_slices>1`; otherwise 0.
- `initialize(args,workspace,stream)` (`:403-451`): same tiled shape; if serial split-K
  with slices>1 it requires workspace (`:415-417`) and `mcMemsetAsync` zeroes
  `get_workspace_size` bytes (`:419-425`); rejects slices>1 when serial split-K is off
  (`:430-432`); fills `GemmKernel::Params{problem, grid, A, B, C, D, epilogue,
  workspace, gather_A, gather_B, scatter_D}` (`:436-448`).
- `update(args,workspace)` (`:454-470`): re-checks workspace, then resets only the A/B/C/D
  data pointers, `output_op` and `semaphore`. `problem_size`, strides, gather/scatter
  pointers and grid are **not** refreshed.
- `run(stream)` (`:473-499`): grid from `params_.grid_tiled_shape`, block
  `GemmKernel::kThreadCount`, sets `mcFuncAttributeMaxDynamicSharedMemorySize` when
  `sizeof(SharedStorage) >= 64 KiB`, launches `Kernel<GemmKernel><<<grid,block,smem,stream>>>`,
  and maps `mcGetLastError()` to `kErrorInternal`.
- `operator()(args,workspace,stream)` (`:507-519`) calls `initialize(args, workspace)` —
  note it **drops `stream`**, unlike the `GemmUniversal` path.

### Column-major output specializations

Classic wrappers are specialized on `LayoutC == layout::ColumnMajor` and implement a
transpose facade: `UnderlyingOperator` exchanges A/B, transposes both layouts, sets the
underlying `LayoutC` to `RowMajor`, and swaps `AlignmentA/AlignmentB`
(`D/gemm.h:605-629`; analogous blocks in each wrapper). `to_underlying_arguments` swaps
`m/n`, A/B `TensorRef`s, and the gather-A/B index pointers (`:699-712`). Because the
kernel-level epilogue is row-major, this is the only supported way to produce a
column-major result. `GemmUniversal<...,ColumnMajor>` does the same through
`args.transposed_problem()` (`D/gemm_universal.h:344-346`), and `GemmUniversalAdapter`
does it conditionally on `kInternalTranspose`.

Operator forwarding is not uniform across the facades. `Gemm<...,ColumnMajor>` passes
`SplitKSerial`, `Operator`, `GatherB`, `GatherA`, `ScatterD` and `PermuteDLayout` through
to its `UnderlyingOperator` (`D/gemm.h:605-629`; `SplitKSerial`/`Operator` at `:623-624`, gather/scatter/permute at `:625-628`), but
`GemmArray<...,ColumnMajor>` (`D/gemm_array.h:563-581`) and
`GemmBatched<...,ColumnMajor>` (`D/gemm_batched.h:541-559`) stop after the two
alignments. A caller-supplied `Operator_` is therefore silently replaced by
`DefaultGemmConfiguration<...>::Operator` in those two facades.
`GemmLayernormMainloopFusion<...,ColumnMajor>` takes a different route: it wraps the
primary's `GemmUniversalBase::Base` (`D/gemm_layernorm_mainloop_fusion.h:275-296`) and
forwards the stream to `initialize` (`:341-344`).

Two related details:

- The generic `GemmUniversal::Arguments::transposed_problem()` (`K/gemm_universal.h:232-244`)
  swaps `m/n`, `ptr_A/ptr_B`, `lda/ldb`, `stride_a/stride_b`,
  `batch_stride_A/B` and gather-A/B indices; it deliberately leaves C/D strides and
  pointers untouched because C/D are the row-major view of the transposed problem.
- The classic `Gemm` primary `Arguments` stores gather/scatter indices as
  `int const*` (`D/gemm.h:306-308`), while its column-major specialization stores them
  as non-const `int*` (`D/gemm.h:650-652`). A `const int*` index array therefore cannot
  be passed through the column-major facade's constructor.

### GemmUniversal / GemmUniversalBase

`GemmUniversal` (`D/gemm_universal.h:64-131`) has no `SplitKSerial` parameter.
Its `Base` is `GemmUniversalBase<kernel::DefaultGemmUniversal<...>::GemmKernel>`
(`:133-161`, `:181-209`). The runtime mode is the first member of
`GemmUniversal::Arguments` (`K/gemm_universal.h:114`). `GemmUniversalMode` has five
values in public 2.20.2 — `{kGemm, kGemmSplitKParallel, kBatched, kArray, kInvalid}` at
public `include/mctlass/gemm/gemm.h:404-410` — and seven in SDK 3.8.2.6, which inserts
the SDK-only `kGroupedContiguous` and `kGemmQuantB` before `kInvalid` at SDK
`/opt/maca/include/mctlass/gemm/gemm.h:404-412`.

`GemmUniversalBase` extracts everything from the kernel type
(`D/gemm_universal_base.h:68-93`): `ThreadblockShape = GemmKernel::Mma::Shape`,
`ElementAccumulator = Mma::Policy::Operator::ElementC`, `Arguments =
GemmKernel::Arguments`, `EpilogueOutputOp`, `ThreadblockSwizzle`, `Operator`.

Grid and split-K arithmetic (`D/gemm_universal_base.h:103-125`):

1. `grid_tiled_shape = Swizzle::get_tiled_shape(problem_size,
   {TB::kM,TB::kN,TB::kK}, args.batch_count)`.
2. `gemm_k_size = problem_size.k()`.
3. For `kGemm` and `kGemmSplitKParallel`:
   `kAlignK = max(max(128/sizeof_bits<ElementA>, 128/sizeof_bits<ElementB>), 1)`;
   `gemm_k_size = round_up(ceil_div(k, batch_count), kAlignK)`; then
   `grid_tiled_shape.k() = ceil_div(k, gemm_k_size)`.

In these two modes `args.batch_count` is the **split-K slice count**, not a batch count;
a value of 0 divides by zero at `:119`. For `kBatched`/`kArray` the third grid dimension
is `batch_count` and `gemm_k_size = k`.

Workspace (`D/gemm_universal_base.h:155-187`):

| Mode | Bytes |
|---|---|
| `kGemmSplitKParallel` | `sizeof(ElementC) * args.batch_stride_D * grid_tiled_shape.k()` |
| `kGemm` and `grid_tiled_shape.k()>1` | `sizeof(int) * grid_tiled_shape.m() * grid_tiled_shape.n()` |
| otherwise | 0 |

then plus `GemmKernel::get_extra_workspace_size(args, grid_tiled_shape)`, which is 0 for
both `kernel::GemmUniversal` definitions (`K/gemm_universal.h:469-473`, `:1146-1150`).

`initialize` (`D/gemm_universal_base.h:281-338`) requires non-null workspace whenever
`get_workspace_size(args) != 0`; it zero-fills only for `kGemm` (serial split-K, `:298-307`)
and does **not** zero `kGemmSplitKParallel` (that mode writes disjoint slices). It then
constructs `GemmKernel::Params(args, grid_tiled_shape, gemm_k_size, workspace)`
(`:317-322`) and, like `device::Gemm`, sets the 64 KiB dynamic-smem attribute when needed
(`:327-335`). `run` (`:357-392`) never sets the attribute; it launches with
`params_.grid_tiled_shape`.

`can_implement` (`:133-152`) checks only that `grid.y` and `grid.z` fit in 16 bits, then
delegates to `GemmKernel::can_implement(args)`. Kernel alignment is checked against the
problem size, not pointers: A RowMajor→k, A ColumnMajor→m; B RowMajor→n, B ColumnMajor→k;
C RowMajor→n, C ColumnMajor→m (plus the 32/64 interleaved overrides)
(`K/gemm_universal.h:387-463`).

Two further details follow from the same arithmetic. `can_implement` calls
`get_grid_shape_` before its checks (`D/gemm_universal_base.h:139`), so it evaluates
`ceil_div(k, args.batch_count)` at `:119`; `batch_count == 0` is undefined in
`can_implement` and `get_grid_shape`, not only at launch. For `kGemmSplitKParallel` the
workspace is `sizeof(ElementC) * args.batch_stride_D * grid.k()` (`:167-174`), and the
kernel advances D by `tile.k() * params.batch_stride_D` (`K/gemm_universal.h:620-622`).
A zero `batch_stride_D` therefore produces a zero-byte workspace while every K slice
writes the same D region; `batch_stride_D` is never validated.

The **primary** `kernel::GemmUniversal::operator()` (`K/gemm_universal.h:477-693`)
implements the mode dispatch and a real serial split-K reduction with
`Semaphore` (`:608-618`, `:658-692`). A second partial specialization
(`K/gemm_universal.h:698-1370`) is selected when the Mma's smem iterators use MACA
layouts (`Maca*TensorOpMultiplicand*`, `:705-742`). That specialization constructs Mma
with six arguments `(smem, tid, warp, lane, problem_size_k, ptr_A, ptr_B)` (`:1241`) and
has **every semaphore operation commented out** (`:1284`, `:1291`, `:1341`,
`:1354-1368`) while still calling `output_op.set_k_partition(...)` (`:1293`). Its
`kGemm` serial split-K path is therefore unsynchronized at source level.

### GemmUniversalAdapter vs MacaGemmUniversalAdapter

Both wrap an already-built `GemmKernel` and both expose the same `can_implement`,
`get_workspace_size`, `get_grid_shape`, `maximum_active_blocks`, `initialize`, `update`,
`run`, `operator()` surface. They differ in the transpose decision:

- public `GemmUniversalAdapter::kInternalTranspose = is_same<GemmKernel::LayoutC,
  RowMajor>` (`D/gemm_universal_adapter.h:57-58`);
- `MacaGemmUniversalAdapter::kInternalTranspose = is_same<GemmKernel::LayoutC,
  ColumnMajor>` (`D/maca_gemm_universal_adapter.h:29-30`).

So for a kernel whose `LayoutC` is `RowMajor` (the normal kernel-level epilogue layout),
the public adapter transposes arguments while the MACA adapter does not. The MACA adapter
also hard-wires `ComplexTransform::kNone` in `MapArguments` (`:50`, `:54`) and defines no
`kTransformA`/`kTransformB` aliases; the public adapter forwards
`GemmKernel::kTransformA/B` (`D/gemm_universal_adapter.h:78`, `:82`).
`MacaMaskedGroupedGemmAdapter` uses the public polarity (RowMajor → transpose,
`D/maca_masked_grouped_gemm_adapter.h:27-28`).

### GemmGrouped / BaseGrouped

`device::GemmGrouped<GemmKernel_>` is `BaseGrouped<GemmKernel_>` plus a `GemmKernel`
alias (`D/gemm_grouped.h:49-53`); `Rank2KGrouped` adds `kFillModeC`/`kBlasMode`
(`D/rank_2k_grouped.h:49-55`). `BaseGrouped` (`D/base_grouped.h:65-66`) derives
`Arguments` from the kernel (`:107`) and adds scheduling helpers:

- `problem_tile_count` = `ProblemVisitor::tile_count(ProblemVisitor::grid_shape(problem))`
  (`:179-182`);
- `group_tile_count(args)` returns -1 when `host_problem_sizes == nullptr` (`:186-189`);
- `get_workspace_size` is `ProblemVisitor::get_workspace_size(...)` only when
  `ProblemVisitor::kRequiresPrecomputation`, else 0 (`:195-203`);
- `get_grid_shape` is `threadblock_count` (`:206-209`);
- `initialize` (`:350-388`): if `kRequiresPrecomputation`, `tile_count =
  group_tile_count(args)` (may be -1), `precompute` runs `host_precompute` into a host
  `std::vector<uint8_t>` and copies it to device workspace with a synchronous `mcMemcpy`
  (`:130-153`), then `Params(args, workspace, tile_count)`; otherwise `Params(args,
  workspace)`. Shared-memory attribute is set when `sizeof(SharedStorage) >= 64 KiB`
  (`:377-385`).
- `update` repeats the precompute path (`:391-412`).
- `run` does nothing (returns `kSuccess`) when `params_.problem_visitor.problem_count ==
  0` (`:421-423`); otherwise launches `threadblock_count` blocks (`:425-435`).
- `operator()(args, workspace, stream)` has **no default for `workspace`** (`:458-461`).

The kernel `kernel::GemmGrouped` (`K/gemm_grouped.h:58-65`) is a persistent loop over
`ProblemVisitor::next_tile()` (`:350-478`). It has a compile-time `Transposed` parameter
(`:63`) used by `MapArguments` (`:76-87`); when transposed it exchanges the per-problem A/B
pointers and lda/ldb at runtime (`:364-368`). `can_implement` is unconditional success
(`:311-317`).

### Split-K: four distinct implementations

1. **Classic serial split-K** (`device::Gemm`, `SparseGemm`, `GemmComplex`, `RankK`,
   `Rank2K`, `Symm`, `Trmm` with `SplitKSerial=true`): workspace `sizeof(int)*tiled_m*
   tiled_n`; initialized by `mcMemsetAsync`; the kernel uses `Semaphore` per output tile
   (`K/gemm.h:300-374`). Reduction is serialized by the semaphore, D is read back into the
   epilogue for k-slices > 0. The classic `device::Gemm` does **not** apply the universal
   `kAlignK` rounding; the K split is exactly `grid.k = split_k_slices`.
2. **Universal serial split-K** (`GemmUniversal` mode `kGemm`, `batch_count>1`):
   `kAlignK`-rounded `gemm_k_size`; workspace `sizeof(int)*m*n`; zero-filled in
   `initialize`; same semaphore scheme in the primary kernel, disabled in the MACA kernel
   specialization.
3. **Parallel split-K**: two forms.
   - `GemmUniversal` mode `kGemmSplitKParallel`: no semaphore; each k-slice writes its own
     `ptr_D + slice*batch_stride_D` (`K/gemm_universal.h:620-622`), workspace
     `sizeof(ElementC)*batch_stride_D*grid.k()`.
   - `device::GemmSplitKParallel`: an internal accumulator buffer of
     `sizeof(ElementAccumulator)*M*N*grid.k()` (`D/gemm_splitk_parallel.h:260-271`), the
     GEMM writes `TensorRef<ElementAccumulator,RowMajor>(workspace, N)` with
     `partition_stride=M*N` (`:289-303`), then `ReduceSplitK` reduces
     `grid.k()` partitions into D using C and the epilogue (`:306-314`, `:371-384`).
4. **BLAS3 device split-K is not partitioned.** `RankK`, `Rank2K`, `Symm` and `Trmm` set
   `gemm_k_size = args.problem_size.k()` (`D/rank_k.h:244`, `D/rank_2k.h:267`,
   `D/symm.h:274`, `D/trmm.h:432`) while `grid.k()` is `args.batch_count`. The kernels then
   compute `gemm_k_iterations = (problem_size_k - offset_k + kK - 1) / kK` from that value
   (`K/rank_k_universal.h:354-362`, `:426`; `K/rank_2k_universal.h:397-402`;
   `K/symm_universal.h:383-388`; `K/trmm_universal.h:346-354`, `:399`). With
   `batch_count = S > 1`, slices `0..S-2` each run a full-K pass at a K offset of
   `slice*K` (reading beyond the intended K range for slices > 0), and the final slice
   runs zero iterations. For `LinearCombination` epilogues `S = 2` is correct only by
   coincidence (one full pass plus one zero-work pass); `S >= 3` accumulates extra shifted
   full-K passes into D, so the result is not the intended K reduction. `Trmm`'s default
   `OnlyAlphaScaling` epilogue has `is_source_needed() == false`
   (`epilogue/thread/linear_combination.h:166-174` in public 2.20.2; the SDK copy has
   the same function at `:167-175`), so its final zero-work slice stores
   `alpha*0` over D and any `S > 1` zeroes the output. The correct pattern is
   `GemmUniversalBase`'s k-aligned per-slice size (`D/gemm_universal_base.h:103-125`).
   This is header arithmetic: no in-tree caller sets `SplitKSerial=true`, so no measured
   failure exists.

### Status values used by these classes

`mctlass::Status` (`mctlass/mctlass.h:88-101`): `kSuccess`, `kErrorMisalignedOperand`,
`kErrorInvalidDataType`, `kErrorInvalidLayout`, `kErrorInvalidProblem`,
`kErrorNotSupported`, `kErrorWorkspaceNull`, `kErrorInternal`, `kErrorArchMismatch`,
`kErrorInsufficientDriver`, `kErrorMemoryAllocation`, `kInvalid`. Device wrappers return
`kErrorInvalidProblem` for unsupported split-K, `kErrorWorkspaceNull` for missing
workspace, `kErrorMisalignedOperand` from kernel alignment checks, and `kErrorInternal`
when a launch or `mcMemsetAsync` fails.

## Invariants

- **Compile-time configuration.** Element types, layouts, tile shapes, epilogue and
  `Operator` are template parameters. `can_implement` never dispatches dtype; it only
  checks split-K legality and alignment. `ArchTag` selects a `DefaultGemm`
  specialization; it is not a runtime chip test.
- **Row-major kernel epilogue.** `kernel::DefaultGemm` asserts `LayoutC` is RowMajor or
  `AffineRankN<2>` (`K/default_gemm.h:194-196`, `:646-648`, `:773-775`). Any column-major
  result must go through the device-level transpose facade. Kernel `GemmGrouped` has no
  such assert and maps layouts through `MapArguments`.
- **Alignment is in elements.** `AlignmentA/B` are element counts used by vectorized
  iterators; `GemmArray` checks `layout.stride(0) % kAlignment` only
  (`D/gemm_array.h:346-360`); `GemmBatched` additionally checks the base pointer via
  `TensorRef_aligned` (`D/gemm_batched.h:341-355`); classic `Gemm`/`SparseGemm` check the
  `TensorRef`s inside `kernel::Gemm::can_implement` (`K/gemm.h:183-197`).
- **Workspace ownership.** The caller allocates `get_workspace_size(args)` bytes; the
  wrapper never allocates. Serial split-K requires zero-initialized semaphore bytes, which
  `initialize` performs asynchronously on the supplied stream. `update` does not re-zero
  semaphores, so reusing an `update`d object for a different split-K problem is unsafe.
- **D and C may alias but are distinct pointers.** The classic kernels build separate
  `iterator_C` and `iterator_D`; for k-slice 0 C is read, for later slices C is replaced by
  the previous D (`K/gemm.h:342-354`). The MACA `MacaGemmUniversal` kernel instead writes
  only `ptr_C` and ignores `ptr_D` entirely (see below), so D must equal C there.
- **`batch_count` overload.** In universal `kGemm`/`kGemmSplitKParallel` modes,
  `args.batch_count` is the split-K slice count; in `kBatched`/`kArray` it is the batch
  count. Passing 0 is a division-by-zero in `get_grid_shape_`
  (`D/gemm_universal_base.h:119`).
- **BLAS3 `batch_count` has two meanings.** For `RankK`, `Rank2K`, `Symm` and `Trmm`,
  `Arguments.batch_count` is a true batch in `kBatched` mode and a split count in `kGemm`
  mode. `SplitKSerial` only gates acceptance and semaphore zeroing; it does not partition
  K. In `kGemm` mode with `batch_count > 1` these wrappers pass the full K as
  `gemm_k_size` and produce the broken partitioning described in Split-K item 4.
- **Grouped precomputation.** When `ProblemVisitor::kRequiresPrecomputation` is true, the
  workspace holds scheduling data that must be recomputed via `initialize`/`update` after
  any problem-size/threadblock-count change; `run` alone uses stale scheduling.
- **`SplitKSerial=false` rejects split-K.** Classic wrappers return
  `kErrorInvalidProblem` for `split_k_slices>1` in both `can_implement` and `initialize`;
  `GemmComplex` and `SparseGemm` do the same, but `GemmComplex::can_implement` is the only
  check it performs.

### SDK version boundary and fallback

This page records MCTLASS 2.10.0 as installed in MACA 3.8.2.6; that is the only
entry in `sdk_versions`, and `sdk_range` deliberately says other SDK versions
are unverified. A query for a newer SDK such as 3.10 falls back to the nearest
lower captured version (3.8.2.6) and ranks against this snapshot, not against
3.10 headers; the query tool prints the fallback on stderr. No 3.10.2.6 header
tree is captured in this wiki, so 3.10-specific signatures, status codes, tile
specializations and the 3.10-to-3.8 version fallback itself are **unverified**
here.
Re-check the target SDK's `mctlass/version.h` and headers before building. The
public 2.20.2 snapshot is the same 2.10.0 Base lineage captured from the public
repo, not a newer installed SDK; see `api-mctlass-device-gemm` and
`lang-mctlass` for the public-vs-SDK split.

## Failure modes

### Silent or no-op paths

- `GemmSplitKParallel::can_implement` is `// TODO` and always returns `kSuccess`
  (`D/gemm_splitk_parallel.h:252-257`). Null pointers, layout mismatch and bad
  `split_k_slices` are accepted.
- `GemmComplex::can_implement` only checks the split-K flag
  (`D/gemm_complex.h:333-340`); it never calls the kernel's alignment check and never
  validates the epilogue/transform combination.
- `kernel::GemmGrouped::can_implement` returns `kSuccess` unconditionally
  (`K/gemm_grouped.h:311-317`), so grouped layout/alignment errors surface later (or not
  at all).
- `BaseGrouped::run` returns success without launching when
  `problem_visitor.problem_count == 0` (`D/base_grouped.h:421-423`). A zero-problem group
  is a no-op, not an error.
- **Corrected:** `BaseGrouped::initialize` does not reach its `group_tile_count(args) == -1`
  guard when `host_problem_sizes` is null. With `kRequiresPrecomputation`, it first calls
  `get_workspace_size(args)` (`D/base_grouped.h:356`), which in turn calls
  `ProblemVisitor::get_workspace_size(args.host_problem_sizes, ...)` (`:195-203`), which
  calls `BaseGroupedProblemVisitor::group_tile_count` on the null table
  (`K/grouped_problem_visitor.h:442-448` calling `:183-193`) and dereferences it at
  `:186`. For `problem_count > 0` the host faults instead of returning
  -1; the `-1` check at `D/base_grouped.h:186-189` only protects a later explicit call.
- `BaseGrouped::precompute` is synchronous and not stream-ordered: it fills a host
  `std::vector<uint8_t>` and copies it with `mcMemcpy(..., mcMemcpyHostToDevice)`
  (`D/base_grouped.h:130-153`); the `stream` passed to `initialize` is only traced
  (`:350-353`).
- `BaseGrouped` uses `>` 64 KiB in `maximum_active_blocks` (`D/base_grouped.h:221`) but
  `>=` 64 KiB in `initialize` (`:377`); a kernel with exactly 64 KiB of shared storage
  gets the dynamic-smem attribute in one path and not the other.
- `device::GemmComplex<...,ColumnMajor>::operator()` passes `stream` into `initialize`
  (`D/gemm_complex.h:701`), but that `initialize` discards it (`:673-676`). The primary
  `GemmComplex::initialize` zero-fills the split-K workspace with
  `mcMemsetAsync(..., stream)` (`:380`), so the zero-fill lands on the default stream while
  the kernel runs on the caller's stream (ordering hazard; no run record).
  `GemmArray<...,ColumnMajor>::initialize` also discards `stream` (`D/gemm_array.h:692-695`),
  but `GemmArray` has `kSplitKSerial = false` (`:560`), its `initialize` only builds `Params`
  (`:371-399`), and the file contains no `mcMemset`; the discarded stream is harmless there.
  This is not the arity compile failure described for `GemmSplitKParallel` below.
- `kernel::GemmUniversal`'s MACA specialization keeps `set_k_partition` but removes all
  semaphore `fetch`/`wait`/`release` calls (`K/gemm_universal.h:1291-1293`,
  `:1335-1342`, `:1354-1368`). Serial split-K through that specialization is unsynchronized
  and can produce a wrong reduction.

### Compile-time failures (unverified by build)

- `GemmArray::update` calls
  `ThreadblockSwizzle::get_tiled_shape(args.problem_size, args.batch_count,
  {ThreadblockShape::kM,...})` (`D/gemm_array.h:405-408`). The swizzle's signature is
  `get_tiled_shape(GemmCoord, GemmCoord, int)` — for the default
  `GemmBatchedIdentityThreadblockSwizzle` at `threadblock_swizzle.h:266-275` — so the
  second argument is an `int` where a `GemmCoord` is required, and `GemmCoord` has no
  single-`int` constructor (`gemm/gemm.h:122-130`, same lines in both trees).
  Instantiating `GemmArray::update` should therefore fail to
  compile; `initialize` uses the correct order (`D/gemm_array.h:376-379`).
- `GemmSplitKParallel<...,ColumnMajor>::operator()` calls
  `initialize(args, workspace, stream)` (`D/gemm_splitk_parallel.h:622`) while the
  specialization's `initialize` takes only `(args, workspace)` (`:594`); instantiating that
  overload should fail to compile. This is the only arity mismatch among the column-major
  facades: `GemmComplex<...,ColumnMajor>::initialize` takes three parameters
  (`D/gemm_complex.h:673`), so its call at `:701` compiles and discards the stream.
- `GemmSplitKParallel<...,ColumnMajor>` builds `UnderlyingOperator` with
  `(kAlignmentA, kAlignmentB)` unswapped (`D/gemm_splitk_parallel.h:495-496`) even though
  A and B are exchanged at `:477-482`; the transposed facade therefore applies each
  operand's alignment to the wrong matrix.
- `DefaultGemmConfiguration<OpClassWmmaTensorOp, ...>` (`D/default_gemm_configuration.h:
  124-151`) defines `kAlignmentA/B`, `kStages`, `EpilogueOutputOp`, `Operator`, but **no
  `ThreadblockShape`/`WarpShape`/`InstructionShape`**. Using `device::Gemm` with
  `OpClassWmmaTensorOp` and default tile parameters is a substitution failure; explicit
  tiles are required.
- `kernel::MacaGemm` (`K/maca_gemm.h:22-106`) declares `Params` and `SharedStorage` but no
  `operator()`. Any `GemmKernel` alias that names it cannot be launched through
  `Kernel<GemmKernel><<<...>>>`. It is used only as a type carrier: `DefaultMacaGemm`,
  `DefaultGroupGemm`, `DefaultMoeGemm`, `MacaDefaultMaskedGemm` and
  `MacaDefaultContiguousGroupedGemm` all alias `GemmKernel = kernel::MacaGemm<...>` and are
  then unwrapped by another wrapper that builds a real kernel from `::Mma`/`::Epilogue`.

### Dead parameters and ignored arguments

- `MacaGemmUniversal`'s `bool KernelType = true` (`D/maca_gemm_universal.h:105`) is never
  forwarded into `MacaDefaultGemmUniversal` (`:109-136`). The primary wrapper is fully
  defined (`:107-191`); the column-major partial specialization omits `KernelType`, so it
  matches only the default `true` (`:196-253`). `KernelType = false` therefore falls back to
  the primary, which for `LayoutC = ColumnMajor` passes the untransposed column-major layout
  to `DefaultMacaGemm`; that core's Sm80 tensor-op row-major/`AffineRankN<2>`
  `static_assert` fails (`K/maca_default_gemm.h:170-172`). The flag has no supported
  effect: the only non-default value fails to compile for `ColumnMajor`
  instantiations, and the default value is never forwarded.
- `MacaGemmGrouped`'s `bool IsGroupWiseQuant = false` (`D/maca_gemm_grouped.h:73`) is not
  forwarded to `MacaDefaultGemmGrouped` (`:92-111`); the same is true of `Operator_`,
  `SharedMemoryClear`, `PermuteDLayout`, `GatherA/B` and `ScatterD` in that call.
- `MacaGemmUniversalBase::get_workspace_size` always returns 0
  (`D/maca_gemm_universal_base.h:131-138`), so `initialize` never requires or zeroes a
  workspace, and `MacaGemmUniversal` cannot support the serial/parallel split-K modes its
  `Arguments.mode` can name.
- The MACA universal kernel ignores `args.mode` (only `batch_count` and the problem size
  are read) and never dereferences `params.ptr_D`; it writes `ptr_C` only
  (`K/maca_gemm_universal.h:439-492`, `:495-545`, `:928-977`). Pass D == C.
- `MacaGemmUniversalBase::run` builds its own grid `(ceil(m/kTileM), ceil(n/kTileN),
  batch_count)` (`D/maca_gemm_universal_base.h:324-327`) and ignores
  `params_.grid_tiled_shape`/`swizzle_log_tile`; `get_grid_shape(args)` still returns the
  swizzle-based grid (`:141-158`). The two disagree, so a caller that pre-flights with
  `get_grid_shape` is not sizing the grid actually launched.
- `MacaGemmUniversalBase::maximum_active_blocks` uses a hard-coded `smem_size = 8`
  (`:167`), not `sizeof(GemmKernel::SharedStorage)`; the occupancy number is not the real
  kernel footprint. `initialize` similarly uses `smem_size = 0` (`:277`).
- `MacaGemmTwoTileUniversalBase::initialize` copies only part of the big kernel's params
  into `params2_`: `ptr_A`, `ptr_B`, `ptr_C`, `batch_count`, `problem_size`, and
  `output_op.{scale_a,scale_b,bias,azp_adj,azp}` (`D/maca_gemm_universal_base.h:680-690`).
  `ptr_D`, `mode`, `gemm_k_size` and the remaining output-op fields are left at their
  defaults.
- `MacaGemmGroupedBase::initialize` dereferences `args.host_problem_sizes[0]` without a
  null check (`D/maca_gemm_grouped_base.h:286-294`); the public `BaseGrouped`'s explicit
  `group_tile_count(args) == -1` guard is likewise unreachable from `initialize` on a null
  table (see Failure modes above). `update` is a no-op returning `kSuccess` (`:328`), and `run` launches with
  no error check at all (`:347-357` commented out).
- `MacaGemmGroupedBase`'s grid selection (`same_m`, `same_n`, `grid_z = problem_count`)
  assumes the pointer-array "grouped" layout; it never uses `ProblemVisitor`.
- `MacaContiguousGroupedGemmBase::maximum_active_blocks` and `sufficient` return -1
  ("not implemented", `D/maca_contiguous_grouped_gemm_base.h:146-149`, `:181-186`);
  `update` is a no-op (`:207`); `run` has no error check (`:210-224`).
- `MacaMaskedGroupedGemmBase::run` hard-codes `m = 640` after reading the real values
  (`D/maca_masked_grouped_gemm_base.h:310-312`). Any problem with `m != 640` is launched
  with a grid computed for 640 rows. The matching kernel hard-codes `total_block_m = 640`
  and unrolls at most 60 M-blocks (`K/maca_gemm_masked_grouped.h:350-414`).
- The kernel `kernel::MacaMaskedGroupedGemm::Params()` default constructor writes
  `mask(mask)` from the uninitialized member (`K/maca_gemm_masked_grouped.h:197`); its
  `Arguments` carries raw `int lda/ldb` and `int *mask` instead of strides
  (`K/maca_gemm_masked_grouped.h:97-100`).
- `MacaBaseMoe::run` launches without checking `mcGetLastError` and always returns
  `kSuccess` (`D/maca_base_moe.h:181-187`); `update` simply calls `initialize` and
  re-derives the grid (`:175-178`).
- `MacaGemmGroupedAdapter` and `MacaContiguousGemmGroupedAdapter` forward to
  `group_tile_count`, `copy_to_workspace`, `precompute` and `reorder_array` that are
  **private** in their base classes (`D/maca_gemm_grouped_adapter.h:41-61` vs
  `D/maca_gemm_grouped_base.h:76-117`; `D/maca_contiguous_grouped_gemm_adapter.h:41-61`
  vs `D/maca_contiguous_grouped_gemm_base.h:76-117`). Instantiating those adapter members
  should be an access-control compile error.
- `Gemv::get_grid_shape` uses `args.batch_count % 65565` (`D/gemv.h:110`), not 65535.
- `GemmSplitKParallel` uses a 32-thread warp view (`K/gemm_splitk_parallel.h:64`,
  `:190-191`) while the mainline `Gemm`/`GemmUniversal` and the MACA kernels use 64
  (`K/gemm.h:70`, `K/gemm_universal.h:98`, `K/maca_gemm.h:38`); other legacy kernels
  (`GemmArray`, `GemmBatched`, `SparseGemm`, `GemmWithKReduction`,
  `GemmGroupedSoftmaxMainloopFusion`, `GemmLayernormMainloopFusion`) are still 32-lane
  (see `api-mctlass-gemm-kernel-catalog`). Its warp/lane decomposition is inconsistent
  with the `Gemm`/`GemmUniversal` port; treat it as inherited/dead on MACA.
- `Rank2K`, `RankK`, `Symm`, `Trmm`, the primary `GemmArray`, the primary
  `GemmBatched`, the primary `GemmComplex`, and the classic `device::Gemm` call
  `initialize(args, workspace)` from `operator()`, dropping the caller's `stream`
  (`D/rank_2k.h:340` vs `:235`, `D/rank_k.h:317`, `D/symm.h:358`, `D/trmm.h:516`,
  `D/gemm_array.h:467` vs `:371`, `D/gemm_batched.h:445` vs `:366`,
  `D/gemm_complex.h:466` vs `:362`, `D/gemm.h:512` vs `:403`). For wrappers whose
  `initialize` zero-fills split-K semaphores (`Gemm`, `GemmComplex`, `Rank2K`, `RankK`,
  `Symm`, `Trmm`), that `mcMemsetAsync` lands on the default stream while the kernel
  launches on the caller's stream. `Gemv::initialize` accepts but discards `stream`
  (`D/gemv.h:114-117`), so its `operator()` (`:158`) is harmless because it performs no
  stream work. The universal wrappers forward the stream to `initialize`.

### Layout/shape mismatches

- `DefaultGemmConfiguration` Sm75 and Sm80 generic entries compute
  `kAlignmentB = 128 / sizeof_bits<ElementA>::value` instead of `ElementB`
  (`D/default_gemm_configuration.h:202`, `:465`). Mixed-dtype instantiations get an
  alignment derived from the wrong operand.
- `Symm` and `Trmm` `update` methods feed unswapped `Arguments` to `params_.update`
  (`D/symm.h:315`, `D/trmm.h:473`) although `initialize` used `swapped_matrices()` for
  `kRight`; an `update` after a right-side initialize reverts to the unswapped A/B
  interpretation.
- `RankK<...,ColumnMajor>::to_underlying_arguments` returns `args` unchanged
  (`D/rank_k.h:439-441`), unlike every other column-major facade (which transposes the
  problem). The output layout changes to `RowMajor` but problem size, strides and fill mode
  are not transposed; the column-major RankK path therefore has a different argument
  convention from the others.
- `device::Gemm`'s column-major facade accepts only non-const gather/scatter index arrays
  (`D/gemm.h:650-652`) while the primary accepts `int const*` (`:306-308`).
- `SparseGemm::run` launches with `smem_size = sizeof(SharedStorage)` but the 64 KiB
  attribute is only set in `initialize` (`D/gemm_sparse.h:438-447` vs `:473-487`); a
  `update`→`run` sequence that bypasses `initialize` can exceed the default dynamic-smem
  limit.
- `GemmArray`'s `can_implement` checks only `stride(0)`; `TensorRef_aligned` (base pointer
  alignment) is not applied, and an unsupported `batch_count` is not rejected
  (`D/gemm_array.h:344-363`).

### Default-instantiation traps

- `device::GemmComplex` defaults `OperatorClass_ = OpClassSimt` and `ArchTag_ = Sm70`
  (`D/gemm_complex.h:186-188`), but `kernel::DefaultGemmComplex` has only (Simt,Sm50),
  (TensorOp,Sm80) and (Simt,Sm80) specializations (`K/default_gemm_complex.h:158-162`,
  `:253-257`, `:313-317`). A default-instantiated `GemmComplex` is an incomplete type.
- `device::SparseGemm` has the same trap: `OpClassSimt`/`Sm70` defaults
  (`D/gemm_sparse.h:183-185`) against the only `DefaultSparseGemm` specialization,
  TensorOp/Sm80 (`K/default_gemm_sparse.h:162-166`). Set the operator class and arch
  explicitly.
- `GemmArray`'s and `GemmBatched`'s column-major facades silently drop a user `Operator`
  (see the column-major section above), so a custom operator can be lost without a
  diagnostic.

## MACA vs public/CUTLASS boundary

- The 19 public device headers under `include/mctlass/gemm/device/` are **byte-identical**
  between the public 2.20.2 snapshot and SDK 3.8.2.6 (md5 comparison). The SDK adds 12
  `maca_*.h` device headers, and `kernel/gemm_grouped.h` differs only in trailing
  whitespace (so all shared line numbers above hold in both trees).
- The in-file Maca-layout specialization of `kernel::GemmUniversal`
  (`K/gemm_universal.h:698-1370`) is selected purely by the smem-layout pair in its
  `enable_if` (`:705-742`). The public and SDK copies of that kernel header are
  byte-identical, but out-of-slice `threadblock/default_mma_core_sm80.h` is not: SDK
  4,870 lines vs public 4,375, and the SDK adds four fp64 (`double`)
  `DefaultMmaCore<...,GemmShape<16,16,4>,...>` specializations (SDK lines 3863, 4113,
  4499, 4757) that use `MultipleLdg`/`Congruous4x4Perm` Maca smem layouts sized by
  `sizeof_bits<ElementA>` (64 bits here). The `kernel::GemmUniversal` Maca `enable_if`
  (`K/gemm_universal.h:705-742`) matches only 16-/8-bit (half/int8) layout
  instantiations, so these fp64 cores select the primary kernel, not the Maca
  specialization; do not treat "same kernel header" as "same selected Mma" for fp64.
- The public/CUTLASS-shaped `device::Gemm` path still instantiates
  `kernel::DefaultGemm` (public, non-Maca). The prior SDK audit recorded that
  `MacaMmaTensorOp::operator()` is empty and the primary `MacaMmaMultistage` is a no-op
  (see `api-mctlass-threadblock-mma`); a generic `device::Gemm` can therefore compile and
  launch through an empty specialization. That limitation is carried from the existing
  evidence `exp-c500-mctlass-base-gemm-mismatch`, not re-measured here.
- The production host path in the installed SDK is `frontend_op` →
  `MacaGemmUniversalAdapter` → `MacaGemmUniversalBase` →
  `kernel::MacaGemmUniversal` (`K/maca_gemm_universal.h`), not `device::Gemm` and not
  `DefaultMacaGemm` (whose `GemmKernel` is the operator-less `kernel::MacaGemm`).
- MACA-specific behavior concentrated in the SDK layer: hard-coded `int32_t` accumulator
  (`D/maca_gemm_universal_base.h:57`, `:458`), 64-wide waves (`K/maca_gemm_universal.h:64`,
  `K/maca_gemm_grouped.h:67`), `__NATIVE_VECTOR__` accumulator registers
  (`K/maca_gemm_universal.h:79`), `MoeParams`/`QuantScaleParams`
  (`mctlass/maca_fuse_moe_params.h`, `mctlass/maca_quant_scale_params.h`),
  `moe_params.EM`/`problem_size.batch()` (`D/maca_base_moe.h:106-112`),
  `args.same_m`/`args.same_n` (`D/maca_gemm_grouped_base.h:296-310`), and
  `GemmUniversalMode::kGroupedContiguous`/`kGemmQuantB` (SDK `gemm/gemm.h:409-410`).
- The public `GemmUniversalBase` and the MACA `MacaGemmUniversalBase` have the same method
  names but different implementations: public tracks the swizzle grid and workspace, MACA
  ignores both. Do not substitute one for the other in a build.

### Vendored flashattn copy (third artifact, not public 2.20.2 or SDK)

The flashattn repo vendors a third mcTlass tree at
`/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/mctlass/include/mctlass/gemm`
(pin `8f279843ce18cb5c1c9e695267e28060d0b6273c`; include root exported at
`CMakeLists.txt:152`; no `version.h`). It has 24 device headers versus the 19 public
headers and 68 kernel headers versus 53; of the 72 common device+kernel files only 21
are byte-identical (4/19 device, 17/53 kernel). Every locator in this subsection is from
that copy and does not correspond to the public/SDK `both` line numbers above; device
filenames below are under `gemm/device/`.

- **Added device wrappers (5).** `ell_gemm.h` (Blocked-ELL sparse, `IsASparse`
  template), `gemm_sparse_row_broadcast.h`, `gemm_universal_with_broadcast.h`,
  `gemm_universal_streamk_with_broadcast.h`, `gemm_with_k_reduction.h` (verified by
  directory census).
- **`EllGemm` ColumnMajor facade hardcodes the sparse side.** `kIsASparse = false`
  at `ell_gemm.h:623` is forwarded to the transposed `UnderlyingOperator` (`:645`);
  because the facade swaps A/B, a user `IsASparse=false` (B sparse) should become
  A-sparse (`true`) underneath. The default `IsASparse=true` is unaffected; the
  `false` case silently feeds the dense operand to the ELL iterator (verified
  source reading; unsupported-vs-bug unconfirmed, no consumer in flashattn).
- **Dual 2.x/3.x adapter.** `device/gemm_universal_adapter.h` has a CUTLASS-3.x
  specialization selected by `gemm::detail::IsCutlass3GemmKernel` (`:80-392`) that
  launches through `ClusterLauncher::launch` (`:344`), and a 2.x specialization
  (`:398-548`) that delegates to `GemmUniversalBase`; the 2.x `update` takes no
  workspace parameter (`:518`). Nothing in flashattn instantiates either (verified:
  no include of `gemm/device/*` outside the vendored tree).
- **ColumnMajor `initialize` drops the stream in four wrappers.** `Gemm` (`:729`),
  `GemmComplex` (`:675`), `GemmBatched` (`:660`) and `GemmArray` (`:694`) accept
  `mcStream_t stream` and call the underlying `initialize(args, workspace)` without it;
  classic `Gemm`'s underlying serial-split-K path zero-fills semaphores, so that
  `mcMemsetAsync` lands on the default stream while the kernel can run on the caller's
  stream (inferred ordering hazard; not run). The BLAS3 facades do forward it:
  `rank_2k.h:505`, `rank_k.h:468`, `symm.h:560`, `trmm.h:716`.
- **Right-side `Symm`/`Trmm` `update` skips the transpose.** `initialize` uses
  `args.swapped_matrices()` (`symm.h:276-287`, `trmm.h:434-445`) while `update` passes
  raw `args` to `params_.update` (`symm.h:315`, `trmm.h:473`); the same defect is
  recorded for the public/SDK copy above.
- **`GemmComplex::update` ignores a new epilogue.** It resets A/B/C/D and the semaphore
  but never assigns `params_.output_op` (`gemm_complex.h:409-425`), whereas classic
  `Gemm::update` does (`gemm.h:466`).
- **`GemmArray::update` call is ill-formed.** It calls
  `get_tiled_shape(problem_size, batch_count, {tile})` (`gemm_array.h:405-408`) against
  the swizzle's `(problem_size, tile_size, batch_count)` order
  (`threadblock/threadblock_swizzle.h:212-218`); `initialize` uses the
  correct order (`:376-379`). Compile-time failure if instantiated (inferred).
- **Dynamic-smem gates are split 48 vs 64 KiB.** 48 KiB (`>= (48 << 10)`):
  `ell_gemm.h:510-512`, `gemm_sparse_row_broadcast.h:439-441`,
  `gemm_universal_adapter.h:231-235`, `:296-300`, `gemm_universal_base.h:150-154`.
  64 KiB (`>= (64 << 10)`): `gemm.h:484-486`, `gemm_array.h:439-441`,
  `gemm_batched.h:417-419`, `gemm_complex.h:438-440`,
  `gemm_splitk_parallel.h:351-355`, `gemm_sparse.h:439-441`, `rank_2k.h:279-281`,
  `rank_k.h:256-264`, `symm.h:330-332`, `trmm.h:488-490`. `base_grouped.h` uses
  `>` at `:221-223` for occupancy and `>=` at `:378-380` for the attribute. On CUDA the
  opt-in boundary is >48 KiB, so the 64 KiB gates leave 48-64 KiB kernels launched
  without the attribute; MACA's boundary is unverified.
- **`GemmSplitKParallel` is unguarded.** `can_implement` is a `// TODO` returning
  `kSuccess` (`gemm_splitk_parallel.h:252-257`); `initialize` requires a non-null
  workspace even when `split_k_slices == 1` (`:274-287`) and contains no zero-fill
  (verified: no `memset` in the file); `run` always launches the `ReduceSplitK`
  reduction (`:371-386`). The beta/zero-workspace contract for the parallel split is
  not stated in the header (open question; no run record).

### Vendored FlashMLA copy (@ b246af19)

Another vendored tree lives at
`/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/mctlass/include/mctlass/gemm`
(pin `b246af19465084b1a97d4de480c3ea0c1b356e4c`; no `version.h`; CuTe-era, not
the public/SDK lineage). Deep3 reader F2 read all 92 `gemm/{device,kernel}`
files (24 device + 68 kernel, 42,785 lines). Every locator below is
FlashMLA-only and does not correspond to the flashattn locators above or to the
`both` line numbers.

**92-file census (sha256, re-verified for this edit).**

| Comparison | Identical | Changed | Absent |
|---|---|---|---|
| FlashMLA vs public `3d125cdd` | 19 | 53 | 20 |
| FlashMLA vs SDK 3.8.2.6 | 19 | 53 | 20 |
| public vs SDK, 72 shared paths | 71 | 1 (`kernel/gemm_grouped.h`, whitespace-only) | 0 |
| FlashMLA vs flashattn `8f27984` / McFlashInfer `4d23f89` | 87 | 5 | 0 |

The five vendor-vendor exceptions are `device/gemm_splitk_parallel.h`,
`kernel/gemm_universal.hpp`, `kernel/gemv_batched_strided.h`,
`kernel/grouped_problem_visitor.h` and `kernel/rank_2k_grouped.h`. This census
is not the flashattn copy's (21 of 72 common device+kernel files identical,
recorded in `api-mctlass-gemm-kernel-catalog`); the two must not be merged.

- **No `Maca*` class exists in this slice** (case-sensitive `Maca` count over
  `device/` and `kernel/` is 0). MACA appears only as `mc*` runtime API
  (`mcMemcpy`/`mcMemsetAsync`/`mcFuncSetAttribute`/`mcOccupancy*`/`mcStream_t`/
  `mcError_t`/`mcSuccess`, e.g. `device/gemm_universal_base.h:123-178`),
  `__MACACC_RTC__` gates (`device/gemm_universal_base.h:39`;
  `kernel/grouped_problem_visitor.h:427`), `__MACA_ARCH_FEAT_SM90_ALL`
  (`kernel/sm90_gemm_tma.hpp:226`; `..._warpspecialized.hpp:234`;
  `..._cooperative.hpp:254`; `..._pingpong.hpp:262`) and MACA comments in the
  visitor (`kernel/grouped_problem_visitor.h:72,79`). `__MACA_ARCH__` itself
  never occurs. The 64-lane wave is a surrounding-tree property
  (`mctlass/mctlass.h:202` sets `NumThreadsPerWarp = 64`; `:222-235`
  `canonical_warp_idx()` divides by it), not a `Maca*` type.

**Split-K workspace and `batch_stride_D` contract.**

| Claim | FlashMLA locator |
|---|---|
| `kGemmSplitKParallel` workspace `sizeof(ElementC) * batch_stride_D * grid.k()`; serial `kGemm` workspace `sizeof(int) * m_tiles * n_tiles` | `kernel/params_universal_base.h:163-183` |
| Default `mode = kGemm`, `batch_count = 1`, `batch_stride_D = 0` | `kernel/params_universal_base.h:69-73` |
| Parallel split-K advances D by `tile.k() * batch_stride_D` | `kernel/gemm_universal.h:613-615` |
| `GemmSplitKParallel` workspace `sizeof(Accumulator) * M * N * grid.k()`; `initialize` requires non-null workspace even at `grid.k() == 1` | `device/gemm_splitk_parallel.h:259-270`, `:273-286` |
| `can_implement` returns `kSuccess` unconditionally (no validation) | `device/gemm_splitk_parallel.h:252-256` |
| `operator()` calls 3-arg `initialize(args, workspace, stream)`; both overloads are 2-arg | `device/gemm_splitk_parallel.h:621` vs `:273`, `:593` |

A zero `batch_stride_D` therefore yields a zero-byte workspace while every K
slice writes the same D region; the field is never validated. This mirrors the
unchecked public/SDK `batch_stride_D` contract described above; only the line
numbers are vendor-specific. The `:621` call is an arity compile failure if that
`operator()` overload is instantiated. The flashattn and McFlashInfer copies
carry the same defect at `:622`, with `initialize` overloads at `:274` and
`:594`; those two copies are public-identical here, while FlashMLA is not.

**Stream-dropping `initialize` calls.** The four column-major facades drop the
caller's stream at the same lines as the flashattn copy recorded above (those
files are in the 87/92 vendor-identical set, so the locators coincide); the
BLAS3 primary `operator()` overloads do the same.

| Site | FlashMLA locator |
|---|---|
| `Gemm<...,ColumnMajor>::initialize` | `device/gemm.h:729` |
| `GemmArray<...,ColumnMajor>::initialize` | `device/gemm_array.h:694` |
| `GemmBatched<...,ColumnMajor>::initialize` | `device/gemm_batched.h:660` |
| `GemmComplex<...,ColumnMajor>::initialize` | `device/gemm_complex.h:675` |
| `EllGemm` primary `operator()` | `device/ell_gemm.h:538` |
| `Rank2K`/`RankK`/`Symm`/`Trmm` primary `operator()` | `device/rank_2k.h:340`; `device/rank_k.h:317`; `device/symm.h:358`; `device/trmm.h:516` |

These calls compile but send the split-K semaphore memset to the default stream
while the kernel runs on the caller's stream (same inferred ordering hazard as
the public/SDK and flashattn copies; no run record). **Correction to the F2
draft:** F2 also listed `device/ell_gemm.h:729` as a column-major stream drop.
At this pin line 729 is the tail of `to_underlying_arguments`, not an
`initialize` call, and the column-major `EllGemm::initialize` at `:769` forwards
`stream` to `mcMemsetAsync` at `:789`. Only the primary `operator()` at `:538`
drops the stream; there is no column-major EllGemm stream-drop site here.

**Warp width (device-relevant piece).** The exact 32/64-lane census is in
`api-mctlass-gemm-kernel-catalog`. `GemmSplitKParallel` declares 32 threads per
warp (`kernel/gemm_splitk_parallel.h:64`) but indexes `threadIdx.x % 64` at
`:191` and computes `threadIdx.x / 64` at `:190`, in a tree whose
`NumThreadsPerWarp` is 64 (`mctlass/mctlass.h:202`). Whether that under- or
over-covers a block is open pending `Mma::WarpCount` semantics; no launch was
run.

**Reachability.** A grep over FlashMLA `csrc/` excluding `csrc/mctlass` finds
zero includes of any `mctlass/gemm/device/*` or `mctlass/gemm/kernel/*` header.
The 92-file slice is vendored but dormant at this pin, so none of its defects
can affect a FlashMLA build. Independently, the four sm90 TMA kernels are
outside the include closure: `kernel/gemm_universal.hpp:68` includes only
`sm70_gemm.hpp`, and no header includes the four TMA kernels.

### Vendored McFlashInfer copy (@ 4d23f89)

McFlashInfer vendors an mcTlass tree at
`/mnt2/kezengxiang/inference/kerenl/McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm`
(pin `4d23f89fab846c48f40dc096a90fcb2b3ea3e006`; no `version.h`). Deep3 reader
I1b read the same 92 `gemm/{device,kernel}` paths (24 device + 68 kernel,
42,804 lines). Every locator below is McFlashInfer-only; do not reuse the
FlashMLA or flashattn line numbers (the vendor copies differ on five of the 92
paths).

**Census (sha256, re-verified).**

| Comparison | Identical | Changed | Added |
|---|---|---|---|
| McFlashInfer vs public `3d125cdd` | 21 | 51 | 20 |
| McFlashInfer vs SDK 3.8.2.6 | 21 | 51 | 20 |
| public vs SDK, 72 shared paths | 71 | 1 (`kernel/gemm_grouped.h`, whitespace-only) | 0 |

This is not the FlashMLA census (19/53/20). The two vendor copies are 87/92
byte-identical; McFlashInfer is public-identical for
`device/gemm_splitk_parallel.h` and `kernel/gemv_batched_strided.h`, which
FlashMLA changes, and those two files account for the difference. The 20 added
paths are the five device wrappers (`ell_gemm.h`, `gemm_sparse_row_broadcast.h`,
`gemm_universal_with_broadcast.h`, `gemm_universal_streamk_with_broadcast.h`,
`gemm_with_k_reduction.h`) and 15 kernel headers (`default_ell_gemm.h`,
`default_gemm_sparse_row_broadcast.h`, `default_gemm_streamk_with_broadcast.h`,
`ell_gemm.h`, `gemm_streamk_with_fused_epilogue.h`, `gemm_universal.hpp`,
`gemm_universal_streamk.h`, `params_universal_base.h`, `sm70_gemm.hpp`, the four
`sm90_gemm_tma*` kernels, `sm90_tile_scheduler.hpp`,
`sparse_gemm_row_broadcast.h`).

**Device-wrapper arity and latent traps.**

| Trap | McFlashInfer locator |
|---|---|
| `maximum_active_blocks(int smem_capacity = -1)` forwards an int to the base's no-argument `maximum_active_blocks()` | `device/gemm_universal.h:392-393`; `device/gemm_layernorm_mainloop_fusion.h:336-337`; `device/gemm_universal_with_broadcast.h:337-338`; `device/gemm_with_k_reduction.h:366-367`; base at `device/gemm_universal_base.h:292` |
| `GemmArray::update` calls `get_tiled_shape(problem_size, batch_count, tile)` while `initialize` calls `(problem_size, tile, batch_count)` | `device/gemm_array.h:405-408` vs `:376-379` |
| `GemmSplitKParallel<...,ColumnMajor>::operator()` calls a 3-arg `initialize`; the specialization's overload is 2-arg | `device/gemm_splitk_parallel.h:622` vs `:594` |

These are latent unless the member is instantiated. The
`maximum_active_blocks` and `GemmArray` traps also exist at the same lines in
the FlashMLA copy (those files are in the 87/92 identical set); only
`GemmSplitKParallel` shifts (`:622`/`:594` here vs `:621`/`:593` in FlashMLA).

**Live grouped path and build reach.** `include/flashinfer/gemm/group_gemm.cuh:62-101`
is the only live group-GEMM instantiation: `DefaultGemmGrouped<... Sm80,
128x128x32, 64x64x32, 16x8x16 ...>` with 4 stages when
`smem_limit_per_sm >= 147968`, else 2 (`:39-46`), a `device::GemmGrouped` built
with `threadblock_count=4` and `initialize(args, nullptr, stream)` (`:87-95`),
then `run(stream)` (`:101`). Kernel `kernel/gemm_grouped.h:116` launches
`64 * WarpCount::kCount` threads while the visitor keeps 32-lane groups
(`kernel/grouped_problem_visitor.h:219`, `:248`, `:255`, `:296`, `:303`,
`:313`); runtime coherence is open.

The source-instantiated TU cannot be compiled from the repo roots as pinned:
`include/flashinfer/cutlass_utils.cuh:30-43` includes `kernel/gemm_universal.hpp`
and eight `mctlass/util/*` headers (`:36-43`), but the vendor tree has no
`mctlass/util/` directory and SDK 3.8.2.6 has no `util/packed_stride.hpp`
(source-reported; no build record). Runtime dispatch does not reach the mcTlass
path either: `flashinfer/gemm.py:536-591` handles only `sm90` and `sm80`
(per-segment `torch.mm`) (verified source; no run).

## Evidence locators

- Public device tree (all 19 files read):
  `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/gemm/device/`
- flashattn vendored device/kernel tree (24 + 68 files, 42,804 lines):
  `/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/mctlass/include/mctlass/gemm/device/`
  and `.../kernel/`, pin `8f279843ce18cb5c1c9e695267e28060d0b6273c`.
- FlashMLA vendored device/kernel tree (24 + 68 files, 42,785 lines):
  `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/mctlass/include/mctlass/gemm/device/`
  and `.../kernel/`, pin `b246af19465084b1a97d4de480c3ea0c1b356e4c`.
- McFlashInfer vendored device/kernel tree (24 + 68 files, 42,804 lines):
  `/mnt2/kezengxiang/inference/kerenl/McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm/device/`
  and `.../kernel/`, pin `4d23f89fab846c48f40dc096a90fcb2b3ea3e006`.
- SDK grouped headers: `/opt/maca/include/mctlass/gemm/device/`
  (`maca_gemm_grouped.h`, `maca_gemm_grouped_base.h`,
  `default_gemm_configuration.h`) and
  `.../gemm/threadblock/maca_group_mma_multistage/`,
  `.../epilogue/threadblock/maca_group_epilogue_direct_store/`.
- SDK device tree (including 12 `maca_*.h`):
  `/opt/maca/include/mctlass/gemm/device/`
- Kernel definitions:
  `/opt/maca/include/mctlass/gemm/kernel/{default_gemm.h, default_gemm_universal.h,
  default_gemm_grouped.h, default_gemm_splitk_parallel.h, gemm_universal.h,
  gemm_grouped.h, gemm_splitk_parallel.h, gemm.h}` and the SDK-only
  `maca_{default_gemm, default_gemm_universal, default_gemm_grouped, default_group_gemm,
  default_moe_gemm, default_gemm_moe, default_masked_grouped_gemm,
  default_gemm_masked_grouped, default_gemm_contiguous_grouped,
  default_contiguous_grouped_gemm, gemm, gemm_universal, gemm_grouped, gemm_moe,
  gemm_masked_grouped}.h`
- `Status`: `/opt/maca/include/mctlass/mctlass.h:88-101`
- `GemmUniversalMode`: `/opt/maca/include/mctlass/gemm/gemm.h:404-412`
- `TensorRef_aligned`: `/opt/maca/include/mctlass/tensor_ref.h:398-410`
- `MapArguments`: `/opt/maca/include/mctlass/gemm/kernel/gemm_transpose_operands.h:54-112`
- Swizzle API: `/opt/maca/include/mctlass/gemm/threadblock/threadblock_swizzle.h:119-125`

## Verbatim anchor

`/opt/maca/include/mctlass/gemm/device/gemm.h:360-364`:

```cpp
  static Status can_implement(Arguments const &args) {

    if (!kSplitKSerial && args.split_k_slices > 1) {
      return Status::kErrorInvalidProblem;
    }
```

`/opt/maca/include/mctlass/gemm/kernel/gemm_universal.h:1241-1241` and `:1284-1284`
(showing the MACA six-argument Mma and the disabled semaphore):

```cpp
    Mma mma(shared_storage.main_loop, thread_idx, warp_idx, lane_idx, problem_size_k, ptr_A, ptr_B);
...
    // Semaphore semaphore(params.semaphore + block_idx, thread_idx);
```

## Related

`api-mctlass-device-gemm` (the `DefaultGemm`/`DefaultGemmConfiguration` selection
traits that decide what `GemmKernel` each wrapper gets) → `api-mctlass-threadblock-mma` →
`api-mctlass-warp-mma` → `api-mctlass-arch-mma`; epilogue in `api-mctlass-epilogue`;
programming model in `lang-mctlass`.

C550: family-inherited from C500 (same XCORE 1.0, `xcore1000` target); the
device-Gemm contract is SDK-header-verified, not C550-measured.

## mcTlass DefaultGemm selection

### Key constraints

- DefaultGemm is a type factory: it selects a GemmKernel from element/layout/alignment/ArchTag/OpClass plus compile-time feature flags.
- The primary DefaultGemm is only declared; every legal combination must match one partial specialization or the type is incomplete.
- Tile shapes come from the caller or from device::DefaultGemmConfiguration; there is no single default 128x128x32 for all dtypes.
- ArchTag selects a specialization (Sm70/Sm75/Sm80). It is not a runtime chip check.
- The installed SDK uses DefaultMacaGemm, which adds a required bool IsGroupWiseQuant between Stages and SplitKSerial; it is not template-compatible with DefaultGemm.
- MACA default factories cover only OpClassTensorOp + arch::Sm80 in most cases; other ArchTag/OpClass combinations are incomplete types, not fallbacks.


`mctlass::gemm::kernel::DefaultGemm` is the type-level bridge between the device API and a
concrete `GemmKernel`. It has no runtime methods; it picks the threadblock MMA core, the
epilogue and the kernel wrapper for a given compile-time configuration. The tile values it
needs normally come from `mctlass::gemm::device::DefaultGemmConfiguration`, a separate
trait family in `gemm/device/default_gemm_configuration.h`.

This page covers:

- `device::DefaultGemmConfiguration` — the value trait consumed by all device wrappers;
- `kernel::DefaultGemm` — the type factory for `device::Gemm`, `GemmArray`, `GemmBatched`,
  `SparseGemm`, `GemmComplex` and `GemmSplitKParallel`;
- `kernel::DefaultGemmUniversal`, `DefaultGemmGrouped`, `DefaultGemmSplitKParallel` —
  variant factories for the universal / grouped / split-K device APIs;
- SDK-only `DefaultMacaGemm`, `MacaDefaultGemmUniversal`, `MacaDefaultGemmGrouped`,
  `DefaultGroupGemm`, `DefaultMoeGemm`, `MacaDefaultGemmMoe` and the masked/contiguous
  grouped factories.

The public (2.20.2) and SDK (3.8.2.6) copies of `gemm/device/default_gemm_configuration.h`,
`gemm/kernel/default_gemm.h`, `default_gemm_universal.h`, `default_gemm_grouped.h` and
`default_gemm_splitk_parallel.h` are byte-identical, so one line number applies to both
trees. The SDK-only `maca_default_*` / `maca_gemm_*` files exist only in
`/opt/maca/include/mctlass`.

That equivalence covers only these two trees. The McFlashInfer vendored copy at `4d23f89`
is a third lineage and is cited against its own tree root; see
"Vendored McFlashInfer copy (@ 4d23f89)" below.

## Line-level map

Paths are abbreviated: `D/` = `include/mctlass/gemm/device/`,
`K/` = `include/mctlass/gemm/kernel/`. `both` = identical public and SDK copy;
it never includes the McFlashInfer vendored tree.

### Value trait: DefaultGemmConfiguration

| Entry | Locator | Tree | Role |
|---|---|---|---|
| Primary `DefaultGemmConfiguration` | `D/default_gemm_configuration.h:55-63` | both | Declared only; no members |
| `OpClassSimt` generic | `D/default_gemm_configuration.h:67-96` | both | align 1/1, 128x128x8, 32x64x8, 1x1x1, 2 stages |
| `OpClassSimt`, `int8/int8/ElementC/int32` | `D/default_gemm_configuration.h:100-120` | both | align 4/4, 128x128x32, 32x64x32, 1x1x4, clamp epilogue |
| `OpClassWmmaTensorOp` generic | `D/default_gemm_configuration.h:124-151` | both | align 128-bit; **no ThreadblockShape/WarpShape/InstructionShape** |
| `OpClassTensorOp`, `Sm70` generic | `D/default_gemm_configuration.h:155-184` | both | 128x256x32, 64x64x32, 8x8x4, 2 stages |
| `OpClassTensorOp`, `Sm75` generic | `D/default_gemm_configuration.h:188-221` | both | 128x256x32, 64x64x32, 16x8x8, 2 stages; `kAlignmentB` uses `ElementA` (`:202`) |
| `Sm75`, int8/int8/int32 | `D/default_gemm_configuration.h:225-247` | both | 128x256x64, 64x64x64, 8x8x16 |
| `Sm75`, int8/uint8, uint8/int8, uint8/uint8 | `D/default_gemm_configuration.h:251-325` | both | same shapes as above |
| `Sm75`, int4/int4, int4/uint4, uint4/int4, uint4/uint4 | `D/default_gemm_configuration.h:329-429` | both | 128x256x128, 64x64x128, 8x8x32 |
| `Sm75`, uint1b/uint1b | `D/default_gemm_configuration.h:433-455` | both | 128x256x512, 64x64x512, 8x8x128, `OpXorPopc` |
| `OpClassTensorOp`, `Sm80` generic | `D/default_gemm_configuration.h:459-482` | both | 128x256x64, 64x64x64, 16x8x16, 3 stages; `kAlignmentB` uses `ElementA` (`:465`) |
| `Sm80`, double/double | `D/default_gemm_configuration.h:485-503` | both | align 1/1, same shapes, 3 stages |
| `Sm80`, complex<double> | `D/default_gemm_configuration.h:506-529` | both | 64x64x16, 32x32x16, 8x8x4, `OpMultiplyAddComplex` |
| `Sm80`, int8/int8/int32 | `D/default_gemm_configuration.h:533-555` | both | 128x256x64, 16x8x32 |
| `Sm80`, int8/uint8, uint8/int8, uint8/uint8 | `D/default_gemm_configuration.h:559-633` | both | same shapes |
| `Sm80`, int4 combos | `D/default_gemm_configuration.h:637-737` | both | 128x256x128, 64x64x128, 16x8x64 |
| `Sm80`, uint1b/uint1b | `D/default_gemm_configuration.h:741-763` | both | 128x256x512, 64x64x512, 16x8x256, `OpMultiplyAdd` |

### Type factory: kernel::DefaultGemm

| Entry | Locator | Tree | Role |
|---|---|---|---|
| Primary `DefaultGemm` | `K/default_gemm.h:82-135` | both | 25 template parameters; declared only |
| Ampere (`OpClassTensorOp`,`Sm80`) | `K/default_gemm.h:140-224` | both | any Stages; LayoutC RowMajor or `AffineRankN<2>` (`:194-196`) |
| Turing (`OpClassTensorOp`,`Sm75`) | `K/default_gemm.h:228-331` | both | LayoutC **RowMajor only** (`:274`), Stages literal 2 (`:283`, `:308`) |
| Ampere int interleaved | `K/default_gemm.h:335-399` | both | Column/RowMajorInterleaved<K>, accumulator int32, GatherA/B/ScatterD false (`:368-374`) |
| Turing int interleaved | `K/default_gemm.h:403-465` | both | same, Stages literal 2 (`:440`) |
| Volta (`OpClassTensorOp`,`Sm70`) | `K/default_gemm.h:469-570` | both | LayoutC RowMajor, InstructionShape `8x8x4` literal (`:519`), Stages literal 2 (`:522`) |
| SIMT generic (ArchTag != Sm80) | `K/default_gemm.h:574-699` | both | InstructionShape `1x1x1` (`:633`), Stages literal 2 (`:636`), SFINAE `enable_if<!is_same<ArchTag,Sm80>>` (`:644`) |
| SIMT `Sm80` | `K/default_gemm.h:703-811` | both | InstructionShape `1x1x1` (`:761`), any Stages |
| SIMT DP4A (`int8/int8`) | `K/default_gemm.h:813-890` | both | InstructionShape `1x1x4` (`:851`), Stages literal 2 (`:852`), Gather/Scatter false |
| WMMA (`OpClassWmmaTensorOp`) | `K/default_gemm.h:892-983` | both | guarded by `MCTLASS_ARCH_WMMA_ENABLED` (`:70-72`, `:892`, `:983`); Gather/Scatter false |
| `kPartitionsK` | `K/default_gemm.h:205`, `:316`, `:389`, `:455`, `:555`, `:967` | both | `ThreadblockShape::kK / WarpShape::kK` |
| `GemmKernel` alias | `K/default_gemm.h:223`, `:330`, `:398`, `:464`, `:569`, `:698`, `:810`, `:889`, `:979` | both | `kernel::Gemm<Mma,Epilogue,Swizzle,SplitKSerial>` |

### Variant factories

| Entry | Locator | Tree | Role |
|---|---|---|---|
| `DefaultGemmUniversal` primary | `K/default_gemm_universal.h:65-119` | both | 26 parameters incl. TransformA/B and `Enable` |
| Real-valued universal | `K/default_gemm_universal.h:126-236` | both | TransformA/B = kNone; non-complex `enable_if` (`:200`); **forces SplitKSerial=true** (`:221`) |
| Complex-valued universal | `K/default_gemm_universal.h:244-345` | both | requires GatherA/B/ScatterD=false and `NoPermute` (`:310-313`); complex `enable_if` (`:314`); SplitKSerial=false (`:336`) |
| `DefaultGemmGrouped` primary | `K/default_gemm_grouped.h:67-119` | both | adds `GroupScheduleMode_` (`:107`) and default `Operator` from `device::DefaultGemmConfiguration` (`:109-111`) |
| Real-valued grouped | `K/default_gemm_grouped.h:126-249` | both | `kInternalTranspose = is_same<LayoutC,ColumnMajor>` (`:198`); `MapArguments` (`:200-211`); SplitKSerial=true (`:232`); kernel `GemmGrouped` (`:242-248`) |
| Complex-valued grouped | `K/default_gemm_grouped.h:257-376` | both | `DefaultGemmComplex`, SplitKSerial=false (`:365`), `NoPermute` (`:326`) |
| `DefaultGemmSplitKParallel` | `K/default_gemm_splitk_parallel.h:56-128` | both | one definition; `DefaultGemm<...,ElementAccumulator,LayoutC,ElementAccumulator,...>` (`:98-118`), SplitKSerial=false (`:116`), kernel `GemmSplitKParallel` (`:127`) |
| `DefaultGemmComplex` primary | `K/default_gemm_complex.h:77-118` | both | 19 parameters; declared only |
| `DefaultGemmComplex`, Simt/Sm50 | `K/default_gemm_complex.h:123-213` | both | `LayoutC` RowMajor; `DefaultMmaCore` + `MmaPipelined`; IteratorA access 1, IteratorB access 0; `DefaultEpilogueSimt` |
| `DefaultGemmComplex`, TensorOp/Sm80 | `K/default_gemm_complex.h:218-273` | both | `DefaultMultistageMmaComplex`; `DefaultEpilogueComplexTensorOp` |
| `DefaultGemmComplex`, Simt/Sm80 | `K/default_gemm_complex.h:278-336` | both | `DefaultMultistageMmaComplex` with Simt/Sm80; `DefaultEpilogueSimt` |
| `DefaultGemmGroupedSoftmaxMainloopFusion` | `K/default_gemm_grouped_softmax_mainloop_fusion.h:62-155` | both | single non-complex definition; `MapArguments` hard-codes `ComplexTransform::kNone` (`:118-129`), so TransformA/B are dead; `Mma`/`Epilogue` are private (`:131-146`) |
| `DefaultGemmPlanarComplexUniversal` | `K/default_gemm_planar_complex_universal.h:112`, `:159-181`, `:275-297` | both | `Stages<=2` selects `DefaultMmaPlanarComplexPipelined`; `Stages>2` selects `DefaultMmaPlanarComplexMultistage`; each exposes `GemmKernel` = `kernel::GemmPlanarComplex` and `GemmArrayKernel` = `kernel::GemmPlanarComplexArray` (`:216-227`, `:332-343`) |
| `DefaultGemmWithBroadcast` | `K/default_gemm_with_broadcast.h:56-100` | both | definition, not a declaration; composes `DefaultGemmUniversal<...>::GemmKernel` without a `SharedMemoryClear` argument and replaces the epilogue; the Sm70 spec (`:143-200`) uses the Volta broadcast epilogue and returns `GemmWithFusedEpilogue` |
| `DefaultGemmWithReduction` | `K/default_gemm_with_reduction.h:56-102` | both | primary passes `SharedMemoryClearOption::kClearLastStage` (`:117`); the Sm70 spec (`:144-204`) builds its base without it (`:206-219`), so Volta silently uses `kNone` |
| `DefaultGemmWithKReduction` | `K/default_gemm_with_k_reduction.h:69-142` | both | single definition; hard-codes TensorOp/Sm80 (`:121-125`); flips `ReduceKForA_` for non-row-major C (`:118`) |
| `DefaultGemmLayernormMainloopFusion` | `K/default_gemm_layernorm_mainloop_fusion.h:67-129` | both | single definition; hard-codes TensorOp/Sm80 (`:115`); `OperatorClass`/`ArchTag` are dead parameters |

The public (2.20.2) and SDK (3.8.2.6) copies of every factory header added to this table
are byte-identical (`cmp` on each cited file), so `both` covers their locators as well.

### SDK-only MACA factories

| Entry | Locator | Tree | Role |
|---|---|---|---|
| `DefaultMacaGemm` primary | `K/maca_default_gemm.h:54-109` | SDK | 26 parameters incl. required `IsGroupWiseQuant` (`:90`) |
| `DefaultMacaGemm<...,OpClassTensorOp,Sm80,...>` | `K/maca_default_gemm.h:115-200` | SDK | the **only** specialization; `DefaultMacaMma` (`:175-179`); kernel `MacaGemm` (`:199`) |
| `MacaDefaultGemmUniversal` primary | `K/maca_default_gemm_universal.h:36-92` | SDK | adds required `IsGroupWiseQuant` (`:76`) |
| `MacaDefaultGemmUniversal` real | `K/maca_default_gemm_universal.h:99-213` | SDK | only non-complex; SplitKSerial=true (`:198`); kernel `MacaGemmUniversal` (`:208-212`) |
| `MacaDefaultGemmGrouped` primary | `K/maca_default_gemm_grouped.h:35-89` | SDK | adds `GroupScheduleMode_` (`:75`) |
| `MacaDefaultGemmGrouped` real | `K/maca_default_gemm_grouped.h:96-210` | SDK | `DefaultGroupGemm` (`:179-202`), kernel `MacaGemmGrouped` (`:205-209`) |
| `DefaultGroupGemm` primary | `K/maca_default_group_gemm.h:56-109` | SDK | separate factory used only by grouped |
| `DefaultGroupGemm<...,TensorOp,Sm80,...>` | `K/maca_default_group_gemm.h:115-189` | SDK | `DefaulMacaGroupMma` (`:173-177`), `MacaDefaultEpilogueTensorOp` (`:183-185`), `MacaGemm` (`:188`); LayoutC assert **commented out** (`:168-170`) |
| `DefaultMoeGemm` primary | `K/maca_default_moe_gemm.h:56-111` | SDK | adds `mStages` and `IsTopkLog2` before `SplitKSerial` (`:91-92`) |
| `DefaultMoeGemm<...,TensorOp,Sm80,...>` | `K/maca_default_moe_gemm.h:117-216` | SDK | `DefaultMacaMoeMma` (`:177-197`), `MacaMoeDefaultEpilogueTensorOp` with 9 args (`:202-212`) |
| `MacaDefaultGemmMoe` primary | `K/maca_default_gemm_moe.h:35-89` | SDK | `int mStage` (`:74`), `bool IsTopkLog2` (`:75`); name differs from specialization's `mStages` |
| `MacaDefaultGemmMoe` real | `K/maca_default_gemm_moe.h:96-197` | SDK | `DefaultMoeGemm` (`:166-191`), kernel `MacaGemmMoe` (`:194-196`) |
| `MacaDefaultMaskedGemm` primary | `K/maca_default_masked_grouped_gemm.h:49-102` | SDK | masked-grouped Mma factory |
| `MacaDefaultMaskedGemm<TensorOp,Sm80>` | `K/maca_default_masked_grouped_gemm.h:108-182` | SDK | `DefaulMacaMaskedGroupedMma` (`:166-170`), `MacaMaskedGroupedDefaultEpilogueTensorOp` (`:176-178`) |
| `MacaDefaultMaskedGroupedGemm` primary | `K/maca_default_gemm_masked_grouped.h:37-91` | SDK | device-facing factory; one real specialization at `:141-210` writing `MacaDefaultMaskedGemm` (`:181-204`) |
| `MacaDefaultContiguousGroupedGemm` primary | `K/maca_default_contiguous_grouped_gemm.h:56-109` | SDK | contiguous Mma factory |
| Same, `<TensorOp,Sm80>` | `K/maca_default_contiguous_grouped_gemm.h:115-190` | SDK | `DefaulMacaContiguousGroupedMma` (`:174-178`), `MacaContiguousGroupedDefaultEpilogueTensorOp` (`:184-186`) |
| `MacaDefaultGemmContiguousGrouped` primary | `K/maca_default_gemm_contiguous_grouped.h:34-86` | SDK | one real specialization at `:134-204` writing `MacaDefaultContiguousGroupedGemm` (`:173-197`) |

## Mechanism

### DefaultGemmConfiguration values

The primary is declared without a body (`D/default_gemm_configuration.h:55-63`). Matching is
on `(OperatorClass, ArchTag, ElementA, ElementB, ElementC, ElementAccumulator)`. Values for
the common configurations:

| Configuration | alignA/alignB | Threadblock | Warp | Instruction | Stages | Epilogue | Operator |
|---|---|---|---|---|---|---|---|
| Simt generic (`:67-96`) | 1 / 1 | 128x128x8 | 32x64x8 | 1x1x1 | 2 | `LinearCombination<C,1,Acc,Acc>` | `OpMultiplyAdd` |
| Simt int8/int8/int32 (`:100-120`) | 4 / 4 | 128x128x32 | 32x64x32 | 1x1x4 | 2 | `LinearCombinationClamp<C,1,int32,float>` | `OpMultiplyAdd` |
| Wmma generic (`:124-151`) | 128b / 128b | — | — | — | 2 | `LinearCombination<C,128b(C),Acc,Acc>` | `OpMultiplyAdd` |
| TensorOp Sm70 (`:155-184`) | 128b / 128b | 128x256x32 | 64x64x32 | 8x8x4 | 2 | `LinearCombination<C,128b(C),Acc,Acc>` | `OpMultiplyAdd` |
| TensorOp Sm75 generic (`:188-221`) | 128b(A) / **128b(A)** | 128x256x32 | 64x64x32 | 16x8x8 | 2 | `LinearCombination<C,128b(C),Acc,Acc>` | conditional `OpMultiplyAddSaturate` for int8/int4/uint8/uint4 A (`:215-220`) |
| TensorOp Sm80 generic (`:459-482`) | 128b(A) / **128b(A)** | 128x256x64 | 64x64x64 | 16x8x16 | 3 | `LinearCombination<C,128b(C),Acc,Acc>` | conditional saturate (`:476-481`) |
| TensorOp Sm75 int8 (`:225-247`) | 16 / 16 | 128x256x64 | 64x64x64 | 8x8x16 | 2 | `LinearCombinationClamp<C,128b(C),int32,float>` | `OpMultiplyAddSaturate` |
| TensorOp Sm80 int8 (`:533-555`) | 16 / 16 | 128x256x64 | 64x64x64 | 16x8x32 | 3 | clamp | `OpMultiplyAddSaturate` |
| TensorOp Sm75 int4 (`:329-351`) | 32 / 32 | 128x256x128 | 64x64x128 | 8x8x32 | 2 | clamp | `OpMultiplyAddSaturate` |
| TensorOp Sm80 int4 (`:637-659`) | 32 / 32 | 128x256x128 | 64x64x128 | 16x8x64 | 3 | clamp | `OpMultiplyAddSaturate` |
| TensorOp Sm75 uint1b (`:433-455`) | 128 / 128 | 128x256x512 | 64x64x512 | 8x8x128 | 2 | clamp | `OpXorPopc` |
| TensorOp Sm80 uint1b (`:741-763`) | 128 / 128 | 128x256x512 | 64x64x512 | 16x8x256 | 3 | clamp | `OpMultiplyAdd` |
| TensorOp Sm80 double (`:485-503`) | 1 / 1 | 128x256x64 | 64x64x64 | 16x8x16 | 3 | `LinearCombination` | `OpMultiplyAdd` |
| TensorOp Sm80 complex<double> (`:506-529`) | 1 / 1 | 64x64x16 | 32x32x16 | 8x8x4 | 3 | `LinearCombination<complex<double>,1,...>` | `OpMultiplyAddComplex` |

`128b(T)` means `128 / sizeof_bits<T>::value`. Note that the Sm75 and Sm80 **generic**
entries derive `kAlignmentB` from `ElementA`, not `ElementB`; the dtype-specific entries
correctly use their own operand types.

This table is public/SDK only. The McFlashInfer vendored copy keeps the ElementA-derived
`kAlignmentB`, changes the Sm80 double shapes, and adds Sm90 double/complex entries; see
below.

`device::Gemm` consumes these values as default template arguments
(`D/gemm.h:189-224`), and `DefaultGemmGrouped` uses
`device::DefaultGemmConfiguration<...>::Operator` as its default `Operator`
(`K/default_gemm_grouped.h:109-111`).

### DefaultGemm (kernel) selection

The primary template (`K/default_gemm.h:82-135`) is:

```cpp
template <typename ElementA_, typename LayoutA_, int kAlignmentA,
          typename ElementB_, typename LayoutB_, int kAlignmentB,
          typename ElementC_, typename LayoutC_, typename ElementAccumulator,
          typename OperatorClass, typename ArchTag,
          typename ThreadblockShape, typename WarpShape, typename InstructionShape,
          typename EpilogueOutputOp, typename ThreadblockSwizzle,
          int Stages, bool SplitKSerial, typename Operator,
          SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone,
          bool GatherA = false, bool GatherB = false, bool ScatterD = false,
          typename PermuteDLayout = layout::NoPermute,
          typename Enable = void>
struct DefaultGemm;
```

Each specialization produces the same three outputs:

1. `Mma` — a `threadblock::DefaultMma<ElementA,LayoutA,kAlignmentA,
   ElementB,LayoutB,kAlignmentB, ElementAccumulator, LayoutC, OperatorClass, ArchTag,
   ThreadblockShape, WarpShape, InstructionShape, Stages, Operator, <bool>, SharedMemoryClear,
   GatherA, GatherB>::ThreadblockMma`.
2. `kPartitionsK = ThreadblockShape::kK / WarpShape::kK`.
3. `Epilogue` — `DefaultEpilogueTensorOp` / `DefaultEpilogueVoltaTensorOp` /
   `DefaultEpilogueSimt` / `DefaultInterleavedEpilogueTensorOp` /
   `DefaultEpilogueWmmaTensorOp`, or the `AffineRankN<2>` variant when `LayoutC` is
   `AffineRankN<2>`.
4. `GemmKernel = kernel::Gemm<Mma, Epilogue, ThreadblockSwizzle, SplitKSerial>`.

Selection matrix:

| Configuration | Constraint | Mma tag | Epilogue |
|---|---|---|---|
| TensorOp + Sm80 | `LayoutC` RowMajor or AffineRankN<2>; any Stages | `DefaultMma<...,Sm80,...,Operator,false,...>` | TensorOp / TensorOpAffineRankN |
| TensorOp + Sm75 | `LayoutC` exactly RowMajor; Stages == 2 | `DefaultMma<...,Sm75,...,Operator,false,...>` | TensorOp |
| TensorOp + Sm70 | `LayoutC` exactly RowMajor; InstructionShape == 8x8x4; Stages == 2 | `DefaultMma<...,Sm70,...,Operator,false,...>` | VoltaTensorOp |
| TensorOp + Sm80 int interleaved | A `ColumnMajorInterleaved<K>`, B `RowMajorInterleaved<K>`, C `ColumnMajorInterleaved<K>`, accumulator int32; Gather/Scatter false | `DefaultMma<...,Sm80,...,Operator,true,...>` | InterleavedTensorOp (`64/sizeof_bits<C>`) |
| TensorOp + Sm75 int interleaved | same layouts; Stages == 2 | `DefaultMma<...,Sm75,...,Operator,true,...>` | InterleavedTensorOp |
| Simt + any ArchTag except Sm80 | InstructionShape == 1x1x1; Stages == 2; LayoutC RowMajor or AffineRankN<2> | `DefaultMma<...,OpClassSimt,Sm50,...>` (literal `Sm50`) | Simt / SimtAffineRankN |
| Simt + Sm80 | InstructionShape == 1x1x1; any Stages; LayoutC RowMajor or AffineRankN<2> | `DefaultMma<...,OpClassSimt,Sm80,...>` | Simt / SimtAffineRankN |
| Simt DP4A int8/int8 | InstructionShape == 1x1x4; Stages == 2; Gather/Scatter false | `DefaultMma<...,OpClassSimt,Sm50,...>` | Simt |
| WMMA (`MCTLASS_ARCH_WMMA_ENABLED`) | OpClassWmmaTensorOp; Gather/Scatter false | `DefaultMma<...,OpClassWmmaTensorOp,ArchTag,...>` | WmmaTensorOp |

The SIMT generic specialization deliberately passes `arch::Sm50` as the Mma arch tag
(`K/default_gemm.h:661`), independent of `ArchTag`; the Sm80 SIMT specialization passes
`Sm80` (`:780`). Both assert `EpilogueOutputOp::kCount == 1`
(`:672-673`, `:784-785`).

### DefaultGemmUniversal

Real-valued (`K/default_gemm_universal.h:126-236`):

- Matches only `TransformA == kNone`, `TransformB == kNone`, and
  `!is_complex<ElementAccumulator>` (`:177`, `:181`, `:200`).
- Builds `DefaultGemm<ElementA,LayoutA,kAlignmentA, ElementB,LayoutB,kAlignmentB,
  ElementC,LayoutC,ElementAccumulator,...,Stages, true, Operator, SharedMemoryClear,
  GatherA,GatherB,ScatterD,PermuteDLayout>` — `SplitKSerial` is hard-coded **true**
  (`:221`), because `GemmUniversal` mode `kGemm` may perform a serial split-K reduction.
- Then `GemmKernel = kernel::GemmUniversal<DefaultGemmKernel::Mma,
  DefaultGemmKernel::Epilogue, ThreadblockSwizzle>` (`:231-235`).

Complex-valued (`:244-345`):

- Matches any `TransformA/B`, requires `GatherA/B/ScatterD == false` and
  `PermuteDLayout == layout::NoPermute`, and `is_complex<ElementAccumulator>` (`:310-314`).
- Builds `DefaultGemmComplex<...>` with `SplitKSerial = false` (`:336`), then the same
  `kernel::GemmUniversal` wrapper.

The complex path also drops `kAlignmentA/B`: `DefaultGemmComplex` has no alignment
parameters at all (`K/default_gemm_complex.h:158-162`), and the complex
`DefaultGemmUniversal` pattern fixes gather/scatter false and `NoPermute` inline
(`K/default_gemm_universal.h:288-315`). Because `DefaultGemmComplex` only matches
`LayoutC == RowMajor`, this path cannot serve a column-major output directly; the
device-level `GemmUniversal<...,ColumnMajor>` facade is what transposes it.

`DefaultGemmUniversal` does not use `MapArguments`; column-major output is handled by the
device-level `GemmUniversal<...,ColumnMajor>` specialization
(`D/gemm_universal.h:217-407`), which instantiates the `RowMajor` variant.

### DefaultGemmGrouped

Real-valued (`K/default_gemm_grouped.h:126-249`):

- `kInternalTranspose = is_same<LayoutC, ColumnMajor>` (`:198`).
- `MapArguments<ElementA,LayoutA,kNone,kAlignmentA, ElementB,LayoutB,kNone,kAlignmentB,
  LayoutC, kInternalTranspose>` (`:200-211`) exchanges A/B and transposes layouts when
  true.
- `DefaultGemm<MappedA,MappedB,...,ElementC,MapArguments::LayoutC,...,Stages, true,
  Operator, SharedMemoryClear, false,false,false, PermuteDLayout>` (`:214-239`); the
  `SplitKSerial=true` argument is **dead** because only `::Mma` and `::Epilogue` are
  consumed.
- `GemmKernel = kernel::GemmGrouped<Mma, Epilogue, ThreadblockSwizzle, GroupScheduleMode_,
  kInternalTranspose>` (`:242-248`).

Complex-valued (`:257-376`) is the same shape but builds `DefaultGemmComplex` with
`SplitKSerial=false` (`:346-366`) and then `kernel::GemmGrouped` with the same
`kInternalTranspose`.

These locators describe the public/SDK copy only. The vendored McFlashInfer copy has
its own locators and an additional live consumer; see below.

### DefaultGemmSplitKParallel

`K/default_gemm_splitk_parallel.h:56-128` is a single definition, not a partial
specialization. It instantiates `DefaultGemm` with **`ElementAccumulator` in the
`ElementC_` slot and again in the accumulator slot**:

```cpp
using Default = DefaultGemm<
  ElementA_, LayoutA_, kAlignmentA, ElementB_, LayoutB_, kAlignmentB,
  ElementAccumulator, LayoutC_, ElementAccumulator, OperatorClass, ArchTag,
  ThreadblockShape, WarpShape, InstructionShape, EpilogueOutputOp,
  ThreadblockSwizzle, Stages, false, Operator>;           // :98-118
```

It then exposes `Mma = Default::Mma`, `Epilogue = Default::Epilogue`, and
`GemmKernel = kernel::GemmSplitKParallel<Mma, Epilogue, ThreadblockSwizzle>` (`:121-127`).
Consequences: the C/D element type of the GEMM stage is the accumulator type, and the
`DefaultGemm` specialization must exist for `(ElementC = ElementAccumulator, LayoutC_)`.
`SplitKSerial=false` is likewise dead because only `Mma`/`Epilogue` survive.

### BLAS3 factories

The BLAS-3 type factories are narrower than the GEMM ones and are equally byte-identical
between the public and SDK trees:

- `DefaultRankK` has one specialization, TensorOp/Sm80 with RowMajor C
  (`K/default_rank_k.h:151-179`). `BlasMode_` is accepted by the primary but the epilogue
  and kernel are hard-coded to `BlasMode::kSymmetric` (`:173-178`).
- `DefaultRank2K`'s only specialization omits the trailing `BlasMode_` argument in its
  pattern (`K/default_rank_2k.h:163-170`), so only the primary's default `kSymmetric`
  (`:120`) matches. Real-valued Hermitian Rank2K has no path: `DefaultRank2KUniversal`'s
  real specialization fixes `kSymmetric` (`K/default_rank_2k_universal.h:185`), and
  `DefaultRank2KGrouped`'s real path forwards `BlasMode_` into that same symmetric-only
  factory (`K/default_rank_2k_grouped.h:209`).
- `DefaultSymm`'s only specialization accepts `BlasMode_` but builds `SymmUniversal` with
  side/fill only (`K/default_symm.h:168-221`); the parameter is dead.
- `DefaultTrmm` has one TensorOp/Sm80, RowMajor-C specialization
  (`K/default_trmm.h:168-193`). `DefaultTrmmComplex` likewise has one Sm80 specialization
  and no alignment parameters (`K/default_trmm_complex.h:167-189`).
- `DefaultSymmComplex` fixes the epilogue's `kPartitionsK` to the literal `1`
  (`K/default_symm_complex.h:202-205`), and its Hermitian `Mma2` calls
  `DefaultMultistageTrmmComplex` without `BlasMode::kHermitian` (`:291-298`); that core's
  default is `BlasMode::kTriangular` (`gemm/threadblock/default_multistage_trmm_complex.h:93`).
  Whether the kernel's `conj(alpha)` second pass compensates is an open question, not
  settled by header reading.

### MACA default factories

All SDK-only factories are built on the same pattern but with a much narrower match set.

- **`DefaultMacaGemm`** (`K/maca_default_gemm.h:54-109`): 26 parameters. The signature
  inserts a required `bool IsGroupWiseQuant` between `Stages` and `SplitKSerial`
  (`:90`). The only specialization is
  `<ElementA,LayoutA,kAlignmentA, ElementB,LayoutB,kAlignmentB, ElementC,LayoutC,
  ElementAccumulator, arch::OpClassTensorOp, arch::Sm80, ThreadblockShape, WarpShape,
  InstructionShape, EpilogueOutputOp, ThreadblockSwizzle, Stages, IsGroupWiseQuant,
  SplitKSerial, Operator, SharedMemoryClear, GatherA, GatherB, ScatterD, PermuteDLayout>`
  (`:164-168`). It asserts `LayoutC` RowMajor or `AffineRankN<2>` (`:170-172`), builds
  `threadblock::DefaultMacaMma<...,Stages,IsGroupWiseQuant,Operator,false,
  SharedMemoryClear,GatherA,GatherB>` (`:175-179`), uses the same TensorOp/AffineRankN
  epilogues as public (`:184-196`), and sets
  `GemmKernel = kernel::MacaGemm<Mma,Epilogue,ThreadblockSwizzle,SplitKSerial>` (`:199`).
  `kernel::MacaGemm` has no `operator()` (see `api-mctlass-device-gemm`); it is a Params
  carrier only.
- **`MacaDefaultGemmUniversal`** (`K/maca_default_gemm_universal.h:36-92`): primary adds
  `IsGroupWiseQuant` at position 25 (after `Stages`). The only specialization is the
  real-valued one (`:99-213`): requires `TransformA/B == kNone` and non-complex
  accumulator (`:152-156`, `:176`), builds `DefaultMacaGemm<...,true,Operator,...>`
  (`:179-205`, SplitKSerial hard-coded true at `:198`), then
  `GemmKernel = kernel::MacaGemmUniversal<Mma,Epilogue,ThreadblockSwizzle>`
  (`:208-212`). There is no complex specialization.
- **`MacaDefaultGemmGrouped`** (`K/maca_default_gemm_grouped.h:35-89`) → only real
  specialization at `:96-210`. It computes `kInternalTranspose = is_same<LayoutC,
  ColumnMajor>` (`:165`), maps arguments (`:167-176`), builds
  `DefaultGroupGemm<...,Stages,true,Operator,SharedMemoryClear,false,false,false,
  PermuteDLayout>` (`:179-202`), then
  `GemmKernel = kernel::MacaGemmGrouped<Mma,Epilogue,ThreadblockSwizzle,
  GroupScheduleMode_,kInternalTranspose>` (`:205-209`).
- **`DefaultGroupGemm`** (`K/maca_default_group_gemm.h:56-109`) → one specialization
  `<TensorOp,Sm80>` (`:162-166`). It builds
  `threadblock::DefaulMacaGroupMma<...>` (spelling as in source, `:173-177`) and
  `MacaDefaultEpilogueTensorOp<ThreadblockShape, Mma, kPartitionsK, EpilogueOutputOp,
  kCount, ScatterD, PermuteDLayout>` (`:182-185`), then `kernel::MacaGemm<...>` (`:188`).
  Its LayoutC row-major static assert is commented out (`:168-170`).
- **`DefaultMoeGemm`** (`K/maca_default_moe_gemm.h:56-111`) → one specialization
  `<TensorOp,Sm80>` with `mStages` and `IsTopkLog2` between `Stages` and `SplitKSerial`
  (`:166-170`). It builds `DefaultMacaMoeMma<...,Stages,mStages,IsTopkLog2,Operator,false,
  SharedMemoryClear,GatherA,GatherB>` (`:177-197`) and
  `MacaMoeDefaultEpilogueTensorOp<ThreadblockShape,Mma,kPartitionsK,EpilogueOutputOp,
  kCount,ScatterD,PermuteDLayout,IsTopkLog2,Stages,mStages>` (`:202-212`), then
  `kernel::MacaGemm<...>` (`:215`).
- **`MacaDefaultGemmMoe`** (`K/maca_default_gemm_moe.h:35-89`) → one real specialization
  (`:139-197`) that calls `DefaultMoeGemm<...,Stages,mStages,IsTopkLog2,true,Operator,
  SharedMemoryClear,false,false,false,PermuteDLayout>` (`:166-191`) and sets
  `GemmKernel = kernel::MacaGemmMoe<Mma,Epilogue,ThreadblockSwizzle>` (`:194-196`).
  The primary names the parameter `mStage`, the specialization `mStages`; matching is
  positional, so both positions mean the same thing.
- **Masked / contiguous**: `MacaDefaultMaskedGemm` (`K/maca_default_masked_grouped_gemm.h:
  108-182`) and `MacaDefaultContiguousGroupedGemm` (`K/maca_default_contiguous_grouped_gemm.h:
  115-190`) each define exactly one `<TensorOp,Sm80>` specialization, build a MACA grouped
  Mma plus a dedicated epilogue, and alias `GemmKernel = kernel::MacaGemm<...>`.
  `MacaDefaultMaskedGroupedGemm` (`K/maca_default_gemm_masked_grouped.h:141-210`) and
  `MacaDefaultGemmContiguousGrouped` (`K/maca_default_gemm_contiguous_grouped.h:134-204`)
  are the device-facing wrappers; each has exactly one real specialization and then builds
  `kernel::MacaMaskedGroupedGemm` or `kernel::MacaContiguousGemmGrouped`.

## Invariants

- **LayoutC at the kernel level.** `DefaultGemm` requires RowMajor (or `AffineRankN<2>`
  where noted). Sm75, Sm70, SIMT-DP4A and both interleaved specializations require the
  exact layout named in the pattern; they do not accept `AffineRankN<2>`. Any other
  `LayoutC` either fails the static assert (Sm80/SIMT generic) or fails to match a
  specialization (compile error).
- **Stages is sometimes a literal.** Sm75 (`:283`, `:308`), Sm70 (`:522`), SIMT generic
  (`:636`), SIMT DP4A (`:852`) and the Sm75 interleaved specialization (`:440`) fix
  `Stages == 2` in the specialization pattern. Passing `Stages = 3` with those ArchTag /
  OpClass combinations produces "incomplete type" rather than an assert. Sm80 TensorOp,
  Sm80 SIMT and the Sm80 int-interleaved specialization accept the caller's `Stages`
  (`K/default_gemm.h:373` is the `Stages` parameter).
- **InstructionShape is a literal for SIMT and Volta.** SIMT generic/Sm80 require
  `GemmShape<1,1,1>`; DP4A requires `GemmShape<1,1,4>`; Sm70 requires `GemmShape<8,8,4>`.
  The TensorOp Sm75/Sm80 specializations take the caller's InstructionShape.
- **`kPartitionsK` must divide cleanly.** It is computed by integer division
  (`ThreadblockShape::kK / WarpShape::kK`) and passed to the epilogue as the number of K
  partitions. A threadblock K that is not a multiple of warp K silently truncates and
  mismatches the MMA's warp decomposition.
- **Alignment values are element counts.** `DefaultGemmConfiguration` derives them as
  `128 / sizeof_bits<T>::value`, i.e. 128-bit vectors: fp32 → 4, fp16/bf16 → 8, int8 → 16,
  int4 → 32, uint1b → 128. The dtype-specific entries override these when shapes differ.
- **Epilogue element count fixes `kAlignmentC`.** Device wrappers set
  `kAlignmentC = EpilogueOutputOp::kCount`; the kernel uses
  `Epilogue::OutputTileIterator::kElementsPerAccess` in its own `can_implement`.
  `DefaultGemm` SIMT asserts `kCount == 1`.
- **`Operator` selection.** For Sm75/Sm80 generic TensorOp configurations `Operator`
  becomes `OpMultiplyAddSaturate` iff `ElementA` is one of `int8_t`, `int4b_t`, `uint8_t`,
  `uint4b_t` (`D/default_gemm_configuration.h:215-220`, `:476-481`); the check uses only
  `ElementA`, so a mixed A/B integer combination with an unusual A escapes it.
- **`ElementAccumulator` position in split-K.** `DefaultGemmSplitKParallel` makes the
  GEMM produce accumulator-typed output; a later reduction epilogue converts to the user's
  D type. Do not instantiate it expecting an `ElementC`-typed first stage.
- **MACAs are Sm80-only.** `DefaultMacaGemm`, `DefaultGroupGemm`, `DefaultMoeGemm`,
  `MacaDefaultMaskedGemm` and `MacaDefaultContiguousGroupedGemm` each have one
  specialization, all `arch::TensorOp` + `arch::Sm80`. `MacaGemmUniversalBase` nonetheless
  re-derives `Operator` through `device::DefaultGemmConfiguration` with a hard-coded
  `int32_t` accumulator (`D/maca_gemm_universal_base.h:57`, `:68-69`).

## Failure modes

### Missing / absent specializations

- `DefaultGemmConfiguration` has no entry for `OpClassTensorOp` with any ArchTag other
  than Sm70/Sm75/Sm80. The primary is incomplete (`D/default_gemm_configuration.h:55-63`),
  so such an instantiation is a compile error, not a fallback.
- `DefaultGemmConfiguration<OpClassWmmaTensorOp, ...>` omits `ThreadblockShape`,
  `WarpShape` and `InstructionShape` (`D/default_gemm_configuration.h:124-151`). Any device
  wrapper that takes its tile defaults from this configuration and selects
  `OpClassWmmaTensorOp` is a substitution failure unless all three tiles are supplied
  explicitly.
- `DefaultGemm` has no specialization for `OpClassTensorOp` + ArchTag outside
  Sm70/Sm75/Sm80, for `OpClassSimt` with an InstructionShape other than `1x1x1`/`1x1x4`,
  or for WMMA when `MCTLASS_ARCH_WMMA_ENABLED` is not defined (`K/default_gemm.h:892`,
  `:983`). The primary is declared only (`:82-135`), so these are incomplete-type errors.
- `DefaultGemmComplex` matches only `LayoutC == RowMajor` and has exactly three
  specializations: (Simt,Sm50), (TensorOp,Sm80), (Simt,Sm80)
  (`K/default_gemm_complex.h:123-336`). There is no Sm70/Sm75 path.
  `device::GemmComplex`'s defaults are (Simt,Sm70) (`D/gemm_complex.h:186-188`), so a
  default instantiation is an incomplete type.
- `DefaultSparseGemm` has one specialization, (TensorOp,Sm80)
  (`K/default_gemm_sparse.h:128-184`); `device::SparseGemm` defaults (Simt,Sm70)
  (`D/gemm_sparse.h:183-185`), so a default instantiation is incomplete.
- `DefaultRank2K`'s only specialization omits the trailing `BlasMode_` argument in its
  pattern (`K/default_rank_2k.h:163-170`); only the primary's default
  `BlasMode::kSymmetric` (`:120`) matches. A real-valued
  `DefaultRank2KUniversal<...,BlasMode::kHermitian>` dies at the inner factory
  (`K/default_rank_2k_universal.h:185` fixes `kSymmetric`), and
  `DefaultRank2KGrouped`'s real path forwards `BlasMode_` into that same symmetric-only
  factory (`K/default_rank_2k_grouped.h:209`).
- `DefaultGemmConfiguration` has no `complex<float>` entry; the only complex configuration
  is `complex<double>` at `D/default_gemm_configuration.h:506-529`. A `complex<float>`
  TensorOp/Sm80 device instantiation falls through to the declared-only primary.
- `DefaultMacaGemm`, `DefaultGroupGemm`, `DefaultMoeGemm`, `MacaDefaultMaskedGemm` and
  `MacaDefaultContiguousGroupedGemm` each match only `OpClassTensorOp` + `arch::Sm80`.
  A `DefaultMacaGemm` instantiation for Sm75/Sm70/SIMT does not exist.
- `MacaDefaultGemmUniversal`, `MacaDefaultGemmGrouped`, `MacaDefaultGemmMoe`,
  `MacaDefaultMaskedGroupedGemm` and `MacaDefaultGemmContiguousGrouped` have no
  complex-valued specialization (`MacaDefaultGemmUniversal` only matches
  `!is_complex<ElementAccumulator>`, `K/maca_default_gemm_universal.h:176`). Complex
  instantiations are incomplete types.
- `DefaultGemmUniversal`'s complex specialization requires `GatherA/B/ScatterD == false`
  and `PermuteDLayout == layout::NoPermute` (`K/default_gemm_universal.h:310-313`). A
  complex GEMM with gather/scatter/permute has no matching specialization.
- `DefaultGemmGrouped`'s complex specialization hard-codes `NoPermute` in the pattern
  (`K/default_gemm_grouped.h:326`), so a complex grouped GEMM with a permuted D also has no
  match.

### Disabled / dead template arguments

- `DefaultGemmUniversal` real forces `SplitKSerial = true` into `DefaultGemm`
  (`K/default_gemm_universal.h:221`); the complex path forces `false` (`:336`). There is no
  template switch: complex universal GEMMs cannot use the serial split-K epilogue path.
- `DefaultGemmGrouped` passes `SplitKSerial = true` to `DefaultGemm`
  (`K/default_gemm_grouped.h:232`) but only uses `::Mma` and `::Epilogue`
  (`:242-248`). The flag never reaches `kernel::GemmGrouped`, which has no split-K concept.
  The same holds for the complex path's `false` at `:365`.
- `DefaultGemmSplitKParallel`'s `SplitKSerial = false` (`K/default_gemm_splitk_parallel.h:
  116`) is discarded for the same reason; only `Mma`/`Epilogue` are used (`:121-124`).
- `DefaultGemmLayernormMainloopFusion` declares `OperatorClass`/`ArchTag` but builds its
  Mma with literal `arch::OpClassTensorOp, arch::Sm80`
  (`K/default_gemm_layernorm_mainloop_fusion.h:115`); there is no `Enable`, so every
  instantiation gets that Mma. `DefaultGemmWithKReduction` does the same
  (`K/default_gemm_with_k_reduction.h:121-125`).
- `DefaultGemmWithReduction` passes `SharedMemoryClearOption::kClearLastStage` only in the
  primary (`K/default_gemm_with_reduction.h:117`); the Sm70 specialization builds its
  `DefaultGemmUniversal` without the argument (`:206-219`), so the Volta path silently
  uses `kNone`.
- `DefaultRank2KGrouped`'s complex path forwards the user's `TransformA`/`TransformB` to
  `kernel::Rank2KGrouped` (`K/default_rank_2k_grouped.h:335-346`), not the mapped ones,
  because `DefaultRank2KComplex` may rewrite them for Hermitian
  (`K/default_rank_2k_complex.h:293-300`).
- `DefaultRank2KUniversal`'s complex specialization takes a `BlasMode kBlasMode` template
  parameter (`K/default_rank_2k_universal.h:277`); the real specialization fixes
  `BlasMode::kSymmetric` in its pattern (`:185`).
- The Sm80 int-interleaved `DefaultGemm` pattern fixes `GatherA/B/ScatterD=false` but
  leaves `PermuteDLayout` and `Enable` at their defaults
  (`K/default_gemm.h:368-374`); the Sm75 int-interleaved (`:434-441`), DP4A (`:849-853`)
  and WMMA (`:936-952`) patterns do the same, so `PermuteDLayout`/`Enable` cannot be
  selected there.
- `SharedMemoryClear` forwarding is uneven: the Sm80 int-interleaved core forwards it
  (`K/default_gemm.h:386-387`), while the Sm75 int-interleaved (`:450-453`) and DP4A
  (`:860-875`) cores drop it, so those Turing/DP4A paths always use the default
  `kNone`.
- `GroupScheduleMode_` defaults to `kDeviceOnly` in `DefaultGemmGrouped`
  (`K/default_gemm_grouped.h:107`); the device `BaseGrouped` path only precomputes when
  the visitor's `kRequiresPrecomputation` is true. Choosing `kDeviceOnly` therefore
  produces zero workspace and no precompute, regardless of the group size.
- `MacaDefaultGemmGrouped` and `DefaultGroupGemm` differ here: the former passes a
  literal `SplitKSerial=true` into `DefaultGroupGemm`
  (`K/maca_default_gemm_grouped.h:196`), while `DefaultGroupGemm` forwards its own
  `SplitKSerial` parameter to `kernel::MacaGemm`
  (`K/maca_default_group_gemm.h:188`). Both are discarded when only `Mma`/`Epilogue` are
  extracted.
- `MacaDefaultGemmMoe`'s primary parameter is spelled `mStage` (`K/maca_default_gemm_moe.h:
  74`) while the specialization uses `mStages` (`:131`, `:159`). It is purely positional;
  code that documents parameter names from the primary is misleading.

### Compile-time constraints that bite at a distance

- A user-supplied `Stages` other than 2 silently loses Sm75/Sm70/SIMT matches (see
  Invariants), producing an incomplete-type error far from the instantiation site.
- `DefaultGemmSplitKParallel` instantiates `DefaultGemm` with
  `ElementC = ElementAccumulator` (`K/default_gemm_splitk_parallel.h:105-107`). For
  accumulator `float` this selects the row-major TensorOp/SIMT configuration for
  `(ElementA,ElementB,float,float)`; for an integer accumulation path it selects the
  dtype-specific integer configuration. A configuration that exists for the user's
  `ElementC` may not exist for the accumulator type, and vice versa.
- `DefaultGroupGemm` has its LayoutC static assert commented out
  (`K/maca_default_group_gemm.h:168-170`), so a non-row-major C reaches
  `MacaDefaultEpilogueTensorOp` and fails there (or produces an incorrect epilogue layout)
  instead of asserting at the factory.
- `device::Gemm` defaults `OperatorClass_ = OpClassSimt` and `ArchTag_ = Sm70`
  (`D/gemm.h:185`, `:187`). The resulting configuration is the **SIMT generic** entry
  (128x128x8, 1x1x1) even on a tensor-core-capable target; tensor-op behavior requires an
  explicit `OpClassTensorOp` and an explicit tile/instruction configuration.
- The SIMT generic `DefaultGemm` specialization internally instantiates its Mma with
  `arch::Sm50` (`K/default_gemm.h:661`) even when the requested `ArchTag` is, e.g., Sm70.
  `ArchTag` in that branch affects specialization matching only, not the Mma tag.

### MACA-specific traps

- `DefaultMacaGemm`'s extra required parameter `IsGroupWiseQuant` sits between `Stages` and
  `SplitKSerial` (`K/maca_default_gemm.h:90`). Porting a `DefaultGemm` configuration by
  appending the flag at the end instead of inserting it there produces a different
  specialization or an arity error.
- `DefaultMoeGemm` adds **two** parameters, `mStages` and `IsTopkLog2`, between `Stages`
  and `SplitKSerial` (`K/maca_default_moe_gemm.h:91-92`). `MacaDefaultGemmMoe` mirrors
  them (`K/maca_default_gemm_moe.h:74-75`).
- Only `MacaDefaultGemmUniversal` forwards `IsGroupWiseQuant` to `DefaultMacaGemm`
  (`K/maca_default_gemm_universal.h:197`). `MacaDefaultGemmGrouped` has no
  `IsGroupWiseQuant` parameter at all; it passes a literal `true` in the
  `DefaultGroupGemm` SplitKSerial slot instead
  (`K/maca_default_gemm_grouped.h:179-202`, literal at `:196`). `MacaGemmGrouped`'s device
  template declares `IsGroupWiseQuant` (`D/maca_gemm_grouped.h:73`) but does not forward
  it to `kernel::MacaDefaultGemmGrouped` (`:92-111`), so the grouped flag is dead at the
  device layer.
- `DefaultGroupGemm`'s Mma type name `DefaulMacaGroupMma` (missing `t`,
  `K/maca_default_group_gemm.h:173`) and `DefaulMacaContiguousGroupedMma` /
  `DefaulMacaMaskedGroupedMma` in the corresponding files are the actual spellings; do not
  "correct" them in code that mirrors the SDK.
- `MacaDefaultGemmUniversal` is the only universal MACA factory and it selects
  `kernel::MacaGemmUniversal`, whose operator ignores `mode`, `ptr_D` and split-K
  (`K/maca_gemm_universal.h:439-492`). The factory's `SplitKSerial=true` therefore
  enables a code path the kernel never executes.

## MACA vs public/CUTLASS boundary

- Shared files (`default_gemm_configuration.h`, `default_gemm.h`,
  `default_gemm_universal.h`, `default_gemm_grouped.h`, `default_gemm_splitk_parallel.h`)
  are byte-identical between public 2.20.2 and SDK 3.8.2.6; the public selection matrix and
  the `DefaultGemmConfiguration` table above apply unchanged to the SDK.
- The SDK adds an entirely separate factory family (`maca_default_*.h`). It does not
  extend `DefaultGemm`; it duplicates the pattern with `DefaultMacaMma` /
  `DefaulMacaGroupMma` / `DefaultMacaMoeMma` / `DefaulMacaMaskedGroupedMma` /
  `DefaulMacaContiguousGroupedMma` and with MACA epilogues
  (`MacaDefaultEpilogueTensorOp`, `MacaMoeDefaultEpilogueTensorOp`,
  `MacaMaskedGroupedDefaultEpilogueTensorOp`,
  `MacaContiguousGroupedDefaultEpilogueTensorOp`).
- MACA factories are Sm80-only. CUTLASS's Sm70/Sm75/SIMT/WMMA selection paths exist in the
  shared `DefaultGemm` but have no MACA counterpart. Whether the shared `DefaultMma` path
  is functional on MACA is out of scope here; the prior audit recorded empty
  `MacaMmaTensorOp::operator()` and a no-op primary `MacaMmaMultistage`
  (`api-mctlass-threadblock-mma`).
- `DefaultMacaGemm` and the grouped/MOE/masked/contiguous MACA factories all alias
  `GemmKernel = kernel::MacaGemm<...>`, a Params-only type with no `operator()`
  (`K/maca_gemm.h:22-106`). The launchable MACA kernels are `MacaGemmUniversal`
  (`K/maca_gemm_universal.h`), `MacaGemmGrouped` (`K/maca_gemm_grouped.h`),
  `MacaGemmMoe` (`K/maca_gemm_moe.h`), `MacaMaskedGroupedGemm`
  (`K/maca_gemm_masked_grouped.h`) and `MacaContiguousGemmGrouped`.
- MACA defaults carry hard-coded `int32_t` accumulation through
  `MacaGemmUniversalBase` (`D/maca_gemm_universal_base.h:57`, `:458`), unlike the shared
  `DefaultGemmConfiguration` which parameterizes `ElementAccumulator`.
- `GemmUniversalMode` in the SDK has two extra enumerators, `kGroupedContiguous` and
  `kGemmQuantB` (SDK `/opt/maca/include/mctlass/gemm/gemm.h:404-412`, the additions at
  `:409-410`), consumed by MACA grouped/quant paths but not by the shared `DefaultGemm`.
  Public 2.20.2 has only the five values `{kGemm, kGemmSplitKParallel, kBatched, kArray,
  kInvalid}` at public `include/mctlass/gemm/gemm.h:404-410`; the two extra names are
  SDK-only symbols.

## Vendored McFlashInfer copy (@ 4d23f89)

**Tree label.** Every locator in this section is the vendored tree
`McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm/` at McFlashInfer commit
`4d23f89fab846c48f40dc096a90fcb2b3ea3e006`; `D/` and `K/` keep the abbreviations above.
They are not public 2.20.2 or SDK 3.8.2.6 line numbers.

**A third lineage.** On this `gemm/device` + `gemm/kernel` slice (92 files, re-checked at
the pin), 72 files also exist in public and SDK and 20 are vendor-only. The vendor differs
byte-wise from public on 51 of the 72 shared files; the 20 additions include the
ell/StreamK/broadcast/k-reduction kernels, `params_universal_base.h`, and the sm70/sm90 3.x
headers. Public 2.20.2 and SDK 3.8.2.6 remain semantically identical for this slice: all 72
shared files are byte-identical except `K/gemm_grouped.h`, where `diff -w` is empty
(whitespace only). The `both` tables above therefore describe only public/SDK.

**Coincident locators.** `K/default_gemm_grouped.h` is one of the 21 files that are
byte-identical across all three trees, so its vendor line numbers happen to equal the
public/SDK ones. They are still cited against the vendor path here. The configuration
header and the consumer are not identical to public/SDK.

### DefaultGemmGrouped (vendor)

| Fact | Vendor locators | Detail |
|---|---|---|
| Schedule default | `K/default_gemm_grouped.h:107` | `GroupScheduleMode_` defaults to `GroupScheduleMode::kDeviceOnly`. |
| Internal transpose | `K/default_gemm_grouped.h:198` | `kInternalTranspose = platform::is_same<LayoutC, layout::ColumnMajor>::value`; `MapArguments` (`:200-211`) exchanges A/B when true. |
| SplitKSerial is a dead slot | `K/default_gemm_grouped.h:214-239`; literal at `:232` | `kernel::DefaultGemm<...>` is instantiated with an unnamed `true` in the SplitKSerial position; no name is bound to it. The argument list starts at `:214`; the literal is at `:232`. |
| Consumed subset | `K/default_gemm_grouped.h:242-248` | `GemmKernel = kernel::GemmGrouped<DefaultGemmKernel::Mma, DefaultGemmKernel::Epilogue, ThreadblockSwizzle, GroupScheduleMode_, kInternalTranspose>`; only `Mma` and `Epilogue` cross from `DefaultGemm`, so the split-K flag never reaches the grouped kernel. |

Live consumer (source-instantiated, no runtime claim):
`McFlashInfer/include/flashinfer/gemm/group_gemm.cuh:62-101` instantiates
`DefaultGemmGrouped` with the argument list `DType, RowMajor, kNone, 8, DType,
WEIGHT_LAYOUT, kNone, 8, DType, RowMajor, float, OpClassTensorOp, Sm80,
GemmShape<128,128,32>, GemmShape<64,64,32>, GemmShape<16,8,16>,
LinearCombination<DType,8,float,float>, GemmBatchedIdentityThreadblockSwizzle,
NUM_STAGES` (`:62-82`). All `:` references in this paragraph are to that consumer file.
`WEIGHT_LAYOUT` is ColumnMajor or RowMajor from the dispatch macros
(`:30-37`), and `NUM_STAGES` is 4 when `smem_limit_per_sm >= 147968`, else 2 (`:39-46`).
The `Arguments` set `threadblock_count = 4` (`:87-92`); the wrapper is initialized with a
null host workspace (`initialize(args, nullptr, stream)`, `:95`) and run at `:101`. Because
`LayoutC` is RowMajor, `kInternalTranspose` is false for this instantiation. The template's
`GroupScheduleMode_` default is also consistent with the null workspace slot, but no
runtime consequence is claimed here.

### DefaultGemmConfiguration (vendor)

All locators are `D/default_gemm_configuration.h` in the vendor tree.

| Entry | Vendor locators | Vendor values |
|---|---|---|
| TensorOp, Sm75 generic | `:188-221`; `kAlignmentB` `:202` | 128x256x32 / 64x64x32 / 16x8x8, 2 stages; `kAlignmentB = 128 / sizeof_bits<ElementA>::value` |
| TensorOp, Sm80 generic | `:459-482`; `kAlignmentB` `:465` | 128x256x64 / 64x64x64 / 16x8x16, 3 stages; `kAlignmentB = 128 / sizeof_bits<ElementA>::value` |
| TensorOp, Sm80 double/double | `:485-503`; shapes `:493-495` | 128x128x16 / 32x64x16 / 8x8x4, align 1/1, 3 stages |
| TensorOp, Sm90 double/double | `:768-784` | 128x256x64 / 64x64x64 / 16x8x4, align 1/1, 3 stages |
| TensorOp, Sm90 complex<double> | `:786-809` | 64x64x16 / 32x32x16 / 16x8x4, align 1/1, 3 stages |

The two generic `kAlignmentB` entries derive from `ElementA` rather than `ElementB`, the
same behavior the public/SDK table records; the dtype-specific entries use their own
operand types. The Sm80 double shapes differ from the public/SDK table above, and the Sm90
double/complex pair (`:768-809`) has no public/SDK counterpart in this slice.

## Evidence locators

- `/opt/maca/include/mctlass/gemm/device/default_gemm_configuration.h` (772 lines; full
  read; identical to public)
- `/opt/maca/include/mctlass/gemm/kernel/default_gemm.h` (989 lines; full read; identical
  to public)
- `/opt/maca/include/mctlass/gemm/kernel/default_gemm_universal.h` (353 lines; identical)
- `/opt/maca/include/mctlass/gemm/kernel/default_gemm_grouped.h` (384 lines; identical)
- `/opt/maca/include/mctlass/gemm/kernel/default_gemm_splitk_parallel.h` (136 lines;
  identical)
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm.h` (206 lines)
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm_universal.h` (221 lines)
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm_grouped.h` (218 lines)
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_group_gemm.h` (195 lines)
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_moe_gemm.h` (222 lines)
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm_moe.h` (205 lines)
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_masked_grouped_gemm.h` (188 lines)
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm_masked_grouped.h` (218 lines)
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_contiguous_grouped_gemm.h` (196
  lines)
- `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm_contiguous_grouped.h` (212
  lines)
- Public snapshot:
  `https://github.com/MetaX-MACA/mcTlass/blob/3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d/include/mctlass/gemm/kernel/default_gemm.h`

## Verbatim anchor

`/opt/maca/include/mctlass/gemm/device/default_gemm_configuration.h:81-86`:

```cpp
  static int const kAlignmentA = 1;
  static int const kAlignmentB = 1;
  using ThreadblockShape = GemmShape<128, 128, 8>;
  using WarpShape = GemmShape<32, 64, 8>;
  using InstructionShape = GemmShape<1, 1, 1>;
  static int const kStages = 2;
```

`/opt/maca/include/mctlass/gemm/kernel/default_gemm.h:194-196`:

```cpp
  static_assert(platform::is_same<LayoutC, layout::RowMajor>::value
             || platform::is_same<LayoutC, layout::AffineRankN<2>>::value,
             "Epilogue in the kernel level must be row major");
```

`/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm.h:164-168`:

```cpp
struct DefaultMacaGemm<ElementA, LayoutA, kAlignmentA, ElementB, LayoutB, kAlignmentB, ElementC,
                   LayoutC, ElementAccumulator, arch::OpClassTensorOp,
                   arch::Sm80, ThreadblockShape, WarpShape, InstructionShape,
                   EpilogueOutputOp, ThreadblockSwizzle, Stages, IsGroupWiseQuant, SplitKSerial,
                   Operator, SharedMemoryClear, GatherA, GatherB, ScatterD, PermuteDLayout> {
```

## Related

`api-mctlass-device-gemm` (the `device::Gemm` family that consumes these factories),
`api-mctlass-threadblock-mma`, `api-mctlass-warp-mma`, `api-mctlass-epilogue`.
