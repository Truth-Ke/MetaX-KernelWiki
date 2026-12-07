---
id: api-mctlass-gemm-kernel-catalog
title: mcTlass GEMM kernel-class catalog
type: api
api_kind: base-template
api_name: "mctlass::gemm::kernel (Gemm, GemmUniversal, GemmGrouped, RankK/2K, Symm, Trmm, Gemv, SparseGemm, and SDK-only Maca* kernels)"
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; public branch 2.20.2 is the same Base lineage; other SDK versions unverified"
version_sensitive: vs-mctlass-2.20.2-xcore1
chips: [c500, c550]
dtypes: [fp32, fp16, bf16, int8, int32, mixed]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, gemm, grouped-gemm, masked-grouped-gemm, contiguous-grouped-gemm, moe, api-contract, template-programming, kernel-selection, device-gemm, split-k, epilogue, reduction, layout]
confidence: source-reported
evidence_basis: "Every assigned header was read in full (public 53 kernel headers/20,590 lines; SDK 69/25,586; thread 4/1,911; public and SDK thread byte-identical). Statements are header-derived; no kernel was launched for this page. Three vendored copies were read over the same 92 gemm/device+kernel paths and are labeled separately in §9: flashattn at pin 8f27984 (42,804 lines; deep3 reader A2), FlashMLA at pin b246af19 (42,785 lines; deep3 reader F2), and McFlashInfer at pin 4d23f89 (42,804 lines; deep3 reader I1b). Locators are labelled by tree; where the 87/92 byte-identical vendor files make lines coincide, this is stated explicitly."
reproducibility: snippet
constraints:
  - "This is a type-level catalog: kernel classes have no runtime dispatch. The Mma/Epilogue/ArchTag template arguments choose the algorithm and dtype at compile time."
  - "A path marked P is byte-identical in the public tree and the installed SDK (whitespace-only differences are called out); a path marked S exists only in /opt/maca/include. Always build against the SDK headers."
  - "A device-layer name in a device/*.h file does not prove the selected Mma specialization is implemented; generic Base GEMM has a recorded negative lab (exp-c500-mctlass-base-gemm-mismatch)."
  - "MacaGemm has no operator(); several SDK default factories return MacaGemm as their GemmKernel. Treat it as a type carrier, not a launchable kernel."
  - "Serial split-K synchronization is per-kernel: the classic Gemm/SparseGemm, GemmPlanarComplex/GemmWithFusedEpilogue and the BLAS3 universal kernels implement their own semaphore protocols; within GemmUniversal the primary is synchronized while the Maca-layout specialization has its semaphore fetch/wait/release commented out."
  - "Warp width is a per-file property: array/batched/split-K kernels and several fused or planar-array kernels still index warps as 32 lanes, while Gemm, GemmUniversal, GemmGrouped, RankK/2K, Symm, Trmm, GemmPlanarComplex and the MACA kernels use 64-lane waves; do not assume a uniform warp width across this directory. All three vendored copies split differently from public/SDK (for example GemmPlanarComplex is 32-lane in them); see §9."
related: [api-mctlass-device-gemm, api-mctlass-device-gemm, api-mctlass-threadblock-mma, api-mctlass-warp-mma, api-mctlass-arch-mma, api-mctlass-epilogue, api-mctlass-layout, api-mctlass-threadblock-mma, lang-mctlass, kernel-grouped-gemm, kernel-moe, api-mctlass-ex-masked-grouped-gemm, api-mctlass-ex-contiguous-grouped-gemm, api-mctlass-ex-fused-moe]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, repo-flashattn-readme, repo-flashmla-readme, repo-mcflashinfer-readme, doc-mcoplib-code-structure, doc-mcoplib-gemm-tn-configure, exp-c500-mctlass-base-gemm-mismatch]
---

# mcTlass GEMM kernel-class catalog

This page is the line-level map of `include/mctlass/gemm/kernel/` and
`include/mctlass/gemm/thread/`. It covers every kernel class, visitor, and
`default_*` type factory in the public snapshot at `3d125cdd` (branch 2.20.2)
and in the installed SDK (MCTLASS 2.10.0 / MACA 3.8.2.6), and it distinguishes
what is actually reachable from a device or MCTLASSEx consumer from what is dead
in this snapshot.

Scope corrections and coverage:

- The assigned public directory has **53** headers, not 49. The SDK directory
  has **69** = the same 53 plus the 16 `maca_*.h` headers.
- All 53 public kernel files and all 69 SDK kernel files were read in full
  (20,590 and 25,586 lines). The four `gemm/thread/` headers were read in full
  (1,911 lines); public and SDK copies are byte-identical.
- Public vs SDK: 52 of 53 kernel headers are byte-identical. `gemm_grouped.h`
  differs only in whitespace (14856 vs 14825 bytes, same 488 lines, no token
  changes), so it is marked **P\*** below.
- `thread/mma*.h` are byte-identical between trees.

Legend used in the tables:

- **Tree**: `P` = identical public+SDK; `P*` = code-identical, whitespace-only
  diff; `S` = SDK-only (absent from public `3d125cdd`).
- **Status**: `DEV` = named by a `gemm/device/*.h` wrapper (compiled only if a
  user instantiates that device API); `FW` = named by `frontend_op/` (the
  MCTLASSEx production path); `EXT` = referenced only by an external consumer
  snapshot (mcoplib); `NONE` = no reference found in the SDK, public tree, or
  local consumer snapshots; `CARRIER` = type container with no `operator()`.

Paths are repo-relative to `include/mctlass/`. For a P header the same line
number holds in both trees. SDK-only line numbers are from
`/opt/maca/include/mctlass/`. In each catalog row, the `Modes / layouts` (or
`Data flow / modes`) cell is the one-sentence role; the next cell gives the
`Params`/workspace layout; the status cell answers the consumer/dead question.

## 1. Runtime kernel classes

| Kernel (tree, path:line) | Template parameters | Modes / layouts | Params and workspace | MACA relevance | Status |
|---|---|---|---|---|---|
| `Gemm` (P, `gemm/kernel/gemm.h:59`) | `Mma, Epilogue, ThreadblockSwizzle, bool SplitKSerial` | Single GEMM. Split-K serial when `SplitKSerial`; grid K partitions reduced through a semaphore. Layouts come from `Mma::IteratorA/B` and `Epilogue::OutputTileIterator`; alignment special-cases `ColumnMajorInterleaved<32/64>` (`:161-181`). | `Params :73-137`: problem/grid, iterator params+refs, C/D params+refs, `OutputOp::Params`, `int* semaphore`, `gemm_k_size`, gather/scatter indices. Workspace is the semaphore array only. | Ported to 64-lane waves: `kThreadCount = 64 * WarpCount::kCount` (`:70`), `warp_idx = threadIdx.x / 64` (`:262`). `can_implement` is a pure `TensorRef_aligned` check (`:152-200`). `Params` derives `gemm_k_size` from `ceil(K/kK)/grid.k()` (`:130-133`); `problem_size_k` is capped at `(tile.k()+1)*gemm_k_size` (`:231-233`), so over-partitioned K can make the `:236` iteration count negative; the Mma is skipped unless `!SplitKSerial` or `gemm_k_iterations > 0` (`:276-279`). | DEV: `device/gemm.h:264` (`DefaultGemm`) -> `kernel::Gemm`. Negative lab for the generic Sm80 route (`exp-c500-mctlass-base-gemm-mismatch`). |
| `GemmUniversal` primary (P, `gemm/kernel/gemm_universal.h:66`) | `Mma, Epilogue, ThreadblockSwizzle, Enable` | All four `GemmUniversalMode`s: `kGemm` (with serial split-K when `grid_tiled_shape.k()>1`), `kGemmSplitKParallel`, `kBatched`, `kArray`; gather/scatter. Pointer selection at `:501-518`, C/D selection at `:610-630`. | `Arguments :108-245` (includes lda/ldb/ldc/ldd and Stride forms); `Params :252-369` converts ldd-style strides with `make_Coord_with_padding`; semaphore points at workspace. `get_extra_workspace_size()` returns 0 (`:469-473`). | Same 64-lane indexing as `Gemm`. Split-K serial path is complete here: `semaphore.fetch/wait/release` at `:615`, `:665`, `:691`. | DEV: `DefaultGemmUniversal` (real path `default_gemm_universal.h:174`) -> `device/gemm_universal.h`; `device/gemm_universal_adapter.h` is a generic adapter over any such kernel. |
| `GemmUniversal` Maca-layout specialization (P, `gemm_universal.h:703`) | Same four parameters; selected by `enable_if` when `Mma::SmemIteratorA/B` use Maca smem layouts (`:705-742`, e.g. `MacaRowMajorTensorOpMultiplicandConflictFreeCrosswise`). | Same modes. Extra Mma constructor arguments `(problem_size_k, ptr_A, ptr_B)` at `:1241`. | Same `Arguments`/`Params` as the primary. | **Semaphore synchronization is disabled**: `semaphore.fetch()` `:1291`, `wait()` `:1341`, and `release()` `:1354-1368` are commented out, although `set_k_partition` still runs at `:1293`. The SDK Sm80 `DefaultMmaCore` includes cores that use `Maca*` smem layouts, and those whose layouts match the exact half/int8-sized types in the `enable_if` list (ConflictFreeCrosswise, MultipleLdg64/MultipleLdg, Congruous4x4Perm) select this specialization; cores using other Maca layouts, including the four fp64 cores the SDK adds to `default_mma_core_sm80.h` (layouts sized by `sizeof_bits<ElementA>` = 64), fall back to the primary. When the specialization is selected, serial split-K through `device::GemmUniversal` is unsynchronized. | DEV (same wrappers). Use `device::MacaGemmUniversal` for the production path. |
| `GemmSplitKParallel` (P, `gemm/kernel/gemm_splitk_parallel.h:55`) | `Mma, Epilogue, ThreadblockSwizzle` | Parallel split-K: `grid_tiled_shape.k()` slices, each CTA writes its slice at `splitk_slice_stride` (`:235`). Always `kGemmSplitKParallel` semantics; no serial reduction. | `Params :69-117`: problem/grid, iterator params+refs, D params+ref, `splitk_slice_stride`, `gemm_k_size`. No workspace. | Still 32-lane: `kThreadCount = 32 * WarpCount::kCount` (`:64`), `warp_idx = threadIdx.x / 32` (`:190`). Inconsistent with the 64-lane `Gemm`/`GemmUniversal` ports. | DEV: `DefaultGemmSplitKParallel` -> `device/gemm_splitk_parallel.h:154`. No in-tree instantiation. |
| `GemmArray` (P, `gemm/kernel/gemm_array.h:55`) | `Mma, Epilogue, ThreadblockSwizzle` | `kArray` only: arrays of A/B/C/D pointers, batch loop over `gridDim.z` (`:157-159`). | `Params :67-123`: pointer arrays, layout-derived iterator params, `OutputOp::Params`, `batch_count`, `gemm_k_iterations`. `int64_t stride_D` (`:79`) is initialized in neither ctor (`:89-122`) and never read. No workspace. | 32-lane (`:64`, `:196-198`). The batch loop is `batch_idx += gridDim.z` (`:157-159`), so `grid.z` may be smaller than `batch_count` and each CTA covers several batches. No `can_implement` in the kernel. | DEV: `device/gemm_array.h:271`. No in-tree instantiation. |
| `GemmBatched` (P, `gemm/kernel/gemm_batched.h:55`) | `Mma, Epilogue, ThreadblockSwizzle` | `kBatched`: single tensor refs plus batch strides, batch loop over `gridDim.z` (`:163-165`); `grid.z` may be smaller than `batch_count` and each CTA covers several batches. | `Params :67-129`: refs, four `int64_t` batch strides, `OutputOp::Params`, `batch_count`, `gemm_k_iterations` computed in the ctor (`:126`). The default ctor initializes only `swizzle_log_tile` (`:91-92`); all other members are indeterminate. No workspace. | 32-lane (`:64`, `:207-209`). No `can_implement` in the kernel; the device wrapper does the checks. | DEV: `device/gemm_batched.h:271`. No in-tree instantiation. |
| `GemmWithFusedEpilogue` (P, `gemm/kernel/gemm_with_fused_epilogue.h:59`) | `Mma, Epilogue, ThreadblockSwizzle` | `kGemm`, `kGemmSplitKParallel`, `kBatched`, `kArray`; split-K; side **Vector** and **Tensor** outputs (`ElementVector`, `ElementTensor`) plus the C/D tile iterators. Single-tile fast path when `mode==kGemm && grid.k()==1` (`:582-634`). | `Arguments :104-205` (ptr_Vector/ptr_Tensor, ldr/ldt, batch strides); `Params :212-352`; `get_extra_workspace_size()` 0. | 64-lane (`:91`, `:520-522`). `SPLIT_K_ENABLED` is `#define`d inside the class (`:440`) and never `#undef`ed, so it leaks to the rest of the translation unit (it is TU-global, not file-local). Latent trace bug: `MCTLASS_TRACE_HOST` prints `this->ptr_Reduction` at `:188`, `:316`, `:348` but the member is `ptr_Vector`; harmless only because the macro expands to nothing unless `MCTLASS_DEBUG_TRACE_LEVEL` is raised on a non-`__MACA_ARCH__` host build. | NONE as a kernel: only `DefaultGemmWithBroadcast` and `DefaultGemmWithReduction` compose it, and neither factory is referenced. Dead chain in this snapshot. |
| `GemmWithKReduction` (P, `gemm/kernel/gemm_with_k_reduction.h:61`) | `Mma, Epilogue, EpilogueGemmKReduction, ThreadblockSwizzle` | `kGemm`/`kGemmSplitKParallel`/`kBatched`/`kArray`; accumulates an extra `Mma::FragmentReduction` and emits a K-reduction vector when `kReduceKForA` (`:641-668`). | `Arguments :107-190` (ptr_gemm_k_reduction, ld_gemm_k_reduction); `Params :197-316`. For `kGemmSplitKParallel`, `ptr_D = workspace` and `ptr_gemm_k_reduction = workspace + sizeof(ElementC)*batch_stride_D*grid.k()` (`:284-291`); `get_extra_workspace_size()` instead sizes with `batch_stride_gemm_k_reduction` (`:416-430`), so the two must agree. | 32-lane (`:95`, `:511-513`). Requires `Mma::FragmentReduction` and `Mma::kReduceKForA`. | NONE: `DefaultGemmWithKReduction` has no device/frontend consumer. Dead. |
| `GemmPipelined` (P, `gemm/kernel/gemm_pipelined.h:56`) | `Mma, Epilogue, ThreadblockSwizzle` (free `__global__` function, not a class) | Single-stage pipelined GEMM; no batching, no split-K; no `can_implement`. | Kernel parameters by value: problem_size, grid_tiled_shape, iterator params/refs, `Epilogue::Params`. | 32-lane indexing (`:114-115`). | Live outside the GEMM device layer: conv kernels include it (`conv/kernel/default_conv2d_*`). No GEMM device reference. |
| `GemmGrouped` (P*, `gemm/kernel/gemm_grouped.h:65`) | `Mma, Epilogue, ThreadblockSwizzle, GroupScheduleMode, bool Transposed` | Persistent grouped GEMM. `kDeviceOnly`/`kHostPrecompute`; optional transposed-and-swapped A/B (`MapArguments`, `:76-99`). Problem visitor drives the tile loop (`:344-478`). | `Arguments :130-210` (arrays of pointers/strides, problem table, optional host problem sizes); its default ctor initializes the pointers/counts/ld arrays but leaves `problem_sizes` uninitialized (`:161-173`). `Params :217-288` embeds `ProblemVisitor::Params`; `get_extra_workspace_size()` 0 (`:319-324`); the visitor's own workspace is sized elsewhere. `operator()` exchanges per-problem A/B pointers and lda/ldb at runtime for `Transposed` (`:364-368`) and calls `__syncthreads()` before the mainloop (`:420`). | 64-lane (`:116`, `:405-407`). `can_implement` is a stub that always returns `kSuccess` (`:311-317`). | DEV surface: `device/gemm_grouped.h` is a generic `GemmGrouped<GemmKernel_> : BaseGrouped<GemmKernel_>`, and `BaseGrouped` requires the kernel to expose `ProblemVisitor` (`device/base_grouped.h:109-197`) - the interface of this class, not of `GemmUniversal`. `DefaultGemmGrouped` is the intended factory. No SDK header instantiates either, so it is exposed but unused in-tree. |
| `GemmGroupedSoftmaxMainloopFusion` (P, `gemm/kernel/gemm_grouped_softmax_mainloop_fusion.h:65`) | `Mma, Epilogue, ThreadblockSwizzle, GroupScheduleMode, bool Transposed` | Persistent grouped GEMM with a fused softmax norm/sum vector: requires `Mma::IteratorNormSum` and a 6-argument `mma(...)` overload (`:451-457`). | `Arguments :132-220` adds `ptr_norm`/`ptr_sum` arrays; `Params :227-307`; 0 extra workspace. | 32-lane (`:118`, `:433-435`). `can_implement` always `kSuccess` (`:330-336`). | NONE: only `DefaultGemmGroupedSoftmaxMainloopFusion`, itself unconsumed. Dead. |
| `GemmLayernormMainloopFusion` (P, `gemm/kernel/gemm_layernorm_mainloop_fusion.h:62`) | `Mma, Epilogue, ThreadblockSwizzle` | `kGemm`/`kGemmSplitKParallel`/`kBatched`/`kArray` with fused layernorm: var/mean and gamma/beta iterators (`Mma::IteratorVarMean`, `Mma::IteratorGammaBeta`, `:643-660`). | `Arguments :107-304` (var/mean/gamma/beta pointers, strides, batch strides); `Params :311-458`; 0 extra workspace. | 32-lane (`:97`, `:664-666`). Default `Params()` omits `batch_stride_gamma`/`batch_stride_beta` from its initializer list (`:374-379`). `can_implement` checks only A/B/C problem-size alignment (`:476-552`), not the four layernorm vectors, pointer alignment or gather/scatter. Mode dispatch advances only A/B (`:590-607`) and C/D (`:722-744`); no branch ever advances `ptr_var`/`ptr_mean`/`ptr_gamma`/`ptr_beta`, so their batch strides are dead and `kBatched`/`kArray` reuse batch-0 vectors. `kSplitKAlignment` (`:100`) is unused. | DEV: `device/gemm_layernorm_mainloop_fusion.h:124/166` -> `DefaultGemmLayernormMainloopFusion`. No frontend_op reference. |
| `GemmPlanarComplex` (P, `gemm/kernel/gemm_planar_complex.h:58`) | `Mma, Epilogue, ThreadblockSwizzle` | Split real/imag planar operands; `kGemm`, `kGemmSplitKParallel`, `kBatched`, `kArray`; serial split-K. | `Arguments :108-244` (8 pointers, 8 strides, 8 batch strides); `Params :251-390`; 0 extra workspace. `transposed_problem()` swaps only m/n, A/B real/imag pointers, lds and batch strides; C/D are untouched (`:231-243`). | 64-lane (`:80`, `:549-551`). `Params::update` is not marked `MCTLASS_HOST_DEVICE` (`:361`). Serial split-K waits on the semaphore and then executes `__threadfence()` (`:692-694`). | NONE: only `DefaultGemmPlanarComplexUniversal`, unconsumed. Dead. |
| `GemmPlanarComplexArray` (P, `gemm/kernel/gemm_planar_complex_array.h:58`) | `Mma, Epilogue, ThreadblockSwizzle` | `kArray` only; per-batch problem sizes may additionally be read from `ptr_M`/`ptr_N`/`ptr_K` in global memory (`:438-448`). Both ctors force `mode = kArray` (`:151-166`, `:193`), and `operator()` never reads `mode`. | `Arguments :108-233`; `Params :240-346` explicitly ignore `gemm_k_size` and `workspace` (`:294-295`); `batch_stride_D` is marked unused (`:145`); `kSplitKAlignment` (`:83-85`) is unused. | 32-lane (`:80`, `:477-478`). | NONE (same dead planar chain). |
| `RankKUniversal` (P, `gemm/kernel/rank_k_universal.h:60`) | `Mma, Epilogue, ThreadblockSwizzle, FillMode FillModeC` | Rank-K update `A * A^T`; `kGemm`/`kBatched`/`kArray`; serial split-K; fill-mode tile skipping and diagonal masking (`:325-343`, `:493-513`). | `Arguments :104-164` (single A; B refs are reused from A in `Params :234-235`); `Params :171-268`; semaphore workspace. | 64-lane (`:94`, `:410-412`). The value ctor self-initializes `ldb(ldb)` (`:160`) - `ldb` is a member, not a parameter, so the value is indeterminate; it is also unused, because `Params` maps the B iterator to `args.lda` (`:235`) and mirrors `ptr_B`/`batch_stride_B` from A (`:243`, `:247`). Unlike Rank2K/Symm, this kernel does adjust A/B for `kBatched`/`kArray` (`:354-371`). `kSplitKAlignment` (`:97`) is unused. | DEV: `device/rank_k.h` -> `DefaultRankKUniversal`. |
| `Rank2KUniversal` (P, `gemm/kernel/rank_2k_universal.h:62`) | `Mma1, Mma2, Epilogue, ThreadblockSwizzle, FillMode, BlasMode` | `A*B^T + B*A^T` (SYRK) or the Hermitian two-pass form with `conj(alpha)` on the second pass (`:634`, `:740-752`); `kGemm`/`kGemmSplitKParallel`/`kBatched`/`kArray`; serial split-K. | `Arguments :117-193`; `Params :200-307`; semaphore workspace. | 64-lane (`:109`, `:457-459`). The value ctor omits `batch_stride_B` from its init list (`:177`), leaving it indeterminate; `operator()` adjusts A/B only for `kGemm`/`kGemmSplitKParallel` (`:394-403`) while C/D honor `kBatched`/`kArray` (`:535-541`, `:687-694`), so batched/array modes read batch-0 A/B while writing the selected batch's C/D. `batch_stride_A/B` are never read by the kernel. | DEV: `device/rank_2k.h` -> `DefaultRank2KUniversal`. |
| `Rank2KGrouped` (P, `gemm/kernel/rank_2k_grouped.h:70`) | `Mma1, Mma2, Epilogue, ThreadblockSwizzle, OriginalTransformA, OriginalTransformB, FillMode, BlasMode, GroupScheduleMode, bool Transposed` | Persistent grouped Rank2K with a triangular problem visitor; Hermitian first pass writes D, second pass reads D (`:653-655`). | `Arguments :195-280`; `Params :287-356`; visitor workspace, 0 extra. | 64-lane (`:181`, `:539-541`). The converting `Params` ctor (`:326-338`) initializes neither `mode` nor `batch_count`, yet `operator()` branches on `params.mode` (`:468-469`), so that read is indeterminate. Split-K offsets would be wrong (it uses `problem_size.k()` as the per-slice size at `:471-475`, and `Params` has no `gemm_k_size`), but the branch is unreachable with the shipped visitor: `threadblock_offset()` always returns `k == 0` (`rank_2k_grouped_problem_visitor.h:358`) and `grid_shape()` returns `z == 1` (`grouped_problem_visitor.h:140`). It becomes a real overrun only for a custom visitor that returns `k > 0`. `block_idx` is computed twice and never used (`:580`, `:648`); `batch_count` is stored but never read. | DEV surface: `device/rank_2k_grouped.h:50` is `Rank2KGrouped<Rank2Kkernel_> : BaseGrouped<Rank2Kkernel_>` (generic, caller-supplied kernel); `DefaultRank2KGrouped` is the intended factory. No in-tree instantiation. |
| `SymmUniversal` (P, `gemm/kernel/symm_universal.h:62`) | `Mma1, Mma2, Epilogue, ThreadblockSwizzle, SideMode, FillMode` | SYMM/HEMM as two TRMMs: full-diagonal pass plus zero-diagonal inverted-fill pass (`:445-526`); `kGemm`/`kBatched`/`kArray`; serial split-K; beta path through C. | `Arguments :117-201`; `Params :208-315`; semaphore workspace. | 64-lane (`:109`, `:421-423`). The value ctor also omits `batch_stride_B` (`:177`). A/B pointers are advanced only for `kGemm`/`kGemmSplitKParallel` (`:380-389`), while C/D honor `kBatched`/`kArray` (`:620-627`). The triangular k-iteration trims for the four (side,fill) cases are at `:469-526`. `mma1`/`mma2` share one union `SharedStorage` (`:318-322`) and run back-to-back without an explicit `__syncthreads()` between them (`:559-572`). | DEV: `device/symm.h` -> `DefaultSymmUniversal`. |
| `TrmmUniversal` (P, `gemm/kernel/trmm_universal.h:62`) | `Mma, Epilogue, ThreadblockSwizzle, SideMode, FillMode, DiagType` | TRMM (beta==0): no C pointer in `Arguments`; the C tile iterator aliases D (`:526-542`); `kGemm`/`kBatched`/`kArray`; serial split-K; triangular k-iteration trimming (`:415-449`). | `Arguments :107-184` (only A/B/D); `Params :191-282`; semaphore workspace. | 64-lane (`:97`, `:383-385`). `DiagType_` is stored as `kDiagType` (`:78`) but never read anywhere in this file. | DEV: `device/trmm.h` -> `DefaultTrmmUniversal`. |
| `Gemv` (P, `gemm/kernel/gemv.h:63`) | `ElementA, LayoutA, ElementB, ElementC, ElementAccumulator, EpilogueOutputOp` | Single-column-major-A GEMV (`static_assert` at `:70`; `LayoutA` is forced to `ColumnMajor` at `:67`). Batch loop; scalar dot product with `inc_B/C/D`; `is_source_needed()` beta path. | `using Params = Arguments` (`:191`): problem, batch_count, output op, A TensorRef, B/C/D pointers, increments, batch strides. Empty `SharedStorage` union (`:194-196`). | `kThreadCount = 32` (`:82`), one output row per thread (`:224`). `can_implement` always `kSuccess` (`:208-211`). `update()` does `ref_A = ref_A` (self-assignment) instead of `args.ref_A` (`:182`). | DEV surface only: `device/gemv.h` is a generic wrapper over a `GemvKernel`; no in-tree instantiation. |
| `GemvBatchedStrided` (P, `gemm/kernel/gemv_batched_strided.h:94/189/208/224`) | Free functions: `<GemvKernel, ElementAlphaBeta, bool BetaIsZero>` and a no-alpha/beta overload | Batched strided GEMV built on `GemvKernel::ThreadBlockGemv`; `BetaIsZero` skips the C load (`:157-169`); alpha/beta scaling at `:52-88`. | No Params struct; arguments passed by value. | Scalar per-thread epilogue; block size comes from the caller's `GemvKernel`. | Only the swizzle type `GemvBatchedStridedThreadblockDefaultSwizzle` is referenced by `threadblock/threadblock_swizzle.h:446`; the `__global__` templates have no in-tree instantiation. |
| `SparseGemm` (P, `gemm/kernel/sparse_gemm.h:57`) | `Mma, Epilogue, ThreadblockSwizzle, bool SplitKSerial` | Structured-sparse GEMM with metadata operand E (`Mma::IteratorE`, `kSparse`, `kMetaSizeInBits`, `kMaxID2`, `kElementsPerElementE`); `kSplitKSerial`; K offsets divided by `kSparse` (`:231-244`). | `Params :78-138` adds `params_E`/`ref_E`; semaphore workspace; `gemm_k_iterations`. The stored `Params::gemm_k_iterations` (`:94`, computed `:131-134`) is never read - `operator()` recomputes it at `:252`. `can_implement :154-211` checks A/B/C/D/E alignment, `k % kK == 0`, and `m % 32` (E=16-bit) or `m % 16`. | 32-lane (`:75`, `:280-281`). Its serial split-K is the strictest of the classic kernels: `__threadfence()` after the wait (`:367`) and before release (`:390`), unlike `kernel::Gemm` which has no fence. | DEV surface: `device/gemm_sparse.h:255` -> `DefaultSparseGemm`; also enumerated in `library/library.h`. No in-tree instantiation. |

Notes on the two `GemmUniversal` rows: the file defines `USESEMAPHORE` (`:50`) and
`kSplitKAlignment` (`:101`, `:778`) but never uses them. The generic `Arguments` ctors use
`lda..ldd == 0` as the sentinel that selects the `Stride` object instead of
`make_Coord_with_padding` (`:187-190`, `:225-228`, `:322-325`), so a genuine zero leading
dimension cannot be expressed through the `LongIndex` ctor. The Maca specialization
duplicates the entire `Arguments`/`Params`/`can_implement` block (`:785-1150`), including
that sentinel; fixes must be applied twice. Its `iterator_C = iterator_D` rebinding for
split-K (`:1338-1340`) executes with `fetch`/`wait`/`release` commented out (`:1291`,
`:1341`, `:1354-1368`) while `set_k_partition` remains active (`:1293`).

### Visitors, params POD, and compile-time map helpers

| Type (path:line) | Role | Notes | Status |
|---|---|---|---|
| `GemmGroupedProblemSizeHelper<Transposed>` (`gemm_grouped_problem_visitor.h:54`) | Transposes a `GemmCoord` problem and counts tiles for the grouped visitor | `tile_count = grid.m()*grid.n()` (`:66-68`) | Used by `GemmGrouped` / `GemmGroupedSoftmaxMainloopFusion` |
| `GemmGroupedProblemVisitor` (`gemm_grouped_problem_visitor.h:79`) | Thin CRTP wrapper over `GroupedProblemVisitor` with a GEMM size helper | `Params`/`SharedStorage` inherited (`:90-91`) | Used by `GemmGrouped` |
| `GroupScheduleMode` (`grouped_problem_visitor.h:51`) | `kDeviceOnly`, `kHostPrecompute` | kDeviceOnly schedules in-kernel; kHostPrecompute prefetches a problem table | Shared by GEMM and Rank2K grouped visitors |
| `BaseGroupedProblemVisitor` (`grouped_problem_visitor.h:61`) | Tile/problem index bookkeeping, `grid_shape`, `problem_size`, `group_tile_count` | `ProblemInfo` declares **each constructor twice**: once with `MCTLASS_DEVICE` and once host-only (the vendor comment says "Add HOST function for MACA") (`:69-81`). If mxcc treats the annotation as part of the signature these are distinct overloads; otherwise it is a redefinition. Possible redefinition, mxcc-unverified; not build-tested. | unverified/possible redefinition |
| `GroupedProblemVisitor<kDeviceOnly>` (`grouped_problem_visitor.h:214`) | Warp-cooperative on-device scheduler; empty `SharedStorage`; `next_tile()` prefix-sums tile counts with shuffles | `kThreadsPerWarp = 32` (`:223`). `__popc_maca` software fallback when `USE_BUILTIN` is undefined (`:249-260`). `get_workspace_size()` 0 (`:349-353`). | Used by grouped kernels |
| `GroupedProblemVisitor<kHostPrecompute>` (`grouped_problem_visitor.h:368`) | Host-precomputed problem table prefetched into shared memory | Workspace = `sizeof(ProblemInfo) * entries_per_block * block_count` (`:442-448`); `host_precompute()` fills it (`:450-471`); guarded out under `__MACACC_RTC__` (`:449`). | Used by grouped kernels |
| `Rank2KGroupedProblemVisitorOffsetHelper` (`rank_2k_grouped_problem_visitor.h:186/192/222/255`) | Macro-tile to true-tile mapping for M>N, M<N, M==N threadblock shapes | `static_assert` that the larger tile dimension is a multiple of the smaller (`:196-198`, `:227-229`) | Used by `Rank2KGrouped` |
| `Rank2KGroupedProblemSizeHelper` (`rank_2k_grouped_problem_visitor.h:280`) | Counts triangular tiles: `(dim + dim*(dim-1)/2) * skew` (`:284-295`) | `possibly_transpose_problem` is a no-op (`:298`) | Used by `Rank2KGrouped` |
| `Rank2KGroupedProblemVisitor` (`rank_2k_grouped_problem_visitor.h:312`) | Triangular tile scheduler; maps threadblock id to `(row,col)` via `fast_sqrt` (`:346-359`) | `static_assert` fill mode must be `kLower` or `kUpper` (`:321-322`) | Used by `Rank2KGrouped` |
| `GemmParams` (`gemm_params.h:58`) | Plain host/device POD carrying problem, grid, iterator params, mode, batch count, pointers, lda..ldd, batch strides, semaphore | `update()` resets pointers/strides/workspace (`:165-190`); not itself a kernel | Helper for universal-style launchers |
| `detail::MapArguments` (`gemm_transpose_operands.h:66`, specialization `:91`) | Compile-time A/B exchange for transposed grouped GEMM: swaps element, layout, transform, alignment; `LayoutC` transposed | `Transpose=true` specialization | Used by `DefaultGemmGrouped`, `DefaultGemmGroupedSoftmaxMainloopFusion`, Maca grouped defaults |
| `detail::Rank2KMapArguments` (`rank_2k_transpose_operands.h:67`, specialization `:94`) | Same idea for Rank2K; also inverts `FillMode` (`:116`) | `InvertFillMode` | Used by `DefaultRank2KGrouped` |

## 2. `default_*` type factories

These have no runtime methods. Each selects an `Mma` + `Epilogue` and exposes a
kernel typedef (`GemmKernel`, `RankKkernel`, `Rank2Kkernel`, `SymmKernel`,
`TrmmKernel`, or `GemmArrayKernel`). Only two kernel-level transforms exist in
this layer: the Sm80/TensorOp, Sm75/TensorOp, Sm70/Volta and SIMT `DefaultMma`
cores (public), and the SDK `Maca*Mma` cores (SDK-only).

| Factory (path:line) | Key template parameters | Specializations present | Produces | Status |
|---|---|---|---|---|
| `DefaultGemm` (`default_gemm.h:135`, specializations `:188`, `:271`, `:368`, `:434`, `:510`, `:619`, `:748`, `:849`, `:936`) | element/layout/alignment, accumulator, OpClass, ArchTag, `ThreadblockShape`, `WarpShape`, `InstructionShape`, epilogue, swizzle, `Stages`, `SplitKSerial`, `Operator`, `SharedMemoryClear`, `GatherA/B`, `ScatterD`, `PermuteDLayout` | Sm80 TensorOp (row-major or `AffineRankN<2>` C only, `static_assert :194-196`); Sm75 TensorOp (`Stages=2`); Sm80 and Sm75 int8 interleaved; Sm70 Volta; SIMT (any non-Sm80 ArchTag, `:644`); SIMT Sm80; SIMT int8 DP4A; WMMA behind `MCTLASS_ARCH_WMMA_ENABLED`. The Sm80 int-interleaved pattern fixes Gather/Scatter=false but leaves `PermuteDLayout`/`Enable` at their defaults (`:368-374`); the Sm75 int-interleaved (`:434-441`), DP4A (`:849-853`) and WMMA (`:936-952`) patterns do the same. `SharedMemoryClear` is forwarded by the Sm80 int-interleaved core (`:386-387`) but not by the Sm75 int-interleaved (`:450-453`) or DP4A (`:860-875`) cores. | `kernel::Gemm<Mma,Epilogue,Swizzle,SplitKSerial>` (`:223/330/398/464/569/698/810/889/979`) | DEV: `device/gemm.h`, `device/gemm_array.h:249`, `device/gemm_batched.h:249`, `device/gemm_splitk_parallel.h` (via Default) |
| `DefaultGemmComplex` (`default_gemm_complex.h:118`, specializations `:158`, `:253`, `:313`) | complex element types, `TransformA/B`, complex `Operator`, `SplitKSerial` | Simt Sm50 (the comment says Ampere but the tag is Sm50); TensorOp Sm80 via `DefaultMultistageMmaComplex`; Simt Sm80. All three require `LayoutC == RowMajor`; there is no Sm70/Sm75 path, so `device::GemmComplex`'s (Simt,Sm70) defaults are an incomplete type. | `kernel::Gemm<...>` | DEV: `device/gemm_complex.h`; also composed by `DefaultGemmUniversal` (complex) and `DefaultGemmGrouped` (complex) |
| `DefaultGemmUniversal` (`default_gemm_universal.h:119`, real `:174`, complex `:288`) | + `TransformA/B` | Real path requires non-complex accumulator (`:200`); complex path requires complex accumulator and fixes gather/scatter/PermuteD off (`:314`). The complex path also drops `kAlignmentA/B`, because `DefaultGemmComplex` has no alignment parameters (`default_gemm_complex.h:158-162`), and it is RowMajor-C only. | `kernel::GemmUniversal<...>` (`:231`, `:340`) | DEV: `device/gemm_universal.h:134/182` |
| `DefaultGemmGrouped` (`default_gemm_grouped.h:119`, real `:170`, complex `:303`) | + `GroupScheduleMode`, `SharedMemoryClear`, `PermuteDLayout` | Real forces `SplitKSerial=true` into `DefaultGemm` (`:232`) even though `GemmGrouped` has no such parameter; complex fixes it false (`:365`) and `PermuteDLayout=NoPermute` (`:326`) | `kernel::GemmGrouped<...>` (`:242`, `:369`) | DEV surface: intended factory for the generic `device::GemmGrouped<GemmKernel_>` wrapper; no SDK header instantiates the pair. `DefaultGemmGrouped` is also included by frontend group config and by mcoplib. |
| `DefaultGemmGroupedSoftmaxMainloopFusion` (`default_gemm_grouped_softmax_mainloop_fusion.h:114`) | + `ElementScaleBias`, `LayoutScaleBias` | Single non-complex definition; `MapArguments` hard-codes `ComplexTransform::kNone` (`:118-129`), so `TransformA/B` are dead; `Mma`/`Epilogue` are private (`:131-146`) | `kernel::GemmGroupedSoftmaxMainloopFusion` (`:149-155`) | NONE. Dead. |
| `DefaultGemmLayernormMainloopFusion` (`default_gemm_layernorm_mainloop_fusion.h:110`) | + `ElementScaleBias`, `LayoutScaleBias` | Single definition; hardcodes `arch::OpClassTensorOp` and `arch::Sm80` in the Mma (`:115`), so `OperatorClass`/`ArchTag` parameters are dead | `kernel::GemmLayernormMainloopFusion` (`:128`) | DEV: `device/gemm_layernorm_mainloop_fusion.h:124/166`; no frontend_op reference |
| `DefaultGemmPlanarComplexUniversal` (`default_gemm_planar_complex_universal.h:112`, pipelined `:159`, multistage `:275`) | + planar transforms | `Stages<=2` selects `DefaultMmaPlanarComplexPipelined`; `Stages>2` selects `DefaultMmaPlanarComplexMultistage` (`:180`, `:296`) | `GemmKernel` = `kernel::GemmPlanarComplex`; `GemmArrayKernel` = `kernel::GemmPlanarComplexArray` (`:216-227`, `:332-343`) | NONE. Dead. |
| `DefaultSparseGemm` (`default_gemm_sparse.h:122`, Sm80 `:162`) | + `SplitKSerial` | One specialization: TensorOp Sm80, row-major C | `kernel::SparseGemm<...>` (`:183`) | DEV: `device/gemm_sparse.h:255` |
| `DefaultGemmSplitKParallel` (`default_gemm_splitk_parallel.h:94`) | no `SplitKSerial` (always false into `DefaultGemm`) | One generic definition; `ElementC_` parameter is unused - `ElementAccumulator` is passed as C to `DefaultGemm` (`:105-107`) | `Mma`/`Epilogue` from `DefaultGemm`; `kernel::GemmSplitKParallel` (`:127`) | DEV: `device/gemm_splitk_parallel.h:154` |
| `DefaultGemmWithBroadcast` (`default_gemm_with_broadcast.h:100`, Sm70 `:185`) | epilogue must satisfy `EpilogueWithBroadcastOp`; no `PermuteDLayout`/gather/scatter | Generic TensorOp wrapper, plus Sm70 Volta epilogue | Replaces the epilogue of `DefaultGemmUniversal` and returns `kernel::GemmWithFusedEpilogue` (`:130-134`, `:230-234`) | NONE. Dead. |
| `DefaultGemmWithReduction` (`default_gemm_with_reduction.h:102`, Sm70 `:188`) | + `EpilogueReductionOp` | Generic TensorOp and Sm70; base built with `SharedMemoryClearOption::kClearLastStage` (`:117`) | Replaces epilogue; returns `kernel::GemmWithFusedEpilogue` (`:132-136`, `:233-237`) | NONE. Dead. |
| `DefaultGemmWithKReduction` (`default_gemm_with_k_reduction.h:116`) | + `bool ReduceKForA_` before `ArchTag`, `Operator` | One generic definition; hardcodes TensorOp/Sm80 in the Mma (`:123`) | `kernel::GemmWithKReduction<Mma,Epilogue,EpilogueGemmKReduction,Swizzle>` (`:141`) | NONE. Dead. `kReduceKForA` silently flips the caller's flag when `LayoutC` is not row-major (`:118`). |
| `DefaultGemv` (`default_gemv.h:63`) | threadblock/thread shapes, A/B/C elements and layouts, accumulator | Single generic definition; selects the stripmined contiguous or strided CD iterator policy (`:110-115`); swizzle `GemvBatchedStridedThreadblockDefaultSwizzle` (`:125`) | `ThreadBlockGemv = threadblock::Gemv<Core>`, iterators, `FragmentCD` (no kernel typedef named `GemmKernel`) | DEV surface: `device/gemv.h` requires a caller-supplied kernel; no in-tree instantiation |
| `DefaultRankK` (`default_rank_k.h:115`, Sm80 `:151`) | A/layout/alignment, C/layout, `FillModeC`, accumulator, OpClass, ArchTag, tiles, epilogue, `BlasMode_` | One specialization: TensorOp Sm80, row-major C. `BlasMode_` is accepted but hardcoded `BlasMode::kSymmetric` in the epilogue and kernel (`:175`, `:178`) | `RankKkernel = kernel::RankKUniversal<Mma,Epilogue,Swizzle,FillModeC>` (`:178`) | DEV via `DefaultRankKUniversal` |
| `DefaultRankKComplex` (`default_rank_k_complex.h:111`, symmetric `:189`, Hermitian `:250`) | + `TransformA`, `Operator`, `SplitKSerial`, `BlasMode_` | `RankKTransposedComplexTransform` maps HERK `CUBLAS_OP_N`/`CUBLAS_OP_C` to conjugate transforms (`:115-155`) | `RankKkernel` (`:213`, `:286`) | DEV via `DefaultRankKUniversal` |
| `DefaultRankKUniversal` (`default_rank_k_universal.h:105`, real `:148`, complex `:248`) | + transform and `BlasMode` | Real requires `BlasMode::kSymmetric`; complex accepts any `kBlasMode` | `RankKkernel` re-wrapped (`:193-198`, `:293-298`) | DEV: `device/rank_k.h` |
| `DefaultRank2K` (`default_rank_2k.h:121`, Sm80 `:163`) | A/B/layouts/alignments, C/layout, `FillModeC`, tiles, `SplitKSerial`, `BlasMode_` | One specialization: TensorOp Sm80, row-major C; only symmetric. Its pattern omits the trailing `BlasMode_` argument (`:163-170`), so only the primary's default `kSymmetric` (`:120`) matches; real-valued Hermitian has no path. | `Rank2Kkernel = kernel::Rank2KUniversal<...,BlasMode::kSymmetric>` (`:200`) | DEV via `DefaultRank2KUniversal` |
| `DefaultRank2KComplex` (`default_rank_2k_complex.h:117`, symmetric `:205`, Hermitian `:280`) | + `TransformA/B`, `Operator`, `BlasMode_` | HER2K transform helper (`:121-165`); both symmetric and Hermitian | `Rank2Kkernel` (`:237`, `:325`) | DEV via `DefaultRank2KUniversal` / `DefaultRank2KGrouped` |
| `DefaultRank2KUniversal` (`default_rank_2k_universal.h:113`, real `:162`, complex `:280`) | + transforms, `BlasMode_` | Real requires `kSymmetric` (`:185`); complex covers both | `Rank2Kkernel` (`:214-221`, `:332-339`) | DEV: `device/rank_2k.h` |
| `DefaultRank2KGrouped` (`default_rank_2k_grouped.h:107`, real `:162`, complex `:280`) | + `GroupScheduleMode_` | Real forwards `BlasMode_` to `DefaultRank2K`, which only has the symmetric specialization (`:209`) | `Rank2Kkernel = kernel::Rank2KGrouped<...>` (`:213-224`, `:335-346`) | DEV surface: intended factory for the generic `device::Rank2KGrouped<Rank2Kkernel_>` wrapper; no in-tree instantiation. |
| `DefaultSymm` (`default_symm.h:124`, Sm80 `:168`) | A/layout/side/fill/alignment, B, C/layout, accumulator, tiles, `SplitKSerial`, `BlasMode_` | One specialization: TensorOp Sm80, row-major C; `BlasMode_` is accepted but the kernel is built with `kSideModeA`/`kFillModeA` only (`:220`) | `Mma1` = full-diagonal TRMM, `Mma2` = zero-diagonal inverted-fill TRMM (`:179-209`); `SymmKernel` (`:220`) | DEV via `DefaultSymmUniversal` |
| `DefaultSymmComplex` (`default_symm_complex.h:116`, symmetric `:155`, Hermitian `:249`) | + `Operator`, `SplitKSerial`, `BlasMode_` | Symmetric uses no transforms; Hermitian conjugates the transposed pass (`:286-298`). The epilogue hard-codes `kPartitionsK = 1` (`:202-205`). In the Hermitian path, `Mma2` calls `DefaultMultistageTrmmComplex` without `BlasMode::kHermitian` (`:291-298`); that core defaults to `kTriangular` (`threadblock/default_multistage_trmm_complex.h:93`), an open question. | `SymmKernel` (`:208`, `:307`) | DEV via `DefaultSymmUniversal` |
| `DefaultSymmUniversal` (`default_symm_universal.h:111`, real `:162`, complex `:278`) | + `BlasMode_` | Real requires `kSymmetric`; complex covers both | `SymmKernel` (`:214-221`, `:328-335`) | DEV: `device/symm.h` |
| `DefaultTrmm` (`default_trmm.h:123`, Sm80 `:168`) | A/layout/alignment, B, `SideMode`, `FillMode`, `DiagType`, C/layout, accumulator, tiles, `SplitKSerial`, `Operator` | One specialization: TensorOp Sm80, row-major C | `TrmmKernel` (`:192`) | DEV via `DefaultTrmmUniversal` |
| `DefaultTrmmComplex` (`default_trmm_complex.h:121`, Sm80 `:167`) | + `TransformA/B`, `Operator`, `SplitKSerial` | One specialization: TensorOp Sm80; the template takes no alignment parameters, and the epilogue uses the literal `kPartitionsK = 1` (`:182-185`) | `TrmmKernel` (`:188`) | DEV via `DefaultTrmmUniversal` |
| `DefaultTrmmUniversal` (`default_trmm_universal.h:115`, real `:168`, complex `:289`) | + transforms, `SplitKSerial` | Real requires non-complex accumulator; complex requires complex accumulator | `TrmmKernel` (`:222-229`, `:343-350`) | DEV: `device/trmm.h` |

BLAS3 factory limits (public/SDK-identical): `DefaultRankK`, `DefaultSymm` and
`DefaultTrmm` each have a single TensorOp/Sm80, RowMajor-C specialization
(`default_rank_k.h:151-179`, `default_symm.h:168-221`, `default_trmm.h:168-193`).
`DefaultRankK` hard-codes `BlasMode::kSymmetric` in the epilogue and drops the parameter
from the kernel (`:175`, `:178`); `DefaultSymm` builds `SymmUniversal` with side/fill
only (`:220`); `DefaultRank2K`'s pattern omits `BlasMode_` (`default_rank_2k.h:163-170`),
so only the primary default `kSymmetric` (`:120`) matches. `DefaultSymmComplex` fixes the
epilogue's `kPartitionsK` to `1` (`default_symm_complex.h:202-205`), and its Hermitian
`Mma2` omits `BlasMode::kHermitian` (`:291-298`). These factories feed the BLAS3 device
wrappers whose split-K arithmetic is described in Section 6.1.

## 3. SDK-only `Maca*` kernels and factories

These 16 headers exist only in `/opt/maca/include/mctlass/gemm/kernel/`. They
are where the MACA production path lives. The public tree has none of these
symbols (verified by grep over the whole public include tree).

| Class / factory (path:line) | Template parameters | Data flow / modes | Params and workspace | MACA specifics | Status |
|---|---|---|---|---|---|
| `MacaGemm` (`maca_gemm.h:28`) | `Mma, Epilogue, ThreadblockSwizzle, bool SplitKSerial` | **No `operator()`.** Only `Params :41-92` (problem/grid, A/B iterator params/refs, semaphore, `gemm_k_size`, gather/scatter) and a constructor (`:103-104`). `SharedStorage` holds only `Mma::SharedStorage` (`:94-97`) - no epilogue storage, no `output_op`, no C/D params. | semaphore points at workspace | 64-lane `kThreadCount` (`:38`). It is a type carrier used to extract `Mma`/`Epilogue` from the `DefaultMaca*` factories. | CARRIER. Returned as `GemmKernel` by `DefaultMacaGemm`, `DefaultGroupGemm`, `DefaultMoeGemm`, `DefaultMacaMaskedGemm`, `MacaDefaultContiguousGroupedGemm`; never launched directly. |
| `DefaultMacaGemm` (`maca_default_gemm.h:109`, OpClassTensorOp+Sm80 `:164`) | like `DefaultGemm` but **adds a required `bool IsGroupWiseQuant` between `Stages` and `SplitKSerial`** (`:88-93`) | Single TensorOp/Sm80 specialization. Uses `threadblock::DefaultMacaMma` with `IsGroupWiseQuant`; epilogue is the ordinary `DefaultEpilogueTensorOp` (`:175-196`). | - | `static_assert` C is row-major or `AffineRankN<2>` (`:170-172`) | CARRIER: `GemmKernel = kernel::MacaGemm<...>` (`:199`). Used only by `MacaDefaultGemmUniversal`. |
| `MacaGemmUniversal` primary (`maca_gemm_universal.h:33`) | `Mma, Epilogue, ThreadblockSwizzle, Enable` | "Single tile and normal grid(m,n,batch)". Launch maps `bidy=blockIdx.x` (M), `bidx=blockIdx.y` (N), `bidz=blockIdx.z` (batch). For `kTileM==kTileN==128`, `blockIdx.z` is split: `block_num_m = gridDim.z / batch_count`, `block_m = bidz % block_num_m`, `bidy += block_m*gridDim.x` (`:450-455`). Calls `mma(ptr_A, ptr_B, M, N, K, output, smem_data, tid, bidx, bidy, bidz)` then the direct-store epilogue. | `Arguments :90-231` (mode, problem, batch, epilogue, pointers, batch strides, strides, ld's, gather/scatter); `Params :238-361`; `get_extra_workspace_size()` 0 (`:432-435`). | `kWaveSize = 64`, `kThreadCount = 64*kWaveNum` (`:63-65`); `kAccumVecSize` depends on `Epilogue::kMacaEpilogueReduceTag` (`:72-76`); `StoreVector = __NATIVE_VECTOR__(kAccumVectorAccess,int32_t)` (`:79`). **`mode` and all `batch_stride_*` fields are ignored by `operator()`; output is written through `ptr_C`; `ptr_D` is never read** (`:439-492`, `:496-545`). | FW: `frontend_op/gemm_config.h:74` -> `device::MacaGemmUniversal`, which instantiates `MacaDefaultGemmUniversal`; `frontend_op/mctlass_splitk_parallel_gemm.h` mentions the name only in copied trace strings, not as an instantiation. Device: `device/maca_gemm_universal*.h`. |
| `MacaGemmUniversal` mixed-element specialization (`maca_gemm_universal.h:551`) | Same, selected when `ElementA != ElementB` (`enable_if :555-557`) | Same launch/store as the primary, plus `QuantScaleParams scale_params` (`:624`, `:736`) passed into `mma(...)` (`:952-959`). | `Arguments :613-717` (adds `scale_params`); `Params :724-850`. Default `Arguments()` does not initialize `scale_params` (`:654-660`). | `StoreVector` is still `int32_t` (`:602`). Same `ptr_C` output and ignored mode/batch strides. | FW for W8A16/W4A16-style mixed A/B. |
| `MacaDefaultGemmUniversal` (`maca_default_gemm_universal.h:92`, real `:149`) | like `DefaultGemmUniversal` + `IsGroupWiseQuant` | Real path requires non-complex accumulator (`:176`); forces `SplitKSerial=true` into `DefaultMacaGemm` (`:198`) even though `MacaGemmUniversal` has no such parameter | - | `GemmKernel = kernel::MacaGemmUniversal<DefaultGemmKernel::Mma, DefaultGemmKernel::Epilogue, Swizzle>` (`:208-212`) | DEV + FW: `device/maca_gemm_universal.h:109/159` |
| `MacaGemmGrouped` (`maca_gemm_grouped.h:34`) | `Mma, Epilogue, ThreadblockSwizzle, GroupScheduleMode, bool Transposed` | Persistent grouped GEMM; `Mma::mma(...)` receives pointer arrays, problem table, `same_m`/`same_n`, and returns `M`, `N`, `bidx`, `bidy`, `idx`; epilogue receives the same plus output fragments and both C and D pointer arrays (`:355-391`). `ElementC = Epilogue_::ElementOutput` (`:50`), `LayoutC = Mma::LayoutC` (`:51`). | `Arguments :74-195`; `Params :202-280`; `get_extra_workspace_size()` 0 (`:308-313`). `Params::update` does **not** update `problem_count` or `problem_sizes` (`:261-279`). | 64-lane `warpThread` (`:330`); per-thread `INT4 output[(tileM*tileN)/kThreadCount/4]` (`:331`, `:347-348`); epilogue constructed **without** shared storage (`:371-374`). `Arguments` contains a `std::vector<GemmCoord>` member (`:99`) and `transposed_problem()` calls `mcMemcpy(..., mcMemcpyHostToDevice)` (`:190`) - host-only, device-illegal if `Arguments` is copied to device. The ctor dereferences `host_problem_sizes[i-1]` for `i>=1` without a null check (`:158-171`). | DEV + FW: `device/maca_gemm_grouped.h`; `frontend_op/gemm_group_config.h:151/249`. |
| `MacaDefaultGemmGrouped` (`maca_default_gemm_grouped.h:89`, real `:139`) | like `DefaultGemmGrouped` + `SharedMemoryClear`/`PermuteDLayout` | Real requires non-complex accumulator (`:163`); uses `DefaultGroupGemm` | - | `GemmKernel = kernel::MacaGemmGrouped<...>` (`:205-209`) | DEV + FW |
| `DefaultGroupGemm` (`maca_default_group_gemm.h:109`, OpClassTensorOp+Sm80 `:162`) | like `DefaultGemm` + `SplitKSerial` | One specialization; uses `DefaulMacaGroupMma`; epilogue `MacaDefaultEpilogueTensorOp` (`:173-185`); the row-major `static_assert` is commented out (`:168-170`) | - | `GemmKernel = kernel::MacaGemm<...>` (`:188`) - a carrier | Only used by `MacaDefaultGemmGrouped` |
| `MacaContiguousGemmGrouped` primary (`maca_contiguous_grouped_gemm.h:33`) | `Mma, Epilogue, ThreadblockSwizzle, bool Transposed, Enable` | Ragged contiguous grouped GEMM. Batch selection scans `m_num_tiles_indptr[i+1]` (`:311-316`); `bidy -= m_num_tiles_indptr[batch_id]` only when `batch_id > 0` (`:322-324`); `gemm_M = seg_indptr[batch_id+1] - seg_indptr[batch_id]`, `batch_B = weight_indices[batch_id]`, `ptr_A += m_start*K`, `ptr_B += batch_B*N*K`, `ptr_C += m_start*N` (`:325-332`). | `Arguments :87-170`; `Params :177-267`; 0 extra workspace (`:295-300`). `lda..ldd` are stored but unused by the kernel. | `kWaveSize=64` (`:65`); `StoreVector = __NATIVE_VECTOR__(kAccumVectorAccess,int32_t)` (`:80`); `kAccumVecSize` honors `Epilogue::kMacaEpilogueReduceTag` (`:73-77`). Writes `ptr_C`; `ptr_D` unused. `can_implement` always success (`:287-293`). | FW: `frontend_op/gemm_config.h:397` via `MacaContiguousGemmGroupedAdapter<GemmBase>` where `GemmBase` is `MacaDefaultGemmContiguousGrouped::GemmKernel`. |
| `MacaContiguousGemmGrouped` quantized specialization (`maca_contiguous_grouped_gemm.h:371`) | Same, selected when `ElementA != ElementB` (`:376-378`) | Different segmentation convention: `cur_rows = seg_indptr[i]` is the **end** row of segment `i`, `m_start = seg_indptr[batch_id-1]` (`:664-683`); `batch_B = batch_id` (not `weight_indices`); `mma` receives `scale_params.scale_b_quant` and `batch_B` (`:697-705`). `m_num_tiles_indptr` is ignored. | `Arguments :432-518` adds `QuantScaleParams`; `Params :525-617`. | `StoreVector = __NATIVE_VECTOR__(kAccumVectorAccess, float)` (`:425`) - different from the primary's `int32_t`; `QuantScaleParams` is used without including `maca_quant_scale_params.h` in this file (only works through include order from `maca_gemm_universal.h` / frontend headers). Writes `ptr_C`; `ptr_D` unused. | FW (quantized contiguous path) |
| `MacaDefaultGemmContiguousGrouped` (`maca_default_gemm_contiguous_grouped.h:86`, real `:134`) | like `DefaultGemm` plus `Operator`, `SharedMemoryClear`, `PermuteDLayout`; no `IsGroupWiseQuant`, no `SplitKSerial` | Real only (`:157`); uses `MapArguments` and `MacaDefaultContiguousGroupedGemm` | - | `GemmKernel = kernel::MacaContiguousGemmGrouped<...>` (`:200-203`) | FW: `frontend_op/gemm_config.h:374` |
| `MacaDefaultContiguousGroupedGemm` (`maca_default_contiguous_grouped_gemm.h:109`, OpClassTensorOp+Sm80 `:162`) | like `DefaultGemm` + `SplitKSerial` | One specialization; `Mma = DefaulMacaContiguousGroupedMma`; epilogue `MacaContiguousGroupedDefaultEpilogueTensorOp` (`:174-186`) | - | `GemmKernel = kernel::MacaGemm<...>` (`:189`) - a carrier | Only used by `MacaDefaultGemmContiguousGrouped` |
| `MacaGemmMoe` (`maca_gemm_moe.h:32`) | `Mma, Epilogue, ThreadblockSwizzle, Enable` | Fused MoE GEMM: `BatchedGemmCoord problem_size` + `MoeParams`; `mma(ptr_A, ptr_B, m, n, k, m, moe_params, &num_tokens_post_padded, &group_idx, output, rowC, smem_data)`; epilogue gets `group_idx`, `topk_bits`, `topk`, `num_tokens_post_padded`, `rowC` (`:222-253`). | `Arguments :85-126`, `Params :128-176`; `get_extra_workspace_size(Arguments const&)` takes **only** the args (no `grid_tiled_shape`) (`:200`). | `kWaveSize=64`; `kAccumVectorAccess=4`; `rowCSize = Mma::rowCSize` (`:61-75`); `INT4` store vectors (`:77`); `int rowC[rowCSize]` and `__shared__ int8_t smem_data[kSmemSize]` (`:215-217`). `mode` is stored but never consulted in `operator()`. `can_implement` always success (`:194-198`). | FW: `frontend_op/mctlass_moe_gemm.h` -> `MacaDefaultGemmMoe` -> this kernel; `device/maca_gemm_moe_adapter.h`. mcoplib's SGLang sources include `mctlass_ex.h` but the local `.cu` is not built (documented in `doc-mcoplib-gemm-tn-configure`). |
| `DefaultMoeGemm` (`maca_default_moe_gemm.h:111`, OpClassTensorOp+Sm80 `:166`) | like `DefaultGemm` + `int mStages, bool IsTopkLog2` between `Stages` and `SplitKSerial` | One specialization; `Mma = DefaultMacaMoeMma`; epilogue `MacaMoeDefaultEpilogueTensorOp` parameterized by `IsTopkLog2`, `Stages`, `mStages` (`:177-212`) | - | `GemmKernel = kernel::MacaGemm<...>` (`:215`) - a carrier | Only used by `MacaDefaultGemmMoe` |
| `MacaDefaultGemmMoe` (`maca_default_gemm_moe.h:89`, real `:139`) | like `DefaultGemmMoe` + `mStages`, `IsTopkLog2` | Real only (`:164`) | - | `GemmKernel = kernel::MacaGemmMoe<...>` (`:194-196`) | FW: `frontend_op/gemm_config.h:290` |
| `MacaMaskedGroupedGemm` (`maca_gemm_masked_grouped.h:28`) | `Mma, Epilogue, ThreadblockSwizzle` | Masked grouped GEMM. `mask` is read with `__builtin_mxc_ldg_b32_predicator(..., MACA_ICMP_SLT)` (`:341-347`); the value is treated as the number of valid rows: `bidy > mask_value/Mma::kTileM` exits, `num_iter = (mask_value + 639)/640` (`:349-351`); `MMA_REPEAT` launches up to 60 chunked MMA calls in fixed strides of `total_block_m = 640` (`:353-414`). | `Arguments :80-144` (A/B/C/D, lda/ldb, `int* mask`); `Params :151-243`; 0 extra workspace. Default `Params()` initializes `mask(mask)` from itself (`:197`) - indeterminate. `params_C`/`params_D` are commented out (`:159-160`). | 64-lane `kWaveSize`; but `kAccumVecSize` ignores `kMacaEpilogueReduceTag` (`:65-66`). Arguments to `mma` are ordered `(..., N, M, K, ldb, lda, ...)`, i.e. swapped from the C/D naming. **The `Epilogue` object is constructed (`:393-398`) but never called; the only epilogue call is commented out (`:367-376`).** File-local `MMA_REPEAT`/`MMA_10_REPEAT` macros remain defined after the class. | EXT only: no SDK device/frontend reference. mcoplib `op/sglang/include/gemm_tn_configure.h:68-95` instantiates `MacaDefaultMaskedGroupedGemm` for int8 A/RM, int8 B/CM, bf16 C, 128x128x256; that header is not included by any `.cu` in the snapshot (see `doc-mcoplib-gemm-tn-configure`). Effectively dead in-build. |
| `MacaDefaultMaskedGemm` (`maca_default_masked_grouped_gemm.h:102`, OpClassTensorOp+Sm80 `:155`) | like `DefaultGemm` + `SplitKSerial` | One specialization; `Mma = DefaulMacaMaskedGroupedMma`; epilogue `MacaMaskedGroupedDefaultEpilogueTensorOp` (`:166-178`) | - | `GemmKernel = kernel::MacaGemm<...>` (`:181`) - a carrier | Only used by `MacaDefaultMaskedGroupedGemm` |
| `MacaDefaultMaskedGroupedGemm` (`maca_default_gemm_masked_grouped.h:91`, real `:141`) | like `DefaultGemmGrouped` | Real only (`:165`); composes `MacaDefaultMaskedGemm` | - | `GemmKernel = kernel::MacaMaskedGroupedGemm<...>` (`:207-209`) | EXT only via the unbuilt mcoplib config |

## 4. `gemm/thread/` warp-level primitives

| Class (tree, path:line) | Signature | Covers | MACA relevance | Status |
|---|---|---|---|---|
| `Mma` primary (P, `thread/mma.h:52`) | `Shape, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, Operator = OpMultiplyAdd, Enable = bool` | Undefined primary; includes `mma_sm50.h`, `mma_sm60.h`, `mma_sm61.h` at `:86-88` | NVIDIA-lineage dispatch retained unchanged | Used by `threadblock/default_gemv_core.h:119` and `warp/mma_simt.h` |
| `MmaGeneric` + `Mma<...,OpMultiplyAdd>` (P, `thread/mma_sm50.h:71`, `:273`) | generic SIMT; `FragmentA/B/C = Array<..., Shape::kMK/kKN/kMN>` | Scalar FFMA/DFMA with a serpentine M index `(n%2) ? M-1-m : m` (`:229`) | A MACA float 2x2 zigzag fast path is present but wrapped in `#if 0` (`:146-221`); the `__TLASS_ARCH__ >= 860`/`__MACA_ARCH__` condition is therefore dead, and `kMultipleOf2` (`:115`) is unused. | Live for SIMT paths |
| `Mma<half,...>` (P, `thread/mma_sm60.h:1011`; HFMA2 helpers `detail::Mma_HFMA2` `:72`) | half A/B/C, `OpMultiplyAdd`, any layouts | 8 full outer-product layout combinations (`NNN/NNT/NTN/NTT/TNN/TNT/TTN/TTT`, `:79-828`), 2 inner-product/1x1x2K forms (`:834-1000`), and a C-row-major transpose wrapper (`:1119-1170`) | Pure NVIDIA HFMA2 tactic; not a MACA matrix-core path | Live through `thread::Mma` for fp16 SIMT |
| `Mma<int8,...>` (P, `thread/mma_sm61.h:58`, `:173`) | int8 A/B, int32 C, `OpMultiplyAdd`, `Enable` = `bool` and `int8_t` | IDP4A 1x1x4 dot-product: row-major A x column-major B, and column-major A x row-major B | NVIDIA DP4A lineage; used only when that layout/type combination is requested | Surface only; no in-tree instantiation found |

## 5. Mechanism

### 5.1 Two-layer composition

Every device API is built the same way:

1. A `default_*` factory names a threadblock `Mma` (public `DefaultMma` /
   `DefaultMultistageMmaComplex` / `DefaultTrmm`, or SDK `DefaultMacaMma`) and
   an `Epilogue`, then exposes a kernel typedef.
2. The kernel class holds `Params` (host-precomputed) and a `MCTLASS_DEVICE
   operator()(Params const&, SharedStorage&)`.
3. The device wrapper owns `Params`, computes grid/workspace, and launches
   `mctlass::Kernel<GemmKernel><<<grid, block, smem, stream>>>(params)`.

Consequences: `default_*` has no runtime methods; the kernel class has no
runtime dtype or layout dispatch; the device wrapper is the only place that
sizes workspace and checks `can_implement`.

### 5.2 `Params` construction and workspace

- Iterator params come from a layout or an `ld`: e.g. `params_A(ref_A.layout())`
  in `Gemm`, versus `make_Coord_with_padding<StrideRank>(lda)` in
  `GemmUniversal`-style kernels. `GemmGrouped` carries per-problem `lda..ldd`
  arrays and builds its iterators in-kernel from `LayoutA(ldm_A)` etc.
- `gemm_k_size` is derived in the `Params` constructor: `Gemm` uses
  `ceil(ceil(K/kK)/grid.k()) * kK` (`gemm.h:130-133`);
  `GemmSplitKParallel` uses floor division
  (`full_k_iterations = K/kK`, then `/grid.k()`, `gemm_splitk_parallel.h:112-115`)
  and folds the remainder into the last K slice by resetting
  `problem_size_k = K` there (`:162-167`).
- Workspace is the `int* semaphore` for serial split-K kernels. Only
  `GemmWithKReduction` adds data to it (split-K-parallel D staging plus the
  reduction vector, `:284-291`), and its `get_extra_workspace_size()` uses a
  different stride than the offset computation.
- Grouped kernels put their schedule in the problem-visitor workspace, not in
  `get_extra_workspace_size()`: `GemmGrouped`/`Rank2KGrouped` return 0 there,
  and `GroupedProblemVisitor<kHostPrecompute>` computes
  `sizeof(ProblemInfo)*entries_per_block*block_count`
  (`grouped_problem_visitor.h:442-448`).
- `MacaGemmUniversal` and `MacaGemmMoe` return 0 unconditionally; their device
  bases are the place to look for any real allocation.

### 5.2b Parameter lifetime hazards

- `GemmBatched::Params`'s default ctor initializes only `swizzle_log_tile`
  (`gemm_batched.h:91-92`); every other member is indeterminate.
- `GemmGrouped::Arguments` and `Rank2KGrouped::Arguments` default ctors leave
  `problem_sizes` uninitialized (`gemm_grouped.h:161-173`,
  `rank_2k_grouped.h:227-242`).
- `GemmLayernormMainloopFusion::Params`'s default ctor omits
  `batch_stride_gamma`/`batch_stride_beta` (`gemm_layernorm_mainloop_fusion.h:374-379`).
- `Rank2KUniversal::Arguments` and `SymmUniversal::Arguments` value ctors omit
  `batch_stride_B` (`rank_2k_universal.h:177`, `symm_universal.h:177`).
- `RankKUniversal::Arguments` value ctor self-initializes `ldb`
  (`rank_k_universal.h:160`).
- `Rank2KGrouped::Params(Arguments const&, ...)` initializes neither `mode` nor
  `batch_count` (`rank_2k_grouped.h:326-338`), yet `operator()` branches on
  `params.mode` (`:468-469`).
- `GemmParams::update` refreshes A/B/C/D pointers, the four batch strides and the
  semaphore, but not `lda..ldd`, problem/grid/mode/batch_count/gemm_k_size or the
  iterator params (`gemm_params.h:165-190`).
- The universal-style `Params` ctors treat `ld == 0` as "use the Stride object"
  (`gemm_universal.h:322-325`, `gemm_layernorm_mainloop_fusion.h:395-398`), so a genuine
  zero leading dimension cannot be expressed through the `LongIndex` ctor.

### 5.3 Serial split-K protocol (the reference implementation)

`Gemm::operator()` is the only complete serial reduction:

1. CTA computes `block_idx = m + n*grid.m()` (`gemm.h:300`).
2. Split-K path calls `semaphore.fetch()` non-blockingly and sets the output
   operator's k-partition (`:306-313`).
3. It builds C/D iterators, then for `k>0` aliases C to D and waits on the
   semaphore (`:342-351`).
4. After the epilogue it releases lock 0 for the final K block, else `k+1`
   (`:360-374`).

`GemmUniversal`'s primary repeats this protocol (`:610-692`). Its Maca-layout
specialization keeps only `set_k_partition` and drops fetch/wait/release. When
that specialization is selected (see the `enable_if` list at `:705-742`), any
serial split-K use of `DefaultGemmUniversal` is a data race unless the device
wrapper adds its own synchronization.

`GemmSplitKParallel` takes the other approach: no semaphore, each K slice
writes a distinct output region at `splitk_slice_stride` (`:235`). It assumes
the caller performs the reduction.

### 5.4 Mode dispatch and pointer arithmetic

`GemmUniversal` is the clearest mode model:

- `kGemm`/`kGemmSplitKParallel`: `offset_k = tile.k()*gemm_k_size`,
  `problem_size_k` capped at `(tile.k()+1)*gemm_k_size` unless it is the last
  K tile (`:501-510`); D (parallel split-K) or C/D by semaphore (serial
  split-K).
- `kBatched`: A/B advanced by `tile.k()*batch_stride_A/B`; C/D by
  `tile.k()*batch_stride_C/D` (`:511-514`, `:623-626`).
- `kArray`: A/B/C/D fetched from pointer arrays at `tile.k()`
  (`:515-518`, `:627-630`).

`GemmArray` and `GemmBatched` are older, narrower implementations of the same
two modes and still index 32-lane warps.

### 5.5 Grouped persistent loop

`GemmGrouped`, `GemmGroupedSoftmaxMainloopFusion`, `Rank2KGrouped`,
`MacaGemmGrouped` all share the shape:

```
ProblemVisitor visitor(params.problem_visitor, shared_storage.problem_visitor, blockIdx.x);
while (visitor.next_tile()) { ... compute tile ...; visitor.advance(gridDim.x); }
```

`GroupedProblemVisitor<kDeviceOnly>` keeps the tile index per CTA and
recomputes problem boundaries warp-cooperatively with `__shfl_sync` and a
prefix sum (`grouped_problem_visitor.h:262-347`).
`kHostPrecompute` reads a precomputed `ProblemInfo` array from the workspace
and double-buffers it through `kPrefetchTileCount` shared-memory entries
(`:414-484`). The device-only visitor hardcodes `kThreadsPerWarp = 32` and
indexes `lane_idx = threadIdx.x % 32` (`:223`, `:297`), while `GemmGrouped`
uses 64-lane `warp_idx`/`lane_idx`; that mismatch is untested here.
`Rank2KGrouped` instead uses a triangular mapping:
`t_macro = t / skew`, then `i = ceil(sqrt(2t_macro+2.25)-0.5)-1`,
`j = t_macro - i(i+1)/2`, with fill-mode swap (`rank_2k_grouped_problem_visitor.h:346-359`).

### 5.6 Maca kernel data flow

- `MacaGemmUniversal` is a **single-tile** kernel: grid.x indexes N,
  grid.y indexes M, grid.z indexes batch (with the 128x128 M-block fold).
  It ignores `mode`, `batch_stride_*`, and `ptr_D`; the direct-store epilogue
  writes `ptr_C`. `MacaGemmUniversalBase` supplies grid/workspace.
- `MacaGemmGrouped` performs its own problem selection inside
  `Mma::mma(ptr_A_array, ptr_B_array, problem_count, problem_sizes, ...)`,
  which returns `M/N/bidx/bidy/idx`; the epilogue receives both C and D
  pointer arrays, so this is the one Maca kernel with a real D path.
- `MacaContiguousGemmGrouped` derives the segment from
  `seg_indptr`/`weight_indices`/`m_num_tiles_indptr`; the two specializations
  read `seg_indptr` with opposite conventions (cumulative end vs. start/end
  pair) and the quantized one ignores `m_num_tiles_indptr`.
- `MacaGemmMoe` derives the routed token layout from `MoeParams` and writes
  through `ptr_C`; `mode` is dead.
- `MacaMaskedGroupedGemm` reads a per-batch `mask` scalar, chunks the M range
  into 640-row blocks, and calls `Mma::mma(output_op, ...)`. The epilogue is
  constructed but not invoked in this file.

## 6. Invariants

- **Template completeness.** Each kernel requires its `Mma` to provide the
  exact members it uses: `Shape`, `WarpCount`, `IteratorA/B`, `SharedStorage`,
  `FragmentC`, and `kStages`. Fusion kernels require extra members:
  `FragmentReduction` + `kReduceKForA` (`GemmWithKReduction`),
  `IteratorVarMean` + `IteratorGammaBeta` (`GemmLayernormMainloopFusion`),
  `IteratorNormSum` (`GemmGroupedSoftmaxMainloopFusion`),
  `kSparse`/`kMetaSizeInBits`/`kMaxID2`/`kElementsPerElementE`/`IteratorE`
  (`SparseGemm`).
- **Epilogue C layout.** `DefaultGemm` and most Maca tensor-op factories
  `static_assert` that C is `RowMajor` or `AffineRankN<2>`; column-major output
  is expressed by transposing the problem, not by a column-major epilogue.
  `DefaultGroupGemm` has that assert commented out
  (`maca_default_group_gemm.h:168-170`).
- **Alignment.** `Gemm`/`SparseGemm` check `TensorRef_aligned`; the universal
  kernels check `problem_size` dimension modulo the access width, with special
  cases for interleaved 32/64 layouts.
- **Workspace.** Serial split-K requires a semaphore array; passing null
  produces a null-pointer semaphore, not a fallback. `GemmWithKReduction`
  additionally requires the workspace layout implied by
  `batch_stride_D == batch_stride_gemm_k_reduction`.
- **Modes.** `GemmArray` supports only `kArray`; `GemmBatched` only
  `kBatched`; `GemmPlanarComplexArray` only `kArray`; `SparseGemm` has no mode
  parameter. Passing a mismatched mode is silently ignored (the pointer-fetch
  `if` chain falls through), not rejected.
- **Split-K slice count.** `GemmSplitKParallel` computes
  `gemm_k_size` with floor division (`gemm_splitk_parallel.h:112-115`). When
  `grid_tiled_shape.k() > problem_size.k()/Mma::Shape::kK`, `gemm_k_size` becomes zero:
  non-final slices then do zero work and write zero partials, while the final slice
  recomputes the full K (`gemm_splitk_parallel.h:161-170`). Each slice still writes its own region at
  `splitk_slice_stride*tile.k()` (`:235`), so the defect is wasted launches and zero
  partials, not aliasing onto one region. The epilogue runs even when the slice's
  `gemm_k_iterations == 0` and writes `alpha*0 + beta*C` into that slice's
  workspace region (`:245`; source and destination are the same `iterator_D`).
  With `beta != 0` and a workspace the device wrapper never zeroes
  (`gemm/device/gemm_splitk_parallel.h:274-317`; no `mcMemset` in that file),
  those are not zero partials; the reduction sums whatever the epilogue wrote.
  The zero-partial reading is therefore conditional on `beta == 0` or a
  caller-pre-zeroed workspace (source-verified arithmetic; no run record). The
  flashattn vendored copy has the same text at the same lines in these ranges
  (`kernel/gemm_splitk_parallel.h:112-115,161-170,245`).
- **Grouped.** `GemmGrouped` requires a problem table and a matching
  `threadblock_count`; `Rank2KGroupedProblemVisitor` requires fill mode
  `kLower`/`kUpper` (static_assert) and a threadblock shape whose larger
  dimension is a multiple of the smaller.
- **Maca single-tile.** `MacaGemmUniversal` requires the launch grid to match
  its own mapping; with 128x128 tiles, `gridDim.z` must be divisible by
  `batch_count` because `block_num_m = gridDim.z / batch_count`.
- **Warp width.** Kernels that use `threadIdx.x / 64` expect a 64-lane wave;
  kernels that use `/32` expect a 32-lane warp. Mixing a 32-lane kernel with a
  64-lane `Mma` (or vice versa) changes which threads construct iterators and
  which lanes hold fragments.

### 6.1 Wrong argument or configuration -> consequence

| Wrong input / configuration | Consequence | Evidence |
|---|---|---|
| Null workspace on a serial split-K launch | `Semaphore` operates on `params.semaphore + block_idx` with a null base; device fault, not a `Status` error | `gemm.h:303`, `:306-313` |
| Mode not implemented by the kernel (`GemmArray` given non-`kArray`, or an unknown `GemmUniversalMode` value) | Pointer/strides are not adjusted; silent wrong region or wrong answer, no diagnostic | `gemm_array.h:157-159`; `gemm_universal.h:501-518` is an if/else-if chain with no final `else` |
| Misaligned `TensorRef` | `can_implement` returns `kErrorMisalignedOperand`; there is no further runtime check if the caller ignores it | `gemm.h:183-197`, `sparse_gemm.h:167-209` |
| `FillMode::kNone` to `Rank2KGroupedProblemVisitor` | Compile-time `static_assert` failure | `rank_2k_grouped_problem_visitor.h:321-322` |
| C layout not `RowMajor`/`AffineRankN<2>` in a tensor-op `DefaultGemm` | Compile-time `static_assert` failure | `default_gemm.h:194-196`; `DefaultGroupGemm` has no assert (`maca_default_group_gemm.h:168-170`) |
| `grid_tiled_shape.k() > K/kK` in `GemmSplitKParallel` | `gemm_k_size == 0`; non-final slices do zero work but still run the epilogue (`:245`), which writes `alpha*0 + beta*C` from the un-zeroed workspace. With `beta == 0` these are zero partials and the defect is wasted launches; with `beta != 0` the reduction sums garbage. Each slice still writes its own region, so there is no aliasing | `gemm/kernel/gemm_splitk_parallel.h:112-115`, `:161-170`, `:235`, `:245`; device workspace never zeroed (`gemm/device/gemm_splitk_parallel.h:274-317`; no `mcMemset`) (the device file of the same name has unrelated content there) |
| `MacaGemmUniversal` with C != D | `ptr_D` is never written; results land in C | `maca_gemm_universal.h:439-492` |
| `MacaMaskedGroupedGemm` with the wrong `mask` semantics | `bidy` early-exits or the 640-row loop mis-sizes; no epilogue store exists in this file | `maca_gemm_masked_grouped.h:341-351`, `:367-398` |
| Mixing `DefaultGemm` and `DefaultMacaGemm` in one template stack | Compile error: `DefaultMacaGemm` inserts `IsGroupWiseQuant` before `SplitKSerial` | `maca_default_gemm.h:88-93` |
| `Rank2KGrouped` with `grid.k() > 1` | Dead with the shipped visitor (`k` is always 0 and grid z is 1); with a custom visitor returning `k > 0`, `offset_k` grows by `problem_size.k()` per slice and overruns the K range | `rank_2k_grouped_problem_visitor.h:358`; `grouped_problem_visitor.h:140`; `rank_2k_grouped.h:471-476` |
| BLAS3 device split-K (`RankK`/`Rank2K`/`Symm`/`Trmm`, `mode==kGemm`, `batch_count=S>1`, `SplitKSerial=true`) | Slices 0..S-2 each run a full-K pass at offset `slice*K`; the final slice runs zero iterations. S=2 is accidentally correct for LinearCombination; S>=3 accumulates extra shifted passes; Trmm's default OnlyAlphaScaling zeroes D for any S>1 | `gemm/device/rank_k.h:244`, `rank_2k.h:267`, `symm.h:274`, `trmm.h:432`; `gemm/kernel/rank_k_universal.h:426`, `trmm_universal.h:399` |
| `Rank2KGrouped` launched without setting `Params.mode` | Indeterminate `params.mode` read at `rank_2k_grouped.h:468`; whether the K-splitting branch runs is undefined | `rank_2k_grouped.h:326-338` |
| `Rank2KUniversal`/`SymmUniversal` in `kBatched`/`kArray` | A/B stay at batch 0 while C/D select the batch | `rank_2k_universal.h:394-403`, `:535-541`; `symm_universal.h:380-389`, `:620-627` |
| `GemmLayernormMainloopFusion` in `kBatched`/`kArray` | var/mean/gamma/beta stay at batch 0 (their batch strides are never applied) | `gemm_layernorm_mainloop_fusion.h:590-607`, `:643-660` |
| Zero `batch_stride_D` with `kGemmSplitKParallel` | Zero-byte workspace and all K slices write the same D region | `gemm/device/gemm_universal_base.h:167-174`; `gemm/kernel/gemm_universal.h:620-622` |
| `Gemm` with a caller-supplied `grid.k` larger than `ceil(K/gemm_k_size)` | Per-tile iteration count at `:236` goes negative; the Mma is skipped but the epilogue still runs | `gemm/kernel/gemm.h:231-236`, `:276-279` |
| 32-lane kernel launched with a 64-lane `Mma` (or vice versa) | Fragment/iterator ownership differs from the lane mapping; silent wrong answer | see the 32-lane list in section 7 item 15 |
| Including `grouped_problem_visitor.h` | Duplicate `ProblemInfo` constructors (`MCTLASS_DEVICE` + host-only pair); possible redefinition, mxcc acceptance unverified | `grouped_problem_visitor.h:69-81` |

## 7. Empty, no-op, dead, and broken pieces

Ordered by severity for an operator author:

1. **`MacaGemm` has no `operator()` and no usable epilogue state**
   (`maca_gemm.h:28-106`). Five `default_*` factories return it as
   `GemmKernel`; they are carriers, not kernels.
2. **`MacaMaskedGroupedGemm` never runs its epilogue** in this file: the
   `Epilogue` object is constructed at `:393-398`, but the only epilogue call
   is commented out (`:367-376`). The class therefore cannot store results
   through the epilogue path as written.
3. **`GemmUniversal`'s Maca specialization disables serial split-K
   synchronization** (`:1291`, `:1341`, `:1354-1368`).
4. **`grouped_problem_visitor.h` declares `ProblemInfo` constructors twice**
   (`:69-81`), once `MCTLASS_DEVICE` and once host-only ("Add HOST function for
   MACA"). Whether mxcc accepts the pair as distinct overloads is unverified; if it
   does not, any TU including the header fails to build. The grouped path cannot be
   assumed to build.
5. **`Rank2KGrouped` split-K offsets use `problem_size.k()` as the slice
   size** (`:471-476`), which would overrun for `grid.k() > 1`. With the shipped
   visitor the branch is dead: `threadblock_offset()` always returns `k == 0`
   (`rank_2k_grouped_problem_visitor.h:358`) and `grid_shape()` returns `z == 1`
   (`grouped_problem_visitor.h:140`). It is a real defect only for a custom visitor
   that returns `k > 0`.
6. **`GemmWithKReduction` workspace sizing/offset mismatch**
   (`batch_stride_D` at `:287` vs `batch_stride_gemm_k_reduction` at `:425`),
   and `Params::update()` does not re-apply the split-K workspace juggling
   (`:294-315`).
7. **Uninitialized members**: `RankKUniversal::Arguments` self-initializes `ldb`
   (`:160`); `Rank2KUniversal` and `SymmUniversal` omit `batch_stride_B`
   (`:177` in both); `GemmLayernormMainloopFusion::Params()` omits
   `batch_stride_gamma/beta` (`:374-379`); `GemmBatched::Params()` initializes only
   `swizzle_log_tile` (`:91-92`); `Rank2KGrouped::Params(Arguments const&, ...)`
   initializes neither `mode` nor `batch_count` (`:326-338`) even though `operator()`
   reads `params.mode` (`:468-469`); `GemmGrouped::Arguments` and
   `Rank2KGrouped::Arguments` default ctors leave `problem_sizes` uninitialized
   (`gemm_grouped.h:161-173`, `rank_2k_grouped.h:227-242`).
8. **`Gemv::Arguments::update` self-assigns `ref_A`** (`:182`), so a pointer
   update leaves A unchanged.
9. **`MacaGemmGrouped::Arguments` constructors are annotated
   `MCTLASS_HOST_DEVICE` while using `std::vector` and `mcMemcpy`** (`:99`,
   `:190`), and the constructor
   dereferences `host_problem_sizes` without a null check (`:158-171`).
10. **`MacaGemmUniversal` ignores `mode`, batch strides, and `ptr_D`**
    (`:439-492`); it is not a universal kernel despite the name.
11. **`MacaMaskedGroupedGemm::Params()` initializes `mask(mask)`** from itself
    (`:197`).
12. **`GemmWithFusedEpilogue` trace statements name a nonexistent
    `ptr_Reduction`** (`:188`, `:316`, `:348`); latent unless host tracing is
    enabled.
13. **Dead parameters**: `TrmmUniversal`'s `DiagType_` (`:78`) is never read;
    `DefaultRankK`'s `BlasMode_` is hardcoded to symmetric (`default_rank_k.h:175/178`);
    `GemmPlanarComplexArray`'s `batch_stride_D` is marked unused (`:145`);
    `MacaGemmMoe::mode` is never read; `MacaContiguousGemmGrouped`'s `lda..ldd`
    are never read.
14. **Dead files in this snapshot**: `GemmWithFusedEpilogue`,
    `GemmWithKReduction`, `DefaultGemmWithBroadcast`, `DefaultGemmWithReduction`,
    `GemmGroupedSoftmaxMainloopFusion`, `GemmPlanarComplex*` have no consumer
    chain that reaches a device or frontend header.
15. **32-lane leftovers in otherwise 64-lane ports**: `GemmSplitKParallel`
    (`:64`), `GemmArray` (`:64`), `GemmBatched` (`:64`), `GemmWithKReduction`
    (`:95`), `GemmGroupedSoftmaxMainloopFusion` (`:118`),
    `GemmLayernormMainloopFusion` (`:97`), `GemmPlanarComplexArray` (`:80`),
    `SparseGemm` (`:75`), `Gemv` (`:82`, 32 threads/block),
    `GemmPipelined` (`:114-115`), `GemmGrouped`'s visitor
    `kThreadsPerWarp=32` (`grouped_problem_visitor.h:223`).
16. **Disabled MACA fast path** in `thread/mma_sm50.h:146-221` (`#if 0`),
    including the `__TLASS_ARCH__`/`__MACA_ARCH__ >= 860` float 2x2 zigzag
    variant.
17. **`DefaultGemmWithKReduction` silently flips `ReduceKForA`** for
    non-row-major C (`default_gemm_with_k_reduction.h:118`) instead of
    rejecting the configuration.
18. **Dead fields/constants added by this slice's files**: `USESEMAPHORE`
    (`gemm_universal.h:50`); `kSplitKAlignment` in `gemm_universal.h:101`/`:778`,
    `gemm_layernorm_mainloop_fusion.h:100`, `gemm_planar_complex_array.h:83-85`,
    `rank_k_universal.h:97`; `Rank2KGrouped::block_idx` (`rank_2k_grouped.h:580`,
    `:648`); `Rank2KGrouped::batch_count` (never read);
    `Rank2KUniversal`/`SymmUniversal` `batch_stride_A/B` (never read);
    `RankKUniversal::ldb` (`rank_k_universal.h:160`);
    `GemmPlanarComplexArray::mode` (`:151-166`, never read);
    `GemmPlanarComplexArray::batch_stride_D` (`:145`, marked unused);
    `GemmLayernormMainloopFusion` `batch_stride_var/mean/gamma/beta` (stored, never
    applied); `SparseGemm::Params::gemm_k_iterations` (`sparse_gemm.h:94`, computed
    `:131-134`, never read); `TrmmUniversal::DiagType_` (`trmm_universal.h:78`).
    `SPLIT_K_ENABLED` (`gemm_with_fused_epilogue.h:440`) is `#define`d inside the class
    and never `#undef`ed, so it leaks to the rest of the TU.
19. **Uninitialized state in kernels**: `Rank2KGrouped::Params` `mode`/`batch_count`
    (`rank_2k_grouped.h:326-338`); `GemmBatched::Params` default ctor
    (`gemm_batched.h:91-92`); `GemmGrouped`/`Rank2KGrouped` Arguments `problem_sizes`
    (`gemm_grouped.h:161-173`, `rank_2k_grouped.h:227-242`); `GemmArray::Params::stride_D`
    (`gemm_array.h:79`, initialized in neither ctor, never read).
20. **Visitor workspace assumptions**: `GroupedProblemVisitor<kHostPrecompute>`
    casts `params.workspace` with `reinterpret_cast` and no null check, then prefetches
    from it (`grouped_problem_visitor.h:406`, `:481`); its host precompute
    layout uses the host `block_count` (`:467`) while the device prefetch uses
    `ceil(tile_count/gridDim.x)` (`:408`), so the two must be equal.

## 8. Consumer map and dead-in-snapshot summary

| Consumer layer | Kernels it can instantiate | Evidence |
|---|---|---|
| `gemm/device/` (Base API) | `Gemm`, `GemmUniversal` (+ Maca specialization), `GemmArray`, `GemmBatched`, `GemmSplitKParallel`, `SparseGemm`, `RankKUniversal`, `Rank2KUniversal`, `SymmUniversal`, `TrmmUniversal`, `GemmLayernormMainloopFusion`, `Gemv` (generic), `MacaGemmUniversal`, `MacaGemmGrouped`, `MacaGemmMoe`; `GemmGrouped` and `Rank2KGrouped` only as generic wrappers that need a caller-supplied grouped kernel | `device/*.h` typedefs (`gemm.h:264`, `gemm_universal.h:134/182`, `gemm_array.h:271`, `gemm_batched.h:271`, `gemm_splitk_parallel.h:154`, `gemm_sparse.h:255`, `rank_k.h`, `rank_2k.h`, `symm.h`, `trmm.h`, `gemm_layernorm_mainloop_fusion.h:124/166`, `maca_gemm_universal.h:109/159`, `maca_gemm_grouped.h:92/115`, `maca_gemm_moe_adapter.h`; `device/gemm_grouped.h:50`, `device/rank_2k_grouped.h:50`, `device/base_grouped.h:109/195-197`) |
| `frontend_op/` (MCTLASSEx) | `MacaGemmUniversal` (both specializations), `MacaGemmGrouped`, `MacaContiguousGemmGrouped` (both), `MacaGemmMoe` via `MacaDefaultGemm*` | `frontend_op/gemm_config.h:74/101`, `:290`, `:374/397`; `frontend_op/gemm_group_config.h:151/249`; `frontend_op/mctlass_moe_gemm.h`, `mctlass_contiguous_grouped_gemm.h`, `mctlass_gemm_scale.h` |
| External (mcoplib snapshot) | `MacaDefaultMaskedGroupedGemm` (therefore `MacaMaskedGroupedGemm`, `MacaDefaultMaskedGemm`) | `op/sglang/include/gemm_tn_configure.h:68-95`; the file is not included by any `.cu` (per `doc-mcoplib-gemm-tn-configure`) |
| No instantiation found in-tree (public API surface only) | `GemmGroupedProblemVisitor` (reached only via `GemmGrouped`), `GemmGroupedSoftmaxMainloopFusion`, `GemmWithFusedEpilogue`, `GemmWithKReduction`, `GemmPlanarComplex`, `GemmPlanarComplexArray`, `GemvBatchedStrided` (`__global__` templates), `DefaultGemmWithBroadcast`, `DefaultGemmWithReduction`, `DefaultGemmWithKReduction`, `DefaultGemmPlanarComplexUniversal`, `DefaultGemmGroupedSoftmaxMainloopFusion`, `DefaultGemv` | grep over `/opt/maca/include`; "no instantiation" is not "removed" |

Reading the table: `device-reachable` means a device header names the kernel,
so it compiles if that device API is instantiated. It does **not** mean the
selected Mma specialization is numerically correct. The only executed
evidence in this Wiki for the generic Base path is negative
(`exp-c500-mctlass-base-gemm-mismatch`: `device::Gemm` with Sm80 TensorOp
compiled, `can_implement` returned 0, and output was incomplete except C[0,0]).

## 9. MACA vs public/CUTLASS boundary

- **Same files, same lines.** The 53 public kernel headers and the SDK's
  non-Maca 53 are the same code; `gemm_grouped.h` has a whitespace-only diff.
  Every public line number in this page is valid for the SDK copy.
- **Shared vocabulary header differs.** `gemm/gemm.h` (outside the 53-header kernel
  directory) is not byte-identical: public 2.20.2 defines five `GemmUniversalMode` values
  at public `include/mctlass/gemm/gemm.h:404-410`; SDK 3.8.2.6 inserts the SDK-only
  `kGroupedContiguous` and `kGemmQuantB` before `kInvalid` at SDK `:404-412`. The kernel
  and thread headers remain identical as stated above; do not attach those two SDK-only
  enumerators to a public locator.
- **SDK-only surface.** The 16 `maca_*.h` files plus `device/maca_*` and
  `frontend_op/*` are absent from public `3d125cdd`. They are the only place
  where the production MCTLASSEx path is defined.
- **NVIDIA lineage retained.** `gemm/thread/mma_sm50.h`, `mma_sm60.h`,
  `mma_sm61.h` are NVIDIA FFMA/HFMA2/IDP4A tactics; the `__MACA_ARCH__` branch
  in `mma_sm50.h` is disabled. `Sm70`/`Sm75`/`Sm80` are template tags, not
  MetaX chips, and several `default_*` specializations are keyed only on
  `arch::Sm80`.
- **MACA port edits are visible as warp-width changes.** The port moved
  `Gemm`, `GemmUniversal`, `GemmGrouped`, `RankK/2K`, `Symm`, `Trmm`,
  `GemmPlanarComplex` and `MacaGemmUniversal` to 64-lane indexing,
  but left `GemmSplitKParallel`, `GemmArray`, `GemmBatched`,
  `GemmWithKReduction`, `GemmGroupedSoftmaxMainloopFusion`,
  `GemmLayernormMainloopFusion`, `GemmPlanarComplexArray`, `SparseGemm`,
  `GemmPipelined`, and the visitors at 32. Treat warp width as a per-file
  property.
- **Maca kernels are not built on the generic `GemmUniversal`.** They use
  direct-store epilogues (`maca_epilogue_direct_store`) and their own
  threadblock Mma cores (`MacaMmaMultistage`). Their `Params` largely carry
  legacy universal fields (mode, lda..ldd, batch strides) that the kernels do
  not read.
- **Header-only verification.** No launch, benchmark, or numeric test was run
  for this catalog. Statements about race conditions, overruns, and no-op
  epilogues are source-reading conclusions; each names the exact lines so a
  disassembly or device run can confirm or refute it.

### Vendored flashattn copy (third artifact, not public 2.20.2 or SDK)

The flashattn repo vendors a third mcTlass tree at
`/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/mctlass/include/mctlass/gemm`
(pin `8f279843ce18cb5c1c9e695267e28060d0b6273c`, branch `2.25.2`; bundled
code/README version 2.6.3; no `version.h`; include root exported at
`CMakeLists.txt:152`). All 92
`gemm/{device,kernel}` files were read in full (42,804 lines; deep3 reader A2).
Every locator in this subsection is from that tree and must not be reused for a
public/SDK row; kernel filenames below are under `gemm/kernel/` unless another
directory is named.

- **Header census.** 24 device + 68 kernel headers (61 `.h` + 7 `.hpp`) versus
  19 + 53 in public 2.20.2. Of the 72 common device+kernel files, 21 are
  byte-identical and 51 differ (4/19 device and 17/53 kernel headers identical),
  so the `P`/`both` markings above do not transfer to this copy.
- **Added kernel headers (15).** `ell_gemm.h`, `sparse_gemm_row_broadcast.h`,
  `default_ell_gemm.h`, `default_gemm_sparse_row_broadcast.h`,
  `default_gemm_streamk_with_broadcast.h`, `gemm_streamk_with_fused_epilogue.h`,
  `gemm_universal_streamk.h`, `gemm_universal.hpp`, `params_universal_base.h`,
  `sm70_gemm.hpp`, the four `sm90_gemm_tma*.hpp`, and `sm90_tile_scheduler.hpp`
  (verified by directory diff). The five matching device additions are listed in
  `api-mctlass-device-gemm`.
- **Sm90 2.x factories without an Sm90 threadblock core.** Nine `default_*`
  factories contain `arch::Sm90` specializations - `default_gemm.h:144-217`,
  `default_gemm_complex.h:158-178`, `default_rank_2k.h:162-200`,
  `default_rank_k.h:150-178`, `default_rank_k_complex.h:189-215,250-288`,
  `default_symm.h:167-220`, `default_symm_complex.h:249-304,343-403`,
  `default_trmm.h:168-193`, `default_trmm_complex.h:167-189` - but no
  `gemm/threadblock/default_mma*.h` file in this tree mentions `Sm90` (grep
  returns zero). Instantiating one is therefore a compile-time incomplete-type
  failure (inferred from the verified absence; not build-tested).
  `device/default_gemm_configuration.h` likewise defines Sm90 configuration only
  for `double` (`:766-784`) and `complex<double>` (`:786-809`), so half/bf16/int8
  Sm90 default configurations do not exist.
- **Warp-width split in this copy.** 32-lane `kThreadCount = 32 * WarpCount`
  sites: `kernel/ell_gemm.h:72,457`, `gemm_array.h:64`, `gemm_batched.h:64`,
  `gemm_splitk_parallel.h:64`, `gemm_planar_complex.h:81`,
  `gemm_planar_complex_array.h:81`, `gemm_universal_streamk.h:101`,
  `gemm_streamk_with_fused_epilogue.h:105,1291`, `gemm_with_k_reduction.h:97`,
  `gemm_with_fused_epilogue.h:837` (single-source specialization only),
  `gemm_grouped_softmax_mainloop_fusion.h:118`,
  `gemm_layernorm_mainloop_fusion.h:98`, `sparse_gemm.h:75`,
  `sparse_gemm_row_broadcast.h:75`. Patched to `64 * WarpCount` with the
  commented 32 line retained: `gemm.h:69-70`, `gemm_grouped.h:116`,
  `gemm_universal.h:106`, `gemm_with_fused_epilogue.h:102` (two-source),
  `rank_2k_universal.h:108-109`, `rank_2k_grouped.h:180-181`,
  `rank_k_universal.h:93-94`, `symm_universal.h:108-109`,
  `trmm_universal.h:97`. This split differs from the public/SDK list in §9
  above (e.g. flashattn `gemm_planar_complex.h:81` is 32-lane while public 2.20.2
  uses 64-lane waves). `gemm_splitk_parallel.h:64` (32*) versus `:190`
  (`warp_idx = threadIdx.x / 64`) is self-inconsistent. If a 32* class were
  instantiated while its Mma/Epilogue targets 64-thread blocks
  (`WarpSize::value = 64` at `gemm/warp/mma.h:49-52`; `DefaultMmaCore` uses
  `WarpCount * kWarpSize` at `threadblock/default_mma_core_sm80.h:136`), half
  the warp tiles would never execute; none of these paths is instantiated by
  flashattn at this pin (latent; inferred).
- **32-lane visitor inside 64-lane kernels.** `grouped_problem_visitor.h:219`
  sets `kThreadsPerWarp = 32` and `:280` computes `lane_idx = threadIdx.x % 32`,
  with all-ones `__shfl_sync` at `:248,255,303,321`, `__shfl_up_sync` at
  `:296` and `__ballot_sync` at `:313`; stream-K broadcasts also use
  `__shfl_sync(0xffffffff, threadIdx.x / 64, 0)`
  (`gemm_universal_streamk.h:1149`). On a 64-lane wave an all-ones 32-bit mask
  names only lanes 0-31; whether MACA's builtin enforces CUDA-style mask
  participation is unverified (open question; no device probe in the audit).
  If it does, lanes 32-63 are undefined in those calls (inferred).
- **3.x TMA headers are cargo.** `gemm_universal.hpp:68-73` includes only
  `sm70_gemm.hpp`; the four `sm90_gemm_tma*` includes are commented out under
  `// TODO(qili)`, and nothing else includes them. Those four Hopper kernels are
  parsed only if included, so they are dead in this tree; their 2.x factory
  counterparts are the uninstantiable Sm90 set above.
- **Exported but dead.** No flashattn source outside the vendored tree includes
  any `mctlass/gemm/device/*` or `mctlass/gemm/kernel/*` path (grep over the repo
  excluding `csrc/mctlass/include`). Consumer includes are
  `<mctlass/mctlass.h>`, `<mctlass/array.h>`, `<mctlass/numeric_types.h>`,
  `<mctlass/numeric_conversion.h>`, plus `detail/dependent_false.hpp` and
  `arch/memory_sm75.h`; none reaches the device/kernel directories. The whole
  92-file slice is therefore unreachable from flashattn at this pin, independent
  of the defects catalogued above.

### Vendored FlashMLA copy (@ b246af19)

The FlashMLA repo vendors another mcTlass tree at
`/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/mctlass/include/mctlass/gemm`
(pin `b246af19465084b1a97d4de480c3ea0c1b356e4c`; no `version.h`; CuTe-era).
Deep3 reader F2 read all 92 `gemm/{device,kernel}` files (24 device + 68 kernel,
42,785 lines). Every locator in this subsection is FlashMLA-only; it must not
be mixed with the public/SDK `P` rows above, the flashattn subsection, or the
McFlashInfer subsection below.

**92-file census (sha256; re-verified for this edit).**

| Comparison | Identical | Changed | Absent |
|---|---|---|---|
| FlashMLA vs public `3d125cdd` | 19 | 53 | 20 |
| FlashMLA vs SDK 3.8.2.6 | 19 | 53 | 20 |
| public vs SDK, 72 shared paths | 71 | 1 (`kernel/gemm_grouped.h`, whitespace-only) | 0 |
| FlashMLA vs flashattn `8f27984` and McFlashInfer `4d23f89` | 87 | 5 | 0 |

The 20 absent paths are the same set that McFlashInfer adds (five device
wrappers and 15 kernel headers, listed exactly in the McFlashInfer census
below). The five vendor-vendor exceptions are
`device/gemm_splitk_parallel.h`, `kernel/gemm_universal.hpp`,
`kernel/gemv_batched_strided.h`, `kernel/grouped_problem_visitor.h` and
`kernel/rank_2k_grouped.h`. This is a different census from the flashattn one
above (21 of 72 common files identical); do not carry either number across
copies.

- **No `Maca*` type exists in this slice.** Case-sensitive `Maca` count over the
  92 files is 0. MACA appears only as `mc*` runtime aliases
  (`device/gemm_universal_base.h:123-178`), `__MACACC_RTC__`
  (`device/gemm_universal_base.h:39`; `kernel/grouped_problem_visitor.h:427`),
  `__MACA_ARCH_FEAT_SM90_ALL` (`kernel/sm90_gemm_tma.hpp:226`;
  `..._warpspecialized.hpp:234`; `..._cooperative.hpp:254`;
  `..._pingpong.hpp:262`) and MACA comments
  (`kernel/grouped_problem_visitor.h:72,79`). `__MACA_ARCH__` itself never
  occurs. The public §1 row "GemmUniversal Maca-layout specialization" has no
  counterpart here: vendor `kernel/gemm_universal.h` is 698 lines with 0 `Maca`
  tokens.

**Warp-width census (from the `kThreadCount` declarations).**

| Width | Sites |
|---|---|
| `64 * WarpCount::kCount` (9 class sites) | `kernel/gemm.h:70`, `gemm_grouped.h:116`, `gemm_universal.h:106`, `gemm_with_fused_epilogue.h:102` (two-source), `rank_2k_grouped.h:181`, `rank_2k_universal.h:109`, `rank_k_universal.h:94`, `symm_universal.h:109`, `trmm_universal.h:97` |
| `32 * WarpCount::kCount` (15 files, 18 sites) | `kernel/ell_gemm.h:72,457`, `gemm_array.h:64`, `gemm_batched.h:64`, `gemm_grouped_softmax_mainloop_fusion.h:118`, `gemm_layernorm_mainloop_fusion.h:98`, `gemm_planar_complex.h:81`, `gemm_planar_complex_array.h:81`, `gemm_splitk_parallel.h:64`, `gemm_streamk_with_fused_epilogue.h:105,1291`, `gemm_universal_streamk.h:101`, `gemm_with_fused_epilogue.h:837` (one-source), `gemm_with_k_reduction.h:97`, `sparse_gemm.h:75`, `sparse_gemm_row_broadcast.h:75` |

Every 32-lane class still indexes 64-lane waves: `threadIdx.x % 64` at
`gemm_array.h:198`, `gemm_batched.h:209`, `ell_gemm.h:238,623`,
`gemm_splitk_parallel.h:191`, `gemm_streamk_with_fused_epilogue.h:1234,2382`,
`gemm_universal_streamk.h:1150`, `gemm_with_fused_epilogue.h:520,1240`,
`sparse_gemm.h:281`, `gemm_planar_complex.h:538`,
`gemm_layernorm_mainloop_fusion.h:633`, `gemm_with_k_reduction.h:515`,
`gemm_planar_complex_array.h:470`; several also compute
`warp_idx = threadIdx.x / 64` (`gemm_splitk_parallel.h:190`,
`gemm_universal_streamk.h:1149`, `gemm_streamk_with_fused_epilogue.h:1233,2381`).
StreamK's `BlockStripedReduce<kThreadCount, ...>` is therefore 32-lane-striped
(`gemm_universal_streamk.h:110`; `gemm_streamk_with_fused_epilogue.h:114,1300`),
and the warp-id broadcast uses a 32-bit mask on a 64-lane wave:
`__shfl_sync(0xffffffff, threadIdx.x / 64, 0)` at
`gemm_universal_streamk.h:1149` and
`gemm_streamk_with_fused_epilogue.h:1233,2381`. The visitor is 32-lane inside
64-thread grouped blocks: `kThreadsPerWarp = 32`
(`grouped_problem_visitor.h:219`), `lane_idx = threadIdx.x % 32` (`:280`),
all-ones `__shfl_sync` at `:248,255,303,321`, `__shfl_up_sync` at `:296`,
`__ballot_sync` at `:313`. Gemv row-major uses a 32-wide
`__shfl_xor_sync(0xFFFFFFFF, ..., 32)` (`kernel/gemv.h:611-612`).

Whether a 32-lane class under-launches (if `Mma::WarpCount` counts 64-thread
waves) or a 64-lane class over-launches (if it counts 32-thread waves) is
**open**: it depends on `Mma::WarpCount` semantics, and no launch was compiled
or run. The surrounding tree fixes `NumThreadsPerWarp = 64`
(`mctlass/mctlass.h:202`) and divides by it in `canonical_warp_idx()`
(`:222-235`); if that is authoritative, the 32-lane classes leave half the
block's threads without a warp tile, and their StreamK reduction stripes are
half-width.

**Vendor defects and regressions.**

| Defect | FlashMLA locator | Status |
|---|---|---|
| `ProblemInfo()` and `ProblemInfo(int,int)` are each defined twice ("Add HOST function for MACA"), once `MCTLASS_DEVICE` and once host-only | `kernel/grouped_problem_visitor.h:69-81` | Possible redefinition if compiled (mxcc-unverified); included by `gemm_grouped_problem_visitor.h:41` and `rank_2k_grouped_problem_visitor.h:168`, but no FlashMLA TU reaches the grouped factories. Also present in public/SDK, so not vendor-only. |
| `Arguments` value ctor omits `batch_stride_B` | `kernel/rank_2k_universal.h:177`; `kernel/symm_universal.h:177` | Indeterminate member, but this copy's `operator()` never reads `batch_stride_A/B`: the mode branches advance only C/D (`rank_2k_universal.h:528-540`, `:682-692`; `symm_universal.h:618-625`), so the omission is latent state rather than a wrong-address path. F2's cited "usage" lines are the C/D advances. |
| `ldb(ldb)` self-initialization with no `ldb` parameter | `kernel/rank_k_universal.h:160` | Indeterminate self-read; `Params` maps B to A's stride anyway. |
| `Arguments::update` self-assigns `ref_A` | `kernel/gemv.h:250`, `:483` | A pointer update is silently ignored. |
| `SPLIT_K_ENABLED` defined inside both class bodies and never undefined | `kernel/gemm_with_fused_epilogue.h:438`, `:1158` | Macro leaks to the rest of the TU. |
| `GemmPlanarComplexArray` value ctor reads inherited `mode`/`batch_stride_D` before base construction; default ctor leaves `mode = kGemm` | `kernel/gemm_planar_complex_array.h:185`; default ctor `:146-158`; base members `params_universal_base.h:59,63`; base default `:69-73` | Vendor-lineage regression, **not a compile error**: the mem-initializer is valid C++ but feeds the base from inherited members before they are constructed, so the base gets indeterminate values (R2's reduced case compiled with a warning; not recompiled here). Public/SDK set `mode(GemmUniversalMode::kArray)` at `kernel/gemm_planar_complex_array.h:152,193`. Included by `default_gemm_planar_complex_universal.h:52`, so an external user gets indeterminate base state and defaults to `kGemm` instead of `kArray`. The §1 `GemmPlanarComplexArray` row (P tree) does not describe this copy. |

**Serial split-K fence variance.**

| Explicit `__threadfence()` | FlashMLA locator |
|---|---|
| sparse GEMM, after wait and before release | `kernel/sparse_gemm.h:367`, `:390` |
| SYMM | `kernel/symm_universal.h:661` |
| TRMM | `kernel/trmm_universal.h:560` |
| Rank2K | `kernel/rank_2k_universal.h:581`, `:733` |
| RankK | `kernel/rank_k_universal.h:528` |
| planar complex, after wait | `kernel/gemm_planar_complex.h:681` |

No explicit fence appears in the classic serial path `kernel/gemm.h:301-372`,
the primary `kernel/gemm_universal.h:652-688`, or ELL
`kernel/ell_gemm.h:365-436`; the StreamK and fused-epilogue variants use the
`Barrier` protocol instead. These nine kernel files are in the 87/92
vendor-identical set, so the flashattn `8f27984` and McFlashInfer `4d23f89`
copies carry the same fence sites at the same lines.

**Reachability and 3.x cargo.** No file under FlashMLA `csrc/` outside
`csrc/mctlass` includes any `mctlass/gemm/device/*` or
`mctlass/gemm/kernel/*` header (grep returns 0), so the subtree is dormant at
this pin and every defect above is latent. `kernel/gemm_universal.hpp:68`
includes only `sm70_gemm.hpp`, and no header includes the four sm90 TMA
kernels; those files are gated by `__MACA_ARCH_FEAT_SM90_ALL` and
print-and-return without it (`kernel/sm90_gemm_tma.hpp:226-230` and the three
warp-specialized variants).

### Vendored McFlashInfer copy (@ 4d23f89)

McFlashInfer vendors an mcTlass tree at
`/mnt2/kezengxiang/inference/kerenl/McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm`
(pin `4d23f89fab846c48f40dc096a90fcb2b3ea3e006`; no `version.h`). Deep3 reader
I1b read the same 92 paths (24 device + 68 kernel, 42,804 lines). Every locator
here is McFlashInfer-only.

**Census (sha256; re-verified).**

| Comparison | Identical | Changed | Added |
|---|---|---|---|
| McFlashInfer vs public `3d125cdd` | 21 | 51 | 20 |
| McFlashInfer vs SDK 3.8.2.6 | 21 | 51 | 20 |
| public vs SDK, 72 shared paths | 71 | 1 (`kernel/gemm_grouped.h`, whitespace-only) | 0 |

The 21 identical paths are device `{gemm_grouped, gemm_sparse,
gemm_splitk_parallel, rank_2k_grouped}` and kernel `{default_gemm_grouped,
default_gemm_grouped_softmax_mainloop_fusion,
default_gemm_layernorm_mainloop_fusion,
default_gemm_planar_complex_universal, default_gemm_sparse,
default_gemm_splitk_parallel, default_gemv, default_rank_2k_complex,
default_rank_2k_grouped, default_rank_2k_universal, default_rank_k_universal,
default_symm_universal, default_trmm_universal, gemm_params,
gemm_transpose_operands, gemv_batched_strided, rank_2k_transpose_operands}`.
The 20 added paths are the five device wrappers (`ell_gemm.h`,
`gemm_sparse_row_broadcast.h`, `gemm_universal_with_broadcast.h`,
`gemm_universal_streamk_with_broadcast.h`, `gemm_with_k_reduction.h`) and 15
kernel headers (`default_ell_gemm.h`,
`default_gemm_sparse_row_broadcast.h`,
`default_gemm_streamk_with_broadcast.h`, `ell_gemm.h`,
`gemm_streamk_with_fused_epilogue.h`, `gemm_universal.hpp`,
`gemm_universal_streamk.h`, `params_universal_base.h`, `sm70_gemm.hpp`, the
four `sm90_gemm_tma*` kernels, `sm90_tile_scheduler.hpp`,
`sparse_gemm_row_broadcast.h`). Do not conflate with the FlashMLA census
(19/53/20): McFlashInfer is public-identical on
`device/gemm_splitk_parallel.h` and `kernel/gemv_batched_strided.h`, which
FlashMLA changes; the two vendor copies are otherwise 87/92 byte-identical
(same five exceptions as the FlashMLA subsection).

- **3.x structural deadness.** `kernel/gemm_universal.hpp:68-73` includes only
  `sm70_gemm.hpp`; the four `sm90_gemm_tma*` includes are commented out under
  `// TODO(qili)`, so the four TMA kernels and `sm90_tile_scheduler.hpp` stay
  outside the include closure. The scheduler embeds NVIDIA GH100 assumptions
  (`kernel/sm90_tile_scheduler.hpp:156-165`: 8 GPCs, 18 SMs per GPC, 144 SMs).
  The FlashMLA copy differs here (68-line `gemm_universal.hpp`, `:68` only, no
  commented block), so this locator does not transfer.
- **Live grouped path.** `include/flashinfer/gemm/group_gemm.cuh:62-101`
  instantiates `DefaultGemmGrouped<DType, RowMajor, WEIGHT_LAYOUT, Sm80,
  128x128x32, 64x64x32, 16x8x16,
  LinearCombination<DType,8,float,float>,
  GemmBatchedIdentityThreadblockSwizzle, NUM_STAGES>`, picking 4 stages when
  `smem_limit_per_sm >= 147968` else 2 (`:39-46`), then builds
  `device::GemmGrouped` with `threadblock_count=4` and calls
  `initialize(args, nullptr, stream)` / `run(stream)` (`:87-101`). Kernel
  `kernel/gemm_grouped.h:116` launches `64 * WarpCount::kCount` threads while
  the visitor keeps 32-lane groups
  (`kernel/grouped_problem_visitor.h:219`, `:248`, `:255`, `:296`, `:303`,
  `:313`). Whether one 64-lane hardware warp executes two 32-lane visitor
  groups correctly is **open** (no run record).
- **No public/SDK Maca mainloop specialization.** Vendor
  `kernel/gemm_universal.h` is 698 lines with 0 `Maca` tokens; the public/SDK
  file is 1378 lines and specializes on `Maca*Multiplicand` layouts (the §1
  row above). The live grouped path therefore uses generic threadblock mainloop
  templates plus warp-level Maca iterators, not the public/SDK Maca mainloop.
- **Line-level defects shared with FlashMLA.** The five defect rows in the
  FlashMLA table above also hold at the same lines here (re-opened at the
  McFlashInfer pin), including the row in `grouped_problem_visitor.h`, which is
  one of the files that differs between the vendor copies: duplicate ctors
  `kernel/grouped_problem_visitor.h:69-81`; missing `batch_stride_B`
  `kernel/rank_2k_universal.h:177` and `kernel/symm_universal.h:177`;
  self-`ldb` `kernel/rank_k_universal.h:160`; Gemv self-assign
  `kernel/gemv.h:250,483`; `SPLIT_K_ENABLED`
  `kernel/gemm_with_fused_epilogue.h:438,1158`. The planar-complex-array
  regression is also present at `kernel/gemm_planar_complex_array.h:185`.
- **Compilability and runtime reach.** `include/flashinfer/cutlass_utils.cuh:30-43`
  includes `kernel/gemm_universal.hpp` and eight `mctlass/util/*` headers
  (`:36-43`); the vendor tree has no `mctlass/util/` and SDK 3.8.2.6 has no
  `util/packed_stride.hpp`, so the pinned TU cannot compile from the repo roots
  alone (source-reported; no build). `flashinfer/gemm.py:536-591` dispatches
  only `sm90` and `sm80` (per-segment `torch.mm`), so the mcTlass group-GEMM
  path is runtime-unreached in the main Python API. Device-side arity traps for
  this copy are listed in `api-mctlass-device-gemm`.

## 10. Evidence locators

- Public tree: `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/gemm/kernel/`
  (53 files) and `.../gemm/thread/` (4 files), commit
  `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`.
- flashattn vendored tree: `.../flashattn/csrc/mctlass/include/mctlass/gemm/kernel/`
  (68 files: 61 `.h` + 7 `.hpp`) and `.../gemm/device/` (24 `.h`), pin
  `8f279843ce18cb5c1c9e695267e28060d0b6273c`; 42,804 lines over the 92
  device+kernel files. Flashattn-only locators in §9 refer to this tree.
- FlashMLA vendored tree: `.../FlashMLA/csrc/mctlass/include/mctlass/gemm/kernel/`
  (68 files: 61 `.h` + 7 `.hpp`) and `.../gemm/device/` (24 `.h`), pin
  `b246af19465084b1a97d4de480c3ea0c1b356e4c`; 42,785 lines over the 92
  device+kernel files. FlashMLA-only locators in §9 refer to this tree.
- McFlashInfer vendored tree:
  `.../McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm/kernel/` (68 files:
  61 `.h` + 7 `.hpp`) and `.../gemm/device/` (24 `.h`), pin
  `4d23f89fab846c48f40dc096a90fcb2b3ea3e006`; 42,804 lines over the 92
  device+kernel files. McFlashInfer-only locators in §9 refer to this tree.
- SDK tree: `/opt/maca/include/mctlass/gemm/kernel/` (69 files) and
  `.../gemm/thread/` (4 files), MCTLASS 2.10.0, MACA 3.8.2.6.
- Device mappings: `/opt/maca/include/mctlass/gemm/device/gemm.h:264`,
  `gemm_universal.h:134/182`, `gemm_array.h:271`, `gemm_batched.h:271`,
  `gemm_splitk_parallel.h:154`, `gemm_sparse.h:255`,
  `gemm_layernorm_mainloop_fusion.h:124/166`,
  `maca_gemm_universal.h:109/159`, `maca_gemm_grouped.h:92/115`.
- Frontend instantiation: `/opt/maca/include/mctlass/frontend_op/gemm_config.h:74`,
  `:290`, `:374`, `:397`; `gemm_group_config.h:151`, `:249`.
- External consumer config: `/mnt2/kezengxiang/inference/kerenl/mcoplib/op/sglang/include/gemm_tn_configure.h:68-95`.
- Key source anchors: `maca_gemm.h:28-106` (stub);
  `maca_gemm_universal.h:450-492` (launch mapping and C-only store);
  `maca_gemm_universal.h:952-959` (quant scale path);
  `maca_gemm_grouped.h:330-391` (64-lane grouped launch);
  `maca_contiguous_grouped_gemm.h:311-362`, `:664-719`;
  `maca_gemm_moe.h:204-254`; `maca_masked_grouped_gemm.h:321-415`;
  `gemm_universal.h:1284-1368` (disabled semaphores);
  `grouped_problem_visitor.h:69-81` (duplicate constructors).

## 11. Verbatim anchor

`maca_gemm.h:94-106` - the complete remainder of `MacaGemm` after `Params`;
there is no `operator()`:

```cpp
  /// Shared memory storage structure
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
  };

  //
  // Methods
  //

  MCTLASS_HOST_DEVICE
  MacaGemm() { }

};
```

`gemm_universal.h:1354-1368` - the serial split-K release is commented out in
the Maca-layout specialization:

```cpp
    // Release the semaphore
    //
    // if (params.mode == GemmUniversalMode::kGemm && params.grid_tiled_shape.k() > 1) {

    //   int lock = 0;
    //   if (params.grid_tiled_shape.k() == threadblock_tile_offset.k() + 1) {

    //     The final threadblock resets the semaphore for subsequent grids.
    //     lock = 0;
    //   }
    //   else {
    //     Otherwise, the semaphore is incremented
    //     lock = threadblock_tile_offset.k() + 1;
    //   }

    //   semaphore.release(lock);
    // }
```
