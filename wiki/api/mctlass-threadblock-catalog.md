---
id: api-mctlass-threadblock-catalog
title: mcTlass threadblock operator catalog
type: api
api_kind: base-template
api_name: mctlass::gemm::threadblock (class catalog)
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; public mcTlass 2.20.2 compared header-by-header; other SDK versions unverified"
version_sensitive: vs-mctlass-2.20.2-xcore1
chips: [c500, c550]
dtypes: [fp32, tf32, fp16, bf16, int8, int4, uint8, mixed]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, threadblock-mma, multistage, template-programming, kernel-selection, api-contract, api-ledger, sdk-header]
confidence: verified
evidence_basis: "Every class/specialization locator below was read in the installed SDK 3.8.2.6 and public mcTlass 2.20.2 headers. The public tree and SDK are byte-identical for all 29 non-A4 threadblock headers (diff -q); only default_mma.h, default_mma_core_sm80.h and mma_multistage.h differ, and those are covered by api-mctlass-threadblock-mma. The Maca* layer exists only in the SDK: 0 maca_* files in public, 78 maca_* files under the SDK threadblock directory. For the per-shape matrix, all 60 specializations plus the 5 family primaries and 5 default wrappers were read line by line (76 files, 38399 lines, 0 unread); builtin counts are source call-site occurrences. Vendored-tree inventory and locators were read from FlashMLA csrc/mctlass @ b246af19, flashattn csrc/mctlass @ 8f27984 and McFlashInfer 3rdparty/mcTlass @ 4d23f89. No runtime launch."
reproducibility: snippet
constraints:
  - "The Maca* layer exists only in the installed SDK; the public mcTlass 2.20.2 tree contains zero maca_* files, so these classes cannot be used against the public snapshot."
  - "Every Maca per-shape file is a partial specialization selected at compile time by exact BlockShape M/N/K, IteratorA/IteratorB layout and element types; there is no runtime shape dispatch."
  - "MacaSpecialTag_ is never read: it appears in template argument lists but in no enable_if condition and in no kernel body."
  - "Body stage counts are hardcoded per file (kStages or kStage); the template Stages argument is only consulted by a few Moe guards (Stages == 1, Stages == 2, mStages == 4)."
  - "The i8 and fp32 MACA MMA builtins compile to 0 for __MACA_ARCH__ 1500/1501/1600 and are undefined for values outside the guard list (SDK mctlass/maca_kernel_utils.hpp:9-23)."
  - "Shared memory is either a static __shared__ array inside the specialization or a caller-supplied smem pointer; kSmemSize is the advertised dynamic-smem size."
  - "The filename suffix convention is MACA-specific: TN = A row-major and B column-major, TT = both row-major, NT = A column-major and B row-major, NN = both column-major. This is the opposite of the CUTLASS TN meaning."
related: [api-mctlass-threadblock-mma, api-mctlass-default-gemm, api-mctlass-device-gemm, api-mctlass-multistage, api-mctlass-warp-mma, api-mctlass-arch-mma, api-mctlass-layout, technique-shared-memory-tiling, technique-double-buffering, kernel-grouped-gemm, kernel-moe]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, repo-flashmla-readme, repo-flashattn-readme, repo-mcflashinfer-readme, doc-metax-c500-architecture, doc-mcoplib-c500-optimization-guide]
---

# mcTlass threadblock operator catalog

This page is the index of every class and partial specialization under
`mctlass/gemm/threadblock/`. It answers three questions an agent needs before
picking a mainloop: which tree has the symbol, what selects the specialization,
and whether any kernel or device class reaches it. The deep mechanism of the
generic `MmaMultistage` is on `api-mctlass-threadblock-mma`; this page covers the
rest of the directory and the SDK-only `Maca*` stack.

Two trees are referenced throughout:

- `public` = `/mnt2/kezengxiang/inference/kerenl/mcTlass` at
  `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` (branch 2.20.2).
- `SDK` = `/opt/maca/include/mctlass` (MCTLASS 2.10.0, MACA 3.8.2.6).

All 29 threadblock headers assigned to this page that exist in both trees are
byte-identical (`diff -q`). Only `default_mma.h`, `default_mma_core_sm80.h` and
`mma_multistage.h` differ between trees (public line counts 1055 / 4375 / 6121
versus SDK 1116 / 4870 / 6157); those three are A4's files and are only
catalogued here. Unless a row says otherwise, `public:x` equals `SDK:x`.

## 1. Public/shared threadblock classes

### 1.1 CTA mainloop templates

| Symbol | Locator | Variant / role |
|---|---|---|
| `MmaMultistage` primary | `mma_multistage.h:92` | Generic staged mainloop; covered by `api-mctlass-threadblock-mma`. |
| `MmaMultistage` MACA-layout specializations, any Stages | `mma_multistage.h:711` (S1 TN), `:1399` (S2 NN) | S1: A RowMajor `CpAsyncCrosswise`, B ColumnMajor `CpAsyncCrosswise`, 16/8/32-bit (SDK adds 64-bit); S2: A RowMajor `CpAsyncCrosswise`, B RowMajor `Congruous`, 16/8-bit. Both are generic in `Stages`. |
| `MmaMultistage` MACA 2-stage precompute paths | `mma_multistage.h:2078` (S3 NN), `:2703` (S4 TN) | S3: A RowMajor `CpAsyncCrosswise`, B RowMajor `Congruous`/`Congruous4x4Perm`/`Congruous<int8>`; S4: A RowMajor `CpAsyncCrosswise`, B ColumnMajor `CpAsyncCrosswise`; precomputed smem pointers; Stages fixed to 2. |
| `MmaMultistage` MACA i8 specialization | `mma_multistage.h:3341` (S5) | int8 both-row-major path: A RowMajor `MultipleLdgCrosswise<int8>`, B RowMajor `Congruous4x4Perm<int8>`; register-staged; Stages 2. |
| `MmaMultistage` MACA 2-stage fast paths | `mma_multistage.h:4101` (S6), `:4796` (S7), `:5519` (S8) | S6: four layout pairs, TN 16-bit plus NN/TT/NT 16- and 32-bit (SDK adds 64-bit); S7: 16-bit `MultipleLdg64Crosswise` only; S8: `ConflictFreeCrosswise` for 16-, 8- and 32-bit (SDK adds 64-bit); all Stages 2. |
| `MmaPipelined` | `mma_pipelined.h:92` | Two-stage double-buffered mainloop, `MmaBase<Shape,Policy,2>`. |
| `MmaSingleStage` | `mma_singlestage.h:82` | One-stage mainloop, `MmaBase<Shape,Policy,1>`; reachable only through the WMMA `DefaultMma`. |
| `MmaBase` | `mma_base.h:90` | Shared-memory storage + warp tile iterators for the three mainloops. |
| `MmaPolicy` | `mma_base.h:63` | `Operator`, `SmemPaddingA/B`, `kPartitionsK`. |

Two naming caveats: only S3-S8 fix `Stages` to the literal 2 (S1/S2 accept any
stage count), and the file comments' TN/NN/TT/NT letters do not always match
the layout pair (S5 is labelled `NN` although both operands are RowMajor).
Read the layout lists, not the letters.

### 1.2 `DefaultMma` dispatch (public tree; SDK adds one fp64 spec)

`DefaultMma` has 14 partial specializations in public and 15 in the SDK (the
extra one is fp64). Spec locators below are `struct DefaultMma<...>` start
lines; mainloop locators are the `using ThreadblockMma = ...` lines.

| Public spec | SDK spec | Discriminator | Public mainloop | SDK mainloop |
|---|---|---|---|---|
| `:142` | `:142` | `OpClassSimt`, Stages 2, RowMajor/AffineRankN C, `kNone` | `MmaPipelined` `:171` | `:171` |
| `:212` | `:212` | `OpClassTensorOp`, RowMajor C, Stages 2, `kNone` | `MmaPipelined` `:238` | `:238` |
| `:270` | `:270` | `float` A/B/C, RowMajor, generic InstructionShape, Stages 2; core uses `OpMultiplyAddFastF16` | `MmaPipelined` `:294` | `:294` |
| `:324` | `:324` | `float` A/B/C, `16x16x8`, Stages 2 | `MmaMultistage` `:354` | `:354` |
| `:386` | `:447` | `tfloat32_t` A/B, float accum, `16x16x8`, Stages 2 | `MmaMultistage` `:416` | `:477` |
| — (public `:386` is tf32) | `:386` | `double` A/B/C, `16x16x4`, Stages 2, `MacaTag=true` | — | `MmaMultistage` `:416` |
| `:455` | `:516` | ColumnMajorInterleaved C, Stages 2, `AccumulatorsInRowMajor=true`; asserts 128-bit alignment `:467-471` | `MmaPipelined` `:484` | `:545` |
| `:528` | `:589` | `OpClassSimt`, generic Stages | `MmaMultistage` `:561` | `:622` |
| `:607` | `:668` | `OpClassTensorOp`, generic Stages/LayoutC/SharedMemoryClear, gather | `MmaMultistage` `:655` | `:716` |
| `:693` | `:754` | `OpClassTensorOp`, RowMajor C, `16x16x16`, Stages 2 | `MmaMultistage` `:723` | `:784` |
| `:761` | `:822` | `OpClassTensorOp`, RowMajor C, `16x16x32`, Stages 2 | `MmaMultistage` `:791` | `:852` |
| `:832` | `:893` | ColumnMajorInterleaved C, generic Stages, row-major accumulators | `MmaMultistage` `:861` (literal `layout::RowMajor` C `:864`) | `:922` |
| `:890` | `:951` | `int8_t` A/B, `OpClassSimt`, `1x1x4`, Stages 2 | `MmaPipelined` `:921` | `:982` |
| `:958` | `:1019` | `OpClassWmmaTensorOp`, Stages 2 | `MmaPipelined` `:982` | `:1043` |
| `:1018` | `:1079` | `OpClassWmmaTensorOp`, Stages 1 | `MmaSingleStage` `:1042` | `:1103` |

Two locator hazards: public `:386-421` is the tf32 specialization while SDK
`:386-421` is the fp64 one, and the file is 1,055 lines in public vs 1,116 in
the SDK (every public start after `:386` shifts by +61 in the SDK). Do not mix
the columns.

### 1.3 `DefaultMmaCore` specializations

`DefaultMmaCore` is the policy factory consumed by `DefaultMma`; the primary
template is `default_mma_core.h:110` (A4-owned). Every specialization below
selects by layout pair, element type and/or `InstructionShape`.

| File | Specializations | Discrimination |
|---|---|---|
| `default_mma_core_sm70.h` | `:85, 240, 395, 550` | `GemmShape<8,8,4>` Volta tensor op, `OpClassTensorOp`, Stages 2; CM/RM, RM/CM, RM/RM, CM/CM. |
| `default_mma_core_sm75.h` | `:87, 223, 374, 515` | Generic `InstructionShape`, `OpClassTensorOp`, Stages 2; four layout pairs. |
| `default_mma_core_sm75.h` | `:633, 761, 900, 1033` | `float` A/B with `OpMultiplyAddFastF16`; four layout pairs. |
| `default_mma_core_sm75.h` | `:1168` | `ColumnMajorInterleaved`/`RowMajorInterleaved`, `AccumulatorsInRowMajor`. |
| `default_mma_core_sm80.h` | `:99, 218, 336, 450` | `double` A/B/C, four layout pairs, generic Stages. |
| `default_mma_core_sm80.h` | `:568, 660, 754, 848` | `double` A/B/C with `AffineRank2*` layouts. |
| `default_mma_core_sm80.h` | `:950` | `complex<float>`, `GemmShape<16,8,8>`. |
| `default_mma_core_sm80.h` | `:1100` | `complex<double>`, generic InstructionShape. |
| `default_mma_core_sm80.h` | `:1246, 1502, 1640, 1773` | NVIDIA-derived generic `OpClassTensorOp` by layout pair, any InstructionShape, any Stages; not the Maca layout path. |
| `default_mma_core_sm80.h` | `:1362` | Dead copy of the `:3345` core, inside `#if 0` `:1338-1468`. |
| `default_mma_core_sm80.h` | `:1916` | Interleaved layouts, `OpClassTensorOp`. |
| `default_mma_core_sm80.h` | `:2061, 2219, 2370, 2531` | `OpClassSimt`, four layout pairs. |
| `default_mma_core_sm80.h` | `:2688, 2783, 2878, 2974` | `OpClassSimt`, `AffineRank2*` layout pairs. |
| `default_mma_core_sm80.h` | `:3073, 3345, 3485, 3616` | `GemmShape<16,16,32/sizeof(ElementA)>`, TensorOp, generic Stages; four layout pairs. |
| `default_mma_core_sm80.h` | `:3205` | `int8_t`, `GemmShape<16,16,16>`, CM/RM. |
| `default_mma_core_sm80.h` | public `:3744, 3870, 4130, 4262` | Four live 2-stage Maca TensorOp cores: RM/RM MultipleLdg+4x4Perm (`:3744`), RM/CM ConflictFree (`:3870`), CM/CM 4x4Perm+MultipleLdg (`:4130`), CM/RM 4x4Perm pair (`:4262`); all force Builtin and have no `Stages`/`CacheOp` parameters. |
| `default_mma_core_sm80.h` | SDK `:3863-3964, :4113-4218, :4499-4606, :4757-4864` | SDK-only fp64 16x16x4 cores (RM/RM, RM/CM, CM/CM, CM/RM) using the same Maca layouts and Builtin cache; feeds the SDK fp64 `DefaultMma`. |
| `default_mma_core_simt.h` | `:107, 263, 432, 597, 762` | `GemmShape<1,1,1>`, `OpClassSimt`, five layout/element variants. |
| `default_mma_core_simt.h` | `:849, 936, 1023` | `GemmShape<1,1,1>`, additional SIMT layout variants. |
| `default_mma_core_simt.h` | `:1106, 1260, 1423, 1582` | `GemmShape<1,1,4>`, `int8_t`, four layout variants. |
| `default_mma_core_with_access_size.h` | `:107, 147, 189` | Primary, delegating `kAccessSizeInBits == -1`, and SIMT non-default access size. No referrer in either tree. |
| `default_mma_core_wmma.h` | `:92, 249, 420, 584` | `OpClassWmmaTensorOp`, four layout pairs; whole file under `MCTLASS_ARCH_WMMA_ENABLED`. |
| `default_mma_core_sparse_sm80.h` | `:117, 153, 319, 507, 689` | Primary + four `OpClassTensorOp` sparse layout pairs. |
| `default_mma_core_with_reduction.h` | `:122` | `DefaultMmaWithReductionCore` wrapper over `DefaultMmaCore`. |

Dispatch note: `DefaultMmaCore` has **no ArchTag parameter**. The "sm70"/"sm75"
files are not gated by `arch::Sm70`/`Sm75`; selection is by
`InstructionShape`/`OperatorClass`/layout and, for `sm80`, by the more-specialized
match. `sm70` fires only for `GemmShape<8,8,4>`; `sm75` is the generic 2-stage
TensorOp fallback that also carries `OpMultiplyAddFastF16` and interleaved
variants. `ArchTag` is carried by `DefaultMma` and the device layer, not by the
core.

Matching order in practice: (1) sm70 fires only for `GemmShape<8,8,4>` with
literal Stages 2 and default trailing args; (2) sm75 generic cores cover
2-stage/default TensorOp, with the FastF16 float and interleaved variants;
(3) sm80 generic TensorOp cores accept any InstructionShape/Stages; (4) the
sm80 double cores force `CacheOp=Always`; (5) live sm80 Maca
16x16x(32/sizeof) cores and the four 2-stage Builtin cores cover the Maca
layouts; sparse, complex and WMMA have separate primaries.

Bare-locator hazard: `default_mma_core_sm80.h` is 4,375 lines in public vs
4,870 in the SDK. The SDK fp64 insertion shifts public `:3870` -> SDK `:3989`
(+119), public `:4130` -> SDK `:4373` (+243) and public `:4262` -> SDK `:4631`
(+369); public `:3073`/`:3205`/`:3345`/`:3485`/`:3616`/`:3744` precede it.
Public's second dead `#if 0` block (`:3978-4106`) is SDK `:4221-4349`. There
are two `#if 0` blocks in this file, not four.

### 1.4 Sparse family

| Symbol | Locator | Role |
|---|---|---|
| `SparseMmaPolicy` | `mma_sparse_base.h:65` | Policy with an extra `SmemPaddingE` and `kPartitionsK`. |
| `SparseMmaBase` | `mma_sparse_base.h:95` | Shared storage: A (K/2), B, E (metadata) buffers; see `:157-172`. |
| `SparseMmaMultistage` | `mma_sparse_multistage.h:97` | cp.async mainloop with E operand, `ArchTag=Sm80`; E loaded only by `kValidWarps`. |
| `DefaultSparseMma` | `default_sparse_mma.h:96, 129` | Primary + TensorOp row-major-C specialization producing `SparseMmaMultistage` (`:182`). |
| `DefaultSparseMmaCore` | `default_mma_core_sparse_sm80.h:117, 153, 319, 507, 689` | Primary + 4 layout pairs; `kSparse = 2`. |

Reached by `gemm/kernel/default_gemm_sparse.h:168` (and therefore
`gemm/device/gemm_sparse.h`). No `Maca*` kernel or frontend path references the
sparse family.

### 1.5 Complex / planar-complex family

| Symbol | Locator | Role |
|---|---|---|
| `DefaultMultistageMmaComplexCore` primary | `default_multistage_mma_complex_core.h:110` | Declares the complex core interface. |
| Complex core, `complex<double>` | `default_multistage_mma_complex_core_sm80.h:100, 231, 362, 494` | Four layout pairs, `OpClassTensorOp`, `CacheOp=Always`, `kThreads/2`. |
| Complex core, `complex<float>` | `default_multistage_mma_complex_core_sm80.h:626, 756, 887, 1018` | `GemmShape<16,8,8>` (TF32 complex), four layout pairs, 64-bit access. |
| Complex core, SIMT | `default_multistage_mma_complex_core_sm80.h:1151, 1318, 1482, 1652` | `GemmShape<1,1,1>`, `OpClassSimt`, four layout pairs; forces `SmemLayoutA=ColumnMajor`, `SmemLayoutB=RowMajor` regardless of global layout and takes `WarpSize<arch::OpClassTensorOp>` (`:1192`). |
| `DefaultMultistageMmaComplex` | `default_multistage_mma_complex.h:53-87, 92-153` | Primary + row-major-C specialization producing `MmaMultistage` (`:148`). Default operator `OpMultiplyAddComplex` (`:83`); access types from `ThreadMap::kElementsPerAccess` (`:133`, `:141`); `AccumulatorsInRowMajor` (`:86`) is dead. |
| `MmaPlanarComplexBase` | `mma_planar_complex_base.h:64` | Splits each operand into real/imag halves (`kImaginaryStrideA/B`); A has `2*ShapeA::kCount` elements with the imaginary half at `kImaginaryStrideA = ShapeA::kCount` (`:113-137`). |
| `MmaPlanarComplexPipelined` | `mma_planar_complex_pipelined.h:87` | Two-stage real/imag mainloop, `kTransformA/B`. |
| `MmaPlanarComplexMultistage` | `mma_planar_complex_multistage.h:94` | cp.async real/imag mainloop, `ArchTag=Sm80`. |
| `DefaultMmaPlanarComplexPipelined` | `default_mma_planar_complex_pipelined.h:88` | Wraps a real `DefaultMma::ThreadblockMma`. |
| `DefaultMmaPlanarComplexMultistage` | `default_mma_planar_complex_multistage.h:91` | Wraps a real `DefaultMma::ThreadblockMma`. |
| `MmaBlas3Multistage` | `mma_blas3_multistage.h:94` | TRMM/HERM mainloop. Unit-diagonal triangular accesses write a literal 1 (`:256`); `kHermitian` complex copies the real part and zeroes the imaginary part (`:244-253`); a non-unit, non-Hermitian operand reads its diagonal normally. `cp_async_diag` supports only double/float/complex<float>/complex<double> (`arch/memory_sm80.h:322-332`), so fp16/bf16 unit-diagonal TRMM asserts at runtime. Non-diagonal copies always use `cp_async_zfill`; `SharedMemoryClear` only selects `kClearLastStage` and the final drain. |
| `DefaultMultistageTrmmComplex` | `default_multistage_trmm_complex.h:97, 137, 211, 285, 357, 432, 508` | Primary + 6 triangular/hermitian variants. |
| `DefaultTrmm` | `default_trmm.h:105, 144, 227, 310, 391` | Primary + 4 TensorOp TRMM variants (`SideMode`, `FillMode`, `DiagType`). |

Reached by `gemm/kernel/default_gemm_complex.h:260, 320`,
`default_rank_k_complex.h:199, 272`, `default_rank_2k_complex.h:215`,
`default_gemm_planar_complex_universal.h:184, 300`, `default_trmm.h:176`,
`default_symm.h:180, 202`, `default_trmm_complex.h:175`,
`default_symm_complex.h:170, 192, 264, 291`. None of these are on the `Maca*`
kernel path.

### 1.6 Reduction and mainloop-fusion family

| Symbol | Locator | Role |
|---|---|---|
| `DefaultMmaWithReductionCore` | `default_mma_core_with_reduction.h:122` | Derives from `DefaultMmaCore`, swaps in `DefaultMmaWithReductionTensorOp`; zero shared-memory padding and `kPartitionsK = WarpCount::kK` (`:159-160`). |
| `DefaultMmaWithReduction` | `default_mma_with_reduction.h:93` | Builds `MmaWithReductionMultistage` (`:128`); hardcodes RowMajor C/TensorOp; its `AccumulatorsInRowMajor` parameter (`:89`) is dead. |
| `MmaWithReductionMultistage` | `mma_with_reduction_multistage.h:90` | cp.async mainloop that also accumulates a K-reduction fragment (`:301`, `:454`); always zfills the prologue (`:335`, `:361`) and honors `SharedMemoryClear` only in steady state; computes an unused `src_bytes` (`:333`). |
| `DefaultMmaLayernormMainloopFusion` | `default_mma_layernorm_mainloop_fusion.h:99` | Adds `IteratorVarMean`, `IteratorGammaBeta`, `SmemIteratorGammaBeta`, warp `ScaleBiasTileIterator`; hardcodes TensorOp+RowMajor and `AccumulatorsInRowMajor=false` (`:114-117`); its own `AccumulatorsInRowMajor` (`:95`) is dead. |
| `MmaMainloopFusionBase` (layernorm) | `mma_layernorm_mainloop_fusion_multistage.h:79` | Shared storage for A, B and gamma/beta (`:133-210`); 6 template parameters. |
| `MmaLayernormMainloopFusionMultistage` | `mma_layernorm_mainloop_fusion_multistage.h:298` | Applies `LayernormScaleBiasTransform` between smem load and warp MMA (`:677-680`); that transform is an `assert(0)` trap (`layernorm_scale_bias_transform.h:113`). |
| `DefaultMmaSoftmaxMainloopFusion` | `default_mma_softmax_mainloop_fusion.h:102` | Softmax variant with `IteratorNormSum`; hardcodes TensorOp+RowMajor and `AccumulatorsInRowMajor=false` (`:117-120`); its own `AccumulatorsInRowMajor` (`:98`) is dead. |
| `MmaMainloopFusionBase` (softmax) | `mma_softmax_mainloop_fusion_multistage.h:71` | Shared storage for A/B only; 3 template parameters. |
| `MmaSoftmaxMainloopFusionMultistage` | `mma_softmax_mainloop_fusion_multistage.h:243` | `InternalTranspose` picks `SoftmaxFragment` = A or B (`:328-330`). |

The two `MmaMainloopFusionBase` declarations collide: same namespace and name
with 6 versus 3 template parameters (`:79` layernorm, `:71` softmax), so a TU
including both headers is ill-formed. Each is currently included only by its
own `default_mma_*_mainloop_fusion.h`, so the collision is latent.

Reached by `gemm/kernel/default_gemm_with_k_reduction.h:121`,
`default_gemm_layernorm_mainloop_fusion.h:113`,
`default_gemm_grouped_softmax_mainloop_fusion.h:133`, and
`gemm/device/gemm_layernorm_mainloop_fusion.h`. No `Maca*` kernel references
them.

### 1.7 GEMV and threadblock swizzle

| Symbol | Locator | Role |
|---|---|---|
| `DefaultGemvCore` | `default_gemv_core.h:74` | SIMT GEMV core; asserts M == 1, `ThreadShape::kK` in {1,2,4,8,16,32}. |
| `Gemv` | `gemv.h:57` | GEMV driver over `Core_` iterators. |
| `GemmIdentityThreadblockSwizzle<N>` | `threadblock_swizzle.h:111` | Default GEMM swizzle; `get_log_tile` thresholds at `:171-182`. |
| `GemmHorizontalThreadblockSwizzle` | `threadblock_swizzle.h:218` | Column-major tile order. |
| `GemmBatchedIdentityThreadblockSwizzle` | `threadblock_swizzle.h:262` | Batched GEMM, batch in blockIdx.z. |
| `GemmSplitKIdentityThreadblockSwizzle<N>` | `threadblock_swizzle.h:322` | Split-K tile order. |
| `GemmSplitKHorizontalThreadblockSwizzle` | `threadblock_swizzle.h:395` | Split-K column-major tile order. |
| `GemvBatchedStridedThreadblockDefaultSwizzle` | `threadblock_swizzle.h:446` | Batched GEMV; M pinned to 1. |

Gotchas: `GemmBatchedIdentityThreadblockSwizzle` truncates `batch_count` with
`% (1 << 16)` (`threadblock_swizzle.h:274`), silently dropping batches above
65,535; `GemvBatchedStridedThreadblockDefaultSwizzle::get_batch_idx` is
`blockDim.y*blockIdx.y + threadIdx.y` (`:503-505`); the identity and split-K
swizzles each have two `get_tile_offset` overloads (bit-swizzle with `log_tile`
at `:186-194`/`:363-371`, division with `kTile` at `:198-212`/`:375-389`) that
must be paired with the matching `get_grid_shape`. `Gemv::operator()` accepts
`src_accum` and never reads it (`gemv.h:95`), so a beta·C term is silently
ignored; `DefaultGemvCore` asserts M==1 and restricts `ThreadShape::kK` to
{1,2,4,8,16,32} (`default_gemv_core.h:131-144`).

Reference status: `GemmIdentityThreadblockSwizzle` is the default in
`gemm/device/gemm.h:206`, `gemm/device/gemm_universal.h:102`, `trmm.h`,
`gemm_sparse.h`, `gemm_complex.h`, `rank_2k.h` and
`gemm_layernorm_mainloop_fusion.h`; `conv/threadblock/threadblock_swizzle.h:129`
derives `StridedDgradIdentityThreadblockSwizzle` from it.
`GemmBatchedIdentityThreadblockSwizzle` is the default in
`gemm/device/gemm_array.h:203` and (SDK only)
`frontend_op/gemm_group_config.h:68`.
`GemmSplitKHorizontalThreadblockSwizzle` is the only split-K swizzle with a
referrer (`gemm/device/gemm_splitk_parallel.h:114`).
`GemmSplitKIdentityThreadblockSwizzle` has **zero referrers** in the SDK.
`GemmHorizontalThreadblockSwizzle` is only used as a base class by
`conv/threadblock/threadblock_swizzle.h:88`.
`GemvBatchedStridedThreadblockDefaultSwizzle` is used by
`gemm/kernel/default_gemv.h:125`.

## 2. SDK-only Maca* layer

The Maca layer replaces `DefaultMma`/`MmaMultistage` with a hand-written,
shape-specialized native path. It has three levels:

1. a default-policy wrapper (`DefaultMacaMma`, `DefaulMacaGroupMma`,
   `DefaulMacaContiguousGroupedMma`, `DefaulMacaMaskedGroupedMma`,
   `DefaultMacaMoeMma`),
2. a family class with an **empty** primary `operator()`,
3. per-shape partial specializations that contain the actual kernel.

### 2.1 Base/policy and default wrappers

| Symbol | Locator | Role |
|---|---|---|
| `MacaMmaPolicy` | `SDK:maca_mma_base.h:33` | `Operator`, `SmemPaddingA/B`, `kPartitionsK`. |
| `MacaMmaBase` | `SDK:maca_mma_base.h:60` | `kSmemSize = 0`, `kAccumVectorAccess = 4` (`:90-91`); `SharedStorage` declares only `ShapeA/ShapeB` typedefs and **no buffers** (`:111-136`); warp iterators are commented out (`:140-148`). |
| `DefaultMacaMmaCore` primary | `SDK:maca_default_mma_core.h:71` | Declaration only. |
| `DefaultMacaMmaCore<...OpClassTensorOp...>` | `SDK:maca_default_mma_core.h:102` | Sets `CacheOpA/B = Builtin`, `SmemLayoutA/B = LayoutA/B`, and builds `MacaDefaultMmaTensorOp` policy. |
| `DefaultMacaMma` | `SDK:maca_default_mma.h:79, 122` | TensorOp + row-major/affine-C specialization; creates `MacaPredicatedTileAccessIterator` A/B and `MacaMmaMultistage` (`:162-164`). |
| `DefaulMacaGroupMma` | `SDK:maca_default_group_mma.h:79, 120` | Same but produces `MacaGroupMmaMultistage` (`:162`). |
| `DefaulMacaContiguousGroupedMma` | `SDK:maca_default_contiguous_grouped_mma.h:79, 120` | Produces `MacaContiguousGroupedMmaMultistage` (`:162`). |
| `DefaulMacaMaskedGroupedMma` | `SDK:maca_default_masked_grouped_mma.h:78, 119` | Produces `MacaMaskedGroupedMmaMultistage` (`:161`). |
| `DefaultMacaMoeMma` | `SDK:maca_default_moe_mma.h:80, 123` | Extra `mStages`/`IsTopkLog2`; produces `MacaMoeMmaMultistage` (`:168`). |

Note: `DefaultMacaMma` at `SDK:maca_default_mma.h:142-145` instantiates
`DefaultMacaMmaCore<..., ElementA, LayoutA, ElementA, LayoutB, ...>` — the B
element argument is `ElementA`, not `ElementB`. `DefaultMacaMoeMma` repeats the
same pattern at `SDK:maca_default_moe_mma.h:147-150`. The group, contiguous and
masked wrappers pass `ElementB` correctly. Because the per-shape enable_if uses
`IteratorB_::Element` (built from the real `ElementB`) and the body ignores the
policy operator, the typo only affects metadata (`Policy::Operator::ElementB`),
but it is a real defect to be aware of when inspecting `Policy` types.

### 2.2 Family classes and their empty primaries

| Class | Locator | Primary `operator()` | Additional stub state |
|---|---|---|---|
| `MacaMmaMultistage` | `SDK:maca_mma_multistage.h:61` | `:120-123` — empty body | `MacaSpecialTag = false` at `:79` |
| `MacaGroupMmaMultistage` | `SDK:maca_group_mma_multistage.h:58` | `:118-121` — empty body | `MacaSpecialTag = false` at `:77` |
| `MacaContiguousGroupedMmaMultistage` | `SDK:maca_contiguous_grouped_mma_multistage.h:58` | `:118-121` — empty body | `MacaSpecialTag = false` at `:77` |
| `MacaMaskedGroupedMmaMultistage` | `SDK:maca_masked_grouped_mma_multistage.h:49` | `:108-111` — empty body | `MacaSpecialTag = false` at `:67` |
| `MacaMoeMmaMultistage` | `SDK:maca_moe_mma_multistage.h:62` | `:123-134` — empty body | `kSmemSize = 0`, `rowCSize = 0` at `:83-84` |

These primaries are what gets instantiated when no per-shape specialization
matches. They compile and do nothing; see failure modes.

### 2.3 Per-shape specialization matrix (exhaustive)

Every file below was read in full, line by line, not sampled and not grep-only.
The coverage table records the exact scope; the per-family tables that follow
are the complete selection matrix. All paths are relative to
`/opt/maca/include/mctlass/gemm/threadblock/` in the SDK tree. The public
mcTlass 2.20.2 tree contains **zero** `maca_*` headers, so no row in this
section has a public counterpart: the public/SDK difference is "absent in
public" for all 60 specializations, the 5 family primaries, the 5 default
wrappers and the split-K kernel.

#### 2.3.1 Coverage table

`wc -l` counts are used (a file without a trailing newline reports one fewer
line than `Read`'s last line number). Every file was covered from line 1 to its
last line.

| Scope | Files | wc -l | Reads performed | Unread |
|---|---|---|---|---|
| `maca_mma_multistage/` (20 per-shape + `_kernel.h`) | 21 | 10069 | each file, lines 1..wc-l | 0 |
| `maca_group_mma_multistage/` (19 per-shape + `_kernel.h`) | 20 | 14473 | each file, lines 1..wc-l | 0 |
| `maca_moe_mma_multistage/` (15 per-shape + `_kernel.h`) | 16 | 8456 | each file, lines 1..wc-l | 0 |
| `maca_masked_grouped_mma_multistage/` (1 per-shape + `_kernel.h`) | 2 | 759 | each file, lines 1..wc-l | 0 |
| `maca_contiguous_grouped_mma_multistage/` (5 per-shape + `_kernel.h`) | 6 | 2455 | each file, lines 1..wc-l | 0 |
| `maca_mma_splitk_parallel/` (standalone `__global__`) | 1 | 674 | lines 1..674 | 0 |
| **Total in-scope files** | **66** | **36886** | | **0** |
| Family primaries one level up (`maca_{,group_,moe_,masked_grouped_,contiguous_grouped_}mma_multistage.h`) | 5 | 653 | each file | 0 |
| Default wrappers one level up (`maca_default_{mma,group_mma,moe_mma,masked_grouped_mma,contiguous_grouped_mma}.h`) | 5 | 860 | each file | 0 |
| **Grand total read** | **76** | **38399** | | **0** |

The 60 per-shape specializations alone total 36,151 lines; 36,825 is the
per-shape total including the standalone split-K file's 674 lines, which this
page does not count as a threadblock specialization. The five `*_kernel.h`
include hubs add 61 lines (20/19/15/1/5 includes respectively, matching the
per-shape count in each family).

#### 2.3.2 How each family is selected

All specializations are selected at compile time by partial-specialization
matching on the `std::enable_if` in the class head. The default wrapper builds
the iterators and the `ThreadblockMma` type; the device/frontend layer never
inspects shapes at run time.

| Family | Aggregator that instantiates `ThreadblockMma` | Kernel that calls the per-shape `operator()` | Device adapter / entry |
|---|---|---|---|
| Mma | `DefaultMacaMma<...>::ThreadblockMma` (`maca_default_mma.h:122-164`) | `DefaultMacaGemm::GemmKernel` (`maca_default_gemm.h:162-199`), wrapped as `kernel::MacaGemmUniversal` (`maca_default_gemm_universal.h:208`) | `device::MacaGemmUniversalAdapter` (`maca_gemm_universal_adapter.h:24`), `frontend_op/gemm_config.h:106` |
| Group | `DefaulMacaGroupMma<...>::ThreadblockMma` (`maca_default_group_mma.h:120-164`) | `DefaultGroupGemm::GemmKernel`, wrapped as `kernel::MacaGemmGrouped` (`maca_default_gemm_grouped.h:205`) | `device::MacaGemmGroupedAdapter` (`maca_gemm_grouped_adapter.h:13`) |
| Moe | `DefaultMacaMoeMma<...>::ThreadblockMma` (`maca_default_moe_mma.h:123-170`) | `DefaultMoeGemm::GemmKernel` (`maca_default_moe_gemm.h:166-215`), wrapped as `kernel::MacaGemmMoe` (`maca_default_gemm_moe.h:194`) | `device::MacaGemmMoeAdapter` (`maca_gemm_moe_adapter.h:13`) |
| Masked | `DefaulMacaMaskedGroupedMma<...>::ThreadblockMma` (`maca_default_masked_grouped_mma.h:119-163`) | `kernel::MacaMaskedGroupedGemm` (`maca_default_gemm_masked_grouped.h:207`); call site `maca_gemm_masked_grouped.h:356-366` | `device::MacaMaskedGroupedGemmAdapter` (`maca_masked_grouped_gemm_adapter.h:22`) |
| Contiguous | `DefaulMacaContiguousGroupedMma<...>::ThreadblockMma` (`maca_default_contiguous_grouped_mma.h:120-164`) | `kernel::MacaContiguousGemmGrouped` (`maca_default_gemm_contiguous_grouped.h:200`); call site `maca_contiguous_grouped_gemm.h:341-348` and `:696-705` | `device::MacaContiguousGemmGroupedAdapter` (`maca_contiguous_grouped_gemm_adapter.h:13`) |
| Split-K | none (standalone `__global__`) | `hgemm_tnt_128x128x64_2stage_2wave` (`maca_mma_splitk_parallel/...f16...h:41-49`) | `macaMctlassGemmSplitkParallel` (`frontend_op/mctlass_splitk_parallel_gemm.h:40`), launches at `:492-496` |

Two families use an `operator()` signature that does **not** match their
family primary; the per-shape body is the real contract and the kernel calls it
directly:

- Contiguous: `(const void* Aptr, const void* Bptr, int M, int N, int K,
  StoreVector output[], void* smem_data, int tid, int bidx, int bidy, int bidz)`
  (the w8a16 file inserts `const void* scale_b_ptr, int batch_B` after `Bptr`).
  The family primary instead takes `const void** Aaddr, const void** Baddr,
  int group, GemmCoord* problem_sizes, ...`; that primary is shadowed whenever a
  per-shape specialization matches and is not the group-loop contract. The
  group loop lives in `kernel::MacaContiguousGemmGrouped`, which calls the
  single-CTA form at `maca_contiguous_grouped_gemm.h:341-348` and `:696-705`.
- Masked: `template<typename OutputOp> (OutputOp, const void* Aptr, const void*
  Bptr, void* Cptr, int M, int N, int K, int lda, int ldb, int* Mask,
  int mask_value, INT4 output[], void* smem_data = nullptr, int iter = 0)`,
  called with `B`/`A` and `N`/`M` swapped for the transposed masked layout at
  `maca_gemm_masked_grouped.h:356-366`. The family primary has no `OutputOp`,
  no `Cptr`, no `lda/ldb`, and takes `int* mask_value`.

Mma, Group and Moe per-shape bodies do match their family primary signatures
(Group: `Aaddr/Baddr/group/problem_sizes/same_m/same_n/M/N/cur_bidx/cur_bidy/
idx`; Moe: `Aptr/Bptr/M/N/K/num_valid_tokens/MoeParams/num_tokens_post_padded/
group_idx_/output/rowC/smem`).

#### 2.3.3 Reading the tables

- **Guard** gives `BlockShape_` M,N,K; `IteratorA_`/`IteratorB_` layout and
  element. `InstrK=n` means `Policy_::Operator::InstructionShape::kK == n`;
  `Warp a×b×c` is a `WarpShape_` constraint. Types: `i8`=`int8_t`,
  `bf16`=`mctlass::bfloat16_t`, `f16`=`mctlass::half_t`, `f32`=`float`,
  `u4b`=`mctlass::uint4b_t`, `u8`=`uint8_t`. `bf16|f16` means either matched
  pair is accepted.
- **st** is the hardcoded numeric `kStage`/`kStages`. `n/s` means no numeric
  stage constant: the body either uses the template `Stages` or an unrolled
  schedule with no single named extent.
- **tile** is `kTileM×kTileN×kTileK` as defined by the body; where it differs
  from the guard it is flagged.
- **wave** is `kWaveM×kWaveN` over four 64-thread waves (256 threads). `4w`
  means the body addresses `wave_id` directly and defines no `kWaveM/N`; `4w-K`
  means the four waves split K rather than M/N.
- **mma** is the per-thread accumulator repeat tile × instruction:
  `i8`/`bf16`/`f16` = 16×16×16, `tf32` = 16×16×8, `f32` = 16×16×4.
- **smem**: `S` = static `__shared__` inside the specialization; `D` = `extern
  __shared__`; `X` = caller-supplied `smem`/`smem_data` pointer. Sizes are the
  declared bytes where the expression is type-resolvable, otherwise the source
  formula.
- **Builtins** counts are textual occurrences in the file, macro definitions
  included, i.e. source call sites, not dynamic trip counts. Aliases:
  `L128`=`__builtin_mxc_ldg_b128`, `L128p`=`_b128_predicator`,
  `L128b`=`_b128_bsm`, `L128bp`=`_b128_bsm_predicator`,
  `L96p`=`_b96_predicator`, `L64p`=`_b64_predicator`, `L64b`=`_b64_bsm`,
  `L64bp`=`_b64_bsm_predicator`, `L32`=`_b32`, `L32p`=`_b32_predicator`,
  `L32b`=`_b32_bsm`, `L32bp`=`_b32_bsm_predicator`, `L16p`=`_b16_predicator`,
  `L8p`=`_b8_predicator`, `BAR`=`__builtin_mxc_barrier_inst`,
  `BP`=`__builtin_mxc_byte_perm`, `SBFE`=`__builtin_mxc_sbfe`,
  `STG64p`=`__builtin_mxc_stg_b64_predicator`,
  `STG128p`=`__builtin_mxc_stg_b128_predicator`,
  `IG`=`__builtin_mxc_igroup_config`,
  `SB`/`SE`=`__builtin_mxc_schedbound_begin/end`,
  `arr_g`=`arrive_gvmcnt`, `arr_b`=`arrive_bsmcnt`,
  `mma_i8`=`BUILTIN_MMA_16X16X16_I8`, `mma_bf16`=`__builtin_mxc_mma_16x16x16bf16`,
  `mma_f16`=`__builtin_mxc_mma_16x16x16f16`,
  `mma_tf32`=`__builtin_mxc_mma_16x16x8tf32`,
  `mma_f32`=`BUILTIN_MMA_16X16X4_F32`. `syncN` is the count of
  `__syncthreadshared()`/`__syncthreads()`.
- **op** gives the `operator()` definition line; every per-shape body is
  non-empty. No per-shape file is assert-only or empty. Only the five family
  primaries have empty bodies (section 2.2).

#### 2.3.4 `maca_mma_multistage/` - 20 specializations

Public counterpart: none.

| File (g = enable_if line, op = operator() line) | L | Guard: M,N,K; A/B layout+element; extra | st | tile | wave; mma | smem | Builtins and arrive counts | op |
|---|---|---|---|---|---|---|---|---|
| `maca_mma_multistage/maca_mma_multistage_i8_tn_128x128x128.h` (g66, op152) | 756 | 128,128,128; RM/i8, CM/i8 | 2 | Shape 128,128,128 | 2×2; 4×4×8 i8 | X kSizeA+kSizeB = 32768 B | L128×2, L128p×4; mma_i8×3; sync7 | body |
| `..._i8_tn_128x128x256.h` (g66, op152) | 656 | 128,128,256; RM/i8, CM/i8 | 4 | 128,128,256 | 2×2; 4×4×16 i8 | X kABSize*2*sizeof(T) = 65536 B | L128bp×4, BAR×2; arr_b1, arr_g2; mma_i8×2 | body |
| `..._i8_tn_16x128x256.h` (g64, op140) | 444 | 16,128,256; RM/i8, CM/i8 | 2 | Shape 16,128,256 | 1×4; 1×2×16 i8 | X kSizeB/2+kSizeA = 20480 B | L128, L128b, L128bp, L128p×2; arr_b4, arr_g4; mma_i8×1; sync3 | body |
| `..._i8_tn_16x32x256.h` (g66, op150) | 362 | 16,32,256; RM/i8, CM/i8 | 2 | Shape | 4w-K; 1×2×4 i8 | X max(kSmemSizeC, kSmemSizeAB) | L128bp×4, BAR×3; arr_g3; mma_i8×1; sync1 | body |
| `..._i8_tn_16x64x256.h` (g66, op151) | 373 | 16,64,256; RM/i8, CM/i8 | 2 | Shape | 4w-K; 1×4×4 i8 | X max(kSmemSizeC, kSmemSizeAB) | L128bp×4, BAR×3; arr_g3; mma_i8×1; sync1 | body |
| `..._i8_tn_16x96x256.h` (g67, op151) | 397 | 16,96,256; RM/i8, CM/i8 | 2 | Shape | 4w-K; 1×6×4 i8 | X max(kSmemSizeC, kSmemSizeAB) | L128bp×4, BAR×3; arr_g3; mma_i8×1; sync1 | body |
| `..._i8_tn_32x128x256.h` (g64, op140) | 415 | 32,128,256; RM/i8, CM/i8 | 2 | Shape 32,128,256 | 1×4; 2×2×16 i8 | X kSizeB/2+kSizeA = 24576 B | L128, L128b, L128bp, L128p; arr_b2, arr_g5; mma_i8×1; sync3 | body |
| `..._i8_tn_32x32x256.h` (g66, op150) | 371 | 32,32,256; RM/i8, CM/i8 | 2 | Shape | 4w-K; 2×2×4 i8 | X max(kSmemSizeC, kSmemSizeAB) | L128bp×4, BAR×3; arr_g3; mma_i8×1; sync1 | body |
| `..._i8_tn_32x64x256.h` (g67, op151) | 411 | 32,64,256; RM/i8, CM/i8 | 2 | Shape | 4w-K; 2×4×4 i8 | X max(kSmemSizeC, kSmemSizeAB) | L128bp×4, BAR×3; arr_g3; mma_i8×1; sync1 | body |
| `..._i8_tn_32x96x256.h` (g67, op151) | 447 | 32,96,256; RM/i8, CM/i8 | 2 | Shape | 4w-K; 2×6×4 i8 | X max(kSmemSizeC, kSmemSizeAB) | L128bp×4, BAR×3; arr_g3; mma_i8×1; sync1 | body |
| `..._i8_tn_64x128x256_32x64x256.h` (g66, op146) | 566 | 64,128,256; RM/i8, CM/i8; Warp 32×64×256 | 2 | Shape | 2×2; 2×4×16 i8 | X kSizeA+kSizeB/2 = 32768 B | no raw ldg: `arch::maca_cp_async_zfill`/`maca_global_load`; mma_i8×1; sync7 | body |
| `..._i8_tn_64x128x256_64x32x256.h` (g64, op141) | 486 | 64,128,256; RM/i8, CM/i8; Warp 64×32×256 | 2 | Shape | 1×4; 4×2×16 i8 | X kSizeB/2+kSizeA = 32768 B | L128, L128b, L128bp, L128p; arr_b2, arr_g5; mma_i8×1; sync3 | body |
| `..._i8_tn_64x64x256.h` (g67, op151) | 480 | 64,64,256; RM/i8, CM/i8 | 2 | Shape | 4w-K; 4×4×4 i8 | X max(kSmemSizeC, kSmemSizeAB) | L128bp×4, BAR×3; arr_g3; mma_i8×1; sync1 | body |
| `..._i8_tn_64x96x256.h` (g67, op152) | 556 | 64,96,256; RM/i8, CM/i8 | 2 | Shape | 4w-K; 4×6×4 i8 | X max(kSmemSizeC, kSmemSizeAB) | no raw ldg: `arch::maca_cp_async_zfill`/`maca_global_load`; mma_i8×1; sync4 | body |
| `..._i8_tt_128x256x128.h` (g70, op155) | 993 | 128,256,128; RM/i8, RM/i8 | n/s | 128,256,128 | 4w-K; 4×8×8 i8 | X kSharedMemBuffer*kASize = 32768 B | L128bp×2, L32p×3, BAR×2; arr_b32, arr_g2; mma_i8×1 | body |
| `..._i8_tt_32x128x128.h` (g70, op134) | 447 | 32,128,128; RM/i8, RM/i8 | n/s | Shape | 4w-K; 2×8×8 i8 | X kSmemSizeC/kSmemTimesC (half-smem) | L64p×13, BP×64; mma_i8×64; sync2 | body |
| `..._i8_tt_32x512x128.h` (g70, op147) | 459 | 32,512,128; RM/i8, RM/i8 | 1 | Shape | repeat 1×4×1; 2×8×8 i8 | X 65536 B | L128bp×3, L128p×2, BAR×4; arr_g7; shared `MMA_MNK` -> mma_i8; sync6 | body |
| `..._i8_tt_32x64x128.h` (g71, op152) | 366 | 32,64,128; RM/i8, RM/i8 | 4 | Shape | repeat 1×1×2; 2×4×4 i8 | X 49152 B | L128bp×4, BAR×5; arr_g5; `gemm_tile_32x64x64_` helper (mma_i8) | body |
| `..._w4a16_tn_16x64x128.h` (g67, op158) | 533 | 16,64,128; RM/bf16, CM/u4b | 2 | Shape | 4w-K; 1×4×2 bf16 | X max(kSmemSizeC, kSmemSizeAB) | L128b, L128bp, L16p×2, L32b, L32bp, BAR×3; arr_g3; mma_bf16×1, SBFE×24; sync1 | body |
| `..._w8a16_tn_16x64x128.h` (g67, op158) | 531 | 16,64,128; RM/bf16, CM/i8 | 2 | Shape | 4w-K; 1×4×2 bf16 | X max(kSmemSizeC, kSmemSizeAB) | L128b, L128bp, L16p×2, L64b, L64bp, BAR×3; arr_g3; mma_bf16×1, SBFE×24; sync1 | body |

Notes: the two `w*a16` files dequantize B in registers with `SBFE` and
`NumericArrayConverter<bf16,float>` before the bf16 MMA. `i8_tt_32x64x128`
delegates the inner MMA to `gemm_tile_32x64x64_` from
`mctlass/maca_kernel_utils.hpp`; `i8_tt_32x512x128` uses the header-level
`MMA_MNK` macro (`maca_kernel_utils.hpp:59`), which is why no `BUILTIN_MMA_`
text appears in those files. The ten `tn` files with the
`kSmemSizeC > kSmemSizeAB` selection stage the C accumulator in shared memory:
the eight i8 files use `kSmemSizeC = kTileM*kTileN*kWaveNum*sizeof(int32_t)`
(the three *x96 files hardcode the N factor as 64), and the two `w*a16` files
use `sizeof(float)`; each chooses the larger of C staging and A/B staging.

#### 2.3.5 `maca_group_mma_multistage/` - 19 specializations

Public counterpart: none. Every row walks `problem_sizes[i]` at run time and
returns `(M,N,cur_bidx,cur_bidy,idx)` by reference through the family
signature.

| File (g, op) | L | Guard: M,N,K; A/B layout+element; extra | st | tile | wave; mma | smem | Builtins and arrive counts | op |
|---|---|---|---|---|---|---|---|---|
| `maca_group_mma_multistage/maca_group_mma_multistage_bf16_and_fp16_nn_128x128x128.h` (g59, op128) | 919 | 128,128,128; CM/bf16 or f16, CM/bf16 or f16 | 4 | 128,128,128 | 4w; 4×4×8 bf16/f16 | S kABSmemSize = 65536 B | L128bp×4, L96p×3, BP×128, BAR×1; arr_g2; mma_bf16×1, mma_f16×1 | body |
| `..._bf16_and_fp16_nt_128x128x128.h` (g64, op152) | 543 | 128,128,128; CM/bf16 or f16, RM/bf16 or f16 | 8 | 128,128,128 | 4w; 4×4×8 | S (kSizeA+kSizeB) = 65536 B | L128bp×2, L96p×3, BP×48, BAR×1; arr_g2; mma_bf16×1, mma_f16×1 | body |
| `..._bf16_and_fp16_tn_128x128x128.h` (g67, op133) | 749 | 128,128,128; RM/bf16 or f16, CM/bf16 or f16 | 4 | 128,128,128 | 2×2; 4×4×8 | S (kABSize+kABSize)*sizeof(T) = 65536 B | L128bp×4, L96p×3, BAR×2; arr_b1, arr_g3; mma_bf16×1, mma_f16×1 | body |
| `..._bf16_and_fp16_tt_128x128x128.h` (g67, op135) | 935 | 128,128,128; RM/bf16 or f16, RM/bf16 or f16 | 1 | 128,128,128 | repeat 4,1,1; 2×8×8 | D kSmemSize = 32768 B | L128×2, L128p×4, L96p×3, BP×4, BAR×8; arr_b43, arr_g1; mma_bf16×1, mma_f16×1 | body |
| `..._bf16_nt_128x256x64.h` (g64, op157) | 812 | 128,256,64; A CM/bf16, B bf16; **no B layout check** | n/s | 128,256,64 | 4w; 8×4×4 bf16 | D smem_data[kSmemPerBuffer*2], kSmemPerBuffer=8192 elem = 32768 B | L128bp×2, L64p×2, L96p×3, BP×49, BAR×2; arr_g3; mma_bf16×1 | body |
| `..._bf16_tt_256x256x64.h` (g65, op131) | 780 | 256,256,64; RM/bf16, RM/bf16 | n/s | 256,256,64 | 4w; 16×2×4 bf16 | D uint8_t smem[kASmemSize*2], kASmemSize=32768 -> 65536 B | L32, L32p, L64, L64p, L96p×3, BP×32; arr_g1; mma_bf16×1; sync2 | body |
| `..._fp32_nn_128x128x32.h` (g65, op128) | 591 | 128,128,32; CM/f32, CM/f32; InstrK4 | 2 | 128,128,32 | 4w; 2×8×8 f32 | S kSizeB*sizeof(T)*kStage = 32768 B | L128bp×2, L64p×2, L96p×3; arr_g5; mma_f32×1; sync4 | body |
| `..._fp32_nt_128x128x32.h` (g67, op135) | 742 | 128,128,32; CM/f32, RM/f32; InstrK4 | 4 | 128,128,32 | 4w; 4×4×8 f32 | S kABSmemSize = 32768 B | L128bp×4, L96p×3, BAR×1; arr_b1, arr_g2; mma_f32×1 | body |
| `..._fp32_tn_128x128x32.h` (g65, op128) | 586 | 128,128,32; RM/f32, CM/f32; InstrK4 | 4 | 128,128,32 | 2×2; 4×4×8 f32 | S 2*kABSize*sizeof(T) = 32768 B | L128bp×4, L96p×3, BAR×3; arr_b1, arr_g4; mma_f32×13 | body |
| `..._fp32_tt_128x64x64.h` (g67, op135) | 570 | 128,64,64; RM/f32, RM/f32; InstrK4 | 1 | **128,64,32** (guard K=64, body kTileK=32) | 4w; 2×4×8 f32 | S (M*K+M*K)*sizeof(T) with K=32 = 32768 B | L128p×4, L96p×3, BAR×2; arr_b2, arr_g4; mma_f32×64 | body |
| `..._i8_nn_256x128x128.h` (g59, op121) | 1137 | 256,128,128; CM/i8, CM/i8 | 8 | 256,128,128 | 4×1; 4×8×8 i8 | S kSizeB*2 = 32768 B | L128bp×2, L32p×3, L96p×3, BAR×2; arr_b32, arr_g3; mma_i8×1 | body |
| `..._i8_nt_256x128x128.h` (g59, op121) | 1129 | 256,128,128; CM/i8, RM/i8 | 4, SmemK=64 | 256,128,128 (smem K=64) | 4×1; 4×8×4 i8 | S kSizeA+kSizeB = 24576 B | L128bp×11, L96p×3; arr_g1; mma_i8×1; sync6 | body |
| `..._i8_tn_128x128x128.h` (g59, op121) | 792 | 128,128,128; RM/i8, CM/i8 | 2 | 128,128,128 | 2×2; 4×4×8 i8 | S kSizeA+kSizeB = 32768 B | L128×2, L128p×4, L96p×3; arr_g1; mma_i8×3; sync7 | body |
| `..._i8_tt_128x256x128.h` (g59, op121) | 1049 | 128,256,128; RM/i8, RM/i8 | n/s | 128,256,128 | 4w; 4×8×8 i8 | S kSharedMemBuffer*kASize*sizeof(T) = 32768 B | L128bp×2, L32p×3, L96p×3, BAR×2; arr_b32, arr_g3; mma_i8×1 | body |
| `..._tf32_nt_128x128x32.h` (g55, op115) | 612 | 128,128,32; CM/f32, RM/f32; InstrK8 | n/s | 128,128,32 | 2×2; 4×4×4 tf32 | S (kSizeA+kSizeB)*sizeof(T) = 32768 B | L128bp×6, L96p×3; arr_b1, arr_g9; mma_tf32×1; sync8 | body |
| `..._tf32_tn_128x128x32.h` (g62, op120) | 552 | 128,128,32; RM/f32, CM/f32; InstrK8 | n/s | 128,128,32 | 2×2; 4×4×4 tf32 | S (kSizeA+kSizeB)*sizeof(T) = 32768 B | L128bp×4, L96p×3; arr_g9; mma_tf32×1; sync8 | body |
| `..._tf32_tn_64x128x64.h` (g58, op112) | 541 | 64,128,64; RM/f32, CM/f32; InstrK8, Warp 64×32×64 | 2 | 64,128,64 | 1×4; 4×2×8 tf32 | X kSizeB/2+kSizeA = 8192 elem = 32768 B | L128, L128b, L128bp, L128p, L96p×3; arr_b1, arr_g6; mma_tf32×1; sync3 | body |
| `..._tf32_tn_64x128x64_64x64x64.h` (g56, op116) | 831 | 64,128,64; RM/f32, CM/f32; Warp 32×64×64, InstrK8 | 2 | 64,128,64 | 1×4; 4×2×8 tf32 | S 64*64+64*64 = 8192 elem = 32768 B | L128, L128b, L128bp×5, L128p, L96p×4; arr_b1, arr_g11; mma_tf32×1; sync8 | body |
| `..._tf32_tt_32x32x128.h` (g62, op120) | 584 | 32,32,128; RM/f32, RM/f32; InstrK8 | 2 | 32,32,128 | 4w; 2×2×16 tf32 | S (M*K+M*K)*kStage*sizeof(T) = 65536 B | L128bp×3, L32bp×3, L96p×3, BAR×7; arr_b3, arr_g5; mma_tf32×1; sync0 | body |

Notes: `bf16_nt_128x256x64` checks only A's layout and both elements, so a
row-major B also selects it; the body indexes B as `(N,K)` row-major. All four
`bf16_and_fp16` files emit both `mma_bf16` and `mma_f16` in mutually exclusive
dtype branches. `tf32_tn_64x128x64_64x64x64` is the C500-AP-aware two-tile
variant (`kC500ApNums`, `blocks_every_group`, residual-block path). The
`tf32_tn_64x128x64` and the `bf16_and_fp16_tt` rows use caller/extern dynamic
shared memory; the rest of this family uses a static `__shared__` array.

#### 2.3.6 `maca_moe_mma_multistage/` - 15 specializations

Public counterpart: none. All rows consume `MoeParams` and
`num_tokens_post_padded`, scatter rows through `rowC`, and guard on the exact
`Stages`/`mStages` values shown.

| File (g, op) | L | Guard: M,N,K; A/B layout+element; extra | st | tile | wave; mma | smem | Builtins and arrive counts | op |
|---|---|---|---|---|---|---|---|---|
| `maca_moe_mma_multistage/maca_moe_mma_multistage_bf16_tn_128x128x64.h` (g57, op124) | 752 | 128,128,64; RM/bf16, CM/bf16 | 4 | 128,128,64 | 2×2; 4×4×4 bf16 | S (kABSize+kABSize)*sizeof(T) = 32768 B | L128×4, L128b, L128bp×4, L32, L32p, BP×1, IG×1, SB×2, SE×2, STG64p×1, BAR×2; arr_b1, arr_g9; mma_bf16×1 | body |
| `..._i8_tn_128x128x128.h` (g62, op172) | 596 | 128,128,128; RM/i8, CM/i8; Stages==1 | n/s | 128,128,128 | 4×1; 2×8×8 i8 | X kSizeA+kSizeB = 32768 B | L128, L128p×3, L32×3; mma_i8×2; sync3 | body |
| `..._i8_tn_128x128x128_2stage.h` (g62, op172) | 829 | 128,128,128; RM/i8, CM/i8; Stages==2 | 2 | 128,128,128 | 2×2; 4×4×8 i8 | X kSizeA+kSizeB = 32768 B | L128, L128p×5, L32×4; mma_i8×3; sync7 | body |
| `..._i8_tn_128x128x256_m4.h` (g62, op170) | 754 | 128,128,256; RM/i8, CM/i8; mStages==4 | 4 | 128,128,256 | 2×2; 4×4×16 i8 | S 2*kABSize = 65536 B; advertised `kSmemSize = 0` is stale | L128×4, L128b, L128bp×3, L32, BP×1, BAR×2; arr_b1, arr_g2; mma_i8×2 | body |
| `..._i8_tn_128x128x64.h` (g70, op174) | 492 | 128,128,64; RM/i8, CM/i8; Stages==1 | n/s | 128,128,64 | 4×1; 2×8×4 i8 | X kSizeA+kSizeB = 32768 B | L128, L128p×3, L32×3; mma_i8×2; sync3 | body |
| `..._i8_tn_16x128x128.h` (g63, op136) | 387 | 16,128,128; RM/i8, CM/i8 | 1 | 16,128,128 | 1×4; 1×2×8 i8 | S kSizeA*2+kSizeB = 20480 B | L128, L128b, L128bp×3, BAR×2; arr_g2; mma_i8×1; sync1 | body |
| `..._i8_tn_16x128x256.h` (g62, op132) | 471 | 16,128,256; RM/i8, CM/i8 | 2 | 16,128,256 | 1×4; 1×2×16 i8 | S kSizeB/2+kSizeA = 20480 B | L128×2, L128bp×2, L128p, BP×1; arr_b4, arr_g4; mma_i8×1; sync3 | body |
| `..._i8_tn_16x256x64.h` (g71, op135) | 399 | 16,256,64; RM/i8, CM/i8 | 1 | 16,256,64 | 1×4; 1×4×4 i8 | S kSizeA*4+kSizeB = 20480 B | L128, L128b, L128bp×3; arr_g5; mma_i8×1; sync3 | body |
| `..._i8_tn_16x64x256_2stage.h` (g63, op173) | 442 | 16,64,256; RM/i8, CM/i8; Stages==2 | 2 | 16,64,256 | 4w-K; 1×4×4 i8 | S max(kSmemSizeC, kSmemSizeAB) | L128b, L128bp×3, L32, BAR×3; arr_g3; mma_i8×1; sync3 | body |
| `..._i8_tn_32x128x128.h` (g62, op132) | 434 | 32,128,128; RM/i8, CM/i8 | 2 | 32,128,128 | 1×4; 2×2×8 i8 | S kSizeA+kSizeB = 20480 B | L128×2, L128b, L128bp×3, BP×1, BAR×2; arr_g3; mma_i8×1; sync1 | body |
| `..._i8_tn_32x128x256.h` (g62, op132) | 500 | 32,128,256; RM/i8, CM/i8 | 2 | 32,128,256 | 1×4; 2×2×16 i8 | S kSizeB/2+kSizeA = 24576 B | L128×3, L128bp×4, L128p, BP×1; arr_b2, arr_g6; mma_i8×1; sync3 | body |
| `..._i8_tn_64x128x128.h` (g71, op137) | 527 | 64,128,128; RM/i8, CM/i8 | 1 | 64,128,128 | 1×4; 4×2×8 i8 | S kSizeA+kSizeB/2 = 16384 B | L128×5, L128bp×2, L128p×2, L32; arr_b1, arr_g2; mma_i8×1; sync3 | body |
| `..._i8_tn_64x128x256.h` (g71, op137) | 549 | 64,128,256; RM/i8, CM/i8 | 2 | 64,128,256 | 1×4; 4×2×16 i8 | S kSizeB/2+kSizeA = 32768 B | L128×2, L128bp×2, L128p, L32; arr_b2, arr_g5; mma_i8×1; sync3 | body |
| `..._w4a16_tn_128x128x128.h` (g62, op132) | 810 | 128,128,128; RM/bf16, CM/u8 | n/s | 128,128,128 | 1×4; 8×2×8 bf16 | S kSizeA = 32768 B | L128×9, L128bp×2, L128p, L16p, L8p, BP×1, BAR×1; arr_g8; mma_bf16×1; sync7 | body |
| `..._w4a16_tn_16x128x128.h` (g62, op132) | 499 | 16,128,128; RM/bf16, CM/u8 | 2 | 16,128,128 | 1×4; 1×2×8 bf16 | S kSizeB/2+kSizeA = 12288 B | L128×2, L128bp×2, L128p, L16p, L8p, BP×1; arr_b3, arr_g3; mma_bf16×1; sync4 | body |

Notes: `bf16_tn_128x128x64` is the only file in this directory that includes
`maca_mma_multistage.h` instead of the Moe family header; it is also the only
one using `IG`, `SB/SE`, and `STG64p` (the MoE top-k epilogue). The two
`w4a16` rows take `uint8_t` B, extract nibbles with `SBFE`, apply a per-group
zero point (`L8p`) and `scale_b`, then convert to bf16. The m4 row advertises
`kSmemSize = 0` even though it declares a 65536-byte static array; the
advertised value is used only if a caller allocates dynamic smem.

#### 2.3.7 `maca_masked_grouped_mma_multistage/` - 1 specialization

Public counterpart: none. Selected by `DefaulMacaMaskedGroupedMma` ->
`kernel::MacaMaskedGroupedGemm` -> `MacaMaskedGroupedGemmAdapter`.

| File (g, op) | L | Guard: M,N,K; A/B layout+element | st | tile | wave; mma | smem | Builtins and arrive counts | op |
|---|---|---|---|---|---|---|---|---|
| `maca_masked_grouped_mma_multistage/maca_masked_grouped_mma_multistage_i8_tn_128x128x256.h` (g63, op149) | 758 | 128,128,256; RM/i8, CM/i8 | 4 | 128,128,256 | 2×2; 4×4×16 i8 | X kABSize*2*sizeof(T) = 65536 B | L128bp×4, BAR×2; arr_b1, arr_g2; mma_i8×2 | body |

Signature (differs from the family primary):
`template<typename OutputOp> operator()(OutputOp, const void* Aptr, const void*
Bptr, void* Cptr, int M, int N, int K, int lda, int ldb, int* Mask, int
mask_value, INT4 output[], void* smem_data = nullptr, int iter = 0)`. The body
runs the mask epilogue in-register and writes through `output[]`; the kernel
call swaps B/A and N/M for the transposed masked layout.

#### 2.3.8 `maca_contiguous_grouped_mma_multistage/` - 5 specializations

Public counterpart: none. Selected by `DefaulMacaContiguousGroupedMma` ->
`kernel::MacaContiguousGemmGrouped` -> `MacaContiguousGemmGroupedAdapter`.
Every per-shape body implements **one CTA tile** with the single-problem
signature; the group loop is outside the operator.

| File (g, op) | L | Guard: M,N,K; A/B layout+element | st | tile | wave; mma | smem | Builtins and arrive counts | op |
|---|---|---|---|---|---|---|---|---|
| `maca_contiguous_grouped_mma_multistage/maca_contiguous_grouped_mma_multistage_i8_tn_128x128x256.h` (g63, op149) | 653 | 128,128,256; RM/i8, CM/i8 | 4 | 128,128,256 | 2×2; 4×4×16 i8 | X kABSize*2*sizeof(T) = 65536 B | L128bp×4, BAR×2; arr_b1, arr_g2; mma_i8×2 | body |
| `..._i8_tn_16x128x256.h` (g63, op144) | 448 | 16,128,256; RM/i8, CM/i8 | 2 | Shape 16,128,256 | 1×4; 1×2×16 i8 | X kSizeB/2+kSizeA = 20480 B | L128, L128b, L128bp, L128p×2; arr_b4, arr_g4; mma_i8×1; sync3 | body |
| `..._i8_tn_32x128x256.h` (g63, op144) | 420 | 32,128,256; RM/i8, CM/i8 | 2 | Shape 32,128,256 | 1×4; 2×2×16 i8 | X kSizeB/2+kSizeA = 24576 B | L128, L128b, L128bp, L128p; arr_b2, arr_g5; mma_i8×1; sync3 | body |
| `..._i8_tn_64x128x256.h` (g63, op144) | 490 | 64,128,256; RM/i8, CM/i8 | 2 | Shape 64,128,256 | 1×4; 4×2×16 i8 | X kSizeB/2+kSizeA = 32768 B | L128, L128b, L128bp, L128p; arr_b2, arr_g5; mma_i8×1; sync3 | body |
| `..._w8a16_tt_128x128x64.h` (g60, op158) | 438 | 128,128,64; RM/bf16, RM/i8 | 1 | 128,128,64 | 4×1; 2×8×4 bf16 | X (kSizeA+kSizeB)*kStages = 49152 B | L128, L128b, L128bp×3, BP×1, BAR×2; arr_g2; mma_bf16×1, SBFE×16; sync1 | body |

The w8a16 row takes the extra `(const void* scale_b_ptr, int batch_B)` after
`Bptr` (see the call at `maca_contiguous_grouped_gemm.h:696-705`). It loads the
per-column bf16 scale with `L128` and dequantizes int8 B in registers with
`SBFE` and `NumericArrayConverter<bf16,float>`.

#### 2.3.9 `maca_mma_splitk_parallel/` - 1 standalone kernel

Public counterpart: none. This directory contains no class template and no
threadblock operator.

| File | L | Entity | Guard | st | tile | wave; mma | smem | Builtins and counts |
|---|---|---|---|---|---|---|---|---|
| `maca_mma_splitk_parallel/maca_mma_splitk_parallel_f16_tn_128x128x64.h` | 674 | `template<typename EpilogueOutputOp_> __global__ void hgemm_tnt_128x128x64_2stage_2wave` (L41-49) | none (runtime M,N,K; uses `EpilogueOutputOp` flags `is_a_pertensor`, `is_b_pertensor`, `if_bias`, `no_fuse`) | 2 | 128,128,64 | 2×2; 4×4×4 f16 (source comment says `// 8` at L91 but `kTileK/16 = 4`) | S `uint8_t smem[kSmemSize*sizeof(T)]` with `kSmemSize=kSizeA+kSizeB=32768` -> 65536 B | L128×2, L128p×4, mma_f16×1, STG64p×1, STG128p×1; sync7; no arrive/barrier |

The kernel supports `split_k_slices == 1` (fused epilogue, direct
`STG64p` store of the output type) and `split_k_slices > 1` (writes FP32
partials with `STG128p` into a `[split_k_slices, M, N]` workspace). It is
launched by `macaMctlassGemmSplitkParallel` at
`frontend_op/mctlass_splitk_parallel_gemm.h:492-496` with grid/block set by the
frontend; it is not part of the `Maca*Mma*Multistage` hierarchy.

## 3. Mechanism of the Maca per-shape specializations

The specializations do not use `MmaTensorOp`, `SmemIterator`, the CUTLASS
cp.async pipeline, or the `MmaPolicy` operator at all — they only reuse
`Policy_::Operator::InstructionShape` in a few guards. Some do use the MACA
`arch::maca_*` copy helpers (`arch::maca_cp_async_zfill`,
`arch::maca_global_load`, `arch::maca_cp_async_wait`, `arch::maca_barrier`,
declared under `mctlass/arch/maca_memory.h`). Each body is a fully unrolled,
hand-scheduled MACA kernel:

1. **Global to shared/register staging.** `__builtin_mxc_ldg_b128_bsm_predicator`
   (with a predicate and `MACA_ICMP_SLT/EQ`) or `__builtin_mxc_ldg_b128_predicator`
   loads 16 B per thread. Some shapes go global→shared→register with `LDS`
   macros, others load B straight to registers and stage only A.
2. **Barrier accounting.** `arrive_gvmcnt(n)` expands to
   `__builtin_mxc_arrive(64 + n)` and `arrive_bsmcnt(n)` to
   `__builtin_mxc_arrive(4096 + 128 * n)`
   (`SDK:mctlass/maca_kernel_utils.hpp:6-7`); the wait is
   `__builtin_mxc_barrier_inst()`. `__syncthreadshared()` is used in a few
   specializations instead.
3. **MMA.** `BUILTIN_MMA_16X16X16_I8` -> `__builtin_mxc_mma_16x16x16i8`;
   `__builtin_mxc_mma_16x16x16bf16` / `...f16`;
   `__builtin_mxc_mma_16x16x8tf32`; `BUILTIN_MMA_16X16X4_F32` ->
   `__builtin_mxc_mma_16x16x4f32`.
4. **Quantized weights.** w8a16/w4a16 variants extract int8 or int4 lanes with
   `__builtin_mxc_sbfe`, convert to float, multiply by a per-column or per-group
   `scale_b` (optionally loaded with `__builtin_mxc_ldg_b16_predicator`), convert
   to bf16 with `NumericArrayConverter`, and feed the bf16 MMA.
5. **Shared memory.** Either a static `__shared__ uint8_t smem[kSmemSize]` inside
   the specialization (e.g. group bf16 tn `:202`, group i8 tn `:204`, group fp32
   tn `:236`, moe bf16 `:243`) or a caller-supplied `smem`/`smem_data` pointer
   (mma i8 tn `:168`, masked `:202`, moe i8 2stage `:226`). The advertised
   `kSmemSize` values include 49152 (`i8_tt_32x64x128`) and 65536
   (`i8_tt_32x512x128`), i.e. the 64 KiB per-AP budget of C500 is fully used by
   the largest shapes. `LDS`/`STS` are plain vector loads/stores bracketed by
   `cp_async_fenc()`, which expands to an empty `asm(";--------------")`
   (`maca_kernel_utils.hpp:25`) and is only a scheduling barrier.
6. **Layout permutation.** f16/bf16 and int8 group kernels frequently permute
   fragments with `__builtin_mxc_byte_perm` (`permute_4x4_i8`/`permute_8x4_i8`
   for int8 in `maca_kernel_utils.hpp:27-57`); the `nn`/`nt`/`tt` group files
   differ mostly in this permutation and in whether A/B are loaded through shared
   memory or straight to registers.
7. **TF32 rounding.** tf32 group variants apply
   `ROUND_FP32_BEFORE_CVT_TF32(dst, src)` = `dst = src + 0x1000u` on the fp32
   bit pattern (SDK group tf32 tn file `:157`) before
   `__builtin_mxc_mma_16x16x8tf32`. The `tf32_tn_64x128x64_64x64x64` file also
   contains a C500-AP-aware group split (`kC500ApNums`, `blocks_every_group`,
   residual-block handling) so the two-tile kernel maps evenly onto the
   available APs.
8. **Grouped/Moe addressing.** Group variants walk `problem_sizes[i]` at runtime
   and derive `(M,N,K,idx)` from `same_m`/`same_n`; Moe variants read
   `expert_ids_ptr[bidx]`, `token_ids_ptr[...]`, apply `topk`/`topk_bits`, and
   scatter output rows through `rowC`. The Moe bf16 file additionally emits
   `__builtin_mxc_igroup_config` and `__builtin_mxc_schedbound_begin/end`.
9. **MoE w4a16 dequantization.** The two Moe `w4a16` files use a different
   scheme from the mma-family w4a16: B element is `uint8_t`, a per-group
   zero-point is loaded with `__builtin_mxc_ldg_b8_predicator`, and the body
   computes `(b - zp_b) * scale_b` with `group_size_bits` before the bf16 MMA.

The per-shape body is therefore a different kernel per shape, not a template
parameterization of one kernel. Stage counts, wave layout (`kWaveSize = 64`),
thread count (256), and shared-memory size are baked into each file.

## 4. Which Maca class is actually reached

The Maca layer is reached only through the SDK kernel classes; there is no
`DefaultMma` fallback into it.

| Family class | Default wrapper (aggregator) | Effective kernel class (locator) | Device adapter / frontend entry |
|---|---|---|---|
| `MacaMmaMultistage` | `DefaultMacaMma` (`maca_default_mma.h:122-164`) | `DefaultMacaGemm::GemmKernel` (`maca_default_gemm.h:162-199`), wrapped as `kernel::MacaGemmUniversal` (`maca_default_gemm_universal.h:208`) | `device::MacaGemmUniversalAdapter` (`maca_gemm_universal_adapter.h:24`) via `MacaGemmUniversalBase`; `frontend_op/gemm_config.h:106` |
| `MacaGroupMmaMultistage` | `DefaulMacaGroupMma` (`maca_default_group_mma.h:120-164`) | `DefaultGroupGemm::GemmKernel`, wrapped as `kernel::MacaGemmGrouped` (`maca_default_gemm_grouped.h:205`) | `device::MacaGemmGroupedAdapter` (`maca_gemm_grouped_adapter.h:13`) |
| `MacaMoeMmaMultistage` | `DefaultMacaMoeMma` (`maca_default_moe_mma.h:123-170`) | `DefaultMoeGemm::GemmKernel` (`maca_default_moe_gemm.h:166-215`), wrapped as `kernel::MacaGemmMoe` (`maca_default_gemm_moe.h:194`) | `device::MacaGemmMoeAdapter` (`maca_gemm_moe_adapter.h:13`) |
| `MacaMaskedGroupedMmaMultistage` | `DefaulMacaMaskedGroupedMma` (`maca_default_masked_grouped_mma.h:119-163`) | `MacaDefaultMaskedGemm::GemmKernel` (`maca_default_masked_grouped_gemm.h:155-181`), wrapped as `kernel::MacaMaskedGroupedGemm` (`maca_default_gemm_masked_grouped.h:207`) | `device::MacaMaskedGroupedGemmAdapter` (`maca_masked_grouped_gemm_adapter.h:22`) |
| `MacaContiguousGroupedMmaMultistage` | `DefaulMacaContiguousGroupedMma` (`maca_default_contiguous_grouped_mma.h:120-164`) | `MacaDefaultContiguousGroupedGemm::GemmKernel` (`maca_default_contiguous_grouped_gemm.h:162-189`), wrapped as `kernel::MacaContiguousGemmGrouped` (`maca_default_gemm_contiguous_grouped.h:200`) | `device::MacaContiguousGemmGroupedAdapter` (`maca_contiguous_grouped_gemm_adapter.h:13`) |
| — (standalone kernel) | — | `hgemm_tnt_128x128x64_2stage_2wave` (`maca_mma_splitk_parallel/maca_mma_splitk_parallel_f16_tn_128x128x64.h:41-49`) | frontend `macaMctlassGemmSplitkParallel` (`mctlass_splitk_parallel_gemm.h:40`), launch `:492-496` |

The legacy headers `maca_default_group_gemm.h`, `maca_default_moe_gemm.h`,
`maca_default_masked_grouped_gemm.h` and `maca_default_contiguous_grouped_gemm.h`
are all still included by their `maca_default_gemm_*` successor, so none of the
five families is orphaned. The old top-level names `MacaDefaultGemm`,
`MacaDefaultGroupGemm`, `MacaDefaultMoeGemm` do **not** exist; the actual names
are `DefaultMacaGemm`, `DefaultGroupGemm`, `DefaultMoeGemm`.

## 5. Invariants

- A `Maca*Mma*Multistage` instantiation is only functional when one per-shape
  file's enable_if is satisfied exactly. There is no fallback and no diagnostic.
- `BlockShape_::kK` is a compile-time tile K, not the runtime K. Runtime K may be
  smaller; the bodies predicate the K tail (`k_head`, `MACA_ICMP_SLT`).
- The layout convention must be read from the file suffix, not from CUTLASS
  intuition: TN = A RM / B CM.
- `IteratorA_::Element` and `IteratorB_::Element` are the discriminating types,
  not `ElementA_`/`ElementB_` template names.
- `MacaSpecialTag_` must not be used to select behaviour: it is dead.
- `Stages`/`mStages` only matter where the guard says so (some Moe shapes);
  otherwise two different `Stages` values select the same specialization, whose
  body still uses its baked stage count.
- `kSmemSize` is the required dynamic-smem size for shapes that take an external
  `smem` pointer; for shapes with a static `__shared__` array the pointer is
  ignored.
- All five families require `LayoutC` to be `RowMajor` or `AffineRankN<2>`
  (`static_assert` in each default wrapper, e.g. `maca_default_mma.h:128-130`).
- The `Maca*` classes are SDK-only. Code compiled against the public 2.20.2 tree
  cannot instantiate them.

## Vendored trees: FlashMLA @ b246af19, flashattn @ 8f27984, McFlashInfer @ 4d23f89

Two more copies of this directory are vendored by kernel repos: FlashMLA
`csrc/mctlass` at `b246af19465084b1a97d4de480c3ea0c1b356e4c` and flashattn
`csrc/mctlass` at `8f279843ce18cb5c1c9e695267e28060d0b6273c`. The deep3 A3 pass
reports them code-identical across the 80 `gemm/{thread,threadblock,warp}` files
(comment-only deletions in 11 flashmla files), and flashattn code-identical to
McFlashInfer 80/80; 79/80 are sha256-identical, the one difference
(`warp/mma_tensor_op_tile_iterator.h`) being two author comments. Public 2.20.2
differs in 30 files and lacks the five headers listed
below. Locators in this section are relative to
`csrc/mctlass/include/mctlass/gemm/threadblock/` in the named tree and never
apply to public/SDK.

Inventory: 42 threadblock headers per vendor tree, 0 `maca_*` files, and no
S1-S8 Maca-layout `MmaMultistage` specializations; `mma_multistage.h` is 745
lines with a single class (`:91`). `default_mma.h` is 823 lines with 10
`DefaultMma` specializations (`:151, :227, :289, :353, :431, :514, :598, :657,
:726, :786`) versus 14 public / 15 SDK. The whole slice is 80 files / 56,843
lines in FlashMLA and 80 / 56,898 in flashattn.

| Vendor-only family | Locator | Role |
|---|---|---|
| `DefaultEllMma` | `default_ell_mma.h:103` primary; 10 specializations, first `:133` | ELL policy factory producing `EllMmaPipelined` (e.g. `:156`) |
| `EllMmaPipelined` | `ell_mma_pipelined.h:92` | `MmaBase<...,2>` ELL mainloop |
| `EllMmaMultistage` | `ell_mma_multistage.h:89` | cp.async ELL mainloop, `ArchTag=Sm80` `:126` |
| `index_remat` | `index_remat.h:49-97` | `Rematerialize{Thread,Block}{Idx,Dim}{X,Y,Z}` helpers |
| StreamK swizzle | `threadblock_swizzle_streamk.h:214`, `:216`, `:95` | `Print()` body under `#ifndef __MACA_ARCH__` (empty on MACA); `kDpEfficiencyThreshold=0.92f` defined but unused |

Five headers absent from public 2.20.2: `default_ell_mma.h`,
`ell_mma_pipelined.h`, `ell_mma_multistage.h`, `index_remat.h` and
`threadblock_swizzle_streamk.h`. The vendor `mma_with_reduction_multistage.h`
is malformed (`:237-241`, `:270-274`), while public is correct (547 vs 539
lines); see `api-mctlass-threadblock-mma`. The vendored
`mma_tensor_op_tile_iterator_sm80.h` (warp family) is 2,946 lines in FlashMLA
and 2,958 in flashattn, and lacks the public int8 Canonical specialization; see
`api-mctlass-warp-mma`. Severity: dormant in the audited source tree (no
non-vendor include at either pin); a unity or out-of-`csrc` build is not ruled
out (reachability note in `api-mctlass-threadblock-mma`).

### McFlashInfer `3rdparty/mcTlass` @ 4d23f89

Third lineage on its 92-file `gemm/device` + `gemm/kernel` slice: 21 files
identical / 51 changed / 20 added versus both public 3d125cdd and SDK 3.8.2.6
(42,804 lines). Public and SDK are one semantic artifact for the slice: all 72
shared files are byte-identical except whitespace-only `kernel/gemm_grouped.h`
(`diff -w` empty). Threadblock caveat: **no Maca threadblock mainloop
specializations** — `threadblock/mma_multistage.h` is 745 lines / 0 lines
containing `Maca` (public 6,121 / 122 lines, 130 occurrences),
`default_mma_core_sm80.h` has 0, and
`kernel/gemm_universal.h` is 698 lines / 0 with none of public's Maca layout
specialization (public 1,378 lines). Only the four Maca multiplicand layouts at
`layout/tensor_op_multiplicand_sm75.h:1161, :1266, :1373, :1474` survive,
consumed by the warp iterators. The live grouped kernel launches
`64 * WarpCount::kCount` (`kernel/gemm_grouped.h:116`) while the persistent
visitor is 32-lane: `kThreadsPerWarp=32`
(`kernel/grouped_problem_visitor.h:219`), `0xffffffff` shuffles (`:248, :255,
:303`) and unconditional `__popc(__ballot_sync)` (`:313`); runtime coherence is
an open question, not asserted. The vendor-only 3.x surface is dead:
`kernel/gemm_universal.hpp:68-73` includes only `sm70_gemm.hpp`, the four sm90
TMA includes are commented `// TODO(qili)`, and
`kernel/sm90_tile_scheduler.hpp:156-165` assumes GH100 GPCs. Locators:
McFlashInfer `3rdparty/mcTlass` @ `4d23f89` (root
`.../McFlashInfer/3rdparty/mcTlass/include/mctlass/`; the layout file is under
`include/mctlass/layout/`, not `gemm/`).

## 6. Failure modes and dead/unreferenced items

**Silent no-op on shape miss.** If the requested `(M,N,K)`, layout pair or dtype
is not in the 60-file whitelist, overload resolution picks the family primary,
whose `operator()` is empty. The kernel class still launches and the epilogue
still stores whatever was in the output buffer. This is the single most important
failure mode of the Maca layer; there is no `static_assert` on "a
specialization exists".

**Public has no fp64 multistage path.** The fp64 `DefaultMma` exists only at
SDK `default_mma.h:386-421`, and the four fp64 `DefaultMmaCore` specializations
only at SDK `default_mma_core_sm80.h:3863-3964`, `:4113-4218`, `:4499-4606`,
`:4757-4864`. Public `default_mma.h:386-421` is the `tfloat32_t` entry, so the
same bare locator means different types in the two trees. Public cannot
instantiate an fp64 `DefaultMma` multistage entry.

**Dead `#if 0` copies are not live wiring.** In public
`default_mma_core_sm80.h` the core at `:1362` and the Maca block containing
`:4058` sit inside `#if 0` ranges `:1338-1468` and `:3978-4106`; only the live
Maca cores (`:3073`, `:3205`, `:3345`, `:3485`, `:3616`, `:3744`, `:3870`,
`:4130`, `:4262`) instantiate a usable `DefaultMmaTensorOp`. There are two
`#if 0` blocks in the file, not four; the SDK's second block is `:4221-4349`.

**S6 ignores `SharedMemoryClear`.** The `mma_multistage.h` S6 specialization
(`:4101`) accepts the option but has no `kZfill` tail and never branches on it;
S1/S2 are generic in `Stages` while S3-S8 fix the literal 2. See
`api-mctlass-threadblock-mma`.

**Arch guard zeroes the MMA.** `maca_kernel_utils.hpp:9-23` defines
`BUILTIN_MMA_16X16X16_I8` and `BUILTIN_MMA_16X16X4_F32` as `__builtin_mxc_*`
only for `__MACA_ARCH__ == 1000 || 1089`, and as literal `0` for `1500`, `1501`,
`1600` (with a `TODO: support c600 buildin function`). On the 1500/1501/1600
targets the i8 and fp32 specializations therefore compile and accumulate zero.
For any other `__MACA_ARCH__` value the macros are undefined and the file fails
to compile. The bf16/f16/tf32 builtins are not behind this guard.

**Dead template arguments.** `MacaSpecialTag_` is in every specialization's
template argument list but in no enable_if and no body; hardcoded
`static constexpr bool MacaSpecialTag` members (sometimes `true`, sometimes
`false`, e.g. group bf16 tn `:94` true vs group fp32 tn `:91` false) are never
read. `DefaultMacaMmaCore`'s `AccumulatorsInRowMajor`/`CacheOpA/CacheOpB` are
accepted but `kCacheOpA/B` are forced to `Builtin` (`maca_default_mma_core.h:115-118`).

**B-element typo in two wrappers.** `maca_default_mma.h:142-145` and
`maca_default_moe_mma.h:147-150` pass `ElementA` where `ElementB` is meant. Any
code that inspects `MmaCore::MmaTensorOp`'s B element on the w8a16/w4a16 paths
will see bf16 rather than int8/uint4b_t. The per-shape body is unaffected.

**Missing layout guard.** `maca_group_mma_multistage_bf16_nt_128x256x64.h:54-70`
checks only A's layout and both element types; a row-major B also matches, and
the body indexes B as row-major `(N,K)`. This is harmless only because no other
bf16 128×256×64 specialization exists.

**Unreferenced classes in the public tree.**

- `GemmSplitKIdentityThreadblockSwizzle` (`threadblock_swizzle.h:322`) — zero
  referrers in the SDK; only the Horizontal variant is used.
- `DefaultMmaCoreWithAccessSize` (`default_mma_core_with_access_size.h:107`) —
  only self-references; no header or kernel uses it.
- `MmaSingleStage` (`mma_singlestage.h:82`) — reached only by the WMMA
  `DefaultMma` at public `default_mma.h:1042` (SDK `:1103`), i.e. only for
  `OpClassWmmaTensorOp`. No `Maca*` path uses it.
- Sparse family (`mma_sparse_*`, `default_sparse_mma.h`,
  `default_mma_core_sparse_sm80.h`) — reachable via
  `gemm/kernel/default_gemm_sparse.h`, but no Maca kernel or frontend path
  selects it.
- Planar-complex and complex/TRMM families — reachable through the
  `default_*_complex`/`default_trmm*` kernels, but no Maca path selects them.
- Reduction/layernorm/softmax fusion — reachable through their device kernels,
  but no Maca path selects them.

**Family-specific dead shapes.** The mma family contains 96-wide and 512-wide N
tiles (`16x96`, `32x96`, `64x96`, `32x512`) and 16-row M tiles. These are
whitelist entries, not necessarily requested by the frontend; they are only
reachable if a caller passes that exact `ThreadblockShape`. The `Stages == 1`,
`Stages == 2` and `mStages == 4` Moe guards similarly make the other stage
values fall through to the empty primary.

**Standalone file in the directory.** `maca_mma_splitk_parallel/...f16...h` is a
`__global__` kernel, not a threadblock operator; it should not be counted as one.

## 7. MACA vs public/CUTLASS boundary

- The public snapshot has **no** `maca_*` file anywhere (0 matches); the SDK has
  190 `maca*` paths under `mctlass/`. The entire Maca layer in this page is
  SDK-only, even though the shared CUTLASS-derived headers are byte-identical
  between the trees.
- The public tree also contains zero `MacaMmaTensorOp`/`MacaDefaultMmaCore`
  occurrences. Its Maca route is the classic one: live Maca cores in
  `default_mma_core_sm80.h` build Maca Smem layouts and instantiate the public
  `DefaultMmaTensorOp` (e.g. `:3870-3975`, instantiation `:3968`), and
  `gemm_universal.h:703-742` gates the kernel on the same layout pairs. The
  SDK's `MacaDefaultMmaCore`/`MacaMmaTensorOp` shim is a separate track; see
  `api-mctlass-warp-mma`.
- The public `MmaMultistage` is not pure CUTLASS: its 8 partial specializations
  at `mma_multistage.h:711-5519` are selected by `Maca*` shared-memory layout
  types and are the public-tree MACA fast paths. `MacaSpecialTag_` is inert, but
  layout-based dispatch is real.
- `DefaultMmaCore` has no `ArchTag` parameter; `sm70`/`sm75`/`sm80` in the file
  names describe instruction-shape families, not device gates. On MACA the
  generic `sm80` TensorOp cores (`default_mma_core_sm80.h:1246, 1502, 1640,
  1773`) are the policy cores used for fp16/bf16.
- WMMA is enabled on MACA: `arch/wmma.h:43-45` defines
  `MCTLASS_ARCH_WMMA_ENABLED` and `MCTLASS_ARCH_WMMA_SM70_ENABLED` when
  `__MACA_ARCH__` is defined. The `wmma` threadblock cores and `MmaSingleStage`
  therefore compile on MACA, but no `Maca*` kernel or frontend path selects
  `OpClassWmmaTensorOp`; treat that path as untested.
- Complex and sparse paths are CUTLASS-inherited and header-verified only; their
  warp operators reference `arch::Mma` specializations whose MACA device
  behaviour is unverified on this page.
- The device default `ArchTag` is `arch::Sm70` in many device classes
  (e.g. public `gemm/device/gemm_universal.h:84`, SDK
  `gemm/device/maca_gemm_universal.h:55`); that is a
  CUTLASS API default and is overridden by the caller/frontend. It does not mean
  the sm70 core is used.

## 8. Verbatim anchors

Empty primary of the Mma family (the silent no-op path), SDK:

```cpp
// SDK:mctlass/gemm/threadblock/maca_mma_multistage.h:119-123
MCTLASS_DEVICE
void operator()(const void *Aptr, const void *Bptr,
                int M, int N, int K, INT4 output_[4], void *smem_data_ = nullptr,
                int tid = threadIdx.x, int bidx = blockIdx.y,
                int bidy = blockIdx.x, int bidz = blockIdx.z){}
```

Representative per-shape selection guard, SDK:

```cpp
// SDK:mctlass/gemm/threadblock/maca_mma_multistage/maca_mma_multistage_i8_tn_16x64x256.h:66-72
typename std::enable_if<
    (BlockShape_::kM == 16 && BlockShape_::kN == 64 && BlockShape_::kK == 256) &&
    ((std::is_same<typename IteratorA_::Layout, layout::RowMajor>::value) &&
     (std::is_same<typename IteratorB_::Layout, layout::ColumnMajor>::value)) &&
    ((std::is_same<typename IteratorA_::Element, int8_t>::value) &&
     (std::is_same<typename IteratorB_::Element, int8_t>::value)),
    bool>::type>
```

Arch guard for the i8/fp32 builtins, SDK:

```cpp
// SDK:mctlass/maca_kernel_utils.hpp:9-23
#if defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1000 || __MACA_ARCH__ == 1089)
#define BUILTIN_MMA_16X16X16_I8(a, b, c) __builtin_mxc_mma_16x16x16i8(a, b, c);
#endif
#if defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1500 || __MACA_ARCH__ == 1501 || __MACA_ARCH__ == 1600)
#define BUILTIN_MMA_16X16X16_I8(a, b, c) 0
// TODO: support c600 buildin function
#endif
```

## 9. Evidence locators

- `sdk-maca-3-8-2-6` — `/opt/maca/include/mctlass/gemm/threadblock/` (29 shared
  headers and 78 `maca_*` files), `/opt/maca/include/mctlass/gemm/kernel/`,
  `/opt/maca/include/mctlass/gemm/device/`,
  `/opt/maca/include/mctlass/frontend_op/`,
  `/opt/maca/include/mctlass/maca_kernel_utils.hpp`.
- `repo-mctlass-readme-mx` — `/mnt2/kezengxiang/inference/kerenl/mcTlass`
  (37 threadblock headers, 0 `maca_*`).
- Vendored roots: `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/mctlass/include/mctlass/gemm/threadblock/`
  @ `b246af19` (42 headers, 0 `maca_*`);
  `/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/mctlass/include/mctlass/gemm/threadblock/`
  @ `8f27984` (42 headers);
  `/mnt2/kezengxiang/inference/kerenl/McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm/`
  @ `4d23f89` (92-file device+kernel slice; no Maca threadblock mainloop).
- `doc-metax-c500-architecture` — 64 KiB shared memory per AP context for the
  `kSmemSize` budget.
- `doc-mcoplib-c500-optimization-guide` — C500 tile/wave conventions behind the
  TN/TT shape choices.

## 10. Related

`api-mctlass-threadblock-mma` (deep dive on the generic mainloop),
`api-mctlass-default-gemm`, `api-mctlass-device-gemm`, `api-mctlass-multistage`,
`api-mctlass-warp-mma`, `api-mctlass-arch-mma`, `api-mctlass-layout`,
`technique-shared-memory-tiling`, `technique-double-buffering`,
`kernel-grouped-gemm`, `kernel-moe`.
