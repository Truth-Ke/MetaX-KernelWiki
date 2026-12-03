---
id: api-mctlass-default-gemm
title: mcTlass DefaultGemm selection
type: api
api_kind: base-template
api_name: mctlass::gemm::kernel::DefaultGemm
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; other SDK versions unverified"
chips: [c500, c550]
dtypes: [fp16, bf16, int8, fp8, fp32]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, device-gemm, template-programming, threadblock-mma, api-contract]
confidence: verified
evidence_basis: "Every assigned configuration/default-kernel header was read line by line in the installed SDK 3.8.2.6 and in public 2.20.2 (byte-identical where shared). Vendor facts are from the McFlashInfer 3rdparty/mcTlass copy at 4d23f89, re-read at each cited line. Selection statements are header-derived, not benchmarked."
reproducibility: snippet
constraints:
  - "DefaultGemm is a type factory: it selects a GemmKernel from element/layout/alignment/ArchTag/OpClass plus compile-time feature flags."
  - "The primary DefaultGemm is only declared; every legal combination must match one partial specialization or the type is incomplete."
  - "Tile shapes come from the caller or from device::DefaultGemmConfiguration; there is no single default 128x128x32 for all dtypes."
  - "ArchTag selects a specialization (Sm70/Sm75/Sm80). It is not a runtime chip check."
  - "The installed SDK uses DefaultMacaGemm, which adds a required bool IsGroupWiseQuant between Stages and SplitKSerial; it is not template-compatible with DefaultGemm."
  - "MACA default factories cover only OpClassTensorOp + arch::Sm80 in most cases; other ArchTag/OpClass combinations are incomplete types, not fallbacks."
related: [api-mctlass-device-gemm, api-mctlass-threadblock-mma, api-mctlass-warp-mma, api-mctlass-arch-mma, lang-mctlass]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, doc-mcoplib-gemm-tn-configure, commit-mcflashinfer-4d23f89fab84]
aliases: [DefaultMacaGemm, MacaDefaultGemmUniversal, DefaultGroupGemm, DefaultMoeGemm, DefaultGemmSplitKParallel]
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass DefaultGemm selection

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
