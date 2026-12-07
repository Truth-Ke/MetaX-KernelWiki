---
id: api-mctlass-threadblock-mma
title: mcTlass threadblock MMA mainloop
type: api
api_kind: base-template
api_name: mctlass::gemm::threadblock::MmaMultistage
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; public 2.20.2 snapshot 3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d; other SDK versions unverified"
chips: [c500, c550]
dtypes: [fp16, bf16, int8, fp8]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, threadblock-mma, shared-memory-tiling, multistage, api-contract]
confidence: verified
evidence_basis: "Line read of the complete public mma_multistage.h (6121 lines), mma_base.h, mma_pipelined.h, mma_singlestage.h, default_mma.h, default_mma_core.h, default_mma_core_sm80.h (4375 lines) and default_mma_core_simt.h (1723 lines); full unified diff against installed SDK 3.8.2.6 (MCTLASS 2.10.0) mma_multistage.h/default_mma.h/default_mma_core_sm80.h plus line read of every SDK-only Maca* threadblock class. Vendored-tree section read from FlashMLA csrc/mctlass @ b246af19, flashattn csrc/mctlass @ 8f27984 and McFlashInfer 3rdparty/mcTlass @ 4d23f89, plus an include search for gemm/gemm.h; no vendor TU was compiled. Header reading only; no runtime launch."
reproducibility: snippet
constraints:
  - "Shared-memory footprint is Stages x (A tile + B tile) plus epilogue storage; C500 has 64 KiB/AP. The generic MmaBase SharedStorage is ShapeA=(M+padA.row) x (K*Stages+padA.col) and ShapeB=(K*Stages+padB.row) x (N+padB.col)."
  - "CacheOpA/CacheOpB select Global/Always/Streaming/Builtin cache policies; Builtin is the MACA global-to-shared builtin path. With MACA_CP_ASYNC_ACTIVATED=0 the cp.async commit/wait calls are no-ops; SDK 3.8.2.6 lowers Builtin to __builtin_mxc_ldg_b{32,64,128}_bsm_predicator, while public 2.20.2 lowers it to the _vmov_cp_async (llvm.mxc.cp.async.global.to.shared) intrinsic."
  - "Shape_ is the CTA tile (e.g. 128x128x32); the warp tile is carried by Policy_::Operator::Shape. MmaBase computes kWarpGemmIterations = WarpGemm::kK / Operator::Policy::MmaShape::kK and static_asserts it is >1 and even."
  - "MacaSpecialTag_ is inert in both trees: the primary template defines its own member MacaSpecialTag = false (assignment from the parameter is commented out) and seven of the eight specializations do the same; the S6 (multiple-Ldg) specialization does not define the member at all."
  - "Specializations are selected by SmemIterator layout type, and the layout is parameterized by sizeof_bits<Element>, so the 'half' clauses match any 16-bit element (bf16 included) and the 'int8' clauses any 8-bit element that uses the same layout type; the element type itself is not tested by the enable_if."
  - "S1 and S2 accept any Stages, including 2; S3-S8 are partial specializations with Stages fixed to the literal 2 and win by partial ordering for their layouts. S7's constructor takes only (shared_storage, thread_idx, warp_idx, lane_idx); the other specializations accept problem_size_k/ptr_A/ptr_B defaults."
  - "Only S8 uses problem_size_k/ptr_A/ptr_B (K-tail zero fill); the others ignore them. S3/S4 precompute shared-memory pointers in the constructor; S5/S6/S7/S8 stage global loads through v4i register arrays and then write shared memory."
related: [api-mctlass-device-gemm, api-mctlass-warp-mma, api-mctlass-threadblock-mma, technique-shared-memory-tiling, technique-double-buffering]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, repo-flashmla-readme, repo-flashattn-readme, repo-mcflashinfer-readme, doc-metax-c500-architecture, doc-mcoplib-gemm-tn-configure]
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass threadblock MMA mainloop

`MmaMultistage` is the CTA-level mainloop: it streams A/B tiles from global memory
through shared memory, invokes the warp-level MMA, and advances stages. The class
is a MACA fork of the CUTLASS multistage mainloop with the NVIDIA `cp.async`
pipeline compiled out and replaced by MACA builtins and explicit
`__builtin_mxc_arrive` / `__builtin_mxc_barrier` synchronization.

This page covers the generic class plus the eight partial specializations in
`mma_multistage.h`, the `MmaBase` storage contract, and the `DefaultMma` /
`DefaultMmaCore` dispatch that chooses them. The SDK-only `MacaMmaMultistage`
family is a separate class and is summarized at the end.

## Signature

Primary template, `public include/mctlass/gemm/threadblock/mma_multistage.h:56-93`
(same lines in the SDK):

```cpp
template <
  typename Shape_,                 // CTA tile, e.g. GemmShape<128,128,32>
  typename IteratorA_,             // global -> register iterator for A
  typename SmemIteratorA_,         // shared-memory writer iterator for A
  mctlass::arch::CacheOperation::Kind CacheOpA,
  typename IteratorB_,
  typename SmemIteratorB_,
  mctlass::arch::CacheOperation::Kind CacheOpB,
  typename ElementC_, typename LayoutC_,
  typename Policy_,                // MmaPolicy: warp operator + smem padding + PartitionsK
  int Stages,
  SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone,
  bool MacaSpecialTag_ = false,
  typename Enable = bool
>
class MmaMultistage : public MmaBase<Shape_, Policy_, Stages>;
```

The specialization pattern fixes `Stages` to a literal `2` for S3-S8; the `int
Stages` parameter is removed (left as a comment at `:2072, :2697, :3335, :4095,
:4790, :5513`). `Enable` is the SFINAE slot: every specialization supplies
`typename std::enable_if<cond, bool>::type`.

`MmaBase<Shape_, Policy_, Stages, Enable=bool>` is at `mma_base.h:81-227`
(identical in public and SDK). It owns the shared storage and the warp-tile
iterators; it contains no barrier code.

## Line-level map

Paths are relative to the tree roots; all public line numbers are from
`include/mctlass/gemm/threadblock/`. SDK line numbers are given where they differ.

| Class / member | public path:line | SDK line | Role |
|---|---|---|---|
| `MmaPolicy` | `mma_base.h:54-75` | same | Warp operator, smem padding A/B, `kPartitionsK` |
| `MmaBase` | `mma_base.h:81-227` | same | `WarpCount`, `kWarpGemmIterations`, `kStages`, shared storage |
| `MmaBase::SharedStorage` | `mma_base.h:139-195` | same | `operand_A`/`operand_B` AlignedBuffers, `LayoutA()`/`LayoutB()`, refs |
| ShapeA | `mma_base.h:146-148` | same | `(M+padA.row) x (K*kStages+padA.col)` |
| ShapeB | `mma_base.h:151-153` | same | `(K*kStages+padB.row) x (N+padB.col)` |
| `MmaBase` ctor | `mma_base.h:212-226` | same | `warp_tile_iterator_A/B` bound to `operand_A/B_ref()` |
| `MmaPipelined` | `mma_pipelined.h:57-329` | same | 2-stage double-buffered pipeline (no arrive/barrier) |
| `MmaSingleStage` | `mma_singlestage.h:58-259` | same | 1-stage store/syncthreads/MMA loop |
| Primary `MmaMultistage` | `mma_multistage.h:56-671` | same | Generic mainloop, any layout/Stages |
| S1 TN any-Stages | `mma_multistage.h:673-1359` (class 711) | same | A Crosswise, B ColumnMajor Crosswise; 16/8/32-bit elements |
| S2 NN any-Stages | `mma_multistage.h:1361-2038` (class 1399) | class 1405 | A Crosswise, B RowMajor Congruous; 16/8-bit |
| S3 NN Stage=2 | `mma_multistage.h:2040-2663` (class 2078) | class 2084 | Precomputed A smem pointers; 16/8-bit; 2-stage fast path |
| S4 TN Stage=2 | `mma_multistage.h:2665-3301` (class 2703) | class 2709 | Precomputed A+B smem pointers; 16/8-bit |
| S5 NN int8 Stage=2 | `mma_multistage.h:3303-4053` (class 3341) | class 3347 | Register-staged `MultipleLdgCrosswise` x `Congruous4x4Perm` |
| S6 multi-layout Stage=2 | `mma_multistage.h:4055-4755` (class 4101) | class 4107 | TN (16-bit only) + NN/TT/NT (16/32-bit); 64-bit TN/NN/TT/NT in SDK |
| S7 TN Ldg64 Stage=2 | `mma_multistage.h:4757-5479` (class 4796) | class 4826 | `MultipleLdg64Crosswise` half; comment says `<128,128,64> & <32,64,64>` |
| S8 TN ConflictFree Stage=2 | `mma_multistage.h:5481-6113` (class 5519) | class 5549 | `ConflictFreeCrosswise`; only specialization with a K-tail |
| `CopyTilesAndAdvance` (primary) | `mma_multistage.h:243-315` | same | Per-group cp_async of A/B with predicates |
| primary `operator()` | `mma_multistage.h:318-670` | same | Prologue + circular-buffer mainloop |
| S1 ctor/copy/operator | `mma_multistage.h:857-898/900-972/975-1358` | same | Cross offsets on both operands |
| S2 same | `mma_multistage.h:1538-1581/1583-1655/1658-2037` | +6 | Adds B `fragment_int_conversion` |
| S3 same | `mma_multistage.h:2221-2281/2284-2387/2409-2662` | +6 | `smem_ptr_A_[]`, thread-half split |
| S4 same | `mma_multistage.h:2846-2923/2926-3057/3118-3297` | +6 | `smem_ptr_A_[]`/`smem_ptr_B_[]`, helper macros |
| S5 same | `mma_multistage.h:3462-3550/3552-3618/3620-4052` | +6 | Register pipeline, 4-deep K residue |
| S6 same | `mma_multistage.h:4255-4337/4339-4405/4407-4754` | +30 | Same pipeline, four layout pairs |
| S7 same | `mma_multistage.h:4942-5033/5036-5231/5233-5478` | +30 | 8-fragment, `share_offset_64` |
| S8 same | `mma_multistage.h:5677-5767/5769-5960/5962-6112` | +36 | Remainder path, no `kZfill` tail |

Specialization start offsets make the SDK/public mapping explicit: the SDK adds
six lines inside the S1 `enable_if` (64-bit clause) so S2-S6 shift by +6; it adds
24 lines inside the S6 `enable_if` (64-bit clauses) so S7 shifts by +30; and six
more lines inside the S8 `enable_if` (64-bit clause) so S8 shifts by +36.

## Selection: which specialization runs

`MmaMultistage` is chosen first by `Stages` (primary/S1/S2 are generic in
`Stages`), then by the exact `SmemIteratorA::Layout` / `SmemIteratorB::Layout`
types, then by element bit width encoded in those layouts.

| Specialization | SmemIteratorA layout | SmemIteratorB layout | Element clauses | Stages |
|---|---|---|---|---|
| S1 | `MacaRowMajorTensorOpMultiplicandCpAsyncCrosswise<W,Shape::kK>` | `MacaColumnMajorTensorOpMultiplicandCpAsyncCrosswise<W,Shape::kK>` | W=16,8,32 (64 SDK) | any |
| S2 | same as S1 A | `MacaRowMajorTensorOpMultiplicandCongruous<W,128/sizeof>` | W=16,8 | any |
| S3 | same as S1 A | RowMajor `Congruous` (W=16) or `Congruous4x4Perm` (W=16) or `Congruous` (W=8) | W=16,8 | 2 |
| S4 | same as S1 A | same as S1 B | W=16,8 | 2 |
| S5 | `MacaRowMajorTensorOpMultiplicandMultipleLdgCrosswise<W,kK>` | `MacaRowMajorTensorOpMultiplicandCongruous4x4Perm<W,128/sizeof>` | W=8 | 2 |
| S6 | TN: RowMajor `MultipleLdgCrosswise`; TT: ColumnMajor `Congruous4x4Perm`; NN: RowMajor `MultipleLdgCrosswise`; NT: ColumnMajor `Congruous4x4Perm` | TN: ColumnMajor `MultipleLdgCrosswise`; TT: ColumnMajor `MultipleLdgCrosswise`; NN: RowMajor `Congruous4x4Perm`; NT: RowMajor `Congruous4x4Perm` | TN W=16; NN/TT/NT W=16,32; SDK adds W=64 for all four | 2 |
| S7 | `MacaRowMajorTensorOpMultiplicandMultipleLdg64Crosswise<16,kK>` | `MacaColumnMajorTensorOpMultiplicandMultipleLdg64Crosswise<16,kK>` | W=16 | 2 |
| S8 | `MacaRowMajorTensorOpMultiplicandConflictFreeCrosswise<W,kK>` | `MacaColumnMajorTensorOpMultiplicandConflictFreeCrosswise<W,kK>` | W=16,8,32 (64 SDK) | 2 |
| primary | anything else | anything else | any | any |

Consequences that matter when choosing a kernel:

- S1 and S2 are the fallbacks for their layout families at every stage count. A
  2-stage call with the S4 (respectively S3) layout pair is more specialized and
  lands in S4 (S3); a 3-stage call lands in S1 (S2) and uses the generic
  circular-buffer logic.
- S5 is the int8 NN fast path only. S6 is the register-pipeline path for four
  layout pairs: public supports TN for 16-bit elements and NN/TT/NT for 16- and
  32-bit; the SDK adds all four for 64-bit. Its enable_if is a disjunction of
  these layout pairs (`:4115-4157`, SDK adds the four 64-bit pairs).
- No public `DefaultMmaCore` specialization in `default_mma_core_sm80.h`
  produces the S6 TN (`MultipleLdgCrosswise` x ColumnMajor `MultipleLdgCrosswise`)
  pair for 16-bit elements, so public S6 TN is reached through direct
  instantiation/kernel selection rather than `DefaultMma`; NN/TT/NT are produced
  by the cores listed below.
- S7 is the only user of the `MultipleLdg64Crosswise` layouts. Those layout types
  are defined in `layout/tensor_op_multiplicand_sm75.h` and selected by kernel
  code (`gemm/kernel/gemm_universal.h:719-722` tests for them); no
  `DefaultMmaCore` specialization in `default_mma_core_sm80.h` produces them, so
  S7 is reached through direct instantiation/kernel selection, not through
  `DefaultMma`.
- S8 is reached from `DefaultMmaCore`'s 2-stage RowMajor/ColumnMajor
  `ConflictFreeCrosswise` core (`default_mma_core_sm80.h:3870-3975`) and, for the
  SDK 64-bit clause, potentially from a direct instantiation. It is the only
  specialization that consumes `problem_size_k/ptr_A/ptr_B` for a K tail.
- The enable_if tests layouts, not `Iterator::Element`. Because the layout
  template parameter is a bit width, a 16-bit bf16 instantiation with the same
  layout type selects the same clause as fp16. The body then uses
  `IteratorA/B::Element` and the operator fragments from `Policy_`, so the
  warp operator must itself support the element. The 8-bit clause is written for
  int8; an fp8 instantiation would also need an fp8 warp operator and is not
  verified by these headers.

## DefaultMma dispatch

`default_mma.h` (public 1055 lines; SDK 1116) maps a user GEMM configuration to
either `MmaPipelined`, `MmaSingleStage` or `MmaMultistage`.

| `DefaultMma` specialization (public `default_mma.h`) | Selected mainloop |
|---|---|
| Simt, Stages=2, LayoutC RowMajor/AffineRankN, kNone (`:142-175`) | `MmaPipelined` |
| TensorOp, Stages=2, LayoutC RowMajor, generic operator (`:212-242`) | `MmaPipelined` |
| float, Stages=2, generic InstructionShape (`:270-298`) | `MmaPipelined` with `OpMultiplyAddFastF16` |
| float, 16x16x8, Stages=2 (`:324-359`) | `MmaMultistage` 2 stages, `OpMultiplyAdd` |
| tfloat32, 16x16x8, Stages=2, MacaTag=true (`:386-421`) | `MmaMultistage` 2 stages |
| ColumnMajorInterleaved output, Stages=2, AccumulatorsInRowMajor (`:455-489`) | `MmaPipelined` |
| Simt, any Stages (`:528-566`) | `MmaMultistage` Stages |
| TensorOp, any Stages, any LayoutC (`:607-660`) | `MmaMultistage` Stages; `MacaTag = (InstructionShape==16x16x16)`; CacheOpA/B = Global for 128-bit accesses else Always |
| TensorOp, RowMajor 16x16x16, Stages=2 (`:693-728`) | `MmaMultistage` 2 stages, MacaTag=true |
| TensorOp, RowMajor 16x16x32, Stages=2 (`:761-796`) | `MmaMultistage` 2 stages, MacaTag=true |
| ColumnMajorInterleaved output, any Stages (`:832-866`) | `MmaMultistage` Stages |
| int8 Simt dp4a 1x1x4, Stages=2 (`:890-925`) | `MmaPipelined` with `PredicatedTileIterator2dThreadTile` |
| WMMA, 2 stages (`:958-986`) | `MmaPipelined` (guarded by `MCTLASS_ARCH_WMMA_ENABLED`) |
| WMMA, 1 stage (`:1018-1046`) | `MmaSingleStage` (same guard) |
| double, RowMajor output, 16x16x4, Stages=2, MacaTag=true (SDK only `default_mma.h:386-421`) | `MmaMultistage` 2 stages, `OpMultiplyAdd` |

Two dispatch facts are easy to get wrong:

1. The generic TensorOp 2-stage specialization (`:212-242`) is more specialized
   than the generic any-Stages specialization (`:607-660`), so an ordinary
   TensorOp configuration with `Stages == 2` uses `MmaPipelined`, not
   `MmaMultistage`, unless one of the four explicit 2-stage multistage entries
   (float/tf32 16x16x8, 16x16x16, 16x16x32, SDK double 16x16x4) matches.
2. `MacaTag` is passed as the `MacaSpecialTag_` argument but is ignored inside
   `MmaMultistage` (hardcoded false). It is a dead dispatch flag.
3. The SDK-only double entry fixes `GemmShape<16,16,4>` and `MacaTag=true`; it
   calls `DefaultMmaCore<..., double, ..., 2, OpMultiplyAdd>`, whose selected
   core determines whether S1/S6/S8 sees the layouts.

Additional dispatch facts and the public/SDK line contract:

- Public `default_mma.h` has **14** specializations; the SDK has **15** (the
  fp64 entry). Public starts are `:110, :180, :246, :302, :364, :426, :494,
  :571, :662, :730, :800, :870, :929, :990`; their mainloop lines are
  `:171, :238, :294, :354, :416, :484, :561, :655, :723, :791, :861, :921,
  :982, :1042`.
- **Locator collision:** public `:386-421` is `tfloat32_t`; SDK `:386-421` is
  `double`. The SDK insert shifts every later public entry by +61: public
  `:455/:528/:607/:693/:761/:832/:890/:958/:1018` map to SDK
  `:516/:589/:668/:754/:822/:893/:951/:1019/:1079`, and mainloop lines follow
  (public `:484` -> SDK `:545`). Never attach a public range to the SDK double
  entry.
- The float generic-InstructionShape entry (`:246-298`) builds its core with
  `OpMultiplyAddFastF16` (`:279`) and ignores the caller's `Operator`; the
  explicit 2-stage entries (`:302` float 16x16x8, `:364` tf32 16x16x8, `:662`
  16x16x16, `:730` 16x16x32) are intended to override it. Selection among
  overlapping patterns is by partial ordering and was not compile-tested.
- The any-Stages interleaved entry (`:800-866`) instantiates `MmaMultistage`
  with the literal `layout::RowMajor` C (`:864`), while the 2-stage interleaved
  entry (`:426-489`) uses `MmaPipelined` (`:484`) and asserts
  `kAlignmentA/B == 128/sizeof_bits` (`:467-471`); the any-Stages entry has no
  alignment assert.
- The `"simt epilogue must be row major"` assert at `:613-615` sits on the
  generic TensorOp path (copy/paste message), not on the SIMT entry.

`DefaultMmaCore` primary declaration is `default_mma_core.h:62-110` (same both
trees): Shape, WarpShape, InstructionShape, ElementA/LayoutA, ElementB/LayoutB,
ElementC/LayoutC, OperatorClass, Stages=2, Operator (default
`OpMultiplyAddSaturate` for int8/int4/uint8/uint4 TensorOp, else
`OpMultiplyAdd`), AccumulatorsInRowMajor=false, CacheOpA/B=Global,
TransformA/B=kNone, IsComplex=false.

Core partial specializations relevant to the multistage layouts:

| Core (`default_mma_core_sm80.h`) | Layouts produced | Feeds |
|---|---|---|
| `:3073-3178` generic 16x16x(32/sizeof) CM/RM | `MacaColumnMajorTensorOpMultiplicandCongruous` + `MacaRowMajorTensorOpMultiplicandCongruous` | primary / not a crosswise fast path |
| `:3205-3310` int8 16x16x16 CM/RM | same Maca Congruous pair | primary |
| `:3345-3450` generic 16x16x(32/sizeof) RM/CM, `kCacheOp=Builtin` | `MacaRowMajor...CpAsyncCrosswise` + `MacaColumnMajor...CpAsyncCrosswise` | S1 (and S4 at Stages=2) |
| `:3485-3583` generic CM/CM | `MacaColumnMajor...Congruous` + `MacaColumnMajor...Crosswise` | primary |
| `:3616-3720` generic 16x16x(32/sizeof) RM/RM, Builtin | `MacaRowMajor...CpAsyncCrosswise` + `MacaRowMajor...Congruous` | S2 (and S3 at Stages=2) |
| `:3744-3845` generic 16x16x(32/sizeof) RM/RM, 2 stages, Builtin | `MacaRowMajor...MultipleLdgCrosswise` + `MacaRowMajor...Congruous4x4Perm` | S5 (int8) / S6 NN (16/32/64-bit) |
| `:3870-3975` generic 16x16x(32/sizeof) RM/CM, 2 stages, Builtin | `MacaRowMajor...ConflictFreeCrosswise` + `MacaColumnMajor...ConflictFreeCrosswise` | S8 |
| `:4130-4237` generic CM/CM, 2 stages, Builtin | `MacaColumnMajor...Congruous4x4Perm` + `MacaColumnMajor...MultipleLdgCrosswise` | S6 TT |
| `:4262-4369` generic CM/RM, 2 stages, Builtin | `MacaColumnMajor...Congruous4x4Perm` + `MacaRowMajor...Congruous4x4Perm` | S6 NT |
| SDK `:3863-3964, :4113-4218, :4499-4606, :4757-4864` | four 16x16x4 double specializations (RM/RM, RM/CM, CM/CM, CM/RM) using the same `MultipleLdg`/`Congruous4x4Perm` layouts | S6 TN/NN/TT/NT for fp64, and the SDK double `DefaultMma` entry |

`default_mma_core_sm80.h` also contains NVIDIA-derived generic TensorOp cores
(`:1246-1334` CM/RM, `:1502-1605` RM/CM, `:1640-1738` CM/CM, `:1773-1869`
RM/RM, `:1916-2028` interleaved), two `#if 0` blocks (`:1338-1468`,
`:3978-4106`; the SDK's second block is `:4221-4349`),
the 64-bit double cores at the top of the file (`:99-913`), complex cores
(`:950-1210`) and the SIMT multistage cores (`:2061-3040`). The SIMT cores use
`RegularTileAccessIterator` and `MmaSimtPolicy`, not cp.async.

`default_mma_core_simt.h` (identical both trees) provides the GemmShape<1,1,1>
OpClassSimt cores for CM/RM (`:107-236`), RM/CM (`:263-405`), RM/RM
(`:432-570`), CM/CM (`:597-735`), the four AffineRank2 wrappers
(`:762-1083`) and the GemmShape<1,1,4> int8 dp4a cores (`:1106-1719`). They
select `SmemLayoutA/B` ColumnMajor/RowMajor, compute
`simt_transpose_padding`, `WarpNumThreadsM = (WarpShape::kM > kN) ? 8 : 4` and
build `MmaSimtPolicy` + `MmaPolicy` with padding skew.

### DefaultMmaCore selection and trailing-argument contracts

`DefaultMmaCore` has no `ArchTag` parameter; the sm70/sm75/sm80 file names
describe instruction-shape families, not device gates. Matching is exact on
the trailing defaults in most cores:

- Primary `default_mma_core.h:62-110`: default operator is
  `OpMultiplyAddSaturate` for int8/int4/uint8/uint4 TensorOp, else
  `OpMultiplyAdd` (`:86-94`); `AccumulatorsInRowMajor=false`,
  `CacheOpA/B=Global`, `TransformA/B=kNone`, `IsComplex=false` (`:97-108`).
  `IsComplex` is literal false despite the comment at `:108`.
- sm70 cores `:85, :240, :395, :550` require `GemmShape<8,8,4>`, literal
  `Stages=2` and default trailing arguments; the warp op is
  `MmaVoltaTensorOp` with `arch::Mma<GemmShape<16,16,4>, 32, ...>`
  (`:182-206`).
- sm75 generic cores `:87, :223, :374, :515` require `Stages=2` and default
  trailing arguments; the RM/CM core halves `kWarpSize` for
  `m16n8k4 + tfloat32_t + narrow warp` (`:253-258`). The FastF16 float cores
  `:633, :761, :900, :1033` set 256-bit access but declare `half_t` smem
  layouts and `DefaultMmaTensorOp` half operands (`:678-684` etc.); the
  interleaved core `:1168` forwards `AccumulatorsInRowMajor`.
- sm80 double cores `:99, :218, :336, :450` force `kCacheOpA/B=Always`
  (`:113-114`, `:232-233`, `:350-351`, `:464-465`); the RM/CM core lacks the
  `WarpCount::kCount > 1` assert present in the other three.
- Live sm80 Maca cores: `:3073, :3205, :3345, :3485, :3616` (generic Stages)
  and `:3744, :3870, :4130, :4262` (2-stage). `:3073`, `:3205` and `:3485`
  pass `CacheOpA/B` through to `kCacheOpA/B` (`:3087-3088`, `:3219-3220`,
  `:3501-3502`); `:3345` and `:3616` force `Builtin` (`:3360-3362`,
  `:3631-3633`), as do the four 2-stage heads (`:3759-3761`, `:3885-3887`,
  `:4147-4149`, `:4279-4281`). The 2-stage heads have no `Stages`/`CacheOp`
  parameters and therefore match only the defaults at Stages=2.
- `DefaultMmaCoreWithAccessSize`
  (`default_mma_core_with_access_size.h:189-192`) matches only
  `InstructionShape=GemmShape<1,1,1>`, A CM, B RM, `OpClassSimt`, literal
  `Stages=2` and default trailing arguments; its guard (`:229-232`) is weaker
  than its message, and it has no referrer.
- WMMA cores `default_mma_core_wmma.h:92, :249, :420, :584` are wholly under
  `MCTLASS_ARCH_WMMA_ENABLED` (`:45`, `:711`); the CM/RM A thread map uses
  `sizeof_bits<ElementB>` (`:152`), and the RM/CM, RM/RM and CM/CM branches
  compute warp-arrangement constants they never use (`:292-302`, `:461-465`,
  `:622-626`).
- Sparse has a separate primary `default_mma_core_sparse_sm80.h:74-117`
  (`kSparse=2`, A compressed to K/2, E metadata at `:240-278`);
  `kThreadsE = min(kThreads, tileE/accessElements)` (`:259-266`) can reach 0
  for small tiles without a static_assert.

### Complex, planar-complex, reduction and fusion variants

- `DefaultMultistageMmaComplex` (`default_multistage_mma_complex.h:92-153`)
  requires `LayoutC = layout::RowMajor` exactly (`:122`), defaults the
  operator to `OpMultiplyAddComplex` (`:83`), sizes access types from
  `ThreadMap::kElementsPerAccess` (`:132-133`, `:140-141`), and produces
  `MmaMultistage` (`:148`); its `AccumulatorsInRowMajor` parameter (`:86`) is
  never read.
- The sm80 complex core has 12 specializations (`:100, :231, :362, :494,
  :626, :756, :887, :1018, :1151, :1318, :1482, :1652`), all forcing
  `kCacheOpA/B=Always`. The `complex<double>` cores use
  `kThreads = WarpCount::kCount * kWarpSize / 2` (`:144`, `:275`, `:407`,
  `:539`). The SIMT complex cores force `SmemLayoutA=ColumnMajor` and
  `SmemLayoutB=RowMajor` (`:1207-1209` etc.) and take
  `WarpSize<arch::OpClassTensorOp>` despite `OpClassSimt` (`:1192`; benign
  only because `WarpSize` is 64).
- `MmaPlanarComplexBase` stores both operands as two planar halves
  (`mma_planar_complex_base.h:113-137`); the imaginary half is addressed at
  `kImaginaryStrideA = ShapeA::kCount`, not by an interleaved layout.
  `MmaPlanarComplexMultistage` hardcodes `ArchTag=Sm80` (`:119`), zfills the
  prologue (`:408-416`, `:449-457`) but uses plain `cp_async` in steady state
  (`:260-267`), and has no final drain. `MmaPlanarComplexPipelined` takes
  `ArchTag` from the policy (`:111`) and documents that
  `kWarpGemmIterations == 2` is unsupported (`:330`).
- `MmaWithReductionMultistage` carries `FragmentReduction` (`:124`, `:302`,
  `:449-455`), always zfills its prologue (`:335`, `:361`), honors
  `SharedMemoryClear` only in steady state, and computes an unused `src_bytes`
  (`:333`).
- The two fusion default wrappers hardcode `LayoutC=RowMajor`, TensorOp and
  `AccumulatorsInRowMajor=false`
  (`default_mma_layernorm_mainloop_fusion.h:114-117`,
  `default_mma_softmax_mainloop_fusion.h:117-120`); their own
  `AccumulatorsInRowMajor` parameters are dead (`:95`, `:98`). The layernorm
  warp iterator borrows `MmaCore::MmaTensorOp::IteratorA::Base::Policy` and
  uses `kThreadCount=32` (`default_mma_layernorm_mainloop_fusion.h:153-160`).
  Both fusion headers define
  `mctlass::gemm::threadblock::MmaMainloopFusionBase` with different parameter
  lists (`mma_layernorm_mainloop_fusion_multistage.h:79`, 6 parameters;
  `mma_softmax_mainloop_fusion_multistage.h:71`, 3), so a TU including both is
  ill-formed.
- `DefaultTrmm` has four specializations (`default_trmm.h:144, :227, :310,
  :391`); unit diagonal (`:310`, `:391`) selects `MmaBlas3Multistage` with
  `kZfill`, the other two select `MmaMultistage` with `kZfill`. The BLAS3
  mainloop always zero-fills non-diagonal copies
  (`mma_blas3_multistage.h:260-261`, `:308-309`, `:381-382`, `:427-428`);
  `SharedMemoryClear` only selects `kClearLastStage` and the final drain.
  `cp_async_diag` supports only `double`, `float`, `complex<float>` and
  `complex<double>` and otherwise calls `MCTLASS_NOT_IMPLEMENTED()`
  (`arch/memory_sm80.h:322-332`), so fp16/bf16 unit-diagonal TRMM is a
  runtime-assert path. The six `DefaultMultistageTrmmComplex` specializations
  (`default_multistage_trmm_complex.h:137, :211, :285, :357, :432, :508`)
  construct the `kNonUnit + kHermitian` triangular iterator with
  `DiagType::kUnit` so `getOnDiag()` tracks the diagonal (`:444-445`,
  `:530-531`).
- `SparseMmaMultistage` has no `SharedMemoryClearOption`;
  `kValidWarps = IteratorE::ThreadMap::kThreads/32` (`:188`, `:248`) and
  `kBBufferSize` (`:192-200`) decide who copies E and whether B is
  double-buffered. Steady state uses non-zfill `cp_async` (`:295-326`), the
  prologue zfills (`:405-454`), and there is no final drain.

## Mechanism: mainloop structure

### MmaBase storage and warp mapping

`MmaBase` (`mma_base.h:81-227`) defines `Operator = Policy::Operator`,
`WarpGemm = Operator::Shape`, `WarpCount = (M/wM, N/wN, K/wK)` and
`kWarpGemmIterations = WarpGemm::kK / Operator::Policy::MmaShape::kK`. Shared
storage is two `AlignedBuffer`s with the shapes above; there is no barrier state.
The constructor binds `warp_tile_iterator_A/B` to the shared buffers using
`lane_idx`. Warp offsets are computed identically in every mainloop constructor:

```text
warp_idx_mn = warp_idx % (WarpCount::kM * WarpCount::kN)
warp_idx_k  = warp_idx / (WarpCount::kM * WarpCount::kN)
warp_idx_m  = warp_idx_mn % WarpCount::kM
warp_idx_n  = warp_idx_mn / WarpCount::kM
```

then `warp_tile_iterator_A_.add_tile_offset({warp_idx_m, kWarpGemmIterations*warp_idx_k})`
and the B analogue (`mma_multistage.h:230-240`, and per-specialization
constructors).

### Lane cross-offset (XOR swizzle compensation)

Where a crosswise layout needs it, the constructor computes a per-lane
compensation from `lane_idx`:

```text
bid = lane_idx & 0x7; group_id = (lane_idx >> 3) & 0x3
cross_offset = (bid ^ group_id) - bid
```

(`:215-222` primary A-only; `:874-879` S1 A+B; `:1555-1562` S2 A-only;
`:2238-2243` S3 A+B; `:2863-2868` S4 A+B; `:3480-3485` S5 A+B;
`:4957-4965` S7 hardcodes the same value for both; `:5696-5701` S8 A+B). S6 has
no cross-offset member: its constructor instead computes `register_offset_l/r`
gated by `kRegisterShiftA/B` (`:4273-4289`). S1 and S4 match their B layout
(`ColumnMajor...CpAsyncCrosswise`) and apply the B offset. S3's `CrossOffsetB`
constant expects `ColumnMajor...CpAsyncCrosswise` but its B is
`RowMajor...Congruous`/`Congruous4x4Perm`; S5's expects
`ColumnMajor...MultipleLdgCrosswise` but its B is
`RowMajor...Congruous4x4Perm`; and S8's A/B constants expect
`CpAsyncCrosswise` while the layouts are `ConflictFreeCrosswise`. Those offsets
are therefore always 0. S7 comments the conditional out and applies the raw
offset unconditionally. S6's `kRegisterShiftB` is computed with
`IteratorA::Element` (`:4186-4189`), a copy/paste quirk that matters only for
mixed-element instantiations.

### Primary template order (`:318-670`)

1. Prologue, `stage = 0 .. kStages-2`: clear iterator masks when
   `gemm_k_iterations == 0`; reset iteration indices; copy A with
   `cp_async_zfill<kSrcBytesA, kCacheOpA>`; copy B with `cp_async<kSrcBytesB,
   kCacheOpB>` if `kCacheOpB == Builtin`, else `cp_async_zfill`; advance
   `iterator_A.add_tile_offset({0,1})`, `iterator_B.add_tile_offset({1,0})`,
   both smem iterators; call `cp_async_fence()`. Decrement
   `gemm_k_iterations` once per stage.
2. `accum = src_accum`; optional `kClearLastStage` zero fill of the remaining
   shared tiles with plain stores (`:420-462`).
3. `__builtin_mxc_arrive(64); __builtin_mxc_barrier();` (`:467-468`).
4. Load warp fragments 0, transform, then loop
   `for (; gemm_k_iterations > (-Base::kStages + 1);)`.
5. Inner `warp_mma_k = 0 .. kWarpGemmIterations-1`: set
   `kgroup_index((k+1)%N)`, load the next warp fragment, transform the previous
   one, run `warp_mma` (FastF32 math operators use a temporary accumulator and a
   commented-out per-iteration reduction, `:545-563`), then issue copies for
   group `k` via `copy_tiles_and_advance` when `k < N-1`.
6. At `k+2 == N`: issue the last copy group, then either
   `arrive(64*64 + 128*10) + barrier` when both cache ops are `Builtin`
   (`:601-604`) or `if constexpr (!MacaSpecialTag) __syncthreads()` (`:606`;
   always taken because the member is false). Then advance the stage iterators,
   wrap `smem_write_stage_idx`/`smem_read_stage_idx`, decrement
   `gemm_k_iterations`, and clear masks.
7. At `k+1 == N`, transform the fragment feeding the next stage, then
   `__builtin_mxc_arrive(64)` (`:651`) on every inner iteration (the preceding
   `if` controls only the transform statement).
8. After the loop: FastF32 reduction, then for `kZfill` a
   `cp_async_fence(); cp_async_wait<0>(); if constexpr (!MacaSpecialTag)
   __syncthreads();` tail (`:663-668`).

`copy_tiles_and_advance` (`:243-315`) sets `iterator_A.set_iteration_index(
group_start_A * kAccessesPerVector)` and `smem_iterator_A_.set_iteration_index(
group_start_A)`, collects `kAccessesPerVector` destinations/sources and
`valid_tag`s, then chooses `SharedMemoryClear == kZfill ? cp_async_zfill :
cp_async` per access. For A it applies `- cross_offset_` to destinations and
`+ cross_offset_` to sources; in the primary template B gets no cross offset.

`Detail` (`:151-171`) exposes `AsyncCopyIterationsPerStageA/B =
Iterator::ThreadMap::Iterations::kCount` and
`kAccessesPerGroupA/B = ceil(AsyncCopyIterationsPerStage / kWarpGemmIterations)`.
`kSrcBytesA/B = sizeof_bits<Element> * kElementsPerAccess / kAccessesPerVector
/ 8` (`:142-147`).

### S1/S2: crosswise circular buffer, any stage count

S1 (`:673-1359`) and S2 (`:1361-2038`) keep the generic prologue/mainloop but
add `cross_offset_A_`/`cross_offset_B_` to copies, use
`{0,1}`/`{1,0}` tile advances, and wrap the shared iterators with
`smem_write_stage_idx`/`smem_read_stage_idx`. On wrap:

- S1 read reset: A `-kStages * WarpCount::kM` (both branches of the `CrossOffsetA`
  if are identical), B `-kStages * Policy::kPartitionsK * kWarpGemmIterations`
  (`:1300-1319`).
- S2 read reset: A `-kStages * WarpCount::kM`, B
  `-kStages * Policy::kPartitionsK * kWarpGemmIterations` (`:1988-1998`).

When `Base::kStages == 2`, both emit `__builtin_mxc_arrive(64)` immediately
before each copy group (S1 `:1195-1197, :1268-1270`; S2 `:1881-1883,
:1956-1958`). The stage-boundary sync is an unconditional
`__builtin_mxc_barrier()` (S1 `:1281`, S2 `:1969`), and the end of every inner
iteration emits `__builtin_mxc_arrive(64)` (S1 `:1337`, S2 `:2016`). S2
additionally loads B into `WarpLoadedFragmentB_int` and calls
`fragment_int_conversion` before/after each warp load (S2 members `:1518`,
`:1819-1830`, `:1896`, `:1932-1934`).

### MmaPipelined: the non-async fallback

`MmaPipelined` (`mma_pipelined.h:57-329`) derives `MmaBase<Shape,Policy,2>` and
static_asserts `kStages == 2` (`:137`). It never calls `cp_async`; data moves
with `SmemIterator::store(transform(frag))` plus plain `__syncthreads()`.
Prologue: load global tile 0, advance, store to smem stage 0, advance smem
iterators, sync (`:208-220`); load warp fragment 0; clear masks when
`gemm_k_iterations <= 1` (`:240-241`). In the main loop the last `warp_mma_k`
stores the next global tile, syncs, advances and wraps (`:263-289`); at
`warp_mma_k == 0` it loads the next global tile and clears masks for
`gemm_k_iterations <= 2` (`:300-311`). The header states that
`kWarpGemmIterations == 2` is unsupported (`:250`) but does not enforce it.
Masked-off loads retain the zero fragment cleared at `:204-205`, so the smem
store writes zeros (the correct zero-padded tile). There is no fence/wait
group and no arrive/barrier; this is the safe fully synchronous sibling.

### S3/S4: two-stage, precomputed shared pointers, thread-half split

S3 (`:2040-2663`, NN) and S4 (`:2665-3301`, TN) build `smem_ptr_A_[]` in the
constructor by walking `smem_iterator_A_` for every stage, `j` and vector slot:
`smem_ptr_A_[stage*AsyncA + j*kAccessesPerVector + v] =
reinterpret_cast<AccessType*>(smem_iterator_A_.get()) + v - cross_offset`
(S3 `:2265-2281`; S4 also builds `smem_ptr_B_[]`, `:2891-2923`). The mainloop
then uses `copy_tiles_and_advance_A_pre(iterator_A, stage)` writing through
these pointers, so it does not advance the A smem iterator per access.

- S3 prologue: copy A stage 0 and B (`:2428-2429`), decrement
  `gemm_k_iterations`, advance, `arrive(64)+barrier` (`:2492-2493`), load
  fragments, copy A stage 1/B (`:2509-2510`), load fragments.
- S3 mainloop: split by `if (threadIdx.x / 256 == 0)`. The first half uses
  `warp_mma(...)`; the second half uses `frontHalfMma`/`laterHalfMma`. Both
  loops run `gemm_k_iterations > (-kStages + 2)`, issue two
  `arrive(64)+barrier` per iteration (`:2537-2538, :2560-2561` and
  `:2588-2589, :2613-2614`), decrement by 2, and finish with a
  `if (gemm_k_iterations == 0)` pair of MMAs (`:2641-2646`).
- S4 prologue: copy A/B stage 0 (`:3138-3139`), `arrive(64)+barrier`
  (`:3199-3200`), load fragments 0/1, copy stage 1 (`:3215-3216`).
- S4 mainloop: helper macros `GVM_ARRIVE_CNT(cnt)` =
  `arrive(64+cnt); barrier();` (`:3059-3061`) and
  `COMPUTE_FIRST_HALF_THREADS` / `COMPUTE_SECOND_HALF_THREADS`
  (`:3063-3095`). Both thread halves run `k < gemm_k_iterations/2 - 1`, each
  iteration containing two `GVM_ARRIVE_CNT(0)` calls, then a final
  `GVM_ARRIVE_CNT(0)` and an odd-K residue block (`:3237-3281`).
- Both specializations keep the `kZfill` tail with
  `if constexpr (!MacaSpecialTag) __syncthreads()` (S3 `:2659`, S4 `:3294`).

### S5/S6: register-staged four-buffer pipeline

S5 (`:3303-4053`, int8) and S6 (`:4055-4755`, four layout pairs) stage each
global tile into `v4i` register arrays with
`__builtin_mxc_load_global_async128` (`:3559, :3594` in S5; `:4346, :4381` in
S6), then copy registers to shared memory with two half-access stores using
`register_offset_l/r` (S5 `:3577-3578, :3612-3613`; S6 gates the offsets with
`kRegisterShiftA/B`, `:4364-4365, :4399-4400`). They keep four register buffers
(`smem_register_A_1..4`, `_B_1..4`), pre-load two, and drive a
`gemm_k_iterations / 4 - 1` loop with a `% 4` residue:

- Prologue: register-load stage 0 (`:3637-3638`), optional `kClearLastStage`,
  `arrive(64)` (`:3692`, no barrier yet), register-to-shared for stage 0,
  advance iterators, register-load next stage, `barrier()` (`:3703`), load two
  warp fragments, `arrive(64)` (`:3718`), register-to-shared stage 1, then two
  more register loads and `arrive(64+3)` (`:3765`; S6 `:4488`, changed to
  `arrive(64)` in the SDK).
- Main loop: `if constexpr (2 == Base::kWarpGemmIterations)` guards the entire
  body. Inside, `barrier()` and `arrive(64+3)` alternate around the two
  register-to-shared and two register-load groups; the SDK changes S6's seven
  `arrive(64+3)` sites to `arrive(64)`.
- Residue: `residue_gemm_k_iterations = gemm_k_iterations % 4`, then a
  `gemm_k_iterations >= 4` block (with `residue >= 1/2/3` conditionals) and a
  `residue != 0` block, both reusing the register buffers.
- S5 has a `kZfill` tail at `:4045-4049`. **S6 has none**: its operator ends
  at `:4754` after the residue MMAs, and no `cp_async_fence`/`cp_async_wait`
  appears between S5's tail (`:4048`) and S7's tail (`:5473`). S6 also has no
  `MacaSpecialTag` member, and its copy helpers never branch on
  `SharedMemoryClear`, so S6 accepts `kNone`/`kZfill`/`kClearLastStage` but
  ignores all of them. Neither S5 nor S6 reads `problem_size_k`.
- S6 builds its B shared-memory pointer arrays through
  `reinterpret_cast<typename IteratorA::AccessType *>` (`:4329`); S4 (`:2915`),
  S5 (`:3542`), S7 (`:5015`) and S8 (`:5753`) do the same. All enabled clauses
  use equal A/B element widths, so this is a type-correctness defect rather than
  a width mismatch.

### S7: 64-bit multiple-load pipeline

S7 (`:4757-5479`) is specialized for
`MacaRowMajorTensorOpMultiplicandMultipleLdg64Crosswise<16,kK>` plus the
ColumnMajor analogue. Its constructor takes only four arguments (`:4942-4952`),
computes `share_offset_64 = ((lane_idx/4)%2==0) ? 0 : 4*8*2` and adds
`cross_offset_A_64/B_64 = ±4` for lanes above 31 (`:5024-5031`). It precomputes
`smem_ptr_A_/B_` and uses eight warp fragments. The main loop runs
`k < gemm_k_iterations / 2`; each iteration advances, register-loads, `barrier`
(`:5381`), `arrive(64)` (`:5412`), register-to-shared, advances, register-loads,
`barrier` (`:5422`), `arrive(64)` (`:5452`), with a `gemm_k_iterations % 2`
residue at the end (`:5459-5462`). `MacaRowMajor/ColumnMajorTensorOpMultiplicandMultipleLdg64Crosswise`
are defined in `layout/tensor_op_multiplicand_sm75.h` (grep locator).

### S8: ConflictFree pipeline with K tail

S8 (`:5481-6113`) is the only specialization that handles a K tail. The
constructor computes `problem_size_k_`, `remain_k_ = problem_size_k % Shape::kK`,
`group_k_ = remain_k_ / kElementsPerAccess * kElementsPerAccess`,
`remain_k_ %= kElementsPerAccess` and stores `ptr_A_/ptr_B_`
(`:5761-5766`). Prologue:

- If `group_k_ + remain_k_ == 0`: normal `copy_tiles_and_advance_2register_A/B`
  then `arrive(64)` (`:5983-5987`).
- Else: `remain_copy_tiles_and_advance_2register_A/B`, which zero the register
  (`reg_ptr = 0`), compute `index_k = (ptr - ptr_A_) % problem_size_k_`, copy
  only when `index_k <= group_k_`, and zero the tail double-elements according
  to `remain_k_/2` (`:5786-5940`). This path emits no `arrive`.

Then register-to-shared for stage 0, advance, register-load stage 1,
`barrier()` (`:6003`), load two fragments, `arrive(64)` (`:6018`),
register-to-shared stage 1. The main loop is
`for (k = 0; k < gemm_k_iterations / 2; ++k)` with
`if constexpr (2 == Base::kWarpGemmIterations)`, `barrier` (`:6056`),
`arrive(64)` (`:6068`), `barrier` (`:6078`), `arrive(64)` (`:6092`), and an odd
`gemm_k_iterations % 2` residue. There is no `kZfill` tail in S8.

Two preconditions limit the tail. `index_k = (Element*)get() - ptr_A_` followed
by `% problem_size_k_` (`:5797-5798`, `:5896-5897`) recovers the K index only
when the operand leading dimension equals `problem_size_k` (packed row-major A /
column-major B); a padded leading dimension silently mis-indexes. The zero-fill
cases cover only `remain_k_/2` in `{0..3}` (`:5808-5834`, `:5906-5932`), which
is exact for 16-bit elements but incomplete for the int8 clause the same
enable_if admits at `:5541-5551`. The tail-enabled prologue also emits no
`arrive(64)` before its shared-memory writes (`:5983-5991`).

### S3-S8 drop iterator predicates

The primary and S1/S2 capture `valid_tag[v] = iterator_X.valid()` and pass it
to `cp_async`/`cp_async_zfill` (`:261`, `:297`, `:918`, `:954`, `:1187-1190`,
`:1270-1272`). The fast paths do not:

- S3's A `copy_tiles_and_advance_A_pre` passes the literal `true`
  (`:2373`, `:2376`); its B path still uses `valid_tag` (`:2335`, `:2342-2347`).
- S4's A and B `_pre` paths both pass literal `true` (`:3013`, `:3016`,
  `:3043`, `:3046`).
- S5-S8 never call `valid()` at all. S7/S8 retain only commented-out checks
  (`// if (iterator_A.valid())` at `:5174`, `:5208`, `:5776`, `:5874`), and
  their register loads call `iterator.get()` unconditionally
  (`__builtin_mxc_load_global_async128` at `:3559`, `:3594`, `:4346`, `:4381`,
  `:5175`, `:5209`, `:5777`, `:5875`).

With `MACA_CP_ASYNC_ACTIVATED == 0`, `cp_async` is a synchronous predicated copy
(`arch/memory_sm80.h:117-127`, `:159-163`); a false predicate is a no-op, but a
literal `true` (or an unconditional `get()`) dereferences the address. Partial
M/N tiles therefore issue real out-of-bounds global loads; correctness relies
on the caller/epilogue, not on the mainloop. Verified-by-header only; whether a
public kernel launches a partial tile through these paths is a runtime question.

### Barrier and arrive census (active sites)

Public line numbers; SDK = public +6 for S2-S6, +30 for S7, +36 for S8, except
the seven S6 sites listed below which also change argument.

| Site | public lines | SDK lines | Calls |
|---|---|---|---|
| primary prologue | `467-468` | same | `arrive(64)`, `barrier()` |
| primary Builtin+Builtin stage boundary | `603-604` | same | `arrive(64*64+128*10)`, `barrier()`; else `__syncthreads()` at `606` |
| primary end of inner iteration | `651` | same | `arrive(64)` |
| primary kZfill tail | `663-668` | same | `cp_async_fence`, `cp_async_wait<0>`, `__syncthreads()` |
| S1 | `1126-1127`, `1196`, `1269`, `1281`, `1337` | `1132-1133`, `1202`, `1275`, `1287`, `1343` | prologue arrive/barrier; two `arrive(64)` gated on `kStages==2`; stage `barrier()`; per-iteration `arrive(64)` |
| S2 | `1809-1810`, `1882`, `1957`, `1969`, `2016` | `1815-1816`, `1888`, `1963`, `1975`, `2022` | same pattern |
| S3 | `2492-2493`, `2537-2538`, `2560-2561`, `2588-2589`, `2613-2614` | `2498-2499`, `2543-2544`, `2566-2567`, `2594-2595`, `2619-2620` | prologue and two arrive+barrier per thread-half iteration |
| S4 | macro `3059-3061`; prologue `3199-3200`; calls `3240,3242,3250,3252,3257,3274` | `3065-3067`, `3205-3206`, calls +6 | `GVM_ARRIVE_CNT(0)` = `arrive(64)+barrier` |
| S5 | `3692, 3703, 3718, 3765, 3779, 3803, 3823, 3831, 3848, 3858, 3876, 3900, 3928, 3942, 3958, 3968, 3978, 3989, 4003, 4019` | `3698, 3709, 3724, 3771, 3785, 3809, 3829, 3837, 3854, 3864, 3882, 3906, 3934, 3948, 3964, 3974, 3984, 3995, 4009, 4025` | two `arrive(64)` and seven `arrive(64+3)` interleaved with barriers |
| S6 | `4430, 4441, 4456, 4488, 4506, 4531, 4545, 4559, 4569, 4584, 4595, 4619, 4647, 4661, 4676, 4686, 4696, 4707, 4720, 4736` | `4460, 4471, 4486, 4518, 4536, 4561, 4575, 4589, 4599, 4614, 4625, 4649, 4677, 4691, 4706, 4716, 4726, 4737, 4750, 4766` | same shape; SDK rewrites the seven `64+3` sites (`4488/4545/4569/4595/4661/4686/4707` public -> `4518/4575/4599/4625/4691/4716/4737` SDK) as `arrive(64)` |
| S7 | `5317, 5328, 5349, 5381, 5412, 5422, 5452` | `5347, 5358, 5379, 5411, 5442, 5452, 5482` | two prologue arrives, one mid, then per-iteration barrier/arrive/barrier/arrive |
| S8 | `5986, 6003, 6018, 6056, 6068, 6078, 6092` | `6022, 6039, 6054, 6092, 6104, 6114, 6128` | arrive(64) on the normal prologue only, then barrier/arrive pairs |

`maca_memory.h:389-397` provides `maca_cp_async_wait<N>()` =
`__builtin_mxc_arrive(64+N)` and `maca_barrier()` =
`__builtin_mxc_barrier_inst()`; `maca_kernel_utils.hpp:6-7` defines the macros
`arrive_gvmcnt(count) = __builtin_mxc_arrive(64+count);` and
`arrive_bsmcnt(count) = __builtin_mxc_arrive(4096+128*count);`. The generic
`MmaMultistage` does not use those helpers; it emits literal counts.

## Invariants

- `Stages >= 2` for `MmaMultistage` (the prologue issues `kStages-1` stages and
  the loop bound is `-(kStages-1)`). This is not statically enforced:
  `Stages == 1` compiles and leaves the first MMA reading unwritten shared
  memory. `MmaPipelined` static_asserts
  `kStages == 2` (`mma_pipelined.h:137`); `MmaSingleStage` static_asserts
  `kStages == 1` (`mma_singlestage.h:123`).
- `warp::WarpSize<OperatorClass>::value` is 64 for every operator class
  (`gemm/warp/mma.h:51`), while `MmaTensorOp`, `MmaTensorOpFastF32`, the
  complex classes and `SparseMmaTensorOp` use `kThreadCount=32`, and
  `MmaTensorOpWmma` uses 64. CTA thread-count arithmetic and fragment sizing
  therefore use different constants; do not conflate them.
- `kWarpGemmIterations = WarpGemm::kK / Operator::Policy::MmaShape::kK` must be
  `> 1` and even (`mma_base.h:127-132`). `MmaPipelined` additionally comments
  that its loop does not support the value 2 (`mma_pipelined.h:250`).
- `SharedStorage` sizes are `(M+padA.row) x (K*Stages+padA.col)` and
  `(K*Stages+padB.row) x (N+padB.col)`; the stage count multiplies the K extent
  of both operands. A stage count different from the one used to size the
  shared storage aliases the circular buffer.
- The prologue decrements `gemm_k_iterations` once per prefetched stage and the
  mainloop decrements once per stage; a caller that pre-decrements again (as S3
  does at `:2430`) must use the matching loop bound.
- S3/S4 run two CTA halves through different code paths; each half must issue
  the same number of barriers. The barrier primitive is CTA-wide, so a divergent
  count hangs or races.
- S5/S6/S8 gate their mainloop body on `Base::kWarpGemmIterations == 2`. With
  any other value the body compiles away and the accumulator is not updated.
- S8 requires `problem_size_k`, `ptr_A`, `ptr_B` to describe the actual K extent
  for the tail path. With the defaults (`0`, `nullptr`, `nullptr`) `group_k_ +
  remain_k_ == 0` and the no-tail path runs.
- `SharedMemoryClear` is compile-time: `kZfill` picks `cp_async_zfill` in
  `copy_tiles_and_advance`, `kClearLastStage` zero-fills the remaining stage
  with plain stores, `kNone` uses `cp_async`. For `Builtin` on MACA, `zfill` and
  non-zfill lower to the same builtin (see `api-mctlass-threadblock-mma`), so the
  distinction only affects `Global`/`Always` predicates.

## Failure modes

- **Wrong mainloop is not detected.** Passing a layout/dtype that matches no
  specialization selects the primary template, which is a complete generic
  implementation, not a stub. The result is still an MMA, but it uses the
  primary's mixed prologue/mainloop predicate policy and its
  `arrive(64)`/`__syncthreads` sync rather than a specialization's register
  pipeline. It is also much easier to misconfigure.
- **`MacaSpecialTag_` has no effect.** The primary and seven specializations
  hardcode `MacaSpecialTag = false`; the S6 specialization has no member at all.
  Every `if constexpr (!MacaSpecialTag)` takes the `__syncthreads()` branch.
  Passing `true` does not select a different path. Referencing
  `Mma::MacaSpecialTag` on an S6 instantiation is a compile error.
- **S3-S8 have no `Enable` escape hatch beyond SFINAE.** Their pattern fixes
  `Stages` to `2`; a call with `Stages == 3` falls back to S1/S2 or the primary.
- **S7 cannot be constructed with the extended signature.** Its constructor is
  `(shared_storage, thread_idx, warp_idx, lane_idx)` only. Kernel code that
  uniformly passes `problem_size_k/ptr_A/ptr_B` fails to compile for S7.
- **S5/S6/S8 with `kWarpGemmIterations != 2`** run an empty mainloop body.
  Combined with the residue blocks this can produce partially accumulated
  output rather than a clean error.
- **S6 mixed element types**: `kRegisterShiftB` uses `IteratorA::Element`
  (`:4186-4189`). With equal element types this is invisible; with mixed types
  the B register shift is computed from the wrong bit width.
- **S3/S5/S8 cross offsets are partly or wholly dead.** S3's and S5's
  `CrossOffsetB` constants compare against layout families those
  specializations do not use, and S8's `CrossOffsetA/B` compare
  `CpAsyncCrosswise` against `ConflictFreeCrosswise`, so those offsets are
  always 0. S1 and S4 match their layouts and apply the compensation, and S7
  applies the raw offset unconditionally. Do not expect the dead offsets to
  compensate the actual shared layout.
- **FastF32 staging is disabled.** The `OpMultiplyAddFastF32` branch accumulates
  into `tmp_accum` but the per-iteration merge back into `accum` is commented out
  (`:560-563`, `:1232-1235`, and analogues); the header comment says this waits
  on cp.async PTX support that MACA does not implement. The final merge happens
  only after the loop.
- **Too many stages or a too-large tile** overflows shared memory (C500 64
  KiB/AP); the class itself has no size static_assert.
- **Assuming CUDA semantics**: `ArchTag = arch::Sm80` is hardcoded in every
  `MmaMultistage` specialization (`:134`, `:792`, etc.), but the body uses MACA
  builtins and MACA layouts. This code cannot run on an NVIDIA target.
- **`Enable` as a non-bool**: the specializations require the last argument to be
  the `enable_if<..., bool>::type`; supplying another type excludes them and
  silently falls back to the primary (or to `MmaPipelined` in `DefaultMma`).
- **No stage-count assertion outside `MmaPipelined`.** `MmaMultistage`,
  `MmaBlas3Multistage`, `SparseMmaMultistage` and both fusion mainloops accept
  `Stages == 1`; the prologue issues zero stages and the first MMA reads
  never-written shared memory. Only `mma_pipelined.h:137` asserts.
- **S3(A)/S4-S8 can read past partial tiles.** Their fast copy paths pass a
  literal `true` or call `iterator.get()` without `valid()` (see the
  predicate-drop subsection). With `MACA_CP_ASYNC_ACTIVATED == 0`, `cp_async`
  is a synchronous predicated copy, so a partial M/N tile issues a real
  out-of-bounds global load; only the caller/epilogue masks the result.
- **S6 ignores `SharedMemoryClear`.** It accepts the template argument but its
  copy helpers never branch on it and it has no `kZfill` tail (see the S5/S6
  subsection). `kNone`, `kZfill` and `kClearLastStage` behave identically in
  S6.
- **fp16/bf16 unit-diagonal TRMM asserts.** `DefaultTrmm` selects
  `MmaBlas3Multistage` for any `ElementA` (`default_trmm.h:310-355`), but
  `cp_async_diag` supports only double/float/complex<float>/complex<double>
  (`arch/memory_sm80.h:322-332`). The kernel compiles and aborts at the first
  diagonal access.
- **Public cannot instantiate an fp64 multistage entry.** The fp64
  `DefaultMma` lives only at SDK `default_mma.h:386-421`; public `:386-421` is
  tf32. The SDK also adds four fp64 `DefaultMmaCore` specializations
  (SDK `default_mma_core_sm80.h:3863-3964`, `:4113-4218`, `:4499-4606`,
  `:4757-4864`). Bare locators for this range collide across trees.
- **`MmaMainloopFusionBase` is redeclared.** The layernorm and softmax fusion
  headers define the same class name in the same namespace with 6 and 3
  template parameters (`:79` and `:71`); including both in one TU is
  ill-formed. Each is currently included only by its own
  `default_mma_*_mainloop_fusion.h`.
- **S8's K tail assumes packed leading dimensions.** `index_k = get() - ptr_A_`
  followed by `% problem_size_k_` is correct only when the operand leading
  dimension equals `problem_size_k`, and the zero-fill covers only
  `remain_k_/2` in `{0..3}` while the same enable_if also admits int8. See the
  S8 subsection.

## SDK-only: `MacaMmaMultistage`

The installed SDK does not route MACA GEMM through the public `MmaMultistage`
for its MoE/grouped paths. It also ships a separate class hierarchy:

- `MacaMmaBase` (`maca_mma_base.h:24-171`) mirrors `MmaBase` but its
  `SharedStorage` is empty (no operand buffers; section `:111-136`) and the warp
  tile iterators are commented out (`:144-148`). It adds
  `kSmemSize = 0` and `kAccumVectorAccess = 4` (`:90-91`). Each specialization
  overrides `kSmemSize` and carves shared memory from a user `void *smem`.
- `MacaMmaMultistage` primary (`maca_mma_multistage.h:33-124`) has template
  parameters `BlockShape_, WarpShape_, IteratorA_, IteratorB_, ElementC_,
  LayoutC_, Policy_, Stages, IsGroupWiseQuant, MacaSpecialTag_=false,
  Enable=bool`. Its `MacaSpecialTag` member is hardcoded false (`:78-79`) and
  `operator()` is empty (`:119-123`). An unmatched configuration compiles and
  launches without performing the mainloop. The constructor takes
  `(thread_idx, warp_idx, lane_idx, batchsize=1)`.
- `MacaDefaultMma` (`maca_default_mma.h:122-165`) selects
  `MacaMmaMultistage` for any `OpClassTensorOp` configuration, hardcodes
  `CacheOpA/B = Global` (`:132-134`), computes `MacaTag = (InstructionShape ==
  16x16x16)` (`:136-139`) and passes `ElementA` in both the A and B element
  slots of `DefaultMacaMmaCore` (`:142-145`) — a quirk; the group/masked/
  contiguous variants pass `ElementB` correctly.
- `MacaDefaultMmaCore` (`maca_default_mma_core.h:33-166`) has only an
  `OpClassTensorOp` specialization; it sets `kCacheOpA/B = Builtin`, uses the
  user layout directly as `SmemLayoutA/B`, and builds
  `warp::MacaDefaultMmaTensorOp`. There is no SIMT specialization.
- The multistage bodies live in per-shape headers under
  `maca_mma_multistage/` (20 files: 14 int8 TN, 4 int8 TT, 1 w4a16 TN with
  bf16 A + uint4b_t B, 1 w8a16 TN with bf16 A + int8 B), included by
  `maca_mma_multistage/maca_mma_multistage_kernel.h:1-20`. They are selected by
  global `IteratorA::Layout`/`IteratorB::Layout` (RowMajor/ColumnMajor) plus
  `BlockShape_` (M,N,K) and element type; e.g.
  `maca_mma_multistage_i8_tn_16x32x256.h:55-72` matches
  `(M,N,K)==(16,32,256)`, A RowMajor, B ColumnMajor, int8. Each file hardcodes
  its own stage extent (`kStages`/`kStage`): 2 for most, 4 for
  `i8_tn_128x128x256` and `i8_tt_32x64x128`, 1 for `i8_tt_32x512x128`, and no
  single named extent in the `i8_tt_32x128x128`/`i8_tt_128x256x128` files; the
  template `Stages` argument is ignored.
- The bodies use `cute` tensors, `__builtin_mxc_ldg_b128_bsm_predicator`,
  `__syncthreadshared()`, and the macros `arrive_gvmcnt`/`arrive_bsmcnt`
  plus `__builtin_mxc_barrier_inst()`. Representative sync counts per file are
  in `api-mctlass-threadblock-mma`; they are not uniform (e.g.
  `maca_mma_multistage_i8_tn_16x32x256.h` has three `arrive_gvmcnt` and three
  `barrier_inst`, while `maca_mma_multistage_i8_tt_128x256x128.h` has two
  `arrive_gvmcnt` and 32 `arrive_bsmcnt`).
- `MacaGroupMmaMultistage`, `MacaMaskedGroupedMmaMultistage`,
  `MacaContiguousGroupedMmaMultistage` and `MacaMoeMmaMultistage` are further
  SDK-only classes; their primaries are also empty
  (`maca_group_mma_multistage.h:117-122`,
  `maca_masked_grouped_mma_multistage.h:107-111`,
  `maca_contiguous_grouped_mma_multistage.h:117-122`,
  `maca_moe_mma_multistage.h:122-134`). The standalone
  `maca_mma_splitk_parallel` kernel is a separate SDK-only entry point, not a
  family class. Populated bodies are per-shape files in the corresponding
  `maca_*_mma_multistage/` directories.

C550: family-inherited from C500 (same XCORE 1.0, `xcore1000` target); 64 KiB
shared memory and the wave-64 mapping are C500-verified, not C550-measured.

## Vendored trees: FlashMLA @ b246af19, flashattn @ 8f27984, McFlashInfer @ 4d23f89

Two further copies of this directory are vendored by kernel repos: FlashMLA
`csrc/mctlass` at `b246af19465084b1a97d4de480c3ea0c1b356e4c` and flashattn
`csrc/mctlass` at `8f279843ce18cb5c1c9e695267e28060d0b6273c`. The deep3 A3 pass
reports the two copies code-identical across the 80
`gemm/{thread,threadblock,warp}` files (comment-only deletions in 11 flashmla
files), and flashattn code-identical to McFlashInfer 80/80; 79/80 are
sha256-identical, the one difference (`warp/mma_tensor_op_tile_iterator.h`)
being two author comments. Locators below are relative to
`csrc/mctlass/include/mctlass/gemm/threadblock/` in the named tree; they never
apply to public 3d125cdd or SDK 3.8.2.6.

The vendored mainloop is a trimmed older fork, not either catalogued tree:
`mma_multistage.h` is 745 lines with a single `MmaMultistage` class (`:91`) and
none of the Maca-layout S1-S8 specializations; `default_mma.h` is 823 lines with
10 `DefaultMma` specializations (float FastF16 core at `:298`) versus 14 public /
15 SDK. Two general pipeline families plus a WMMA-only single-stage path remain
selectable: `MmaPipelined` (synchronous,
`MmaBase<Shape,Policy,2>` at `mma_pipelined.h:92`, `kStages==2` static_assert
`:137`) for six entries (`default_mma.h:182, :253, :315, :383, :689, :750`),
`MmaMultistage` for three (`:464, :557, :628`), and `MmaSingleStage` only for
WMMA Stages=1 (`:810`). `MmaPipelined` warns that its main loop does not support
`kWarpGemmIterations == 2` (`mma_pipelined.h:319`), while `MmaBase` still
static_asserts the value is `> 1` and even (`mma_base.h:128-133`).

MACA does not implement the PTX cp.async group primitives. The multistage header
states it at `mma_multistage.h:535-543` (same lines in flashattn):
`cp.async.commit_group`, `cp.async.wait_group` and `cp.async.wait_all` in
`memory_sm80.h` are not implemented on MACA, the
`SM80_Device_Her2k_cf32n...fast_f32` device test failed, and staged accumulation
is disabled. `Detail::kStagedAccumulation` (`:160`) still runs the `tmp_accum_`
MMA, but the per-iteration merge into `accum` is commented out (`:539-543`);
`tmp_accum_` is cleared at `:647-648` and merged only once after the main loop
(`:662-665`). The arch layer agrees: `arch/memory_sm80.h:45` defines
`CUDA_CP_ASYNC_ACTIVATED 0`, so `cp_async`/`cp_async_zfill` are synchronous
copies (`:134-140`) and `cp_async_fence`/`cp_async_wait` are empty (`:431-450`).
The comment describes the missing PTX intrinsics, not a working async pipeline.

`mma_with_reduction_multistage.h` does not parse at either vendor pin. The A copy
has an orphaned `} else {` and an unterminated `cp_async<...>(` at `:237-241`;
the B copy repeats it at `:270-274`. The enclosing
`if (SharedMemoryClear == kZfill) {` and both argument lines are missing. The
file is byte-identical between FlashMLA and flashattn (`cmp`), 539 lines; the
public 2.20.2 copy is correct (547 lines, `if` and both argument lines present).
The chain `gemm/device/gemm_with_k_reduction.h` ->
`gemm/kernel/default_gemm_with_k_reduction.h` ->
`default_mma_with_reduction.h` -> `default_mma_core_with_reduction.h` reaches
it, but no non-mctlass TU in either repo includes
`gemm/device/gemm_with_k_reduction.h`; adding that include is a hard parse
error.

Reachability: no non-mctlass source in either repo includes
`mctlass/gemm/gemm.h` or any `gemm/threadblock/*` header (include search at both
pins). FlashMLA's outside `<mctlass/...>` includes are limited to `mctlass.h`,
`array.h`, `numeric_types.h`, `bfloat16.h`, `fast_math.h`,
`numeric_conversion.h` and `layout/layout.h`; `mctlass/mctlass.h:37-38, :71-78`
pulls only the runtime headers, `<iso646.h>` and `<assert.h>`. The vendored
threadblock stack is dormant at these pins. Severity is inferred, not
runtime-proven: a unity build or an out-of-`csrc` target could still include it,
but none was found.

### McFlashInfer `3rdparty/mcTlass` @ 4d23f89

A third lineage, not a Maca threadblock port. On its 92-file `gemm/device` +
`gemm/kernel` slice it is 21 files identical / 51 changed / 20 added versus both
public 3d125cdd and SDK 3.8.2.6 (42,804 lines). Its `threadblock/mma_multistage.h`
is the 745-line generic template with **0 lines containing `Maca`** (public:
6,121 lines / 122 lines containing `Maca`, 130 occurrences),
`threadblock/default_mma_core_sm80.h` has 0, and
`kernel/gemm_universal.h` is 698 lines / 0 with none of public's Maca
layout specialization (public: 1,378 lines). Only four Maca multiplicand layouts
remain, at `layout/tensor_op_multiplicand_sm75.h:1161, :1266, :1373, :1474` (the
file is under `include/mctlass/layout/`, not `gemm/`), referenced from
`gemm/warp/mma_tensor_op_tile_iterator.h:8847, :9081, :9694, :9934`. All
locators in this subsection are McFlashInfer `3rdparty/mcTlass` @ `4d23f89`
(root `.../McFlashInfer/3rdparty/mcTlass/include/mctlass/`).

## Public 2.20.2 vs installed SDK 3.8.2.6

Byte-identical between the two trees: `mma_base.h`, `mma_pipelined.h`,
`mma_singlestage.h`, `default_mma_core.h`, `default_mma_core_simt.h`.

Different:

- `mma_multistage.h` public 6121 lines vs SDK 6157. The SDK adds fp64 clauses
  to S1 (`+6` lines), four fp64 layout pairs to S6 (`+24` lines) and fp64 to S8
  (`+6` lines), and rewrites seven S6 `arrive(64+3)` sites to `arrive(64)`
  (public `:4488, :4545, :4569, :4595, :4661, :4686, :4707` -> SDK
  `:4518, :4575, :4599, :4625, :4691, :4716, :4737`). Public has no fp64 clause.
- `default_mma.h` public 1055 lines vs SDK 1116. The SDK adds one
  `DefaultMma<double, LayoutA, ..., double, LayoutB, ..., double,
  layout::RowMajor, TensorOp, ..., GemmShape<16,16,4>, 2, ...>` specialization
  with `MacaTag=true` (`SDK :386-421`). Public has no fp64 `DefaultMma`.
  **Locator collision:** public `:386-421` is the `tfloat32_t` entry; SDK
  `:447-482` is that tf32 entry, and every later public start shifts by +61
  (public `:455/:528/:607/:693/:761/:832/:890/:958/:1018` -> SDK
  `:516/:589/:668/:754/:822/:893/:951/:1019/:1079`). Never cite public
  `:386-421` as the fp64 specialization.
- `default_mma_core_sm80.h` public 4375 lines vs SDK 4870. The SDK adds four
  fp64 `DefaultMmaCore` specializations for the 16x16x4 TensorOp case using the
  Maca `MultipleLdgCrosswise`/`Congruous4x4Perm` layouts and
  `kCacheOpA/B = Builtin` (`SDK :3863-3964, :4113-4218, :4499-4606,
  :4757-4864`). Shift map: public `:3870` -> SDK `:3989` (+119), public
  `:4130` -> SDK `:4373` (+243), public `:4262` -> SDK `:4631` (+369). Public's
  generic double cores (`:99-913`) use the older
  `...64bCongruous`/`...64bCrosswise` layouts instead. Public's second dead
  `#if 0` block (`:3978-4106`) is SDK `:4221-4349`; the first (`:1338-1468`)
  is unshifted.

Do not copy a public line range into an SDK build (or vice versa) for these
three headers. The other assigned threadblock headers can be cited from either
tree.

## Code locators

- Public: `include/mctlass/gemm/threadblock/mma_multistage.h:56-93` (primary),
  `:673-1359` (S1), `:1361-2038` (S2), `:2040-2663` (S3), `:2665-3301` (S4),
  `:3303-4053` (S5), `:4055-4755` (S6), `:4757-5479` (S7), `:5481-6113` (S8).
- Public: `mma_base.h:81-227`, `mma_pipelined.h:57-329`,
  `mma_singlestage.h:58-259`.
- Public: `default_mma.h:142-1046`, `default_mma_core.h:62-110`,
  `default_mma_core_sm80.h:99-4369`, `default_mma_core_simt.h:107-1719`.
- SDK: `/opt/maca/include/mctlass/gemm/threadblock/mma_multistage.h:92, :711,
  :1405, :2084, :2709, :3347, :4107, :4826, :5549`.
- SDK-only chain: `maca_mma_base.h:24-171`, `maca_mma_multistage.h:33-124`,
  `maca_default_mma.h:122-165`, `maca_default_mma_core.h:33-166`,
  `maca_mma_multistage/maca_mma_multistage_kernel.h:1-20`.
- Vendored roots (section "Vendored trees"):
  `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/mctlass/include/mctlass/gemm/threadblock/`
  @ `b246af19`; `/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/mctlass/include/mctlass/gemm/threadblock/`
  @ `8f27984`; `/mnt2/kezengxiang/inference/kerenl/McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm/threadblock/`
  @ `4d23f89`.
- Public snapshot:
  `https://github.com/MetaX-MACA/mcTlass/blob/3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d/include/mctlass/gemm/threadblock/mma_multistage.h`

## Verbatim anchor

`public include/mctlass/gemm/threadblock/mma_multistage.h:113-121` (identical
SDK `:113-121`) — the dead special tag and the A-only cross-offset:

```cpp
  static mctlass::arch::CacheOperation::Kind const kCacheOpA = CacheOpA;
  static mctlass::arch::CacheOperation::Kind const kCacheOpB = CacheOpB;
  // static constexpr bool MacaSpecialTag = MacaSpecialTag_;
  static constexpr bool MacaSpecialTag = false;

  static constexpr bool CrossOffset =
    platform::is_same<layout::MacaRowMajorTensorOpMultiplicandCpAsyncCrosswise<
      sizeof_bits<typename IteratorA::Element>::value, Shape::kK>,
    typename SmemIteratorA::Layout>::value;
```

## Evidence

- `sdk-maca-3-8-2-6` (header reading: the installed MCTLASS 2.10.0 tree).
- `repo-mctlass-readme-mx` (public 2.20.2 snapshot and the three-header diff).
- `doc-metax-c500-architecture` (64 KiB shared memory, wave-64).
- `doc-mcoplib-gemm-tn-configure` (one CTA/warp/instruction configuration).

## Related

`api-mctlass-warp-mma`, `api-mctlass-threadblock-mma`, `api-mctlass-device-gemm`,
`technique-shared-memory-tiling`, `technique-double-buffering`.

## mcTlass threadblock operator catalog

### Catalog constraints

- The Maca* layer exists only in the installed SDK; the public mcTlass 2.20.2 tree contains zero maca_* files, so these classes cannot be used against the public snapshot.
- Every Maca per-shape file is a partial specialization selected at compile time by exact BlockShape M/N/K, IteratorA/IteratorB layout and element types; there is no runtime shape dispatch.
- MacaSpecialTag_ is never read: it appears in template argument lists but in no enable_if condition and in no kernel body.
- Body stage counts are hardcoded per file (kStages or kStage); the template Stages argument is only consulted by a few Moe guards (Stages == 1, Stages == 2, mStages == 4).
- The i8 and fp32 MACA MMA builtins compile to 0 for __MACA_ARCH__ 1500/1501/1600 and are undefined for values outside the guard list (SDK mctlass/maca_kernel_utils.hpp:9-23).
- Shared memory is either a static __shared__ array inside the specialization or a caller-supplied smem pointer; kSmemSize is the advertised dynamic-smem size.
- The filename suffix convention is MACA-specific: TN = A row-major and B column-major, TT = both row-major, NT = A column-major and B row-major, NN = both column-major. This is the opposite of the CUTLASS TN meaning.

This catalog indexes every class and partial specialization under
`mctlass/gemm/threadblock/`. It answers three questions an agent needs before
picking a mainloop: which tree has the symbol, what selects the specialization,
and whether any kernel or device class reaches it. The mainloop mechanism is
above; this catalog covers the rest of the directory and the SDK-only `Maca*`
stack.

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
`api-mctlass-device-gemm`, `api-mctlass-device-gemm`, `api-mctlass-threadblock-mma`,
`api-mctlass-warp-mma`, `api-mctlass-arch-mma`, `api-mctlass-layout`,
`technique-shared-memory-tiling`, `technique-double-buffering`,
`kernel-grouped-gemm`, `kernel-moe`.

## mcTlass multistage and MACA async copy

### Key constraints

- MACA_CP_ASYNC_ACTIVATED is 0 when __MACA_ARCH__ is defined (memory_sm80.h:44-45); cp.async commit_group/wait_group/wait_all PTX and cp_async_fence()/cp_async_wait() are compiled out. With the gate off, CacheOperation::Global and Always cp_async are synchronous predicated loads/stores, while Builtin lowers to __builtin_mxc_ldg_b{32,64,128}_bsm_predicator.
- For CacheOperation::Builtin on MACA, cp_async<SizeInBytes,Builtin> and cp_async_zfill<SizeInBytes,Builtin> emit the same __builtin_mxc_ldg_b*_bsm_predicator call with the same predicate; the zfill/non-zfill distinction has no effect on this path. With the gate on, both assert SizeInBytes == 16.
- Generic MmaMultistage emits literal arrive counts: arrive(64)+barrier after the prologue (mma_multistage.h:467-468), arrive(64*64+128*10)+barrier only when CacheOpA==CacheOpB==Builtin at the stage boundary (:603-604, else __syncthreads() at :606), and arrive(64) at the end of every warp_mma_k iteration (:651). It does not call the maca_memory/kernel_utils helpers.
- S5 and S6 use arrive(64+3) in their register pipelines; the SDK rewrites the seven S6 sites to arrive(64) (public :4488, :4545, :4569, :4595, :4661, :4686, :4707 -> SDK :4518, :4575, :4599, :4625, :4691, :4716, :4737). S5 keeps arrive(64+3).
- The SDK-only MacaMmaMultistage per-shape bodies use the macros arrive_gvmcnt(count) = __builtin_mxc_arrive(64+count); and arrive_bsmcnt(count) = __builtin_mxc_arrive(4096+128*count); plus __builtin_mxc_barrier_inst(). Their counts are computed from per-shape ldg counts and stage count, and are not the literal constants used by generic MmaMultistage.
- There are no mbarrier objects in either path; all synchronization is counter-coded arrive plus a barrier instruction.
- Stage count and barrier placement determine overlap; the SDK header does not prove copy/compute overlap by itself.
- Public 2.20.2 and installed SDK 2.10.0 are byte-identical for mma_base.h, mma_pipelined.h, mma_singlestage.h, default_mma_core.h and default_mma_core_simt.h; they differ for mma_multistage.h, default_mma.h and default_mma_core_sm80.h (fp64 additions and seven S6 arrive-count changes).


The class signature, specialization census and selection rules are documented on
`api-mctlass-threadblock-mma`; this page covers the copy/barrier layer that page
does not.

This page separates three things that are often conflated:

1. NVIDIA PTX `cp.async` — present in the source tree, **disabled** for MACA.
2. MACA builtin global-to-shared copy — the live path for `CacheOperation::Builtin`.
3. The pipeline/stage policy — how copies and MMA are ordered and where the
   counter-coded arrivals and barriers sit.

All line numbers below are from the installed SDK unless marked public. For
`mma_multistage.h` the public-to-SDK offset is +6 for the S2-S6 regions, +30 for
S7 and +36 for S8 (see `api-mctlass-threadblock-mma`).

## The cp.async gate

`/opt/maca/include/mctlass/arch/memory_sm80.h`:

| Locator | Content |
|---|---|
| `:44-45` | `#if defined(__MACA_ARCH__) //mctlass not support cp_async now` / `#define MACA_CP_ASYNC_ACTIVATED 0` |
| `:129-167` | `cp_async<SizeInBytes, CacheOperation::Always>`; with the gate off it is a software `if (pred_guard) *dst = *src;` |
| `:168-233` | `cp_async_zfill<SizeInBytes, CacheOperation::Builtin>`; gate on asserts 16 B and emits `cp.async.cg.shared.global` with `src_in_bytes = pred ? SizeInBytes : 0`; gate off asserts 4/8/16 B and emits the matching `__builtin_mxc_ldg_b{32,64,128}_bsm_predicator` |
| `:399-436` | `cp_async<SizeInBytes, CacheOperation::Global>`; gate on asserts 16 B and emits predicated `cp.async.cg.shared.global`; gate off is a synchronous predicated copy |
| `:437-505` | `cp_async<SizeInBytes, CacheOperation::Builtin>`; gate off asserts 4/8/16 B and emits `__builtin_mxc_ldg_b{32,64,128}_bsm_predicator` with the same argument list used by the zfill specialization |
| `:554-591` | `cp_async_zfill<SizeInBytes, CacheOperation::Global>`; gate off does a synchronous copy and zero-fills when `pred_guard` is false |
| `:633-638` | `cp_async_fence()`; body is `asm volatile("cp.async.commit_group;")` only under `#if MACA_CP_ASYNC_ACTIVATED` |
| `:643-648` | `cp_async_wait<N>()`; `asm volatile("cp.async.wait_group %0;")` only under the gate |
| `:651-657` | `cp_async_wait<0>()`; `asm volatile("cp.async.wait_all;")` only under the gate |

Consequences:

- With MACA (`MACA_CP_ASYNC_ACTIVATED == 0`), `cp_async_fence()`,
  `cp_async_wait<N>()` and `cp_async_wait<0>()` are empty functions. Code that
  relies on them for ordering or correctness does nothing.
- `CacheOperation::Global` and `Always` are **not** asynchronous on MACA; they
  are synchronous loads/stores with predicate handling.
- `CacheOperation::Builtin` is the MACA global-to-shared builtin path. Because
  `cp_async<...,Builtin>` and `cp_async_zfill<...,Builtin>` have identical gate-off
  bodies, `SharedMemoryClearOption::kZfill` only matters on MACA when the cache
  op is `Global` or `Always` (where the zfill specialization zero-fills in
  software). For `Builtin` the builtin itself receives the predicate.
- The `static_assert`s flip with the gate: gate off accepts 4/8/16 B for
  `Builtin`; gate on accepts only 16 B. `Always` accepts 4/8/16 B in both cases.
  An access size of 12 B exists only in `maca_memory.h`'s
  `maca_cp_async_zfill<12>` (b96 builtin) and has no `cp.async` counterpart.

## Builtin copy in the mainloop

`MmaMultistage::copy_tiles_and_advance` (`mma_multistage.h:243-315` public; same
SDK) chooses the copy primitive per access at compile time:

```text
if constexpr (SharedMemoryClear == SharedMemoryClearOption::kZfill)
    cp_async_zfill<kSrcBytesA, kCacheOpA>(dst, src, valid_tag)
else
    cp_async<kSrcBytesA, kCacheOpA>(dst, src, valid_tag)
```

for A (`:267-273`) and the same for B (`:304-310`). The prologue is different
and asymmetric (`:334-410`): A is always copied with `cp_async_zfill`
(`:360`), B uses `cp_async` only when `kCacheOpB == Builtin` and
`cp_async_zfill` otherwise (`:389-395`). The SDK header still contains the
`@TODO: it need to be filled with zeros while valid_tag[v] is false` comment on
the B prologue (`:388`).

`kSrcBytesA/B = sizeof_bits<Element> * ThreadMap::kElementsPerAccess /
kAccessesPerVector / 8` (`:142-147`); the copy granularity is therefore a
property of the iterator thread map, not a fixed 16 B.

The `Builtin` cache-op pair also changes the stage-boundary synchronization:
the primary uses `arrive(64*64 + 128*10) + barrier` only when
`CacheOpA == CacheOpB == Builtin` (`:601-604`); any other pair falls through to
`if constexpr (!MacaSpecialTag) __syncthreads()` (`:606`). Since the member is
hardcoded false, the `__syncthreads()` branch is always taken in that `else`.

## Synchronization taxonomy in `MmaMultistage`

No named barriers or mbarriers exist. Two primitives appear:

- `__builtin_mxc_arrive(imm)` — a counter-coded arrival with an immediate.
- `__builtin_mxc_barrier()` — the CTA barrier used by the primary and most
  specializations. The SDK-only Maca family uses
  `__builtin_mxc_barrier_inst()` instead.

Active call sites (public, SDK in parentheses where different):

| Region | Sites and order |
|---|---|
| primary prologue | `arrive(64); barrier();` (`:467-468`) |
| primary stage boundary, Builtin+Builtin | `arrive(64*64 + 128*10); barrier();` (`:603-604`); otherwise `__syncthreads()` (`:606`) |
| primary inner iteration | `arrive(64)` after the per-`warp_mma_k` transform (`:651`) |
| primary kZfill shutdown | `cp_async_fence(); cp_async_wait<0>(); __syncthreads();` (`:663-668`) |
| S1 prologue | `arrive(64); barrier();` (`:1132-1133`) |
| S1 `kStages == 2` copy groups | `arrive(64)` before each group (`:1202`, `:1275`) |
| S1 stage boundary | `barrier()` (`:1287`) |
| S1 inner iteration | `arrive(64)` (`:1343`) |
| S2 | same shape: `:1815-1816`, `:1888`, `:1963`, `:1975`, `:2022` |
| S3 prologue | `arrive(64); barrier();` (`:2498-2499`) |
| S3 half-thread loops | two `arrive(64); barrier();` per iteration in each half: `:2543-2544`, `:2566-2567`, `:2594-2595`, `:2619-2620` |
| S4 helper macro | `#define GVM_ARRIVE_CNT(cnt) __builtin_mxc_arrive(64+cnt); __builtin_mxc_barrier();` (`:3065-3067`) |
| S4 prologue | `arrive(64); barrier();` (`:3205-3206`) |
| S4 mainloop | `GVM_ARRIVE_CNT(0)` at `:3246, :3248, :3256, :3258, :3263, :3280` |
| S5 prologue/loop | `arrive(64)` `:3698`; `barrier()` `:3709`; `arrive(64)` `:3724`; seven `arrive(64+3)` at `:3771, :3829, :3854, :3882, :3948, :3974, :3995`; barriers at `:3785, :3809, :3837, :3864, :3906, :3934, :3964, :3984, :4009, :4025` |
| S6 prologue/loop | `arrive(64)` `:4460`; `barrier()` `:4471`; `arrive(64)` `:4486`; `arrive(64)` at the seven former `64+3` sites `:4518, :4575, :4599, :4625, :4691, :4716, :4737`; barriers `:4536, :4561, :4589, :4614, :4649, :4677, :4706, :4726, :4750, :4766` |
| S7 | `arrive(64)` `:5347`; `barrier()` `:5358`; `arrive(64)` `:5379`; then per iteration `barrier()` `:5411`, `arrive(64)` `:5442`, `barrier()` `:5452`, `arrive(64)` `:5482` |
| S8 | `arrive(64)` only on the no-tail prologue `:6022`; `barrier()` `:6039`; `arrive(64)` `:6054`; then per iteration `barrier()` `:6092`, `arrive(64)` `:6104`, `barrier()` `:6114`, `arrive(64)` `:6128` |

Counts worth remembering:

- The generic/primary class uses **literal** counts `64`, `64*64 + 128*10`, and
  `64+3`; it never derives the count from the number of copy instructions.
- S1/S2 add `arrive(64)` only when `Base::kStages == 2`, but their stage
  boundary `barrier()` and per-iteration `arrive(64)` are unconditional.
- S3-S8 are Stage=2-only and therefore contain no `if constexpr (kStages==2)`
  arrive; their barriers are interleaved with register/shared copies.
- S5 (int8 NN) and S6 (four layout pairs) both use the register pipeline. S5
  has seven `arrive(64+3)`; public S6 has seven `arrive(64+3)`, SDK S6 has
  `arrive(64)` at those seven sites.
- S7 has two `arrive(64)` and two `barrier()` per mainloop iteration.
- S8 has two `arrive(64)` and two `barrier()` per mainloop iteration, but its
  tail-enabled prologue (`group_k_ + remain_k_ != 0`) emits no arrival at all
  before the shared-memory writes.

## `maca_memory.h` and `maca_kernel_utils.hpp`

These are the helpers used by the SDK-only `maca_*_mma_multistage` family, not
by generic `MmaMultistage`.

`/opt/maca/include/mctlass/arch/maca_memory.h`:

| Locator | Content |
|---|---|
| `:10-170` | `maca_global_load<SizeInBytes>` for 1/2/4/8/12/16 B; 4/8/12/16 use `__builtin_mxc_ldg_b{32,64,96,128}_predicator`, 1/2 are plain loads (and the 2 B predicated overload has no zero fill) |
| `:174-267` | `maca_global_store<2/4/8/16/32>` using `__builtin_mxc_stg_b{32,64,128}_predicator`; the 32 B case issues two 128-bit predicated stores |
| `:271-386` | `maca_cp_async_zfill<4/8/12/16>` using `__builtin_mxc_ldg_b{32,64,96,128}_bsm_predicator`; the 12 B case exists here even though `memory_sm80.h` has no `cp_async` 12 B specialization |
| `:389-392` | `template <int N> maca_cp_async_wait() { __builtin_mxc_arrive(64 + N); }` |
| `:395-397` | `maca_barrier() { __builtin_mxc_barrier_inst(); }` |

`/opt/maca/include/mctlass/maca_kernel_utils.hpp` (note: directly under
`mctlass/`, not under `arch/`):

```cpp
#define arrive_gvmcnt(count) __builtin_mxc_arrive(64 + count);
#define arrive_bsmcnt(count) __builtin_mxc_arrive(4096 + 128 * count);
```

(`:6-7`; both macros carry a trailing semicolon.) Lines `:9-23` gate the MMA
builtins on `__MACA_ARCH__`: `BUILTIN_MMA_16X16X16_I8` and
`BUILTIN_MMA_16X16X4_F32` expand to the corresponding
`__builtin_mxc_mma_*` only for `__MACA_ARCH__ == 1000 || 1089`; for
`1500 || 1501 || 1600` they expand to `0` with a `TODO: support c600 buildin
function`. On those later arch values an i8/f32 kernel built from these macros
performs no MMA and returns zeros unless another path supplies it. `:25`
defines `cp_async_fenc()` as `asm(";--------------")`, a scheduling no-op.
`:127-134` define `LDS`/`STS` as a copy bracketed by two `cp_async_fenc()`
calls.

The generic `MmaMultistage` does not include `maca_memory.h`,
`maca_kernel_utils.hpp`, or `<cute/tensor.hpp>`; it only includes
`aligned_buffer.h`, `arch/memory.h`, `array.h`, `mctlass.h`, `gemm.h`,
`matrix_shape.h`, `numeric_types.h` and `mma_base.h` (`:37-45` public/SDK).
Do not cite the `arrive_gvmcnt`/`arrive_bsmcnt` pair as the synchronization of
`MmaMultistage`.

## SDK-only `MacaMmaMultistage` sync pattern

The populated bodies under
`/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage/` are per-shape
explicit specializations of the empty primary (`maca_mma_multistage.h:119-123`).
They do not use `mma_multistage.h`'s sync constants. Representative patterns:

- `maca_mma_multistage_i8_tn_16x32x256.h` (`kStages = 2`, 256 threads, wave 64):
  `arrive_gvmcnt((kStages-1)*(kLdgNumA+kLdgNumB)); barrier_inst();` at `:246-247`;
  each mainloop `stage` does `__syncthreadshared()` at `:265`, issues the next
  `ldg_b128_bsm_predicator` copies, runs four MMAs, then
  `arrive_gvmcnt((kStages-1)*(kLdgNumA+kLdgNumB)); barrier_inst();` at `:298-299`
  before the `LDS`s; the last tile does `arrive_gvmcnt(0); barrier_inst();` at
  `:310-311`.
- `maca_mma_multistage_i8_tt_32x64x128.h` (`kStage = 4` prefetch, 2 register
  buffers): `arrive_gvmcnt((kStage-1)*kLdgNum)` `:252`; inside the loop
  `arrive_gvmcnt((kStage-2)*kLdgNum)` `:269`; epilogue stages use
  `(kStage-2)`, `(kStage-3)`, `(kStage-4)` at `:313, :323, :333`, each followed
  by `barrier_inst()`.
- `maca_mma_multistage_i8_tn_128x128x256.h`: defines
  `ARRIVE_GVM_BSM_BARRIER(gvmcnt,bsmcnt)` = `arrive_gvmcnt(gvmcnt);
  arrive_bsmcnt(bsmcnt); __builtin_mxc_barrier_inst();` (`:163-166`); prologue
  `arrive_gvmcnt(2*kLdgNumPerStage*(kStage-1))` `:262`; the mainloop uses
  `ARRIVE_GVM_BSM_BARRIER(2*kLdgNumPerStage*(kStage-2), 0)` at `:274` (and
  analogues). This is the only observed use of `arrive_bsmcnt` in this family,
  and it pairs the GVM and BSM counters before one barrier.

A census over all per-shape files shows the counts are per-kernel, not uniform:
`arrive_gvmcnt` call counts range from 0 to 11 per file and `arrive_bsmcnt`
from 0 to 43 (e.g. `maca_mma_multistage_i8_tt_128x256x128.h` has 32
`arrive_bsmcnt`; `maca_mma_multistage_i8_tn_128x128x128.h` has neither macro).
Treat any statement of the form "the Maca mainloop uses N arrivals" as
specialization-specific.

The `Stages` template argument of `MacaMmaMultistage` is not constrained by any
enable_if and the bodies define their own `kStages`/`kStage`; passing a
different `Stages` changes only `MacaMmaBase`'s `kStages` member, not the
implemented buffering. This is a silent mismatch hazard.

## Pipeline contract

For `MmaMultistage<...Stages, SharedMemoryClear, MacaSpecialTag_, Enable>`:

- `Stages` is the number of shared-memory buffers and the prologue issues
  `Stages-1` complete stages before the mainloop (`mma_multistage.h:334-410`).
- Producer: global-to-shared copy for stage `s` (cp_async builtin or synchronous
  predicated copy, depending on the cache op and the MACA gate).
- Consumer: warp MMA reads stage `s` after the arrival/barrier.
- The mainloop counts `gemm_k_iterations` from the caller's value down to
  `-(Stages-1)`; each stage boundary decrements it once.
- The circular-buffer write and read indices (`smem_write_stage_idx`,
  `smem_read_stage_idx`) wrap at `Stages-1` and apply negative tile offsets to
  the shared/warp iterators. A stage count that disagrees with the one used to
  size `MmaBase::SharedStorage` silently aliases buffers.
- With the MACA gate off there is no commit/wait group; the copy is ordered by
  the arrive/barrier sequence around it. Whether a copy overlaps the previous
  MMA is therefore a property of the specialization's copy/MMA/barrier order,
  not of a hardware async-group mechanism.

The SDK header gives the mechanism, not a measured overlap guarantee. To claim
overlap, collect a trace (mcTracer/CycleTrace) or a controlled A/B benchmark.

### Vendored CuTe-era collective/pipeline layer (source-read)

FlashMLA `csrc/mctlass` at `b246af1` (and flashattn at `8f279843`, 54/55
byte-identical for the audited slice) carries a CuTe-era GEMM/pipeline layer
that is absent from public 2.20.2 and SDK 3.8.2.6. None of the SDK locators
above applies to it. It is present but inert:

- `gemm/collective/collective_mma.hpp:58-73` includes only the SM80 mainloop;
  `sm70_mma_twostage.hpp` and all four SM90 mainloops are commented out. The
  SM90 builders (`builders/sm90_gmma_builder.inl:464-465,559-560,647`) still
  select `MainloopSm90TmaGmma*` policies, for which no `CollectiveMma`
  specialization exists, so an Sm90 builder instantiation hits the primary
  `static_assert` at `collective_mma.hpp:59`. Only the SM80 cp.async path is
  wired.
- `sm90_mma_multistage_gmma_ss.hpp:266-267,576-577` issues
  `cp_async_wait<Stages-2>()` immediately before `cute::gemm` with no
  `__syncthreads()` or warpgroup barrier. This is a barrier hazard inferred
  from the source; it was not run.
- `pipeline/sm90_pipeline.hpp:240-282` initialises the empty barrier with
  `(clusterM + clusterN - 1) * num_consumer_warpgroups` and releases it only
  from `is_signalling_thread_`; if `num_consumers` is neither a multiple of 128
  nor exactly 32, `is_signalling_thread_` is 0 (with a debug `brkpt`), so no
  empty-barrier arrivals occur and the producer stalls (`consumer_release` at
  `:461-468`). Inferred; not run.
- `pipeline/pipeline.hpp:35` includes only `sm90_pipeline.hpp`. No FlashMLA TU
  reaches this layer: the 55-file audit found only `gemm/gemm.h` and
  `transform/thread/unary_op.h` in the FlashMLA closure. Do not document a
  working SM90 builder or TMA pipeline for these consumers.

## Public 2.20.2 vs installed SDK 3.8.2.6

Byte-identical: `mma_base.h`, `mma_pipelined.h`, `mma_singlestage.h`,
`default_mma_core.h`, `default_mma_core_simt.h`.

Different:

- `memory_sm80.h`: the public tree declares `_vmov_cp_async` (`:52`) and calls
  it in the `Always`/`Builtin` paths (`:197, :445, :463`); the installed SDK
  3.8.2.6 contains no `_vmov_cp_async` and uses the
  `__builtin_mxc_ldg_b*_bsm` family. Both trees define
  `MACA_CP_ASYNC_ACTIVATED 0` at `:45`.
- `mma_multistage.h`: SDK 6157 lines vs public 6121. The SDK adds fp64 clauses
  (+6 S1, +24 S6, +6 S8) and rewrites seven S6 `arrive(64+3)` sites to
  `arrive(64)` (public `:4488, :4545, :4569, :4595, :4661, :4686, :4707` -> SDK
  `:4518, :4575, :4599, :4625, :4691, :4716, :4737`).
- `default_mma.h`: SDK adds one fp64 `DefaultMma` for `GemmShape<16,16,4>`
  (`SDK :386-421`).
- `default_mma_core_sm80.h`: SDK adds four fp64 `DefaultMmaCore` specializations
  using Maca `MultipleLdgCrosswise`/`Congruous4x4Perm` layouts (`SDK
  :3863-3964, :4113-4218, :4499-4606, :4757-4864`).
- `linear_combination.h`: the SDK adds a `FragmentSource`/`NumericLoading`
  overlay (see `api-mctlass-epilogue`).

Do not copy a public-repo snippet or line range into an SDK build.

## Constraints and failure modes

- Shared memory: `Stages x (A_tile + B_tile) + epilogue` must fit 64 KiB/AP on
  C500. The generic class has no size static_assert.
- `cp_async_wait<N>()` is a no-op when `MACA_CP_ASYNC_ACTIVATED == 0`; code that
  relies on it for correctness is broken. `cp_async_fence()` is also a no-op.
- Wrong arrive count or barrier placement → hang or race, not a clean error.
  Both CTA halves of S3/S4 must issue identical barrier counts.
- Assuming 16 B is always supported: with the gate off the Builtin
  specializations assert 4/8/16 B; with the gate on they assert 16 B only.
  `cp_async<Always>` asserts 4/8/16 B; only `Global`/`Builtin` PTX asserts 16 B
  when the gate is on.
- `Builtin` is not the live copy instruction when the cache op is `Global` or
  `Always`; with the gate off those are synchronous predicated copies.
- `CacheOperation::Builtin` + `Builtin` is the only pair that gets the
  `64*64 + 128*10` arrival in the primary; mixing Builtin with a non-Builtin op
  selects `__syncthreads()` at the stage boundary.
- S5/S6/S8 gate their mainloop body on `Base::kWarpGemmIterations == 2`; any
  other value compiles the body away.
- S6 mixed-element instantiations miscompute the B register shift because
  `kRegisterShiftB` uses `IteratorA::Element` (`public :4186-4189`).
- The `MacaMmaMultistage` primary `operator()` is empty, so an unmatched
  dtype/layout/shape compiles and launches but performs no mainloop. The
  per-shape bodies also ignore the template `Stages`, and the `MacaTag` computed
  only for `InstructionShape == 16x16x16` is passed as an inert
  `MacaSpecialTag_` (hardcoded false in `maca_mma_multistage.h:78-79`).
- On `__MACA_ARCH__ == 1500/1501/1600`, `BUILTIN_MMA_16X16X16_I8` and
  `BUILTIN_MMA_16X16X4_F32` expand to `0` in `maca_kernel_utils.hpp:12-23`;
  kernels relying on them compute nothing.
- Porting from a C600/xcore1500 kernel may change the copy instruction and
  swizzle; do not assume the C500 builtin list.

C550: family-inherited from C500 (same XCORE 1.0, `xcore1000` target); the copy
and barrier behavior is SDK-header-verified, not C550-measured.

## Code locators

- `/opt/maca/include/mctlass/arch/memory_sm80.h:44-45` (gate), `:129-167`
  (Always), `:168-233` (zfill Builtin), `:399-436` (Global), `:437-505`
  (Builtin), `:554-591` (zfill Global), `:633-657` (fence/wait).
- `/opt/maca/include/mctlass/gemm/threadblock/mma_multistage.h:467-468`,
  `:601-607`, `:651`, `:663-668` (primary sync); `:1132-1133, :1202, :1275,
  :1287, :1343` (S1); `:4460, :4471, :4486, :4518, ... :4766` (S6).
- `/opt/maca/include/mctlass/arch/maca_memory.h:389-397` (`maca_cp_async_wait`,
  `maca_barrier`), `:271-386` (`maca_cp_async_zfill`).
- `/opt/maca/include/mctlass/maca_kernel_utils.hpp:6-7` (`arrive_gvmcnt`,
  `arrive_bsmcnt`), `:9-25` (arch-gated MMA builtins and `cp_async_fenc`).
- `/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage.h:119-123`
  (empty primary), `:78-79` (dead tag).
- `/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage/` (20 per-shape
  bodies; `maca_mma_multistage_i8_tn_16x32x256.h:246-311` is a compact
  representative).
- Public older path:
  `https://github.com/MetaX-MACA/mcTlass/blob/3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d/include/mctlass/arch/memory_sm80.h`

## Verbatim anchor

`/opt/maca/include/mctlass/maca_kernel_utils.hpp:6-7` — the two arrival macros
(each includes a trailing semicolon):

```cpp
#define arrive_gvmcnt(count) __builtin_mxc_arrive(64 + count);
#define arrive_bsmcnt(count) __builtin_mxc_arrive(4096 + 128 * count);
```

`/opt/maca/include/mctlass/arch/memory_sm80.h:633-638` — the commit-group fence
that is empty on MACA:

```cpp
MCTLASS_DEVICE
void cp_async_fence() {
  #if MACA_CP_ASYNC_ACTIVATED
  asm volatile("cp.async.commit_group;\n" ::);
  #endif
}
```

## Evidence

- `sdk-maca-3-8-2-6` (primary: installed headers).
- `repo-mctlass-readme-mx` (public 2.20.2 difference).
- `doc-metax-c500-architecture` (64 KiB shared, latency).
- `doc-metax-kernel-optimization` (GVM/BSM buffer pressure).

## Related

`technique-async-copy-maca`, `technique-double-buffering`,
`technique-software-pipeline`, `api-mctlass-threadblock-mma`.
