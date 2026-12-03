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
related: [api-mctlass-default-gemm, api-mctlass-warp-mma, api-mctlass-multistage, technique-shared-memory-tiling, technique-double-buffering]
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
  non-zfill lower to the same builtin (see `api-mctlass-multistage`), so the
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
  in `api-mctlass-multistage`; they are not uniform (e.g.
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

`api-mctlass-warp-mma`, `api-mctlass-multistage`, `api-mctlass-default-gemm`,
`technique-shared-memory-tiling`, `technique-double-buffering`.
