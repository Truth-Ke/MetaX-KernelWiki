---
id: technique-mctlass-optimization-map
title: mcTlass optimization-to-knob map
type: technique
chips: [c500, c550, c600u]
tags: [maca, mctlass, mctlass-base, optimization-guide, template-programming, device-gemm, threadblock-mma, multistage, epilogue, layout, vectorized-loads, swizzling, shared-memory-tiling, double-buffering, software-pipeline, async-copy, epilogue-fusion, split-k, persistent-kernels, tile-scheduling, register-budgeting, occupancy-tuning, gemm]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "You are editing an mcTlass Base (mctlass-cpp) kernel instantiation, not TileLang or mcTriton"
  - "You know which tree you build against: public 2.20.2 snapshot or installed SDK 3.8.2.6"
  - "You can read the instantiated GemmKernel's Mma and Epilogue types at compile time"
related:
  - technique-vectorized-loads
  - technique-swizzling
  - technique-shared-memory-tiling
  - technique-double-buffering
  - technique-software-pipeline
  - technique-async-copy-maca
  - technique-epilogue-fusion
  - technique-split-k
  - technique-persistent-kernels
  - technique-load-balancing
  - technique-register-budgeting
  - technique-occupancy-tuning
  - api-mctlass-device-gemm
  - api-mctlass-device-gemm
  - api-mctlass-threadblock-mma
  - api-mctlass-threadblock-mma
  - api-mctlass-layout
  - api-mctlass-epilogue
  - api-mctlass-authoring-guide
  - api-mctlass-example-dense-gemm
  - lang-mctlass
sources:
  - sdk-maca-3-8-2-6
  - repo-mctlass-readme-mx
  - commit-mctlass-3d125cdd2ae2
  - doc-metax-gemm-optimization
  - doc-metax-kernel-optimization
  - doc-metax-c500-architecture
symptoms:
  - pipeline-stalls
  - shared-memory-pressure
  - low-occupancy
  - register-pressure
  - low-throughput
  - wave-tail
evidence_basis: "Every template parameter, type and call site in the tables was read in the installed SDK 3.8.2.6 headers; public 2.20.2 line numbers are given where the files differ or are byte-identical. No benchmark, compile or launch was run for this page. Performance guidance is source-reported from vendor guides and is labelled per row."
---

# mcTlass optimization-to-knob map

This page is an index for an author who must turn an optimization intent into the
exact mcTlass Base template argument or header edit. It does not re-teach the
optimizations: each section links the technique page that explains the mechanism
and `api-mctlass-*` for the full class contract. What it adds is the mapping
from intent to a compile-time knob, the file and line that consumes it, and the
failure that the knob causes when it is set wrong.

Two trees are referenced:

- `P/` = `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass` (public
  snapshot `3d125cdd`, branch 2.20.2, README 2.10);
- `S/` = `/opt/maca/include/mctlass` (installed MCTLASS 2.10.0 headers in MACA
  3.8.2.6).

`both` means the two files are byte-identical (md5), so one line number serves
both. Line numbers for `default_mma.h` differ after the SDK-only `double`
specialization; both are given.

Evidence status in every row is one of:

- **header-verified** — the parameter and its use were read in the header;
- **source-reported** — a vendor guide or consumer page makes the effect claim;
- **measured** — a benchmark exists in this wiki for that claim. This page has
  no measured rows of its own.

## Problem

mcTlass optimizations are not independent switches at one API level. A single
intent such as "widen the load" changes a device-level template argument, the
iterator access type, the shared-memory layout, the cache-operation selection,
and sometimes the barrier family. Conversely, one template argument such as
`Stages` is silently ignored by several `DefaultMma` specializations and by all
SDK per-shape `MacaMmaMultistage` bodies. An author who edits the argument
without knowing which layer consumes it gets a no-op at best and a wrong result
at worst.

## Knob layers

| Layer | Symbol | Locator | Tree | Role |
|---|---|---|---|---|
| Device | `device::Gemm` | `P/S gemm/device/gemm.h:169-232` | both | user-facing template; all knobs enter here |
| Device value trait | `DefaultGemmConfiguration` | `gemm/device/default_gemm_configuration.h:73-184` | both | default tile/stage/alignment/epilogue values |
| Kernel factory | `kernel::DefaultGemm` | `gemm/kernel/default_gemm.h:188-223` | both | picks `DefaultMma` and epilogue |
| Kernel factory (MACA) | `DefaultMacaGemm` | `S gemm/kernel/maca_default_gemm.h:54-200` | SDK | picks `DefaultMacaMma` and epilogue |
| TB factory | `DefaultMma` generic TensorOp | `P gemm/threadblock/default_mma.h:607-660` ; `S :668-721` | public/SDK | builds `MmaMultistage` with `Stages` |
| TB factory (MACA) | `DefaultMacaMma` | `S gemm/threadblock/maca_default_mma.h:122-165` | SDK | builds per-shape `MacaMmaMultistage` |
| TC core | `DefaultMmaCore` primary | `gemm/threadblock/default_mma_core.h:62-110` | both | Shape/Warp/Inst/Stages/CacheOp defaults |
| TB mainloop | `MmaMultistage` | `gemm/threadblock/mma_multistage.h:56-91` | both (primary) | stage ring, copies, barriers |
| TB base | `MmaBase` / `SharedStorage` | `gemm/threadblock/mma_base.h:90-195` | both | `kStages`, `WarpCount`, smem tile sizing |
| TB mainloop (MACA) | `MacaMmaMultistage` primary | `S gemm/threadblock/maca_mma_multistage.h:33-124` | SDK | empty primary; per-shape bodies do the work |
| Per-shape body | e.g. `MacaMmaMultistage<16,32,256,i8,TN>` | `S gemm/threadblock/maca_mma_multistage/maca_mma_multistage_i8_tn_16x32x256.h:55-131` | SDK | hardcodes stage/thread/tile constants and builtins |
| Epilogue op | `LinearCombination` | `S epilogue/thread/linear_combination.h:57-67` | SDK (public differs) | scale/bias/store functor |
| Epilogue op (scaled) | `MacaLinearCombinationScale` | `S epilogue/thread/maca_linear_combination_scale.h:26-37` | SDK | W8A8 scale/bias/azp functor |
| Epilogue TB | `DefaultEpilogueTensorOp` | `S epilogue/threadblock/default_epilogue_tensor_op.h:301-391` | SDK (public differs) | output iterator + shared staging |
| Split-K device | `GemmSplitKParallel` | `gemm/device/gemm_splitk_parallel.h:64-131` | both | parallel K partitions + reduce launch |
| Split-K kernel | `kernel::GemmSplitKParallel` | `gemm/kernel/gemm_splitk_parallel.h:50-66` | both | per-partition GEMM launch |
| Swizzle | `GemmIdentityThreadblockSwizzle<N>` | `gemm/threadblock/threadblock_swizzle.h:110-213` | both | launch tile remap |
| Async copy | `cp_async<Size,CacheOp>` | `arch/memory_sm80.h:129-499` | public/SDK differ | copy primitive selection |
| Occupancy | `maximum_active_blocks` | `gemm/device/gemm_universal_base.h:210-273` | both | occupancy query used by grouped/universal |

## Line-level map of the high-traffic symbols

| Symbol | Locator | Tree | One-sentence role |
|---|---|---|---|
| `MmaMultistage<Shape,IteratorA,SmemIteratorA,CacheOpA,IteratorB,SmemIteratorB,CacheOpB,ElementC,LayoutC,Policy,Stages,SharedMemoryClear,MacaSpecialTag,Enable>` | `mma_multistage.h:56-91` | both | 13-parameter mainloop; `Stages` is parameter 10 |
| `MmaBase::SharedStorage::ShapeA/ShapeB` | `mma_base.h:146-153` | both | `(M+padA) x (K*kStages+padA_col)` and `(K*kStages+padB_row) x (N+padB_col)` |
| `MmaBase::WarpCount` | `mma_base.h:110-112` | both | `Shape/WarpGemm` per dimension; `kK` becomes `PartitionsK` |
| `MmaBase::kWarpGemmIterations` | `mma_base.h:115-116` | both | `WarpGemm::kK / MmaShape::kK`, must be `>1` and even (`:127-132`) |
| `MmaPolicy<Operator,SmemPaddingA,SmemPaddingB,PartitionsK>` | `mma_base.h:55-75` | both | per-warp operator plus shared padding and K partitions |
| `MmaMultistage::copy_tiles_and_advance` | `mma_multistage.h:243-315` | both | per-group copy issue; `cp_async<kSrcBytesA,kCacheOpA>` at `:268-272`, B at `:305-309` |
| `MmaMultistage` prologue | `mma_multistage.h:330-410` | both | issues `kStages-1` full stages; A uses zfill at `:360`, B branches on Builtin at `:389-395` |
| `MmaMultistage` stage boundary | `mma_multistage.h:601-607` | both | Builtin+Builtin uses `arrive(64*64+128*10)+barrier`, else `__syncthreads()` |
| `MmaMultistage` ring wrap | `mma_multistage.h:618-637` | both | write index at `kStages-1`, read index wraps with `-kStages*kPartitionsK*kWarpGemmIterations` |
| `MmaMultistage` register buffers | `mma_multistage.h:472-475` | both | `WarpLoadedFragment[2]` and `WarpTransformedFragment[2]` |
| `MmaPipelined` | `mma_pipelined.h:57-92`, static_assert `:136-137` | both | fixed 2-stage mainloop |
| `MmaSingleStage` | `mma_singlestage.h:58-86` | both | fixed 1-stage mainloop |
| `MacaMmaMultistage` primary | `maca_mma_multistage.h:33-124` | SDK | `operator()` empty at `:119-123`; unmatched config is a silent no-op |
| `MacaMmaBase::kSmemSize` | `maca_mma_base.h:89-91` | SDK | base value 0; per-shape bodies override |
| `MacaMmaTensorOp::operator()` | `maca_mma_tensor_op.h:246-250` | SDK | empty body; the warp op performs no MMA |
| `MacaMma` f16 atom | `arch/maca_mma.h:127-185` | SDK | f16 always `16x16x16`; i8 `16x16x16` only for `__MACA_ARCH__==1000` (`:85-88`) |
| `cp_async` MACA gate | `arch/memory_sm80.h:44-45` | public/SDK | defines `MACA_CP_ASYNC_ACTIVATED 0` under `__MACA_ARCH__` |
| `cp_async<...,Builtin>` | `arch/memory_sm80.h:437-499` | SDK | gate-off path emits `__builtin_mxc_ldg_b{32,64,128}_bsm_predicator` |
| `cp_async<...,Global>` | `arch/memory_sm80.h:399-431` | SDK | gate-off path is a synchronous `*smem = *global` |
| `cp_async_fence/wait` | `arch/memory_sm80.h:633-657` | SDK | empty bodies when the gate is off |
| `DefaultGemmConfiguration` Sm70 TensorOp | `default_gemm_configuration.h:160-184` | both | `128x256x32`, `64x64x32`, `8x8x4`, `kStages=2`, align 128 bits |
| `DefaultGemmConfiguration` Sm75 int8 | `default_gemm_configuration.h:227-247` | both | `128x256x64`, `64x64x64`, `8x8x16`, `kStages=2` |

## Optimization map

Each subsection gives: what the knob changes in the generated kernel, the exact
site, a before/after, and the break conditions. Memory arithmetic below is
derived from `MmaBase::SharedStorage` (`mma_base.h:146-153`): one stage costs
`(ThreadblockShape::kM * kK + kK * kN) * sizeof(Element)` bytes, multiplied by
`Stages`. It is arithmetic, not a measurement.

### 1. Vectorized global and shared access

**Changes in the kernel.** The per-thread global access width (bytes), the
number of load instructions per stage, the `kAccessesPerVector` splitting of a
thread-map access, and — through the alignment test — whether the copy is
`CacheOperation::Global` or `Always`.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| `AlignmentA`, `AlignmentB` (elements) | `gemm/device/gemm.h:211-218` | both | `AccessType = Array<Element, Alignment>`; the value is `128/sizeof_bits<Element>` in the default configs (`default_gemm_configuration.h:168-169`, `:235-236`) |
| `AccessTypeA/AccessTypeB` in `DefaultMma` | `P default_mma.h:640-652`; `S :701-713` | public/SDK | feeds `PredicatedTileAccessIterator` |
| `AlignedArray<Element,AccessSize,align>` | `array.h:575` | both | physical access type and its `alignas` |
| `kAccessesPerVector` and divisibility assert | `transform/threadblock/predicated_tile_access_iterator.h:86-89` | both | `ThreadMap::kElementsPerAccess / AccessType::kElements`; fails compile if not divisible |
| `kAccessSizeInBits = 128` | `P default_mma_core_sm80.h:1280`, `:1398` | both (prefix) | thread-map access width |
| `kSrcBytesA/B` | `mma_multistage.h:142-148` | both | shared-store width per cp_async call |
| `LdgType` / `kLdgSize` in MACA bodies | `S maca_mma_multistage_i8_tn_16x32x256.h:96`, `:113` | SDK | 16 B `__NATIVE_VECTOR__(4,int32_t)` global load |

Before/after (last two template arguments of `device::Gemm`):

```cpp
// scalar
/*Stages=*/2, /*AlignmentA=*/1, /*AlignmentB=*/1
// 16 B accesses for half (8 elements) or int8 (16 elements)
/*Stages=*/2, /*AlignmentA=*/8, /*AlignmentB=*/8
```

**Helps.** Contiguous, naturally aligned last dimension; the 8/16/32-lane
coalescing rules in `technique-vectorized-loads` apply. **Breaks.**
`AlignmentA` is an element count, not bytes; it must divide the thread map's
`kElementsPerAccess` or the `static_assert` at
`predicated_tile_access_iterator.h:88-89` fires. An over-wide value also turns
the public copy into `CacheOperation::Always` because the 128-bit test fails
(`P default_mma.h:617-625`; SDK `:678-686`), which on MACA is a synchronous
copy, not a builtin. Unaligned base pointers or a row stride not divisible by
the access width either fail `can_implement` (`kernel/gemm.h:154-200`) or read
the wrong words.

**Evidence.** Knob mapping header-verified. Throughput guidance
source-reported (`technique-vectorized-loads`).

### 2. Swizzled shared-memory layouts

**Changes in the kernel.** The physical shared-memory address permutation used
by the copy destination and by the warp fragment iterator. `Congruous` is
unswizzled pitch-linear; `Crosswise` applies an XOR-style swizzle whose width is
the second template argument; the MACA `CpAsync/ConflictFree/MultipleLdg`
families use a 64-based swizzle and a compile-time `Crosswise` stride.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| `SmemLayoutA/B` (generic 16x16x8) | `default_mma_core_sm80.h:1420-1425` | both (prefix) | `MacaRowMajor/ColumnMajor...ConflictFreeCrosswise<E,Shape::kK>` |
| `SmemLayoutA/B` (16x16x32/sizeof, Builtin) | `default_mma_core_sm80.h:3403-3408` | both (prefix) | `...CpAsyncCrosswise<E,Shape::kK>` |
| `SmemLayoutA/B` (2-stage RM/RM) | `default_mma_core_sm80.h:3798-3803` | both (prefix) | `MultipleLdgCrosswise` + `Congruous4x4Perm` |
| NVIDIA-style default | `default_mma_core_sm80.h:1289-1294` | both (prefix) | `ColumnMajor/RowMajor...Congruous<sizeof_bits, 128/sizeof(Element)>` |
| Base swizzle arithmetic | `layout/tensor_op_multiplicand_sm75.h:53-120` | both | `kFactor = kTileShapeContiguous*kElementsPerAccess/kCrosswise`; `kFactor>0` assert `:92-94` |
| MACA plain base | `layout/tensor_op_multiplicand_sm75.h:1326-1441` | both | plain pitch-linear `strided*ldm+contiguous` (`:1423-1425`) |
| MACA crosswise | `layout/tensor_op_multiplicand_sm75.h:1961-2056` | both | 64-based swizzle |
| `CpAsyncCrosswise` | `layout/tensor_op_multiplicand_sm75.h:2060-2154` | both | `packed()` stores `Crosswise` as stride |
| Lane cross-offset | `mma_multistage.h:118-121`, `:192`, `:216-219` | both | XOR offset `bid ^ group_id` for a CpAsyncCrosswise A layout |
| Copy-site offset use | `mma_multistage.h:259-260`, `:352-353` | both | smem `-cross_offset_`, gmem `+cross_offset_` |
| Shared padding alternative | `MmaPolicy` `SmemPaddingA/B` | `mma_base.h:55-75` | both | padding used in `ShapeA/ShapeB` |

Before/after (A operand):

```cpp
// unswizzled
using SmemLayoutA = layout::ColumnMajorTensorOpMultiplicandCongruous<16, 64>;
// MACA swizzled; Crosswise is the K tile in elements
using SmemLayoutA = layout::MacaRowMajorTensorOpMultiplicandCpAsyncCrosswise<16, Shape::kK>;
```

**Helps.** MMA fragments reading a 64-wide K tile; transposed V tiles; removing
`BK+1` padding. **Breaks.** A transfer written through one layout and read
through another returns valid bytes at the wrong offsets, i.e. a wrong answer
with no error. `Crosswise = Shape::kK` means changing the K tile changes the
swizzle and the physical stage pitch; the `packed()` helpers ignore the logical
extent. The `MmaMultistage` `cross_offset_` is only non-zero for the exact
`MacaRowMajorTensorOpMultiplicandCpAsyncCrosswise<sizeof_bits<ElementA>,
Shape::kK>` type, so a same-family type alias with different spelling silently
loses the compensation. See `technique-swizzling`.

**Evidence.** Header-verified mapping; bank-conflict benefit source-reported.

### 3. Threadblock, warp and instruction tile shape

**Changes in the kernel.** Warp count (`Shape/WarpShape`), threads per block
(`64 * WarpCount`), K partitions per CTA (`WarpCount::kK`), the shared tile
dimensions, the number of MMA atoms, and which `arch::Mma`/`MacaMma`
specialization is selected.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| `ThreadblockShape_`, `WarpShape_`, `InstructionShape_` | `gemm/device/gemm.h:188-199` | both | three `GemmShape`s |
| defaults | `default_gemm_configuration.h:168-174` (Sm70), `:235-241` (Sm75 int8) | both | tile/warp/inst/stages/alignment |
| `WarpCount` | `mma_base.h:110-112` | both | `M/N/K` warp grid |
| `kWarpGemmIterations` | `mma_base.h:115-116`; asserts `:127-132` | both | must be `>1` and even |
| `PartitionsK = WarpCount::kK` | `S maca_default_mma_core.h:165`; `P default_mma_core_sm80.h:1332-1333` | SDK/public | `MmaPolicy` K partitions |
| MACA core shape propagation | `S maca_default_mma.h:142-164` | SDK | `DefaultMacaMmaCore<ThreadblockShape,WarpShape,InstructionShape,...>` |
| MACA per-shape match | `S maca_mma_multistage_i8_tn_16x32x256.h:66-72` | SDK | `enable_if` requires exact `(M,N,K)`, A RowMajor, B ColumnMajor, int8 |
| MACA body constants | same file `:106-111` | SDK | `kTileM/N/K` from `Shape`, `kStages=2`, `kThreadNum=256`, `kWaveSize=64` |
| Instruction atom | `arch/maca_mma.h:65`, `:133`, `:163` | SDK | i8 `16x16x16`; f16 `16x16x16` |
| `MacaTag` | `S maca_default_mma.h:136-139` | SDK | true only for `InstructionShape==16x16x16` |

Before/after:

```cpp
// 128x128 tile, 4x2 warps, 16x16x16 atom, 2 stages
GemmShape<128,128,32>, GemmShape<64,64,32>, GemmShape<16,16,16>
// 128x128 tile with a 64-deep K stage: 64 KiB of operands for 2 stages (half)
GemmShape<128,128,64>, GemmShape<64,64,64>, GemmShape<16,16,16>
```

**Helps.** Larger `kK` amortizes the stage barrier; more warps increase
latency hiding until registers or shared memory bind. **Breaks.**
`WarpShape::kK == InstructionShape::kK` makes `kWarpGemmIterations == 1` and
trips the static assert. `Shape::kM % WarpShape::kM` divisibility is asserted
in the core (`default_mma_core_sm80.h:1387-1389` and analogues). On the SDK
MACA path the per-shape body matches only the exact tile/dtype/layout tuple;
anything else falls to the empty primary (`maca_mma_multistage.h:119-123`), so
a plausible-looking new tile compiles and computes nothing. Per-shape bodies
ignore `WarpShape_` and `Policy_` for their inner loop.

**Evidence.** Header-verified; performance guidance source-reported.

### 4. Stage count and double buffering

**Changes in the kernel.** Number of shared-memory stage buffers, prologue
depth, mainloop drain length, ring-buffer wrap, and the number of stage
barriers. It also selects the mainloop class in the public factory.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| `Stages` | `gemm/device/gemm.h:207-210` | both | default from `DefaultGemmConfiguration::kStages` |
| generic TensorOp any-Stages factory | `P default_mma.h:607-660`; `S :668-721` | public/SDK | passes `Stages` into `MmaMultistage` (`:655-659` / `:716-720`) |
| 2-stage-only factories | `P default_mma.h:212-242`, `:324-359`, `:386-421`, `:761-796` | public | hardcode 2 and select `MmaPipelined` or 2-stage multistage |
| `kStages` member | `mma_base.h:119` | both | sizes `SharedStorage` |
| stage storage | `mma_base.h:146-153` | both | `K*kStages` in both operand shapes |
| prologue / drain | `mma_multistage.h:334-335`, `:517` | both | `kStages-1` prologue, loop to `-(kStages-1)` |
| ring wrap | `mma_multistage.h:618-637` | both | stage index wrap |
| `MmaPipelined` | `mma_pipelined.h:92`, `:136-137` | both | fixed 2 stages, static_assert |
| `MmaSingleStage` | `mma_singlestage.h:82` | both | fixed 1 stage |
| MACA per-shape stages | `S maca_mma_multistage_i8_tn_16x32x256.h:109` (`kStages=2`) | SDK | ignores the template `Stages` |
| MACA TT four-buffer body | `S maca_mma_multistage_i8_tt_32x64x128.h:111` (`kStage=4`) | SDK | hardcodes 4 |
| smem/epilogue union | `kernel/gemm.h:140-142` | both | total is `max(main_loop, epilogue)`, not the sum |

Before/after:

```cpp
GemmShape<128,128,32>, GemmShape<64,64,32>, GemmShape<16,16,16>,
Epilogue, Swizzle, /*Stages=*/2, /*AlignmentA=*/8, /*AlignmentB=*/8
// -> 4 stages: (128*32 + 32*128) * 2 B * 4 = 65536 B of operands
/*Stages=*/4
```

**Helps.** K deep enough to reach steady state; 2-4 stages are the usual
range. **Breaks.** At 64 KiB/AP, the 4-stage `128x128x32` half case above
consumes the whole shared budget before the epilogue; `128x128x64` at 4 stages
is 128 KiB and cannot launch. The generic `MmaMultistage` has no size
static_assert, so the failure is a launch/driver error, not a compile error.
`device::Gemm` with `Stages==2` and an ordinary TensorOp configuration selects
`MmaPipelined`, not the multistage ring (the 2-stage specialization is more
specialized than the any-Stages one); changing `2 -> 3` therefore changes the
mainloop class, not just the buffer count. On MACA per-shape bodies the
template `Stages` is dead: the body's own `kStages` wins, and a mismatch with
`MmaBase`'s `kStages` only changes type-level storage assumptions.

**Evidence.** Storage formula and selection header-verified; stage-count
benefit source-reported (`technique-double-buffering`).

### 5. Software pipeline and prefetch order

**Changes in the kernel.** Where copies are issued relative to the MMA, whether
the warp fragments are double-buffered, and where the wait/barrier sits.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| warp fragment double buffer | `mma_multistage.h:472-475` | both | two loaded and two transformed fragments |
| load-ahead | `mma_multistage.h:530-543` | both | loads group `k+1`, transforms group `k` |
| MMA issue | `mma_multistage.h:545-571` | both | `warp_mma` on the transformed pair |
| copy issue split | `mma_multistage.h:574-592` | both | `kAccessesPerGroupA/B` per `warp_mma_k`, last group at `+2` |
| stage barrier | `mma_multistage.h:601-607` | both | Builtin pair uses arrive+barrier; otherwise `__syncthreads()` |
| per-iteration arrival | `mma_multistage.h:646-651` | both | `arrive(64)` after the final transform |
| `SharedMemoryClear` | `mma_multistage.h:86`, `:267-273`, `:360`, `:389-395` | both | `kNone` vs `kZfill` chooses `cp_async` vs `cp_async_zfill` |
| `SharedMemoryClearOption` values | `S gemm/gemm.h:417-420` | SDK | `kNone`, `kZfill`, `kClearLastStage` |
| fence/wait | `arch/memory_sm80.h:633-657` | SDK | empty when `MACA_CP_ASYNC_ACTIVATED==0` |

Before/after:

```cpp
// predicate-only copy; out-of-range smem is undefined
SharedMemoryClearOption::kNone
// zero-fill out-of-range stage bytes (software-zero on the Global path)
SharedMemoryClearOption::kZfill
```

**Helps.** A pipeline with at least one stage of lookahead and the wait placed
immediately before the first read. **Breaks.** On the public path with
`CacheOperation::Global/Always`, the stage boundary is a plain
`__syncthreads()` and the copies are synchronous, so increasing stages adds
memory and barriers but no overlap. `cp_async_fence`/`cp_async_wait` do
nothing. `kZfill` on the `Builtin` path has no extra effect because the builtin
receives the predicate (see `api-mctlass-threadblock-mma`). S5/S6/S8 bodies gate the
mainloop on `kWarpGemmIterations == 2`; other values compile the body away.
See `technique-software-pipeline`.

**Evidence.** Order and barrier sites header-verified; overlap not measured.

### 6. MACA asynchronous copy

**Changes in the kernel.** The actual copy instruction: synchronous
load/store, `__builtin_mxc_ldg_b*_bsm_predicator`, or — only in the public tree
— `_vmov_cp_async`. It also decides whether the Builtin stage-barrier branch is
taken.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| `CacheOpA`, `CacheOpB` | `mma_multistage.h:66-67`, `:75-76`; static `:112-113` | both | copy primitive per operand |
| copy call | `mma_multistage.h:268-272`, `:305-309` | both | `cp_async<kSrcBytesX,kCacheOpX>` |
| gate | `arch/memory_sm80.h:44-45` | public/SDK | `MACA_CP_ASYNC_ACTIVATED 0` |
| `Builtin` lowering | `arch/memory_sm80.h:437-499` | SDK | `ldg_b32/64/128_bsm_predicator`, 4/8/16 B |
| `Global`/`Always` gate-off | `arch/memory_sm80.h:399-431`, `:129-162` | SDK | synchronous predicated copy |
| public builtin | `P arch/memory_sm80.h:52`, calls `:445`, `:463` | public | `_vmov_cp_async` (absent from SDK) |
| MACA helper wait/barrier | `S arch/maca_memory.h:388-397` | SDK | `arrive(64+N)` and `barrier_inst` |
| arrival macros | `S maca_kernel_utils.hpp:6-7` | SDK | `arrive_gvmcnt(count) = arrive(64+count)`; `arrive_bsmcnt = arrive(4096+128*count)` |
| `MacaDefaultMma` cache-op | `S maca_default_mma.h:132-134` | SDK | hardcodes `Global` and never forwards it to the body |
| `MacaMmaMultistage` signature | `S maca_mma_multistage.h:33-61` | SDK | has no cache-op parameter; per-shape body calls builtins directly |
| per-shape builtin | `S maca_mma_multistage_i8_tn_16x32x256.h:19-27` (`LDG_A/B`), `:169`, `:188` | SDK | 128-bit `ldg_b128_bsm_predicator` in the live path |

Before/after:

```cpp
// public generic path: synchronous on MACA, stage barrier is __syncthreads
MmaMultistage<..., arch::CacheOperation::Global, ..., arch::CacheOperation::Global, ...>
// builtin path: requires the matching CpAsyncCrosswise layouts and 4/8/16 B copies
MmaMultistage<..., arch::CacheOperation::Builtin, ..., arch::CacheOperation::Builtin, ...>
```

**Helps.** When the copy is genuinely asynchronous and the destination layout is
the matching swizzle; `Builtin+Builtin` also selects the
`arrive(64*64+128*10)+barrier` stage boundary. **Breaks.** `Global` and
`Always` are not asynchronous on MACA, so a "multistage async" kernel built
from them is a barrier-per-stage synchronous loop. `Builtin` asserts 4/8/16 B
(gate off) and matches nothing else. A mismatched arrive count or barrier
placement hangs or races; the literals are specialization-specific, and the
SDK's per-shape counts are per-kernel, not uniform. On the SDK
`MacaDefaultGemm` path the template cache-op is a dead knob: the per-shape body
issues its own builtins. See `technique-async-copy-maca`.

**Evidence.** Gate and lowering header-verified; overlap and speedups
source-reported.

### 7. Epilogue fusion and scaling

**Changes in the kernel.** The per-fragment post-MMA arithmetic, the output
dtype conversion, the epilogue shared staging, and the store width (`Count`
elements per operation). It can eliminate a separate bias/scale/activation
kernel and the intermediate global tensor.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| `EpilogueOutputOp_` | `gemm/device/gemm.h:200-203` | both | functor type |
| default functor | `default_gemm_configuration.h:176-181` (float/half), `:243-244` (int8 clamp) | both | `LinearCombination` / `LinearCombinationClamp` |
| `LinearCombination<ElementOutput,Count,Acc,Compute,Scale,Round>` | `S epilogue/thread/linear_combination.h:57-67` | SDK (public differs) | `Count` at `:74`; `Scale` is the 5th parameter |
| source decision | same file `:167-175` | SDK | `NoBetaScaling` always needs C; `OnlyAlphaScaling`/`Nothing` never do |
| serial split-K beta | same file `:179-183` | SDK | `set_k_partition` forces `beta=1` |
| `MacaLinearCombinationScale<Acc,Count,Compute,Bias,FuseScale,NormalScale,Round>` | `S epilogue/thread/maca_linear_combination_scale.h:26-37` | SDK | `Params` at `:67-72`; decimal `FuseScale` decode at `:44-57` |
| `ScaleType::Kind` / `ScaleBiasKind` | `S epilogue/thread/scale_type.h:49-52`, `:63-86` | SDK | `ScaleAvBv=11`, `...Bias=111`, `...BiasAzp=1111`, `...PerTorken=2111` |
| production selector | `S frontend_op/epilogue_output_op_config.h:7-27` | SDK | `LinearCombinationScaleConfig<...,Count=4,FuseScale,...>` |
| mctlassEx enum | `S mctlassEx.h:100-123`; descriptor `:150`, `:160` | SDK | `MCTLASS_EX_EPILOGUE_TYPE_*`, `MCTLASS_EX_DESC_SPLIT_K` |
| epilogue factory | `S maca_default_gemm.h:181-196` | SDK | `DefaultEpilogueTensorOp<ThreadblockShape,Mma::Operator,kPartitionsK,EpilogueOutputOp,EpilogueOutputOp::kCount,...>` |
| Maca epilogue factory | `S default_epilogue_tensor_op.h:397-488` | SDK (public lacks it) | `DefaultMacaEpilogueTensorOp`; padding `:469` |
| epilogue/stage budget | `kernel/gemm.h:140-142` | both | union with the mainloop storage |

Before/after:

```cpp
using Epilogue = mctlass::epilogue::thread::LinearCombination<float, 4, float, float>;
// W8A8 path: per-channel B scale, bias, int32 accumulation, bf16 output
using Epilogue = mctlass::epilogue::thread::MacaLinearCombinationScale<
    int32_t, 4, float, maca_bfloat16, mctlass::epilogue::thread::ScaleType::ScaleAvBvBias>;
```

**Helps.** Same-shape bias/scale/activation on the GEMM output; decode shapes
where the output write dominates. **Breaks.** The fifth template parameter is
`Scale`; passing `Round` in that position fails to compile. `Count` must match
the store width and pointer alignment, and a larger `Count` raises epilogue
registers. `MacaLinearCombinationScale`'s `ElementOutput` alias is marked
`// TODO` and equals the accumulator type (`:39`), while the real store type is
the fourth parameter (`ElementBias`, `FragmentOutput` at `:59`); do not size a
buffer from the alias. The scale enum is decimal-coded, so an arbitrary integer
silently selects the wrong combination. A cross-tile reduction cannot live in
the per-thread op; use split-K. See `technique-epilogue-fusion` and
`api-mctlass-epilogue`.

**Evidence.** Types and decode header-verified; fusion speedups source-reported
(C600-U and mcoplib cases don't transfer to C500).

### 8. Split-K

**Disambiguation.** `Policy::kPartitionsK` (`mma_base.h:62-74`, fed by
`WarpCount::kK`) partitions K *inside* one CTA across warps. `split_k_slices`
partitions K *across CTAs* and needs a workspace and a reduction. They are not
the same knob.

**Changes in the kernel.** Grid K dimension, per-block K range, either a
semaphore serial reduction in D or a parallel workspace plus a second reduction
kernel.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| `SplitKSerial` | `gemm/device/gemm.h:219-220`; kernel flag `kernel/gemm.h:65` | both | enables serial split-K semaphore path |
| rejection | `gemm/device/gemm.h:360-364` | both | `!SplitKSerial && split_k_slices>1` -> `kErrorInvalidProblem` |
| workspace | `gemm/device/gemm.h:382-400` | both | `sizeof(int)*tiled_m*tiled_n` for serial split-K |
| semaphore | `kernel/gemm.h:303-312`, `:342-354` | both | per-tile lock, `set_k_partition` |
| universal mode | `S gemm/gemm.h:404-412` | SDK | `kGemm`, `kGemmSplitKParallel`, `kGroupedContiguous`, `kGemmQuantB` |
| universal split arithmetic | `gemm/device/gemm_universal_base.h:103-125` | both | `batch_count` is the slice count; `kAlignK` rounding at `:115-123` |
| parallel device | `gemm/device/gemm_splitk_parallel.h:64-131` | both | default swizzle `GemmSplitKHorizontalThreadblockSwizzle` `:113-114` |
| parallel workspace | same `:260-271`, `:293-303` | both | `sizeof(Acc)*M*N*grid.k()`; `partition_stride=M*N` |
| parallel launches | same `:363`, `:375-378` | both | GEMM then `ReduceSplitK` |
| MACA split-K threadblock | `S gemm/threadblock/maca_mma_splitk_parallel/maca_mma_splitk_parallel_f16_tn_128x128x64.h:65-73` | SDK | `128x128x64`, `kStages=2`, 256 threads |
| MACA split-K heuristic | `S frontend_op/mctlass_splitk_parallel_gemm.h:363-399` | SDK | `kC500ApNum=104`, `kMinSplitSize=tile_k*stages*2`, picks 1/2/3 splits by AP utilization |
| MACA launch | same `:470-525` | SDK | grid z = `split_k_slices`; a 64-thread direct reduce or a 256-thread elementwise reduce |

Before/after:

```cpp
// no split-K
device::Gemm<... /*SplitKSerial=*/false>; args.split_k_slices = 1;
// serial split-K, one output tile at a time
device::Gemm<... /*SplitKSerial=*/true>;  args.split_k_slices = 4;
// deterministic parallel split-K
device::GemmSplitKParallel<...>;          args.split_k_slices = 4;
```

**Helps.** Decode/deep-K/narrow-N where the MxN tile count cannot fill 104 APs.
**Breaks.** When MxN already fills the APs, split-K adds workspace traffic and
a combine. Serial split-K's semaphore path is disabled in the MACA
`kernel::GemmUniversal` specialization (`kernel/gemm_universal.h:1284-1368`),
so serial split-K through that specialization is unsynchronized; use the
parallel form or the serial form through `device::Gemm`/`kernel::Gemm`.
`args.batch_count == 0` divides by zero in `get_grid_shape_`
(`gemm_universal_base.h:119`). A K tail not rounded to `kAlignK` reads out of
bounds. See `technique-split-k`.

**Evidence.** Contract and dispatch header-verified; split-count gains
source-reported.

### 9. Persistent and stream-K scheduling

**mcTlass has no stream-K.** Searches for `streamk`, `stream_k` and `streamk`
across both trees return no symbol; the technique tag `stream-k` exists in the
vocabulary but no mcTlass implementation does. The only persistent scheduler in
mcTlass is the grouped-GEMM problem-visitor loop.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| persistent grouped loop | `kernel/gemm_grouped.h:349-350`, `:477` | both | `while (problem_visitor.next_tile())` and `advance(gridDim.x)` |
| grid = threadblock count | `device/base_grouped.h:206-209` | both | `dim3(args.threadblock_count,1,1)` |
| occupancy bound | `device/base_grouped.h:212-253`, `:318-345` | both | `available_sm_count * max_active_blocks`, capped by tile count |
| expert ordering | `device/base_grouped.h:258-285` | both | stable sort by descending K |
| MACA AP chunking | `S device/maca_gemm_universal_base.h:328-377` | SDK | `kApNum=104`, 10 M-tiles per chunk for 128x128 i8 TN |
| MACA 128x128 block remap | `S kernel/maca_gemm_universal.h:450-455` | SDK | splits `grid.z` into M chunks |
| TileOPs/FlashMLA persistent kernels | external | n/a | not mcTlass knobs; see `technique-persistent-kernels` |

Before/after:

```cpp
// one block per tile, hardware scheduler decides
grid = dim3(tiled_m, tiled_n, batch);
// persistent grouped: fixed resident grid, tiles claimed in the kernel
args.threadblock_count = min(total_tiles, sm_count * max_active_blocks);
```

**Helps.** Grouped GEMM/MoE with variable expert M and ragged decode. **Breaks.**
The persistent loop must not exceed resident capacity and must not depend on a
non-resident CTA. `MacaGemmUniversalBase::run` builds its own grid
(`:324-327`) and ignores the swizzle grid returned by `get_grid_shape`, so a
host pre-flight is not sizing the launched grid. Stream-K would additionally
need a cross-CTA K reduction; no such path exists here. See
`technique-persistent-kernels` and `technique-load-balancing`.

**Evidence.** Loop and grid code header-verified; persistent gains
source-reported.

### 10. Register and occupancy budgeting

**Changes in the kernel.** Threads per block, per-thread accumulator and
fragment footprint, epilogue fragment width, and therefore the number of
resident waves. mcTlass does not emit `__launch_bounds__`: a search across the
installed header set finds none, so the levers are structural.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| threads per block | `kernel/gemm.h:70`, `kernel/gemm_universal.h:98`, `kernel/maca_gemm.h:38` | both/SDK | `64 * WarpCount::kCount` |
| warp shape / count | `mma_base.h:110-116` | both | more warps per CTA, fewer registers each |
| register buffers | `mma_multistage.h:472-475` | both | two loaded + two transformed fragments |
| warp partitions | `S maca_mma_tensor_op.h:190-207`; `P mma_tensor_op.h:223-244` | SDK/public | `kThreadCount=32`; `PartitionsK/M/N` |
| epilogue Count | `S linear_combination.h:74`; `S default_epilogue_tensor_op.h:316`, `:326-332` | SDK | fragment size and store width |
| epilogue padding | `S default_epilogue_tensor_op.h:469` | SDK | `MatrixShape<0, 64/sizeof_bits<Acc>*4>` |
| occupancy query | `gemm/device/gemm_universal_base.h:210-273` | both | `mcOccupancyMaxActiveBlocksPerMultiprocessor` + smem cap |
| MACA occupancy stub | `S maca_gemm_universal_base.h:161-167`, `:277` | SDK | `smem_size = 8` instead of the real static smem |
| per-shape static smem | `S maca_mma_multistage_i8_tn_16x32x256.h:129-131`; `S kernel/maca_gemm_universal.h:464` | SDK | `max((A+B)*stages, C*waveNum)` bytes as `__shared__` |

Before/after:

```cpp
// 8 warps/CTA, 512 threads, large per-thread accumulator
GemmShape<128,128,32>, GemmShape<64,64,32>
// 4 warps/CTA, 256 threads, smaller accumulator per thread
GemmShape<128,128,32>, GemmShape<64,128,32>
```

**Helps.** Reducing warps per CTA or epilogue `Count` when the resource report
shows spill or low waves/AP. **Breaks.** The MACA per-shape bodies fix
`kThreadNum=256` and `kStages=2`, so tile shape is the only occupancy lever
there. `MacaGemmUniversalBase::maximum_active_blocks` uses `smem_size=8`, not
`sizeof(SharedStorage)` (which is empty anyway) and not the per-shape
`kSmemSize`; its occupancy number is not the real footprint. The per-shape
`__shared__` array is static, so an over-budget `kSmemSize` fails at
compile/launch and cannot be fixed with a dynamic-smem attribute. See
`technique-register-budgeting` and `technique-occupancy-tuning`.

**Evidence.** Structure header-verified; register/occupancy effects
source-reported.

### 11. Launch swizzle

**Changes in the kernel.** Which output tile a block computes, the grid shape,
and L2 locality. It does not change arithmetic.

**Knobs and sites.**

| Knob | Locator | Tree | Effect |
|---|---|---|---|
| `ThreadblockSwizzle_` | `gemm/device/gemm.h:204-206` | both | default `GemmIdentityThreadblockSwizzle<>` (N=1) |
| `GemmIdentityThreadblockSwizzle<N>` | `threadblock_swizzle.h:110-213` | both | `get_tiled_shape` `:119-128`; `get_grid_shape` `:164-167`; `get_log_tile` `:169-182`; offset `:184-194` |
| kernel call site | `kernel/gemm.h:116`, `:209-214`, `:291-300` | both | `swizzle_log_tile` in `Params`, `get_tile_offset`, OOB guard |
| horizontal swizzle | `threadblock_swizzle.h:218-257` | both | grid `(n,m,k)` |
| batched identity | `threadblock_swizzle.h:262-290` | both | grid `(m,n,batch%65536)` |
| split-K horizontal | `threadblock_swizzle.h:395-430` | both | grid `(n,m,partitions)` |
| MACA AP chunking | `S maca_gemm_universal_base.h:328-377` | SDK | host-side M chunking to roughly 10 tiles per 104 APs |

Before/after:

```cpp
typename ThreadblockSwizzle_ = mctlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>
// 8-tile column grouping when the N tile count allows it
typename ThreadblockSwizzle_ = mctlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>
```

**Helps.** N tile counts large enough for the `get_log_tile` thresholds
(`N>=8 && n>=6` -> 3, etc.); row/column-major cache locality. **Breaks.**
`get_grid_shape` and `get_tile_offset` are a pair: a custom swizzle must
implement both consistently or blocks skip or overlap tiles. The default N=1
always returns log-tile 0, so setting `N` without enough N tiles does nothing.
`GemmUniversalBase::get_workspace_size` and the kernel both derive from the
swizzled grid, so a mismatched swizzle changes workspace size as well as launch
geometry. See `technique-persistent-kernels` for tile scheduling beyond the
launch swizzle.

**Evidence.** Mapping header-verified; L2 effect source-reported.

## Ordering for an author

1. Pick the wrapper: `device::Gemm` (compile-time, public-shaped) or the SDK
   `MacaGemmUniversal*` / frontend path. They do not share a mainloop.
2. Fix the tile tuple (`ThreadblockShape`, `WarpShape`, `InstructionShape`);
   check `kWarpGemmIterations` even and `>1`, and that the SDK per-shape body
   exists for that exact tuple.
3. Compute the stage budget from `mma_base.h:146-153`; choose `Stages` that
   fits 64 KiB/AP including the epilogue union.
4. Set `AlignmentA/B` to the natural 128-bit width for the dtype and confirm
   the row stride is a multiple.
5. Choose the shared layout family and make the copy and the warp iterator use
   the same type.
6. Choose the copy op: `Builtin` only with the matching layout; `Global` is
   synchronous on MACA.
7. Choose the epilogue functor and `Count`.
8. Only then consider split-K or persistent scheduling, which change the grid
   contract and need a workspace.

## Invariants

- Element/layout/tile/stage/epilogue choices are compile-time; no runtime
  dtype dispatch exists at this layer.
- `PartitionsK` (inside a CTA) and `split_k_slices` (across CTAs) are distinct.
- `AlignmentA/B` are element counts; the byte width is
  `Alignment * sizeof(Element)`.
- The kernel-level epilogue requires `LayoutC` RowMajor or `AffineRankN<2>`
  (`maca_default_gemm.h:170-172`; `kernel/default_gemm.h:194-196`).
- On MACA, `MACA_CP_ASYNC_ACTIVATED` is 0, so PTX fence/wait are empty and
  `Global`/`Always` copies are synchronous.
- The SDK MACA mainloop is per-shape; only the exact tuple has a real body.

## Failure modes

- **Silent no-op.** `MacaMmaMultistage` primary `operator()` is empty
  (`maca_mma_multistage.h:119-123`); `MacaMmaTensorOp::operator()` is empty
  (`maca_mma_tensor_op.h:246-250`). An unmatched or generic MACA configuration
  compiles and computes nothing.
- **Silent stage ignore.** Per-shape bodies hardcode `kStages`/`kStage`
  (`...16x32x256.h:109`; `...tt_32x64x128.h:111`); the template `Stages` is
  dead.
- **Dead cache-op.** `MacaDefaultMma` hardcodes `Global` (`maca_default_mma.h:132-134`)
  and `MacaMmaMultistage` has no cache-op parameter; the body's builtin wins.
- **Wrong swizzle.** A layout mismatch returns valid bytes at wrong offsets; no
  error.
- **Alignment compile break.** `predicated_tile_access_iterator.h:88-89`.
- **Stage over-budget.** No static_assert in `MmaMultistage`; launch fails or
  the static `__shared__` in the MACA body exceeds the AP budget.
- **Barrier mismatch.** Arrive/barrier literals are specialization-specific;
  a wrong count hangs or races.
- **Semaphore-free serial split-K.** The MACA `kernel::GemmUniversal`
  specialization comments out fetch/wait/release
  (`kernel/gemm_universal.h:1284`, `:1291`, `:1341`, `:1354-1368`).
- **Occupancy misreport.** `MacaGemmUniversalBase` uses `smem_size=8`
  (`maca_gemm_universal_base.h:167`, `:277`), not the real per-shape static
  smem.

## MACA vs public/CUTLASS boundary

- Byte-identical and safe to cite once: `mma_base.h`, `gemm/device/gemm.h`,
  `default_gemm_configuration.h`, `default_gemm.h`, `threadblock_swizzle.h`,
  `gemm_splitk_parallel.h`, `kernel/gemm.h`, the predicated iterators,
  `array.h`, and `layout/tensor_op_multiplicand_sm75.h`.
- Different: `mma_multistage.h` (SDK 6157 vs public 6121 lines; seven S6
  `arrive(64+3)` -> `arrive(64)`), `default_mma.h` (SDK inserts a `double`
  specialization at `:386-446`; public lines after 385 are SDK -61),
  `default_mma_core_sm80.h` (identical through `:3846`, SDK appends fp64
  cores), `linear_combination.h` (SDK adds a `FragmentSource` overlay),
  `default_epilogue_tensor_op.h` (SDK adds
  `DefaultMacaEpilogueTensorOp` at `:397-488`), `scale_type.h` (SDK adds enum
  values), `gemm/gemm.h` (SDK adds `kGroupedContiguous`/`kGemmQuantB`).
- SDK-only: `maca_default_gemm.h`, `maca_default_mma.h`,
  `maca_default_mma_core.h`, `maca_mma_multistage.h` and its `maca_mma_multistage/`
  bodies, `maca_mma_base.h`, `maca_mma_tensor_op.h`, `maca_memory.h`,
  `maca_kernel_utils.hpp`, the `maca_*` device bases and the `frontend_op/`
  selectors.
- Public-only: `_vmov_cp_async` in `arch/memory_sm80.h:52` and its calls.

## Evidence locators

- `/opt/maca/include/mctlass/gemm/device/gemm.h:169-232`, `:204-220`,
  `:358-400`.
- `/opt/maca/include/mctlass/gemm/threadblock/mma_multistage.h:56-91`,
  `:142-148`, `:243-315`, `:330-410`, `:472-475`, `:601-607`, `:618-637`.
- `/opt/maca/include/mctlass/gemm/threadblock/mma_base.h:55-75`,
  `:110-132`, `:146-153`.
- `/opt/maca/include/mctlass/gemm/threadblock/maca_default_mma.h:122-165`;
  `maca_default_mma_core.h:102-166`; `maca_mma_base.h:89-136`;
  `maca_mma_multistage.h:33-124`;
  `maca_mma_multistage/maca_mma_multistage_i8_tn_16x32x256.h:55-131`.
- `/opt/maca/include/mctlass/gemm/threadblock/default_mma.h:668-721` (SDK) and
  `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/gemm/threadblock/default_mma.h:607-660`
  (public); `default_mma_core_sm80.h:1420-1425`, `:3345-3408`,
  `:3798-3803`.
- `/opt/maca/include/mctlass/layout/tensor_op_multiplicand_sm75.h:53-120`,
  `:1326-1441`, `:1961-2056`, `:2060-2154`.
- `/opt/maca/include/mctlass/arch/memory_sm80.h:44-45`, `:129-162`,
  `:399-431`, `:437-499`, `:633-657`; `arch/maca_memory.h:388-397`;
  `maca_kernel_utils.hpp:6-7`.
- `/opt/maca/include/mctlass/epilogue/thread/linear_combination.h:57-67`,
  `:74`, `:167-183`;
  `epilogue/thread/maca_linear_combination_scale.h:26-72`, `:145-151`;
  `epilogue/thread/scale_type.h:49-86`;
  `epilogue/threadblock/default_epilogue_tensor_op.h:301-391`, `:397-488`;
  `frontend_op/epilogue_output_op_config.h:7-27`.
- `/opt/maca/include/mctlass/gemm/device/gemm_splitk_parallel.h:64-131`,
  `:260-303`, `:363-378`; `gemm/kernel/gemm_splitk_parallel.h:50-66`;
  `frontend_op/mctlass_splitk_parallel_gemm.h:363-399`, `:470-525`.
- `/opt/maca/include/mctlass/gemm/device/base_grouped.h:206-345`;
  `gemm/kernel/gemm_grouped.h:349-350`, `:477`;
  `gemm/device/maca_gemm_universal_base.h:161-167`, `:310-402`;
  `gemm/kernel/maca_gemm_universal.h:439-464`.
- `/opt/maca/include/mctlass/gemm/device/gemm_universal_base.h:103-125`,
  `:210-273`.

## Verbatim anchor

`/opt/maca/include/mctlass/gemm/threadblock/mma_base.h:146-153` — the stage
multiplier that every stage-count decision must be computed from:

```cpp
    using ShapeA = MatrixShape<Shape::kM + Policy::SmemPaddingA::kRow,
                               Shape::kK * kStages +
                                   Policy::SmemPaddingA::kColumn>;
    using ShapeB =
        MatrixShape<Shape::kK * kStages + Policy::SmemPaddingB::kRow,
                    Shape::kN + Policy::SmemPaddingB::kColumn>;
```

`/opt/maca/include/mctlass/gemm/threadblock/mma_multistage.h:601-607` — the
stage-boundary branch that decides between the MACA builtin barrier and
`__syncthreads`:

```cpp
          if (mctlass::arch::CacheOperation::Builtin == kCacheOpA &&
              mctlass::arch::CacheOperation::Builtin == kCacheOpB) {
            __builtin_mxc_arrive(64*64 + 128 *10);
            __builtin_mxc_barrier();
          } else {
            if constexpr (!MacaSpecialTag) __syncthreads();
          }
```

## Related

Technique pages: `technique-vectorized-loads`, `technique-swizzling`,
`technique-shared-memory-tiling`, `technique-double-buffering`,
`technique-software-pipeline`, `technique-async-copy-maca`,
`technique-epilogue-fusion`, `technique-split-k`,
`technique-persistent-kernels`, `technique-load-balancing`,
`technique-register-budgeting`, `technique-occupancy-tuning`.

API pages: `api-mctlass-device-gemm` (wrapper lifecycle, split-K status
values), `api-mctlass-device-gemm` (factory selection),
`api-mctlass-threadblock-mma` (specialization census),
`api-mctlass-threadblock-mma` (copy/barrier census), `api-mctlass-layout` (21 Maca
layouts), `api-mctlass-epilogue` (functor contract). The companion pages are
`api-mctlass-authoring-guide` (what to instantiate and how to build it) and
`api-mctlass-example-dense-gemm` (the compile-verified C500 FP16/BF16 example).

C550 is family-inherited from C500 (same XCORE 1.0 target); every locator on
this page is header-verified on the local C500 SDK, not C550-measured.
