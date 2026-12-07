---
id: api-mctlass-warp-mma
title: mcTlass warp MMA
type: api
api_kind: base-template
api_name: mctlass::gemm::warp::MmaTensorOp
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; other SDK versions unverified"
chips: [c500, c550]
dtypes: [fp16, bf16, int8, fp8]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, warp-mma, tensorop-layout, template-programming, api-contract]
confidence: verified
evidence_basis: "Installed SDK 3.8.2.6 and public 2.20.2 warp-MMA/tile-iterator headers read line by line; vendored sections read at FlashMLA csrc/mctlass @ b246af19, flashattn csrc/mctlass @ 8f27984 and McFlashInfer 3rdparty/mcTlass @ 4d23f89, with include/reachability search. No standalone warp-MMA run was performed."
reproducibility: snippet
constraints:
  - "Shape_ is the warp tile; Policy_ describes lane mapping and owns the arch::Mma operator."
  - "PartitionsK/M/N split the warp tile across the CTA; they must divide the tile shapes."
  - "AccumulatorsInRowMajor is for interleaved output layouts; it is not a free performance switch."
  - "Template logical warp size is not necessarily the hardware wave size; C500 hardware wave is 64 threads."
  - "Two Maca routes exist. The SDK's MacaDefaultMmaCore chain selects MacaMmaTensorOp (empty operator(), zero specializations); public 2.20.2 contains neither symbol and instead reaches the same Maca* iterators through the public MmaTensorOp, because default_mma_core_sm80.h builds Maca Smem layouts and DefaultMmaTensorOp forwards PartitionsM/N. Do not share locators between the routes."
  - "The MACA mainloop iterators are the Maca* layout specializations; the NVIDIA SM70/SM80/WMMA iterators are inherited and not used by the installed-SDK default GEMM."
related: [api-mctlass-threadblock-mma, api-mctlass-arch-mma, api-mctlass-layout, technique-wave-reduction, lang-mctlass]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, repo-flashmla-kernel-traits, repo-flashmla-readme, repo-flashattn-readme, repo-mcflashinfer-readme]
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass warp MMA

`MmaTensorOp` owns the warp-level tensor operation: fragment layouts, lane mapping
and the call into `arch::Mma`. It is where a CTA tile becomes per-thread fragments.
This page now also carries the line-level map of every warp tile iterator that
feeds, or is inherited alongside, `MmaTensorOp`.

All paths below are under `include/mctlass/gemm/warp/` unless a full path is given.
`public` = `/mnt2/kezengxiang/inference/kerenl/mcTlass` (2.20.2,
`3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`); `SDK` =
`/opt/maca/include/mctlass`. Files not called out as differing are byte-identical
between the two trees (`diff -q` verified).

## Signature

```cpp
template <
  typename Shape_,           // warp tile, e.g. GemmShape<64,64,32>
  typename ElementA_, typename LayoutA_,
  typename ElementB_, typename LayoutB_,
  typename ElementC_, typename LayoutC_,
  typename Policy_,          // lane mapping; owns ArchMmaOperator
  int PartitionsK_ = 1,
  bool AccumulatorsInRowMajor = false,
  int PartitionsM_ = 1,
  int PartitionsN_ = 1,
  typename Enable = bool
>
class MmaTensorOp;
```

`Policy_` exposes the aliases. In `mma_tensor_op_policy.h`,
`using Operator = Operator_;` (`:56`) and
`using MmaShape = typename Operator::Shape;` (`:58`). The class itself exposes
`ArchMmaOperator`, `ElementA/B/C`, `OperatorClass`
(`using OperatorClass = arch::OpClassTensorOp;`, `mma_tensor_op.h:208`),
fragment types and `operator()`. There is **no** `MmaTensorOp::Operator` and
**no** `MmaTensorOp::MmaShape`; code using those spellings does not compile.

## Thread mapping warning

CUTLASS-shaped code often assumes a 32-thread warp. On C500 the hardware wave is 64
threads (runtime-verified). FlashMLA/flashattn's bundled mcTlass explicitly uses
64-thread layouts (`ThrID Layout<_64>`, `kNThreads = kNWarps * 64`). The template
warp size and the hardware wave size are different concepts:

- Template logical warp: how the layout maps lanes in software.
- Compiler logical warp: what the backend assumes for scheduling.
- Hardware wave: 64 threads on C500.

Do not use `NUM_THREADS_PER_WARP` to infer occupancy or shuffle width without
checking the actual layout.

## Fragment flow

```cpp
// conceptual, from the warp MMA contract
FragmentC accum;
FragmentA a_frag;
FragmentB b_frag;
warp_mma(accum, a_frag, b_frag, accum);
```

The real fragments are `Array<Element, N>` with layout-specific element order. The
order is not plain row-major; it comes from `api-mctlass-layout` and the
`arch::Mma` specialization.

## Tile-iterator source map

| Iterator family | Header | Public vs SDK | Used by MACA default GEMM? |
|---|---|---|---|
| NVIDIA-style multiplicand/accumulator (32-thread LDSM / LDS / canonical) | `mma_tensor_op_tile_iterator.h` | public and SDK; SDK adds one double accumulator specialization | Not in the default MACA chain; available to explicit configs |
| Maca* multiplicand/accumulator (64-lane wave, `__lane_id`, `__builtin_mxc_byte_perm`) | `mma_tensor_op_tile_iterator.h` (from `:9361` public / `:9650` SDK) | same classes; the SDK inserts a real-`double` accumulator after public `:9337`, shifting public lines `:9338` onward by +289 | **Yes** |
| Precompute (address precomputation + indexed loads) | `mma_tensor_op_tile_precompute_iterator.h` | SDK adds `ConflictFreeCrosswise<64,...>` and a double `Congruous4x4Perm<64,16>` class | **Yes** via the Maca wrappers |
| Volta/SM70 | `mma_tensor_op_tile_iterator_sm70.h` | identical | Not in the default MACA chain |
| SM80 64-bit/canonical | `mma_tensor_op_tile_iterator_sm80.h` | identical | Not in the default MACA chain (public canonical path retained) |
| Complex (planar/Gaussian/128b) | `mma_complex_tensor_op_tile_iterator_sm80.h`, `mma_gaussian_complex_tensor_op_tile_iterator_sm80.h` | identical except SDK comments out two `printf`s | Not in the default MACA chain |
| SIMT | `mma_simt_tile_iterator.h` | identical | Only the `OpClassSimt` path, not tensor-op |
| Sparse metadata | `mma_tensor_op_tile_iterator_sparse.h` | identical | No sparse arch path on MACA |
| WMMA | `mma_tensor_op_tile_iterator_wmma.h` | identical | Only `MmaTensorOpWmma`; not in the default tensor-op GEMM |
| Scale/bias vector | `scale_bias_tile_iterator.h` | identical | Only fused conv/layernorm mainloops, not the default tensor-op GEMM |

## Line-level map: `mma_tensor_op_tile_iterator.h` (NVIDIA-style, 32 threads)

Primary template: `:65-85` (`Threads`, `PartitionsK_=1`, `PartitionsM_=1`).
The header includes the precompute iterator at `:55`.

| Class/layout specialization | public lines | threads | Role |
|---|---|---|---|
| `TensorOpMultiplicandCongruous<sizeof_bits<Element>,64>` | `:95-483` | 32 | LDSM base, `arch::ldsm<ColumnMajor>` at `:414-417`; `Policy` `:160-190`; ctor `:236-301`; `add_tile_offset` `:313-337`; `operator++` `:340-356`; `load` `:389-420` |
| `TensorOpMultiplicandCongruous<32,32>` (generic) | `:494-845` | 32 | 32-bit scalar LDS path; ctor `:640-652`; `load` `:741-781` |
| same, `tfloat32_t` | `:847-1228` | 32 | custom tf32 swizzle in `load` `:1082-1164`, `__syncthreads()` at `:1163` |
| same, `float` | `:1230-1586` | 32 | shares the tf32 layout but reads floats directly (`:1482-1500`); no tf32 int-word path and no half-fragment zero-fill; `__syncthreads()` at `:1521` |
| `ColumnMajorTensorOpMultiplicandCongruous<...128b>` wrapper | `:1596-1820` | 32 | A only (`static_assert :1623`); delegates to pitch-linear `Base`; logical-offset `load` is empty `// TODO` `:1772-1792` |
| `RowMajorTensorOpMultiplicandCongruous<...128b>` wrapper | `:1830-2051` | 32 | B only (`:1857`); `// TODO` `:2003-2023` |
| `TensorOpMultiplicandCrosswise<sizeof_bits,Crosswise>` | `:2062-2610` | 32 | XOR swizzle; `add_tile_offset` `:2385-2398`; negative form `:2402-2439`; `operator++` `:2442-2489`; `operator--` = `assert(0)` `:2492-2493`; `load` `:2518-2546` (ldsm RowMajor) |
| same, `tfloat32_t` | `:2612-3211` | 32 | ctor builds byte offset from `Layout` `:2917-2944`; `load` `:3076-3147`; `operator--` `assert(0)` `:3047-3048` |
| same, `float` | `:3217-3630` | 32 | ctor `:3390-3401`; `load` `:3533-3566` |
| same, `signed char` | `:3641-4279` | 32 | `distance_matrix[3]` `:3787`, filled `:3994-3997`; `operator++` `:4073-4124`; `load` uses `ldsmi8` `:4153-4215` |
| `ColumnMajorTensorOpMultiplicandCrosswise` wrapper | `:4290-4519` | 32 | B only (`:4318`); `// TODO` + `assert(0)` `:4472-4493` |
| `RowMajorTensorOpMultiplicandCrosswise` wrapper | `:4530-4759` | 32 | A only (`:4558`); `// TODO` + `assert(0)` `:4712-4733` |
| `half_t` Congruous `<16,64>` | `:7108-7500` | 32 | 16-bit-only **multiplicand** (not an accumulator); dual 16x8x16/16x8x8 `Policy` `:7158-7203`; custom load `:7369-7436`; `--` `:7334-7345` |
| `half_t` Crosswise | `:7516-7965` | 32 | 16-bit-only **multiplicand**; custom load `:7870-7896`; `operator+=` calls `add_tile_offset` and has no `return` `:7803-7807`; `operator-=` prints `"Not Impl Now."` `:7812-7822`; `--` `assert(0)` `:7798-7799` |

Accumulator specializations (forward declaration `:4763-4775`; **12 in public**;
the SDK inserts a 13th real-`double` specialization at SDK `:9345`):

| Specialization | public lines | threads | Notes |
|---|---|---|---|
| `RowMajor, Element_` (generic) | `:4787-5081` | 32 | `Policy::kDivisible` + ceil `MmaIterations` `:4835-4848`; lane offset `:4887-4897`; `++/--` no-op `:4917-4928`; `load` `:4951-4980`; `store` `:5017-5050` |
| `RowMajor, int` | `:5093-5375` | 32 | lane remap `quad=(lane>>4)<<2` `:5190-5193`; `operator-=` no-op `:5236-5240`; `store` uses `row*kAccumulatorRows` at `:5335` (wrong constant) |
| `RowMajor, float` | `:5385-5657` | 32 | `operator-=` no-op `:5520-5524`; `store` drops `mma_m` from `mma_accum_start` and adds `mma_m*4` to `idx` `:5611-5621` |
| `AffineRankN<2>, Element_` | `:5680-5958` | 32 | header comment says "This iterator is not tested." `:5664` |
| `ColumnMajor, Element_` | `:5980-6382` | 32/64 | `kThreads=64` only for 16x16x16 `:6004-6006`; `kRowsPerTile` likewise `:6042-6044`; ctor per-type remaps `:6069-6124`; store dispatch `:6243-6351` |
| `ColumnMajorInterleaved<InterleavedN>` | `:6407-6671` | 32 | `kElementsPerAccess=2` `:6462`; fragment `Shape::kCount/kThreads` `:6473` |
| `TensorNCxHWx<InterleavedN>` | `:6696-7094` | 32 | NHWC epilogue; `Element` hard-coded `int8_t` `:6708`; fragment `Array<int32_t,...>` `:6770`; ctor takes extent/alpha/beta `:6799-6818`; store predication `:7002`, `:7046`; `fast_divmod` `:6992` |
| `int, RowMajor, GemmShape<16,16,16>` | `:7975-8257` | 64 | `kRowsPerTile=16` `:8034`; store uses `row*kElementsPerAccess` `:8192-8226`; `-=` prints `:8113-8117` |
| `int, RowMajor, GemmShape<16,16,32>` | `:8265-8468` | 64 | delegates `Base` 16x16x16 but `add_pointer_offset/add_tile_offset` mutate `ref_`, not `iterator_` `:8342-8352` |
| `float, RowMajor, GemmShape<16,8,16>` | `:8476-8758` | 32 | store `:8693-8727` |
| `float, RowMajor, GemmShape<16,16,16>` | `:8767-9048` | 64 | store `:8984-9017` |
| `float, RowMajor, GemmShape<16,16,8>` | `:9050-9337` | 64 | store `:9272-9306` |

## Line-level map: Maca* 64-lane family (main iterator)

These are the iterators the installed SDK's MACA GEMM actually instantiates. All
have `kThreads = 64` inside except where noted, and all use MACA-only intrinsics
(`__lane_id()`, `__builtin_mxc_byte_perm`, `__syncthreads()`), so they are not
portable back to a plain CUTLASS/NVIDIA toolchain. Public line numbers are listed;
for public lines from `:9338` onward the SDK number is `public + 289` (the SDK
inserts the real `double` accumulator after public `:9337`, at SDK `:9338-9626`).

| Class/layout | public lines | declared `Threads` arg | Role/notes |
|---|---|---|---|
| `MacaTensorOpMultiplicandCongruous<sizeof_bits,128b>` | `:9361-9738` | 64 | base Maca LDSM-style; `Policy` `:9412-9442`; `Fragment` and `Fragment_int` `:9467-9470`; ctor `:9492-9520` (`row/col` from lane, `stride_`); `add_tile_offset` `:9532-9541`; `++/--` `:9544-9557`; `fragment_int_conversion` byte-perm `:9573-9599`; `load(Fragment_int&)` `:9601-9636`; `load(Fragment&)` `:9639-9675`; `set_kgroup_index` no-op `:9734-9737` |
| `MacaColumnMajorTensorOpMultiplicandCongruous` | `:9762-9972` | 32 (kThreads 64 `:9793`) | A only `:9775`; `Base` = Maca Congruous 64 `:9811-9817`; logical-offset loads `// TODO` `:9930-9944` |
| `MacaRowMajorTensorOpMultiplicandCongruous` | `:9996-10226` | 32 (kThreads 64 `:10027`) | B only `:10009`; exposes `Fragment_int` `:10058`; `load(Fragment_int)` `:10135-10139`; `// TODO` `:10184-10198` |
| `TensorOpMultiplicandCrosswise<...>` 64-thread | `:10255-10634` | 64 | `kLdsmOpInner=(sizeof(Element)==1)?4:8` `:10317`; `Fragment_int` `:10363-10364`; ctor `:10398-10412`; XOR `add_tile_offset` `:10424-10439`; negative `:10443-10480`; `++` `:10483-10513`; `load` `:10542-10570`; `--` `assert(0)` `:10516-10517` |
| `MacaColumnMajorTensorOpMultiplicandCrosswise` | `:10661-10874` | 32 (kThreads 64 `:10695`) | B only; `Base` pitch-linear Crosswise 64 `:10710-10716`; `assert(0)` `:10832-10848` |
| `MacaRowMajorTensorOpMultiplicandCrosswise` | `:10901-11114` | 32 (kThreads 64 `:10935`) | A only; `assert(0)` `:11072-11088` |
| `MacaTensorOpMultiplicandCrosswise` + `PartitionsM` | `:11144-11519` | 64 | No `whole_tiles` in `add_tile_offset` `:11313-11325`; `operator++` jumps `{0, PartitionsM}` `:11393-11394`; `load` `:11427-11455`; `--` `assert(0)` `:11401-11402` |
| `MacaRowMajorTensorOpMultiplicandCpAsyncCrosswise` | `:11546-11767` | 32 (kThreads 64 `:11580`) | A only; `Base` = precompute with `MacaTensorOpMultiplicandCrosswise` `:11595-11601`; `pre_compute_pointer` `:11687-11690`; `load_with_index_A` `:11696-11697`; `// TODO`+`assert(0)` `:11725-11741` |
| `MacaColumnMajorTensorOpMultiplicandCpAsyncCrosswise` | `:11794-12015` | 32 (kThreads 64) | B only; `pre_compute_pointer_col_major` `:11936-11939`; `load_with_index_B` `:11944-11945` |
| `MacaRowMajorTensorOpMultiplicandConflictFreeCrosswise` | `:12042-12263` | 32 (kThreads 64) | A only; `Base` precompute `:12091-12097`; `pre_compute_pointer_row_major(warp_idx_m)` `:12183-12186`; `load_with_index_A` `:12192-12193` |
| `MacaColumnMajorTensorOpMultiplicandConflictFreeCrosswise` | `:12290-12511` | 32 (kThreads 64) | B only; `pre_compute_pointer_col_major(warp_idx_n)` `:12432-12435`; `load_with_index_B` `:12440-12441` |
| `MacaRowMajorTensorOpMultiplicandMultipleLdgCrosswise` | `:12538-12759` | 32 (kThreads 64) | A only; `Base` is keyed on **ConflictFree** layout `:12587-12593`; wrapper forwards `(warp_idx_m, tile_k)` `:12679-12682`; `load_with_index_A` `:12688-12689` |
| `MacaColumnMajorTensorOpMultiplicandMultipleLdgCrosswise` | `:12786-13007` | 32 (kThreads 64) | B only; same ConflictFree `Base` mismatch `:12835-12841`; forwards `tile_k` `:12928-12931` |
| `MacaTensorOpMultiplicandCongruous4x4Perm<...,128b>` | `:13031-13396` | 64 | Non-precompute own implementation; ctor `:13162-13174`; `Fragment_int` `:13139-13140`; `fragment_int_conversion` `:13227-13253`; `load(Fragment)` byte-perm `:13293-13333`; `set_kgroup_index` no-op `:13392-13395` |
| `MacaColumnMajorTensorOpMultiplicandCongruous4x4Perm` | `:13420-13639` | 32 (kThreads 64) | A only; `Base` = precompute 4x4Perm `:13469-13475`; `pre_compute_pointer`→`pre_compute_offset` `:13522-13525`; `load_with_index` `:13527-13530` |
| `MacaRowMajorTensorOpMultiplicandCongruous4x4Perm` | `:13663-13903` | 32 (kThreads 64) | B only; `Fragment_int` `:13725`; `pre_compute_pointer` `:13818-13821`; `load_with_index` `:13823-13826` |
| `MacaRowMajorTensorOpMultiplicandMultipleLdg64Crosswise` | `:13932-14153` | 32 (kThreads 64) | A only; `Base` precompute MultipleLdg64 `:13981-13987`; zero-argument `pre_compute_pointer()` `:14073-14076`; `load_with_index_A(frag,index,offset)` `:14082-14083` |
| `MacaColumnMajorTensorOpMultiplicandMultipleLdg64Crosswise` | `:14180-14401` | 32 (kThreads 64) | B only; `Base` `:14229-14235`; `pre_compute_pointer()` `:14322-14325`; `load_with_index_B` `:14330-14331` |

Selection logic for the **SDK** MACA default GEMM lives outside this page:
`SDK gemm/threadblock/maca_default_mma_core.h:160-162` picks
`MacaDefaultMmaTensorOp` -> `MacaMmaTensorOp`; the SDK's specialized
`gemm/kernel/gemm_universal.h:703-742` is gated on exactly the Smem layouts
`MacaRowMajor/ColumnMajorTensorOpMultiplicand{ConflictFreeCrosswise,
MultipleLdg64Crosswise, MultipleLdgCrosswise, Congruous4x4Perm<...>}`. That is
the strongest machine-checkable evidence of which iterators are MACA-live.

## Public 2.20.2 wiring: `MmaTensorOp` to the Maca* iterators

The public tree has no `MacaMmaTensorOp` or `MacaDefaultMmaCore` (grep: zero
occurrences under `gemm/warp/` and `gemm/threadblock/`). Its Maca path uses the
ordinary public warp class:

- `MmaTensorOp` instantiates `IteratorA`/`IteratorB` with `kThreadCount = 32`
  and passes `PartitionsM_`/`PartitionsN_` as the ninth template argument of
  `IteratorA`/`IteratorB` respectively, after `PartitionsK_`
  (`mma_tensor_op.h:220`, `:228-244`). The multiplicand-iterator template has no
  tenth parameter.
- `default_mma_core_sm80.h`'s **live** Maca cores set `SmemLayoutA/B` to Maca
  layout pairs and instantiate the public `DefaultMmaTensorOp`; for example,
  the RM/CM ConflictFree core `:3870-3975` sets them at `:3928-3932` and
  instantiates at `:3968`. The other live Maca cores do the same at `:3171`
  (Congruous pair), `:3303` (int8), `:3443`, `:3576`, `:3713`, `:3838`,
  `:4230` and `:4362`. Two further textual copies at `:1420-1424`/`:1460-1462`
  and `:4058-4062`/`:4098` sit inside the `#if 0` blocks `:1338-1468` and
  `:3978-4106`, so they are dead and must not be cited as the public route.
  `default_mma.h:50` and `gemm/kernel/default_gemm.h:58` include the header,
  and the SDK-only `double` entry is one such core consumer
  (SDK `default_mma.h:386-421`; public `:386-421` is the `tfloat32_t` entry).
- `gemm_universal.h:703-742` gates the public Maca kernel on exactly the
  ConflictFree, MultipleLdg64, MultipleLdg and Congruous4x4Perm layout pairs.

Two consequences: the public selector key is `Threads=32` even on the 64-lane
wave, and `PartitionsM`/`PartitionsN` are what make the precompute-backed Maca
wrappers selectable. The SDK reaches the same iterator classes through
`MacaDefaultMmaCore` -> `MacaMmaTensorOp` (SDK
`maca_default_mma_core.h:102`; SDK `maca_mma_tensor_op.h:190`, `:198-207`,
empty `operator()` `:247`); that shim does not exist in public. The iterator
classes themselves are byte-identical apart from the SDK's double accumulator
and seven commented-out `printf`s.

## Line-level map: `mma_tensor_op_tile_precompute_iterator.h`

Primary declaration `:31-51`. Public classes and key members:

| Class/layout | public lines | Notes |
|---|---|---|
| `MacaTensorOpMultiplicandCrosswise<sizeof_bits,Crosswise>`, 64 | `:83-554` | generic Maca precompute; `pre_pointers_[4]`/`pre_byte_offsets_[4]` `:208-209`; ctor `:229-244`; `pre_compute_pointer_row_major` `:246-275`; `pre_compute_pointer_col_major` `:277-305`; `add_tile_offset` `:318-329`; `operator++` jumps `{0,PartitionsM}` `:374-402`; `--` `assert(0)` `:405-406`; `load_with_index_A/B` `:432-461`; `load_with_byte_offset` `:464-490` |
| `MacaTensorOpMultiplicandCrosswise<32,Crosswise>`, 64 | `:584-1053` | 32-bit-only `static_assert :599-600`; ctor `:733-746`; `load_with_index_A/B` `:935-960`; `load_with_byte_offset` `:964-989` |
| `MacaTensorOpMultiplicandConflictFreeCrosswise<16,Crosswise>`, 64 | `:1081-1565` | warp-indexed `pre_pointers_ = pointer_ + warp_idx*Shape::kStrided*Shape::kContiguous/kElems` `:1263-1268`; `register_offset_` `:1245-1253` |
| `MacaTensorOpMultiplicandConflictFreeCrosswise<sizeof_bits<int8_t>,Crosswise>`, 64 | `:1594-2083` | `shl/vec_len` depend on `LdsmShape::kContiguous*sizeof(Element)` `:1752-1755`; int8 load type `Array<int8_t,4*kContiguous>` `:1959`, `:1977`, `:2000` |
| `MacaTensorOpMultiplicandCongruous4x4Perm<16,64>`, 64 | `:2107-2521` | 16-bit only `:2119-2120`; `pre_compute_offset` `:2256-2270`; `load(Fragment)`/`load_with_index` byte-perm `:2396-2458` |
| `MacaTensorOpMultiplicandConflictFreeCrosswise<32,Crosswise>`, 64 | `:2551-3034` | 32-bit-only `:2566-2567`; ctor `:2701-2727`; `pre_compute_pointer_*` `:2729-2786` |
| `MacaTensorOpMultiplicandCongruous4x4Perm<32,32>`, 64 | `:3056-3440` | 32-bit-only `:3071-3072`; `pre_compute_offset` `:3206-3220`; `load_with_index` `:3363-3377` |
| `MacaTensorOpMultiplicandMultipleLdg64Crosswise`, 64 | `:3470-3949` | `pre_pointers_[2]`, `pre_byte_offsets_[4]` `:3595-3596`; `load_with_index` indexes `index/4` and `index%4` `:3827-3856` |
| `MacaTensorOpMultiplicandCrosswise<sizeof_bits<int8_t>,Crosswise>`, 64 | `:3978-4452` | int8-specific `:4132-4134`; `operator++` jumps `{0,PartitionsM}` `:4292-4294` |
| `MacaTensorOpMultiplicandCongruous4x4Perm<sizeof_bits<int8_t>,...>`, 64 | `:4466-4955` | `load_tmp` `:4798-4809`; `int8_cvt_perm` `:4811-4848`; `load_with_index` `:4850-4892` |

SDK-only additions in this header (verified by whitespace-insensitive diff):

| SDK class/layout | SDK lines | Effect |
|---|---|---|
| `MacaTensorOpMultiplicandConflictFreeCrosswise<64,Crosswise>` (64-bit elements), 64 threads, `PartitionsK_`,`PartitionsM_` | template `:3047-3065`, class `:3066-3546` | `static_assert(sizeof(Element_)==8)` `:3081`; `Layout` aliased to `MacaTensorOpMultiplicandCrosswise<64,Crosswise>` `:3090`; `kLdsmOpInner=8` `:3131`; same precompute model as other ConflictFree classes |
| `MacaTensorOpMultiplicandCongruous4x4Perm<64,16>` (`double`), 64 threads | template `:3962-3975`, class `:3976-4356` | `static_assert(sizeof(Element_)==8)`; `Layout` = 64-bit 4x4Perm `:3998-3999`; `kLdsmOpInner=4` `:4048`; `Fragment_int` is **2x** the element count `:4086-4087`; `load` reinterprets as `double` `:4274`, `:4286` |

SDK offsets: public `:3056`→SDK `:3568` (+512); public `:3470`→SDK `:4386`
(+916). The +512 region starts at public `:3056`; the second insertion (404
lines, `Congruous4x4Perm<64,16>`) sits between public `:3440` (end of
`Congruous4x4Perm<32,32>`) and public `:3451` (template of
`MultipleLdg64Crosswise`). Public `:3376` is therefore still inside the +512
region, not the +916 region. Everything before public `:3056` is identical.

## Line-level map: SM70 (`mma_tensor_op_tile_iterator_sm70.h`)

Identical in public and SDK (3,106 lines). Namespace type is
`MmaVoltaTensorOpMultiplicandTileIterator` (forward `:60-76`).

| Class/layout | lines | Notes |
|---|---|---|
| A, `VoltaTensorOpMultiplicandCongruous` | `:85-391` | `Policy` `:139-156`; fragment `*2` `:177-178`; ctor swizzle `:198-225`; `add_tile_offset` pointer swap `:238-260`; `load` `:302-327` |
| B, `VoltaTensorOpMultiplicandBCongruous` | `:400-680` | ctor swizzle `:510-524`; **`operator--` adds instead of subtracts** `:561-567` |
| A, `ColumnMajorVolta...Congruous` wrapper | `:690-901` | delegates to pitch-linear `Base`; `// TODO` loads `:854-872` |
| B, `RowMajorVolta...BCongruous` wrapper | `:911-1125` | `// TODO` loads `:1077-1096` |
| `MmaVoltaTensorOpAccumulatorTileIterator` | `:1137-1473` | 32x32 interleaved tile `Policy` `:1186-1206`; fragment `Shape::kCount/kThreads` `:1227`; lane offsets `:1248-1262`; `++/--` no-op `:1283-1295` |
| `VoltaTensorOpMultiplicandCrosswise`, 32 | `:1496-1804` | `LdsShape<1,32>` `:1551`; `line_size` `:1592-1594`; ctor swizzle `:1612-1638`; `operator++` swaps 64-bit halves `:1666-1677`; load swap `:1730-1737` |
| `ColumnMajorVolta...Crosswise` wrapper | `:1827-2031` | `assert(0)` `:1989-2004` |
| `RowMajorVolta...Crosswise` wrapper | `:2056-2259` | `assert(0)` `:2217-2232` |
| `MmaVoltaTensorOpMultiplicandTileIteratorCanonicalInner` | `:2282-2611` | 32x32 tile, `kElementsPerAccess=4` `:2323`; ctor with `#if defined(__MACA_ARCH__) __syncthreads();` `:2432-2434`; `load_with_pointer_offset` **ignores `pointer_offset`** `:2511-2544` |
| `MmaVoltaTensorOpMultiplicandTileIteratorCanonicalOuter` | `:2633-2962` | same MACA guard `:2783-2785`; same dead `pointer_offset` `:2861-2895` |
| Layout wrappers to canonical | `:2976-3098` | RowMajor A→Inner, ColumnMajor A→Outer, ColumnMajor B→Inner, RowMajor B→Outer |

## Line-level map: SM80 (`mma_tensor_op_tile_iterator_sm80.h`)

Identical in public and SDK (3,323 lines). It re-opens the primary
`MmaTensorOpMultiplicandTileIterator` template (declared in the main header).

| Class/layout | lines | Notes |
|---|---|---|
| `TensorOpMultiplicandCongruous64b` | `:70-365` | 64b elements `static_assert :101`; `Delta<8,4>` `:143`; ctor `:192-206`; XOR-free; `load` `:269-298` |
| `RowMajorTensorOpMultiplicandCongruous64b` | `:373-599` | lane remap `t_id = row*4+col` `:460-464`; `// TODO` `:550-570` |
| `ColumnMajorTensorOpMultiplicandCongruous64b` | `:609-835` | same remap `:694-700`; `// TODO` `:786-806` |
| `TensorOpMultiplicand64bCrosswise` | `:845-1161` | ctor `:967-982`; `add_tile_offset` XOR `0x40` `:994-1011`; `operator++` XOR `:1024-1037`; `load` swaps 64-bit halves `:1053-1094` |
| `RowMajor/ColumnMajorTensorOpMultiplicand64bCrosswise` wrappers | `:1168-1402`, `:1409-1643` | lane remap `:1254-1259`, `:1495-1500`; `// TODO` |
| `MmaTensorOpMultiplicandTileIteratorCanonical<generic>` | `:1667-2094` | **only predicated multiplicand iterator**; half special lane map `:1774-1781`; zero-fill on extent failure `:1917-1927`, `:1984-1994`, `:2012-2022` |
| Canonical `<int8_t, MatrixShape<16,16>, 32, 1>` | `:2110-2460` | `add_tile_offset` hardcodes 16x16 `:2263`; extent ctor marked `//TODO: need to fit` `:2239` |
| Canonical `<tfloat32_t>` | `:2479-2833` | negative-column offsets `:2720`, `:2746-2748`; `kAccessesInner=.../8` `:2705`; B hardcodes `kAccessesInner0=2` `:2738` |
| `ColumnMajor` wrapper (Template `Threads=32`) | `:2850-3073` | `kThreads = is_same<half_t> ? 64 : 32` `:2878`; lane remap exception for half/int8 `:2921-2930`; `// TODO` `:3032-3044` |
| `RowMajor` wrapper (Threads=32) | `:3091-3314` | `kThreads` conditional `:3119`; `// TODO` `:3273-3285` |

## Line-level map: complex / Gaussian

`mma_complex_tensor_op_tile_iterator_sm80.h` (public = SDK except `printf` at
`:941` and `:1115`, which SDK comments out):

| Class | lines | Notes |
|---|---|---|
| `TensorOpMultiplicandCongruous128b`, 32 | `:84-359` | 128-bit element; `kElementsPerAccess=1` `:137`; complex<double> lane remap `:206-215`; XOR-free `add_tile_offset` `:229-239`; `load` `:265-293` |
| `RowMajor...Congruous128b` wrapper | `:380-586` | `// TODO` loads `:539-558` |
| `ColumnMajor...Congruous128b` wrapper | `:607-813` | `// TODO` `:765-785` |
| `MmaTensorOpAccumulatorTileIterator<RowMajor, complex<RealElement>>` | `:831-1170` | planar `Fragment=Array<Real, Shape::kCount/kThreads*2>` `:904`; `kRealIndex=0`, `kImaginaryIndex=Shape::kCount/kThreads` `:906-907`; ctor per-type remaps `:922-959`; `++/--` no-op `:979-989`; load `:1013-1044`; store `:1082-1139`; **byte-offset load/store call `load_with_pointer_offset(byte_offset/sizeof(Element))` / `store_with_pointer_offset(...)` without the `frag` argument** `:1048-1053`, `:1143-1148` |
| `TensorOpMultiplicandCrosswise128x4`, 32 | `:1197-1479` | `Delta<4,8>` `:1256`; complex<double> remap `:1320-1328`; XOR `byte_offset_^=...` `:1353`, `:1364`; load `:1385-1413`; no `operator--` |
| `RowMajor...Crosswise128x4` wrapper | `:1501-1707` | `// TODO` `:1661-1679` |
| `ColumnMajor...Crosswise128x4` wrapper | `:1729-1935` | `// TODO` `:1889-1907` |
| `complex<float>` `Congruous64b`, 32 | `:1962-2277` | `kElementsPerAccess=2` `:2013`; `pointer_[2]` `:2057`; ctor uses physical `__lane_id()` `:2082-2088`; A/B divergent loads `:2180-2207` |
| `complex<float>` `64bCrosswise`, 32 | `:2304-2663` | `Delta<4,16>` `:2363`; ctor `:2413-2445`; `add_tile_offset_negative` `:2470-2479`; `++` XOR `0x40` and `++k_group_idx_` `:2482-2493`; load `:2510-2596`; `set_kgroup_index` stores `k_group_idx_` `:2659-2662` |

`mma_gaussian_complex_tensor_op_tile_iterator_sm80.h` (identical trees,
`:395` lines): only `MmaTensorOpGaussianComplexAccumulatorTileIterator<Shape,
complex<RealElement>, RowMajor, InstructionShape, OpDelta>` (`:83-386`).
Fragment is `Array<RealElement, (Shape::kCount/kThreads)*3>` with part bases
`kPart1Index/kPart2Index/kPart3Index` `:163-167`; lane map `quad=(lane>>4)&3`,
`lane_in_quad=lane&7` `:191-193`; `++/--` deliberate no-op `:216-226`; load
writes `real+imag`, `-real`, `imag` `:275-277`; store reconstructs
`z(frag1-frag3, frag1+frag2)` `:347-348`. Its `load_with_byte_offset` /
`store_with_byte_offset` also drop `frag` `:290`, `:363`.

## Line-level map: SIMT (`mma_simt_tile_iterator.h`, 1,892 lines)

Primary template `:62-78` (`PartitionsK`, `PartitionGroupSize`). No
`kThreads` constant; thread geometry comes from `Policy::WarpShape` and
`Policy::LaneMmaShape` (`GemmShape`).

| Specialization | lines | Predication / notes |
|---|---|---|
| A, ColumnMajor | `:98-289` | no extent; `ThreadShape` `:141-144`; vector load `:228-248`; `store_with_pointer_offset` uses `Iterations::kN/kM` `:263-267` |
| A, RowMajor | `:309-542` | `divisible_`+extent ctor `:391-430`; scalar load with predicate/zero `:474-500`; store uses `Policy::WarpShape::kM` `:518` |
| B, RowMajor | `:562-753` | no extent; vector load `:691-711`; `store(Fragment const&, Index)` **ignores the offset** `:738-740` |
| B, ColumnMajor | `:773-1004` | extent ctor `:875-892`; scalar load with predicate `:936-962`; `store(...,Index)` ignores offset `:989-991` |
| C, ColumnMajor | `:1020-1216` | `Iterations::kN/kM` in load `:1159-1172`; fragment `ThreadShape::kCount` `:1087`; no `set_kgroup_index` |
| C, RowMajor | `:1232-1429` | mirrors C CM; no `set_kgroup_index` |
| A, `ColumnMajorInterleaved<4>` | `:1451-1657` | `kGroupPerTile=PartitionGroupSize/Shape::kColumn` `:1488`; stage jump `:1572-1586`; store `Iterations::kN/kM` `:1631-1635` |
| B, `RowMajorInterleaved<4>` | `:1677-1886` | `kGroupPerTile=PartitionGroupSize/Shape::kRow` `:1714`; stage jump `:1803-1817`; `store(...,Index)` ignores offset `:1871-1873` |

All SIMT classes lack `operator+=` / `operator-=`; only `++`/`--` exist.

## Scale/bias tile iterator and warp-level transforms

`scale_bias_tile_iterator.h` (574 lines, identical in SDK) has only
`Threads=32` specializations; any other thread count falls through to the
undefined primary (`:65-80`).

| Symbol | public lines | Tree | Notes |
|---|---|---|---|
| PitchLinear `ScaleBiasTileIterator` | `:91-347` | identical | `kElementsPerAccess = 128/sizeof_bits<Element>` `:124`; fragment `2*Policy::kLdsmOpInner*InstructionShape::kContiguous/kThreads` `:152-153`; ctor lane map `((lane>>3)&1)*Shape::kContiguous/kElems + (lane>>4)` `:176-184`; `load` issues `arch::ldsm<RowMajor,4>` `:280-281`; `operator--` is `assert(0)` with no return `:232-233` |
| RowMajor `ScaleBiasTileIterator` | `:358-566` | identical | delegates to a pitch-linear `Base` `:403-408`; `add_tile_offset_negative` calls a Base member the pitch-linear class does not define `:453-458`; `load(tile_offset)` overloads are `assert(0)` `:519-540`; the 3-arg `load_with_byte_offset` calls `.strided()/.contiguous()` on a `MatrixCoord` `:543-553` |
| `SoftmaxScaleBiasTransform` | `softmax_scale_bias_transform.h:66-109` | identical | Live. `h2exp(act - norm_sum[0]) * norm_sum[1]` in `__half2` `:87-93`; `T` is not constrained to `half_t` and `NumNormSum` is never validated. Consumer `mma_softmax_mainloop_fusion_multistage.h:572`. |
| `LayernormScaleBiasTransform` | `layernorm_scale_bias_transform.h:66-134` | public differs (SDK comments the printf) | Trap. The `fma.rn.f16x2` asm is `#if 0` `:91`; the live branch prints `:112` and calls `assert(0)` `:113`. Consumer `mma_layernorm_mainloop_fusion_multistage.h:677`, so the layernorm mainloop-fusion path aborts by header. |

The iterator's consumers are the fused conv and layernorm kernels
(`conv/kernel/default_conv2d_fprop_fusion.h:175`, `:310`;
`conv/kernel/default_conv3d_fprop_fusion.h:176`, `:312`;
`threadblock/default_mma_layernorm_mainloop_fusion.h:156`), always with 32
threads. They use only `load(Fragment&)`, `add_tile_offset(MatrixCoord)`,
`operator++` and `set_kgroup_index`, so the broken overloads above are latent
compile-time traps, not miscomputes.

## Line-level map: sparse metadata, access iterator, WMMA

`mma_tensor_op_tile_iterator_sparse.h` (380 lines, identical trees):
`SparseMmaTensorOpMetaTileIterator` `:64-374`; `Policy` `:119-156`; fragment
`Shape::kRow*InstructionShape::kColumn/kThreads` `:172-173`; fields `:175-188`;
ctor `:200-212`; `add_pointer_offset` `:215-220`; `add_tile_offset` uses
`tile_offset.row()/column()` `:225-233`; `operator++` with K-partition jump
`:236-251`; `operator--` `:254-259` **has no `return` statement**;
`operator+=/-=` `:263-276`; `load_with_byte_offset` `:283-311` uses
`arch::ldsm<RowMajor,...>` `:307-308`; the TensorCoord overload
`:347-361` uses `tile_offset.contiguous()/strided()` on a `MatrixCoord`
(no such members — latent compile error); `set_kgroup_index` is a no-op
`:370-373`.

`mma_tensor_op_tile_access_iterator.h` (362 lines, identical trees):
`MmaTensorOpMultiplicandTileAccessIterator` `:68-352`; `kThreads` hardcoded 32
`:115` while the `Threads` template parameter `:83` is unused;
`kElementsPerAccess` `:130-131`; `kIterations` `:138-139`; fragment `:149-154`;
ctor lane origin A `(lane/4, (lane%4)*kElems)` / B transposed `:189-194`;
residual setup `:198-216`; `add_tile_offset` `:229-239`; `advance()` `:242-263`
(residual jump or `{0,1}`/`{1,0}`); `operator++` counts `iterations_` `:266-275`;
`load` `:278-350` where the extent predicate is **commented out**
`:309-318`, `:337-346`. No `--`, `+=`, `-=`, or `set_kgroup_index`.

`mma_tensor_op_tile_iterator_wmma.h` (800 lines, identical trees). Entire body
is inside `#if defined(MCTLASS_ARCH_WMMA_ENABLED)` `:41`…`:798`; that macro is
defined whenever `__MACA_ARCH__` is defined
(`mctlass/arch/wmma.h:43-44`), so the code is live on MACA, but it calls
`mxmaca::wmma::*`, not `nvcuda::wmma::*` (MACA-only namespace).

| Class | lines | Notes |
|---|---|---|
| `MmaTensorOpWmmaMultiplicandTileIterator<...,Operand::kA,...,64,Policy>` | `:91-323` | `WmmaShape=<kM,kK>` `:145-148`; `Fragment=WmmaFragmentArray<Policy::Operator::FragmentA,...>` `:160`; lane_id unused in ctor `:203-209`; `add_tile_offset` uses `WmmaShape::kColumn` for the column step `:219-227`; `load/store` call `mxmaca::wmma::load_matrix_sync/store_matrix_sync` `:278`, `:301` |
| B, 64-thread | `:335-568` | `WmmaShape=<kK,kN>` `:390-393`; `add_tile_offset` mixes `WmmaShape::kRow` with `Shape::kColumn` `:465-473`; `++` steps `{WmmaShape::kRow,0}` `:476-484`; `mxmaca` `:523`, `:546` |
| `MmaTensorOpWmmaAccumulatorTileIterator` | `:595-790` | `kThreads=64` `:623`; `WmmaShape=<kM,kN>` `:645-648`; `WmmaLayout=MctlassToWmmaLayout<Layout>::value` `:655`; `mxmaca` load/store with `WmmaLayout` `:746`, `:768`; `++/--` step `{±Shape::kRow,0}` `:708-719`; `set_kgroup_index` no-op `:786-789` |

Consumer: `mma_tensor_op_wmma.h:145-165` (`MmaTensorOpWmma`) builds
`IteratorA/IteratorB/IteratorC` from the three classes above.

## Mechanism

### Multiplicand iterator template contract

```cpp
template <typename Shape_, Operand Operand_, typename Element_, typename Layout_,
          typename InstructionShape_, int OpDelta_, int Threads,
          int PartitionsK_ = 1, int PartitionsM_ = 1>
class MmaTensorOpMultiplicandTileIterator;   // mma_tensor_op_tile_iterator.h:65-85
```

- **`Shape_` is pitch-linear** (`PitchLinearShape<Contiguous,Strided>`) for every
  base specialization; the `RowMajor/ColumnMajor` layout wrappers are thin
  adapters that reinterpret `(row,column)` as `(strided,contiguous)`.
  Consequently `TensorCoord` is `PitchLinearCoord` (contiguous()/strided()) for
  base specializations and `MatrixCoord` (row()/column()) for the Matrix-layout
  wrappers. `layout/pitch_linear.h:65` shows `PitchLinear::TensorCoord =
  PitchLinearCoord`; `layout/tensor_op_multiplicand_sm75.h:619/724/929/1029`
  show the Row/ColumnMajor TensorOp layouts use `MatrixCoord`.
- **`OpDelta_` is dead in practice**: every specialization starts with
  `static_assert(kOpDelta == 1, "Alternative arrangements not supported at present.")`
  (e.g. `:194-196`, `:154-156` in the complex file, `:179-180` in precompute).
- **Fragment size is access-pattern-defined, not tile/threads:**
  - LDSM/Congruous base: `Array<Element, Shape::kContiguous *
    InstructionShape::kStrided / kThreads>` (`:215-216`, `:621-622`).
  - Crosswise base: `Shape::kStrided * InstructionShape::kContiguous /
    kThreads` (`:2184-2185`).
  - Maca wrappers inherit `Base::Fragment`, so the count is the base formula
    evaluated with the base's `kThreads` (often 64 even though the wrapper
    specialization was selected with `Threads=32`).
- **Lane/quad arithmetic** is pure integer swizzle on `lane_id`:
  `quad=lane/4`, `lane_in_quad=lane%4`, `quad_pair=lane/8`,
  `lane_in_quad_pair=lane%8`, `quad_quad=lane/16`, then
  `access_contiguous = partition_contiguous_idx *
  Layout::PartitionShape::kContiguous + access_contiguous_idx`,
  `access_strided = access_strided_idx`, and
  `byte_offset = (access_contiguous + access_strided*stride_) * sizeof(Element)`
  (Maca Crosswise, `:2365-2372`; same shape at `:292-299` for the 64b LDSM base).
  `Layout::kFactor` (`1/2/4`) selects the 1688 / 16816 / 16832 family branch.
- **Swizzle interaction**:
  - Congruous 32/64 LDSM: no XOR; when the warp tile's contiguous extent equals
    `PartitionShape::kContiguous*kElementsPerAccess`, odd tile steps swap the
    front/back pointer halves (`:316-328`).
  - Crosswise: `byte_offset_ ^= k_groups_delta * ...` on tile step (`:2391-2393`),
    and `operator++` applies `^1, ^3, ^7` patterns depending on
    `kGroupsPerTile/kPartitionsK` (`:2462-2479`); `add_tile_offset_negative`
    re-derives the XOR from `k_group_idx_` (`:2402-2439`).
  - SM80 `64bCrosswise` uses a fixed `byte_offset_ ^= 0x40` on odd K-groups
    (`sm80:1006-1008`, `:1029-1032`) plus a 64-bit element exchange in `load`
    (`:1083-1093`).
  - Maca 4x4Perm (`:13162-13174`, `:13227-13333`) does not XOR; it uses
    `__builtin_mxc_byte_perm` selectors (`0x05040100`, `0x07060302`,
    `0x06020400`, `0x07030501`) to re-pack 4-byte lanes into 16-bit pairs.
- **K-group / stage advance**: `kGroupsPerTile = Shape::kStrided /
  InstructionShape::kStrided` for the 1688-class base (`:187-189`) and
  `Layout::TileShape::kContiguous / Layout::kFactor /
  LdsmShape::kContiguous` for the Crosswise/Maca base (`:2165-2167`).
  `operator++` increments `k_group_idx_`; when it reaches
  `kGroupsPerTile/kPartitionsK` it resets and jumps
  `{0, (kPartitionsK-1)*kGroupsPerTile}` (`:345-353`) or, in Maca wrappers,
  `{0, PartitionsM}` (`:11392-11395` in the 64-thread Crosswise class).

### Precompute iterator model

`MmaTensorOpMultiplicandTilePrecomputeIterator` precomputes four
`(pointer, byte_offset)` pairs so the inner loop performs an indexed load with no
address arithmetic:

- `pre_compute_pointer_row_major` (generic Maca Crosswise, `:246-275`) does
  `warp_id = threadIdx.x / 64`, sets `pre_pointers_[0..3] = pointer_ +
  (warp_id % 4) * 256`, then walks the iterator once to fill
  `pre_byte_offsets_[0..3]` via three `operator++` calls, then restores state.
- `pre_compute_pointer_col_major` (`:277-305`) uses `(warp_id / 4) * 256`.
- The 256 is a hard-coded shared-memory section stride in `AccessType` units
  (`// 256x128x32 -> 64x64x32` comment).
- `load_with_index_A/B` (`:432-461`) computes
  `source = pre_pointers_[index] + pre_byte_offsets_[index]` and issues
  `Array<float, LdsmShape::kCount/2>` loads — the loader is **32-bit-word
  oriented regardless of `Element`** (half/bf16/int8 classes override the load
  width: int8 uses `Array<int8_t,4*kContiguous>`).
- Single-pointer variants (`ConflictFree<16>/<32>`, 4x4Perm<16,64>) instead use a
  `register_offset_` of `±8` derived from `lane_id/8` and `lane_id/2`
  (`:1245-1253`, `:1760-1768`, `:2717-2725`), added to every indexed load.
- `MultipleLdg64Crosswise` uses only two precomputed pointers and indexes them as
  `index/4` and `index%4` (`:3595`, `:3827-3856`), i.e. it accepts a combined
  `(pointer, byte-offset)` index.

### Fragment-size and lane-map contract

- Fragment count is access-pattern-defined, not tile/threads: Congruous uses
  `Shape::kContiguous * InstructionShape::kStrided / kThreads` (`:215-216`);
  Crosswise uses `Shape::kStrided * InstructionShape::kContiguous / kThreads`
  (`:2184-2185`). The formulas are not interchangeable, and each only works
  with the `Shape_` convention its wrappers feed.
- Matrix wrappers expose `Base::Fragment`, computed with the base's internal
  `kThreads` (usually 64), even when the wrapper is selected with `Threads=32`.
  Register accounting and `Fragment::kElements` follow 64 on the Maca path.
- Four lane-map idioms coexist: CUTLASS `lane>>2`/`lane&3`
  (`:5772-5775`, `:6494-6497`); the 16-lane MACA remap `lane&7`,
  `(lane>>4)<<2` (`:4892-4895`, `:8568-8569`); the 64-lane `lane&0xf`,
  `(lane>>4)<<2` (`:8067-8068`, `:8859-8861`, `:9148-9149`); and classes that
  bind the physical `__lane_id()` inside `load` (`:1089`, `:1476`, `:7382`,
  `:7845`) while ignoring the constructor's `lane_id` (`:7256-7271`). Those
  classes cannot take a remapped lane id.
- Fragment element order is the ABI with `arch::Mma` and the epilogue. There is
  no tag or size check; a wrong interpretation is silent wrong numerics.

### Accumulator mapping

- Generic `RowMajor` (`:4787-5081`) assumes NVIDIA's 8x8 accumulator tiling:
  `kElementsPerAccess = InstructionShape::kN/4`, `kRowsPerTile=8`,
  `kAccumulatorRows = InstructionShape::kM/8` (`:4855-4857`); the lane offset is
  however remapped to 16-lane groups: `lane_in_quad=lane&7`,
  `quad=(lane>>4)&3` (`:4892-4895`), not CUTLASS's `lane>>2`/`lane&3`.
  `store` transposes the per-thread element order:
  `accum_m = mma_m*kM*OpDelta + row*kRowsPerTile +
  col*(InstructionShape::kM/kElementsPerAccess)` (`:5040-5043`).
- The int/float generic RowMajor overrides contain further one-off index
  formulas (`:5335`, `:5611-5621`) and no-op `operator-=`.
- `ColumnMajor` (`:5980-6382`) switches `kThreads` to 64 and `kRowsPerTile` to 16
  for `16x16x16` only (`:6004-6006`, `:6042-6044`); all other shapes keep 32/8.
- The specialized `GemmShape<16,16,16/32>` int/float accumulators use
  `kThreads=64`, 64-lane lane maps (`lane&0xf`, `(lane>>4)<<2`) and, for
  `int 16x16x32` / `float 16x16x8`, a `Base` delegation with `// TODO`-quality
  pointer plumbing.
- `TensorNCxHWx` is the only iterator with an explicit `alpha_`/`beta_` and
  extent-aware store (`:6799-6818`, `:7002`, `:7046`).

### Complex and Gaussian

- Complex accumulators are **planar**: real parts occupy
  `[0, Shape::kCount/kThreads)` and imaginary parts the second half
  (`:904-907`); the Gaussian iterator instead stores three real parts per element
  (Gaussian complex decomposition) with bases at 0, 1/3, 2/3 of the fragment
  (`gaussian:163-167`).
- Both complex accumulator iterators deliberately no-op `operator++/--`
  (complex `:979-989`, gaussian `:216-226`).
- Complex multiplicands are 128b-element (`Congruous128b`, `Crosswise128x4`,
  `kElementsPerAccess=1`) or `complex<float>` 64b (`Congruous64b`,
  `64bCrosswise`, `kElementsPerAccess=2`, two internal pointers). The 64b
  Crosswise class derives its byte offset from `Layout::operator()` on a
  `MatrixCoord` built from the physical lane (`:2428-2444`).

### SIMT

- Thread decomposition is `ThreadShape = Shape / Policy::WarpShape` along the
  operand's outer dimension (`:141-144`, `:352-355`, `:605-608`, `:816-819`);
  `Iterations = ThreadShape / Policy::LaneMmaShape`; `Fragment =
  Array<Element, ThreadShape::kCount>`.
- The lane offset is `Policy::get_lane_layout().inverse(lane_id) *
  MatrixCoord(LaneMmaShape::kM,0)` for A or `(0, LaneMmaShape::kN)` for B/C
  (`:177-186`, `:397-404`, `:641-650`, `:861-870`, `:1108-1113`).
- Only the A-RowMajor (`:489-496`) and B-ColumnMajor (`:951-958`) loads have
  extent predication with zero fill; A-ColumnMajor and B-RowMajor have no extent
  constructor at all.

## Invariants

- The iterator specializations are selected by the **exact**
  `(Layout, Threads, PartitionsK_, PartitionsM_)` quadruple. The installed
  `MacaMmaTensorOp` passes `kThreadCount = 32` and `PartitionsM_/PartitionsN_`
  from the policy (`maca_mma_tensor_op.h:190`, `:198-207`), while most Maca
  specializations internally declare `kThreads = 64`. Changing `PartitionsM` to a
  value that no specialization lists (or using a layout/threads pair with no
  specialization) falls through to the **declared-but-undefined** primary
  template and fails to compile.
- `Shape_` units are pitch-linear `(contiguous,strided)` for base classes, but
  Matrix `(row,column)` for the wrapper classes. Mixing them silently transposes
  the tile.
- `OpDelta_` must be 1; every specialization static-asserts it.
- `Fragment` element order is part of the ABI with `arch::Mma` and the epilogue.
  A fragment interpreted with the wrong layout yields wrong results with no
  error.
- The Maca precompute model assumes a 64-thread wave (`threadIdx.x / 64`) and a
  four-warp shared-memory section layout (`(warp_id % 4) * 256` /
  `(warp_id / 4) * 256`). It is valid only for the Smem layouts selected by
  `gemm_universal.h:703-742`.
- `Layout::kFactor` and `Layout::PartitionShape` must match the actual Smem
  layout object; the iterators do not validate them at runtime.
- Sparse metadata `Fragment` is `Shape::kRow*InstructionShape::kColumn/kThreads`
  and `kOpDelta` must be 1 (`sparse:160-161`); the metadata layout is
  `ColumnMajor` (`mma_sparse_tensor_op.h:174`), i.e. `TensorCoord=MatrixCoord`.

## Failure modes

### Empty/no-op paths (compile and do nothing, or assert at runtime)

- `MmaTensorOpAccumulatorTileIterator` `operator++/--`: "deliberate no-op" in
  generic RowMajor, int, float, AffineRankN, ColumnMajorInterleaved
  (`:4917-4928`, `:5215-5226`, `:5499-5510`, `:5797-5808`, `:6519-6530`), and in
  the WMMA accumulator (`wmma:708-719` steps, but `++/--` do move by
  `±Shape::kRow`).
- `operator-=` is a no-op (or a `printf`) in the int and float generic RowMajor
  accumulators (`:5236-5240`, `:5520-5524`) and prints `"Not Impl Now."` in the
  16x16 int/16x8/16x16 float specializations (`:8113-8117`, `:8377-8381`,
  `:8614-8617`).
- `MmaTensorOpGaussianComplexAccumulatorTileIterator::operator++/--` are
  "deliberate no-op" (`:216-226`).
- `set_kgroup_index` is a no-op in the Congruous/Congruous<32,32> bases
  (`:479-482`, `:841-844`), half Crosswise (`:7961-7964`), Maca Congruous 64
  (`:9734-9737`), Maca 4x4Perm 64 (`:13392-13395`), sparse metadata
  (`sparse:370-373`), WMMA (all three, `wmma:320-322`, `:564-567`, `:786-789`),
  and SIMT (`simt:286-288` etc.). Callers may believe they are setting a K-group
  when nothing happens.
- `load(frag, tile_offset)` / `load(frag, tile_offset, pointer_offset)` are
  `// TODO` empty bodies in the Matrix-layout and Maca wrappers, e.g.
  `:1772-1792`, `:2003-2023`, `:4472-4493`, `:4712-4733`, `:539-558` in the
  complex file, `:9930-9944`, `:10184-10198`, `:10832-10848`, `:11072-11088`,
  `:11725-11741`, `:11974-11988`, `:12222-12236`, `:12470-12484`,
  `:12718-12732`, `:12966-12980`, `:13596-13611`, `:13861-13875`,
  `:14112-14126`, `:14360-14374`. Some of these are plain `// TODO` (silent
  no-iteration, fragment left unchanged); some add `assert(0)`.
- `MmaTensorOpMultiplicandTileIterator::operator--()` is
  `{ assert(0); }` (no `return`) for the Crosswise bases and several Maca
  wrappers (`:2492-2493`, `:3047-3048`, `:3504-3505`, `:4127-4128`,
  `:7798-7799`, `:10516-10517`, `:11401-11402`). With `NDEBUG` this becomes an
  empty non-void function (undefined return).
- `SparseMmaTensorOpMetaTileIterator::operator--()` has no `return` statement at
  all (`sparse:254-259`), independent of `NDEBUG`.
- `MmaTensorOpMultiplicandTileAccessIterator` residual predication is
  commented out (`:309-318`, `:337-346`), so a residual tile reads past
  `extent_`; `extent_` and `is_residual_` exist but are only used for the
  residual offset, not for bounds.
- SM70 `MmaVoltaTensorOpMultiplicandTileIterator` canonical `load` ignores
  `pointer_offset` (`sm70:2511-2544`, `:2861-2895`), so any non-zero pointer
  offset is silently dropped.

### Index/typing bugs that only fire when a template member is instantiated

- `MmaSimtTileIterator` store paths use `MatrixShape` aliases `::kN`/`::kM` and
  `Policy::WarpShape::kM/kN` (`simt:263-267`, `:518-519`, `:727-731`,
  `:978-982`, `:1159-1172`, `:1631-1635`, `:1860-1864`). `mctlass::MatrixShape`
  has only `kRow/kColumn/kCount` (`matrix_shape.h:49-51`), so these paths fail to
  compile if instantiated. The three `store(Fragment const&, Index)` overloads
  also ignore the offset (`simt:738-740`, `:989-991`, `:1871-1873`).
- Complex and Gaussian accumulator `load_with_byte_offset`/`store_with_byte_offset`
  call the pointer-offset functions with one argument where two are required
  (`complex:1048-1053`, `:1143-1148`; `gaussian:286-291`, `:359-364`).
- Many wrapper `load_with_byte_offset(frag, TensorCoord, byte_offset)` bodies
  call `tile_offset.contiguous()/strided()` although the wrapper's
  `TensorCoord` is `MatrixCoord`, which has only `row()/column()`
  (`main:1796-1807`, `:2027-2038`, `:4497-4506`, `:4737-4746`, `:9948-9959`,
  `:10202-10213`, `:10852-10861`, `:11092-11101`, `:11993-12002`,
  `:12241-12250`, `:12489-12498`, `:12737-12746`, `:12985-12994`,
  `:13615-13626`, `:13879-13890`, `:14379-14388`; sparse `:347-361`).
- `MmaTensorOpAccumulatorTileIterator<Shape_, int, RowMajor, GemmShape<16,16,32>>`
  mutates `ref_` in `add_pointer_offset`/`add_tile_offset` while it loads through
  `iterator_`, and its default ctor leaves `iterator_` default-constructed
  (`main:8303-8352`, `:8391-8395`).
- `MacaRowMajorTensorOpMultiplicandMultipleLdgCrosswise` and its ColumnMajor
  sibling select a `Base` keyed on `MacaTensorOpMultiplicandConflictFreeCrosswise`
  rather than `MultipleLdg*` (`main:12587-12593`, `:12835-12841`); the precompute
  class then also aliases `Layout` back to `MacaTensorOpMultiplicandCrosswise`
  (SDK precompute `:3097-3098`).
- The SDK-only precompute `ConflictFreeCrosswise<64,...>` class matches on the
  ConflictFree layout but aliases `Layout` to
  `MacaTensorOpMultiplicandCrosswise<64,Crosswise>` (SDK precompute
  `:3090-3091`), and the `Congruous4x4Perm<64,16>` double class declares
  `Fragment_int` at twice the element count (SDK precompute `:4086-4087`).
- Every public accumulator `load_with_byte_offset`/`store_with_byte_offset`
  calls the pointer-offset overload with one argument where two are required
  (24 sites; e.g. `:4988`, `:5058`, `:5286`, `:5352`, `:5868`, `:8954`,
  `:9243`). Ill-formed if instantiated.
- `half_t` Congruous `load_with_pointer_offset` passes its offset as **bytes**
  (`:7440-7447`), unlike every other class, which multiplies by
  `sizeof(Element)`. The half_t Crosswise `operator+=` calls
  `add_tile_offset` without returning `*this` (`:7803-7807`).
- Maca `Congruous4x4Perm` `load_with_byte_offset` ignores its `byte_offset`
  parameter and uses only the member `byte_offset_` (`:13301-13333`,
  specifically `:13309`).
- tf32 Crosswise small-shape path declares `int x, y, z, w` but assigns only
  `x` and `z` before `make_int4` (`:3106-3118`); `y`/`w` are indeterminate.
- The nine accumulator `kDivisible` flags are dead (`:4836-4838`,
  `:5132-5134`, `:5424-5426`, `:5719-5721`, `:6022-6024`, `:8014-8016`,
  `:8515-8517`, `:8806-8808`, `:9095-9097`), so ceil-divided
  `MmaIterations` load/store has no predication and a non-divisible warp tile
  accesses past the tile.
- `TensorNCxHWx` hard-codes `Element=int8_t` despite `Element_` (`:6708`),
  makes `kPackedFactor = Shape::kColumn/32` (`:6748`) zero for columns < 32,
  and divides by the extent product (`:6946-6962`).
- Three block-wide `__syncthreads()` calls sit inside warp-level `load`s
  (`:1163`, `:1521`, `:3146`); a divergent caller risks deadlock.
- All three public `Congruous4x4Perm` precompute classes read an uninitialized
  `int bank1_` (`mma_tensor_op_tile_precompute_iterator.h:2233`, `:3182`,
  `:4591`; used as byte-perm select and pointer offset at `:2345`/`:2377`,
  `:3294`/`:3325`, `:4700`/`:4731`). The SDK double class repeats the pattern
  (SDK `:4102`, `:4214`, `:4245`, `:5647`).
- Precompute `add_tile_offset` applies only
  `tile_offset.contiguous() % kGroupsPerTile` as a `byte_offset_` XOR and does
  not advance `pointer_` for whole contiguous tiles (`:317-329`), while
  `add_tile_offset_negative` adds `whole_tiles * stride_ / sections_`
  (`:362-369`). Equal positive and negative whole-tile offsets are not
  inverses.
- The precompute logical-offset load converts
  `tile_offset.strided() * Shape::kStrided * stride_` without the
  `Layout::kFactor` divisor that `add_tile_offset` uses (`:526-541` versus
  `:326-328`); latent for `kFactor != 1`.
- SM80 canonical (generic/int8/tf32) `load_with_pointer_offset` never reads
  `pointer_offset` (`sm80:1884-2027`, `:2322-2393`, `:2694-2766`), so
  `load(frag,tile_offset)` at `:2050`/`:2065`, `:2416`/`:2431`,
  `:2789`/`:2804` recomputes from `ref_.offset` and reloads the origin tile.
- SM70 canonical `extent_`/`divisible_` are stored (`sm70:2363`, `:2369`,
  `:2714`, `:2720`) but never read by the loads (`sm70:2511-2544`,
  `:2862-2895`), so extent-constructed iterators do not predicate; the
  `pointer_offset` argument is also dropped. SM70 accumulator byte-offset
  overloads omit `frag` (`sm70:1365-1370`, `:1446-1451`).
- SM80 Matrix wrappers select `kThreads = is_same<Element,half_t> ? 64 : 32`
  (`sm80:2878`, `:3119`) under a template `Threads=32`, while
  `warp::WarpSize` reports 64 (`mma.h:51`) and `NUM_THREADS_PER_WARP` is 32.

### Architectural guards

- WMMA code exists only under `MCTLASS_ARCH_WMMA_ENABLED`
  (`wmma:41-798`), which `mctlass/arch/wmma.h:43-44` defines for
  `__MACA_ARCH__`. It is therefore enabled on MACA but uses `mxmaca::wmma`, a
  MACA toolchain namespace (no `nvcuda::wmma` fallback in this header).
- SM70 canonical classes contain `#if defined(__MACA_ARCH__) __syncthreads();
  #endif` (`sm70:2432-2434`, `:2783-2785`) — a MACA-only synchronisation side
  effect in a constructor.
- The Maca* iterators are guarded only by `static_assert` on element/layout
  size (e.g. precompute `:599-600`, `:2119-2120`, `:2566-2567`, `:3071-3072`,
  SDK `:3082-3083`), not by an arch macro. Instantiating them on a toolchain
  without `__lane_id` / `__builtin_mxc_byte_perm` / `mxmaca::wmma` fails.

### Public vs SDK differences (exact)

- `mma_tensor_op_tile_iterator.h`: SDK inserts
  `MmaTensorOpAccumulatorTileIterator<Shape_, double, RowMajor,
  GemmShape<16,16,4>, OpDelta_>` at SDK `:9338-9626` (template `:9339-9344`,
  class `:9345-9346`, `kThreads=64` `:9368`). Public has no real-`double` warp
  accumulator. SDK also comments out seven `printf` diagnostics (public
  `:6095`, `:6325`, `:6336`, `:7818`, `:8114`, `:8378`, `:8615`). Public lines
  from `:9338` onward are SDK `+289`.
- `mma_tensor_op_tile_precompute_iterator.h`: SDK adds
  `ConflictFreeCrosswise<64,...>` (SDK `:3047-3546`) and the
  `Congruous4x4Perm<64,16>` double class (SDK `:3962-4356`). Public `:3056`
  maps to SDK `:3568` (+512); the second insertion sits between public `:3440`
  and `:3451`, so public `:3470` maps to SDK `:4386` (+916) and public `:3376`
  is still in the +512 region.
- `mma_complex_tensor_op_tile_iterator_sm80.h`: only `printf` → comment at
  public `:941` and `:1115`.
- All other assigned headers (`sm70`, `sm80`, `sparse`, `wmma`, `access`,
  `simt`, `gaussian`) are identical between public and SDK.

## Public 2.20.2 vs SDK 2.10.0: dispatch and locator rules

- `default_mma.h` is not line-compatible: public 1,055 lines vs SDK 1,116. The
  SDK inserts the fp64 `DefaultMma` at SDK `:386-421`; public `:386-421` is the
  `tfloat32_t` entry. Public tf32 maps to SDK `:447-482`. Later public starts
  shift by +61: public `:455/:528/:607/:693/:761/:832/:890/:958/:1018` map to
  SDK `:516/:589/:668/:754/:822/:893/:951/:1019/:1079`, and mainloop lines
  follow the same shift (public `:484` -> SDK `:545`). Never cite public
  `:386-421` as `double` or SDK `:386-421` as tf32.
- `default_mma_core_sm80.h`: public 4,375 / SDK 4,870. The SDK adds four fp64
  16x16x4 Maca cores at SDK `:3863-3964`, `:4113-4218`, `:4499-4606`,
  `:4757-4864` (RM/RM, RM/CM, CM/CM, CM/RM). Shift map: public `:3870` ->
  SDK `:3989` (+119), public `:4130` -> SDK `:4373` (+243), public `:4262` ->
  SDK `:4631` (+369); public `:3073`/`:3205`/`:3345`/`:3485`/`:3616`/`:3744`
  precede the insertion and are unshifted. Public has two dead `#if 0` blocks
  (`:1338-1468`, `:3978-4106`); the SDK's second block is `:4221-4349`.
- `mma_multistage.h`: public 6,121 / SDK 6,157. The SDK adds fp64 clauses
  (+6 in S1, +24 in S6, +6 in S8) and rewrites seven S6 `arrive(64 + 3)` sites
  to `arrive(64)` (public `:4488, :4545, :4569, :4595, :4661, :4686, :4707` ->
  SDK `:4518, :4575, :4599, :4625, :4691, :4716, :4737`). SDK line offsets are
  +6 for S2-S6, +30 for S7 and +36 for S8.
- `mma_tensor_op_tile_iterator.h`: public 14,407 / SDK 14,696; the SDK inserts
  the double accumulator after public `:9337`, so public lines from `:9338`
  onward are SDK +289. Seven `printf` diagnostics are commented out in the SDK (public
  `:6095`, `:6325`, `:6336`, `:7818`, `:8114`, `:8378`, `:8615`). The Maca*
  multiplicand classes are otherwise byte-identical.
- `mma_tensor_op_tile_precompute_iterator.h`: public 4,959 content lines
  (`wc -l` 4,958; no final newline) vs SDK 5,875 content lines (`wc -l` 5,874);
  10 public specializations vs 12 SDK. Offsets are those in the table above.
- Lineage baseline for the s03 warp files: 17/17 are byte-identical between
  public and SDK 2.10.0. After normalizing `cutlass` -> `mctlass`, 10/17 are
  byte-identical to NVIDIA CUTLASS v2.10.0; only seven carry MetaX deltas
  (`default_mma_tensor_op.h` adds `PartitionsM/N`;
  `default_mma_tensor_op_sm80.h` changes float operands and adds a tf32 spec;
  `mma_simt_tile_iterator.h` flips two `#if 0` vector loads to `#if 1`;
  `mma_tensor_op_tile_iterator_sm70.h` changes two arch guards;
  `mma_tensor_op_tile_iterator_sm80.h` adds lane remaps, new int8/tf32 specs
  and 64-thread half wrappers; `mma_tensor_op_tile_iterator_wmma.h` moves
  32->64 threads and `nvcuda`->`mxmaca`; `mma_with_reduction_tensor_op.h` adds
  two unmatched `#endif`s). Defects in the ten unchanged files are inherited
  upstream, not MetaX regressions.

## SDK-only: `MacaMmaTensorOp` is the installed-SDK path

The public `MmaTensorOp` is not what the SDK MACA GEMM chain instantiates. The
SDK adds a separate class `MacaMmaTensorOp`
(`/opt/maca/include/mctlass/gemm/warp/maca_mma_tensor_op.h`) with **one
definition, zero specializations and an empty `operator()`** (`:246-250`). Its
public surface is `:142-251`: `IteratorA` `:198-201`, `IteratorB` `:204-207`,
`IteratorC` `:217-219`, `MmaIterations` `:225-228`, and the empty call operator.
It is selected by `MacaDefaultMmaTensorOp`
(`maca_default_mma_tensor_op.h:87-89`; policy built from `arch::Mma<
InstructionShape_, 32, ...>` at `:79-84`; header includes
`default_mma_tensor_op_sm80.h` at `:100`), which `DefaultMacaMmaCore` selects at
`maca_default_mma_core.h:160-162`. A warp tile outside the CTA core's exact
instruction shapes therefore compiles and produces no MMA. See
`api-mctlass-arch-mma` for the full two-track map and the `MacaMmaMultistage`
census. The helper converters in `maca_mma_tensor_op.h:36-107`
(`MacaConvertAndPack`) are used for operand packing; they do not touch the tile
iterators.

C550: family-inherited from C500 (same XCORE 1.0, `xcore1000` target); the
64-thread wave and all claims here are C500-verified, not C550-measured.

## Vendored trees: FlashMLA @ b246af19, flashattn @ 8f27984, McFlashInfer @ 4d23f89

Two more copies: FlashMLA `csrc/mctlass` at
`b246af19465084b1a97d4de480c3ea0c1b356e4c` and flashattn `csrc/mctlass` at
`8f279843ce18cb5c1c9e695267e28060d0b6273c`. The deep3 A3 pass reports them
code-identical across the 80 `gemm/{thread,threadblock,warp}` files (comment-only
deletions in 11 flashmla files), and flashattn code-identical to McFlashInfer
80/80; 79/80 are sha256-identical, the one difference
(`warp/mma_tensor_op_tile_iterator.h`) being two author comments. Public 2.20.2
differs in 30 of the 80 files and lacks five headers
(`api-mctlass-threadblock-mma`). Locators below are
`csrc/mctlass/include/mctlass/gemm/warp/...` in the named tree; they do not match
public 3d125cdd or SDK 3.8.2.6.

Warp width is 64, stated twice: `WarpSize<OperatorClass>::value = 64`
(`mma.h:50-51`, with `= 32` commented at `:50`) and `NumThreadsPerWarp = 64`
(`mctlass/mctlass.h:202-204`). The warp operators and factories still use 32:
`MmaTensorOp` `kThreadCount = 32` (`mma_tensor_op.h:215`), FastF32 `:251`,
complex `:345`, `:636`, `:947`, sparse `:147`, reduction `:142`; only
`MmaTensorOpWmma` uses 64 (`mma_tensor_op_wmma.h:137`). Default factories pass
the literal 32 as the `arch::Mma` thread parameter (`default_mma_tensor_op.h:101`,
`default_mma_with_reduction_tensor_op.h:74`).

The vendored `mma_tensor_op_tile_iterator.h` is the 10,135-line flashmla
(10,151-line flashattn) fork, not the 14,407-line public file, so the iterator
tables above do not apply. Its MACA replacements are scalar-load
implementations:

| Class (FlashMLA locators) | lines | kThreads | Trap |
|---|---|---|---|
| half_t `Congruous` MACA scalar | `:7041-7433` | 32 | comment "tested with InstructionShape_=<16,8,16> / <16,8,8>" `:7023-7027`; `load_with_pointer_offset` passes the raw offset as bytes `:7379` |
| half_t `Crosswise` MACA scalar | `:7455-7904` | 32 | `byte_offset_` added into an element row `:7829` |
| 64-thread `Congruous<64>` MACA scalar | `:8514-8813` | 64 | only `pointer_[0]` initialized `:8653`; `col` mixes `byte_offset_` `:8739` |
| 64-thread `Crosswise` MACA scalar | `:9303-9653` | 64 | `row` mixes `byte_offset_` `:9569` |
| `MacaColumnMajor...Congruous` wrapper | `:8837-9045` | declares 64 `:8868` | `load(frag,tile_offset)` empty no-op `:9001-9017` |
| `MacaRowMajor...Congruous` wrapper | `:9069-9274` | declares 64 `:9100` | empty no-op loads `:9230-9246` |
| `MacaColumnMajor...Crosswise` 32 wrapper | `:9680-9891` | declares 64 `:9714` | `load(tile_offset)` `assert(0)` `:9847-9865` |
| `MacaRowMajor...Crosswise` 32 wrapper | `:9918-10129` | declares 64 `:9952` | `assert(0)` `:10085-10103` |

The byte-vs-element traps are latent: `:7379` hands a pointer offset straight to
`load_with_byte_offset` (other classes multiply by `sizeof(Element)`), and
`:7829`, `:8739`, `:9569` add `byte_offset_` (bytes) into `row`/`col` element
coordinates. Whether `byte_offset_` is zero at the call sites reaching these
lines is untraced. Wrapper `load(tile_offset)` overloads are empty or
`assert(0)`, so a logical-offset load silently does nothing or aborts. Three
block-wide `__syncthreads()` calls sit inside warp-level loads
(flashmla `:1159`, `:1517`, `:3138`; flashattn `:3142`), and
`mma_simt_tile_iterator.h` store loops use `Iterations::kM/kN`
(`:263-267`, `:727-731`, `:978-982`) although `MatrixShape` exposes only
`kRow/kColumn/kCount` — both are traps if the paths are ever instantiated.

flashattn's sm80 iterator is smaller than public's: 2,958 vs 3,323 lines, with
generic Canonical `:1667-2094`, only the `tfloat32_t` Canonical `:2113-2467`,
and ColumnMajor/RowMajor wrappers `:2484-2708`/`:2726-2949`. The public int8
Canonical specialization has no vendored counterpart.

The vendored float accumulator classes load and store through different logical
coordinates. Load uses
`accum_m = mma_m*kM*OpDelta::kRow + row*kRowsPerTile`,
`accum_n = mma_n*kN*OpDelta::kColumn + col` (flashattn `:8096-8098`,
`:8387-8389`; `kRowsPerTile` 8 at `:7984`, 16 at `:8275`); store uses
`accum_m = ... + row*kElementsPerAccess + col`, `accum_n = ...`
(flashattn `:8163-8164`, `:8454-8455`). The formulas are not inverses when
`kElementsPerAccess != kRowsPerTile`. Recorded as an open contradiction, not a
proven bug: no numeric test exists. The code is dormant in FlashMLA/flashattn;
the McFlashInfer copy is instantiated by its grouped GEMM
(`include/flashinfer/cutlass_utils.cuh:31`;
`include/flashinfer/gemm/group_gemm.cuh:62-82`), where the accumulator mapping
remains untested.

Planar complex is broken in the vendored copies too: `mma_planar_complex.h`
never reads `A_in.imag`/`B_in.imag` (`:135-152`; self-assignments at `:141`,
`:152`), and `tile_iterator_planar_complex.h:213-214` writes `frag.real` twice
in the `(frag, tile_offset, pointer_offset)` overload, so the imaginary plane is
never loaded there.

### McFlashInfer `3rdparty/mcTlass` @ 4d23f89

Same 80-file thread/threadblock/warp copy as flashattn (above), so the iterator
and warp facts apply unchanged. Its device+kernel slice is a third lineage (21
identical / 51 changed / 20 added over 92 files). The warp/epilogue lane split is
mixed: `WarpSize` is 64 (`gemm/warp/mma.h:49-51`), but the epilogue declares
`kBlockThreads = 64 * WarpCount::kCount`
(`epilogue/threadblock/epilogue.h:181`) and redistributes with shfl-by-32 under
`if (__lane_id() < 32)` (`:436-469`); `default_thread_map_tensor_op.h:74` keeps
`kWarpSize=32` and `:88` sizes `kThreads = WarpCount::kCount * kWarpSize`;
`kThreads` is defined at `predicated_tile_iterator.h:93`, and the store guard
`threadIdx.x < kThreads` is at `:456`. Mixed-warp design; runtime semantics are
not proven. Locators in this subsection are McFlashInfer `3rdparty/mcTlass` @
`4d23f89` (root `.../McFlashInfer/3rdparty/mcTlass/include/mctlass/`).

## Constraints

- `PartitionsK/M/N` must divide the warp tile and match the CTA policy.
- `AccumulatorsInRowMajor` requires the epilogue/store layout to agree.
- Element types must have an `arch::Mma` specialization; FP8/INT4 paths are
  SDK-version-specific. Check the value gate too: a specialization whose body
  is gated out compiles and does nothing (`api-mctlass-arch-mma`).
- Sparse MMA and `ldmatrix` are disabled on MACA; see the disabled-path table
  in `api-mctlass-arch-mma`.
- The number of registers per thread is determined by fragment sizes; large warp
  tiles plus high stage counts cause spills (see `pattern-register-pressure`).

## Evidence locators

- Public snapshot root:
  `https://github.com/MetaX-MACA/mcTlass/blob/3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d/include/mctlass/gemm/warp/`
- `mma_tensor_op_tile_iterator.h` (public 14,407 lines; SDK 14,696):
  primary `:65-85`; NVIDIA Congruous `:95-483`; Crosswise `:2062-2610`;
  accumulator generic `:4787-5081`; SDK-only double `:9338-9626`;
  Maca Congruous 64 `:9361-9738`; Maca Crosswise 64 `:10255-10634`;
  Maca 4x4Perm 64 `:13031-13396`.
- `mma_tensor_op_tile_precompute_iterator.h` (public 4,959 content lines,
  `wc -l` 4,958 because the final line has no newline; SDK 5,875 content lines,
  `wc -l` 5,874; 10 public vs 12 SDK specializations): generic Maca Crosswise
  `:83-554`; SDK-only CF64
  `:3047-3546` (SDK); SDK-only double 4x4Perm `:3962-4356` (SDK).
- `mma_tensor_op_tile_iterator_sm70.h` (3,106): Volta classes `:85-3098`;
  canonical `:2282-2962`.
- `mma_tensor_op_tile_iterator_sm80.h` (3,323): 64b bases `:70-1161`;
  canonical `:1667-2833`; Matrix wrappers `:2850-3314`.
- `mma_complex_tensor_op_tile_iterator_sm80.h` (2,669): 128b `:84-359`;
  planar accumulator `:831-1170`; Crosswise128x4 `:1197-1479`;
  complex<float> 64b `:1962-2277`, `:2304-2663`.
- `mma_gaussian_complex_tensor_op_tile_iterator_sm80.h` (395):
  `:83-386`.
- `mma_simt_tile_iterator.h` (1,892): A `:98-542`; B `:562-1004`;
  C `:1020-1429`; interleaved `:1451-1886`.
- `mma_tensor_op_tile_access_iterator.h` (362): `:68-352`.
- `mma_tensor_op_tile_iterator_sparse.h` (380): `:64-374`.
- `mma_tensor_op_tile_iterator_wmma.h` (800): A `:91-323`; B `:335-568`;
  accumulator `:595-790`.
- SDK-only `MacaMmaTensorOp`: `/opt/maca/include/mctlass/gemm/warp/maca_mma_tensor_op.h:142-251`;
  `maca_default_mma_tensor_op.h:78-90`.
- MACA-live layout gate: `/opt/maca/include/mctlass/gemm/kernel/gemm_universal.h:703-742`;
  default core selection: `gemm/threadblock/maca_default_mma_core.h:160-162`.
- Vendored roots (section "Vendored trees"):
  `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/mctlass/include/mctlass/gemm/warp/`
  @ `b246af19`; `/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/mctlass/include/mctlass/gemm/warp/`
  @ `8f27984`; `/mnt2/kezengxiang/inference/kerenl/McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm/warp/`
  @ `4d23f89`.
- 64-thread evidence:
  `https://github.com/MetaX-MACA/FlashMLA/blob/b246af19465084b1a97d4de480c3ea0c1b356e4c/csrc/flash_kernel/kernel_traits.h`

## Verbatim anchor

SDK `mma_tensor_op_tile_precompute_iterator.h:246-258` (MACA precompute model;
public `:246-258` is identical):

```cpp
  MCTLASS_DEVICE
  void pre_compute_pointer_row_major(int warp_idx_m = 0, int tile_k = 0){

    auto org_pointer = pointer_;
    auto org_byte_offset = byte_offset_;

    const int warp_id = threadIdx.x / 64;
    pre_pointers_[0] = pointer_ + (warp_id % 4) * 256; // 256x128x32 -> 64x64x32
    pre_pointers_[1] = pointer_ + (warp_id % 4) * 256;

    add_tile_offset({0, PartitionsM});
    pre_pointers_[2] = pointer_ + (warp_id % 4) * 256;
    pre_pointers_[3] = pointer_ + (warp_id % 4) * 256;
```

This hard-codes a 64-thread wave and a 4-section, 256-`AccessType` shared-memory
stride; both are MACA/C500 layout assumptions, not CUTLASS invariants.

## Evidence

- `sdk-maca-3-8-2-6` (header).
- `repo-mctlass-readme-mx` (same lineage).
- `repo-flashmla-kernel-traits` (64-thread consumer layout).

## Related

`api-mctlass-threadblock-mma`, `api-mctlass-arch-mma`, `api-mctlass-layout`,
`technique-wave-reduction`.

## mcTlass warp MMA policy and conversion catalog

### Catalog constraints

- MmaTensorOp/FastF32/complex/sparse/reduction/Volta fragment math is sized for kThreadCount=32, but mctlass::gemm::warp::WarpSize reports 64; never use one constant to size the other.
- Every `arch::Mma`-based DefaultMma* factory passes the literal 32 as the arch thread parameter and `MatrixShape<1,1>` as OpDelta (`DefaultMmaTensorOpWmma` uses `arch::Wmma` instead); the warp tile and the hardware wave are different concepts.
- MmaTensorOp::operator() assigns D=C before the mma loop; D and C must alias for in-place accumulation, and the frontHalf/laterHalf methods must be called with the same aliased accumulator.
- MmaTensorOp::transform's compiled branch converts B in one piece and A in two halves; the float->fp16/bf16 ConvertAndPack specializations swap element pairs, the same-type specialization does not.
- SparseMmaTensorOp and LayernormScaleBiasTransform are runtime traps: their live bodies call assert(0).
- No stochastic rounding path exists in either tree; FloatRoundStyle has seven deterministic modes, and PreferredRoundingMode defaults to round_to_nearest, with tf32/float mapped to round_half_ulp_truncate.
- mma_with_reduction_tensor_op.h has unbalanced preprocessor directives; any translation unit that includes it fails preprocessing.

This catalog covers the warp-level policy structs, warp MMA classes, default-factory
chains, fragment iterators and numeric conversion functors in
`include/mctlass/gemm/warp/`. `MmaTensorOp` itself is documented above;
`api-mctlass-arch-mma` owns the `arch::Mma` instructions.

Tree roots: public = `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/`,
SDK = `/opt/maca/include/`. All paths below are relative to those roots.
Unless a row says `SDK-only` or `differs`, the policy/class headers catalogued
here are byte-identical between the trees. The three warp-header exceptions are
`layernorm_scale_bias_transform.h`, `mma_complex_tensor_op_tile_iterator_sm80.h`
and `mma_tensor_op_tile_precompute_iterator.h`; the per-file details are on
`api-mctlass-warp-mma`.

## Line-level map

### Policies and dispatch

| Symbol | path:line | Tree | Role |
|---|---|---|---|
| `WarpSize<OperatorClass>` | `mctlass/gemm/warp/mma.h:48-52` | public=SDK | Returns `value = 64` for every operator class; the inherited `32` is commented out at `:50`. |
| `MmaTensorOpPolicy<Operator_, OpDelta_>` | `mctlass/gemm/warp/mma_tensor_op_policy.h:50-59` | public=SDK | `Operator` `:56`, `OpDelta` `:57`, `MmaShape = typename Operator::Shape` `:58`; no validation of the operator concept. |
| `MmaSimtPolicy<WarpShape_, LaneLayout_, LaneMmaShape_>` | `mctlass/gemm/warp/mma_simt_policy.h:47-63` | public=SDK | Aliases `:53-56`; `get_lane_layout()` returns `LaneLayout::packed({WarpShape::kRow, WarpShape::kColumn})` `:59-62`. |
| `DefaultMmaTensorOp` primary | `mctlass/gemm/warp/default_mma_tensor_op.h:46-74` | public=SDK | Declaration only; an unsupported type/shape/layout combination is an incomplete type at instantiation. |
| `DefaultMmaTensorOp` generic tensor-op spec | `default_mma_tensor_op.h:107-119` | public=SDK | Builds `Policy = MmaTensorOpPolicy<arch::Mma<InstructionShape_, 32, ElementA, RowMajor, ElementB, ColumnMajor, ElementC, RowMajor, Operator_>, MatrixShape<1,1>>` `:108-113`; `Type = MmaTensorOp<...>` `:116-118`. |
| `DefaultMmaTensorOp` sm80 specializations | `default_mma_tensor_op_sm80.h:67-269` | public=SDK | FastBF16 16x8x8 `:67-92`, FastF16 16x8x8 `:111-136`, float/OpMultiplyAdd `:157-181`, tfloat32 16x16x8 `:200-224`, FastF32 `:245-269`; includes complex tile iterator at `:279`. |
| `DefaultMmaTensorOp` 13-parameter form | `default_mma_tensor_op.h:46-74`, `:107-119` | public=SDK | Appends `PartitionsM=1, PartitionsN=1` (`:66-73`) and forwards them to `MmaTensorOp` (`:116-118`). No `default_mma_tensor_op_sm80.h` specialization names them (all stop at `AccumulatorsInRowMajor`), so a non-default M/N selects the declared-only primary. CUTLASS 2.10/2.11 have 11 parameters. |
| Public 2.20.2 Maca wiring | `default_mma_core_sm80.h:3870-3975` (Smem `:3928-3932`, `DefaultMmaTensorOp` `:3968`); `gemm_universal.h:703-742` | public only | Live Maca cores build Maca Smem layouts and instantiate the public `DefaultMmaTensorOp`; the textual copies inside `#if 0` `:1338-1468`/`:3978-4106` are dead. Public has zero `MacaMmaTensorOp`/`MacaDefaultMmaCore` occurrences; the SDK shim is `MacaDefaultMmaTensorOp` (`SDK:maca_default_mma_tensor_op.h:87-89`) -> `MacaMmaTensorOp` (`SDK:maca_mma_tensor_op.h:190`, empty `operator()` `:247`). |
| `DefaultMmaComplexTensorOp` dispatch constraints | `default_mma_complex_tensor_op.h:102-471` | public=SDK | The `complex<float>` FastBF16 (`:300-340`) and FastF16 (`:364-404`) branches both dispatch to `MmaComplexTensorOp<complex<float>>`, whose transform hard-codes `round_half_ulp_trunc_dntz` (`mma_complex_tensor_op.h:820-821`). That rounding exists only for `tfloat32_t` (`numeric_conversion.h:633`); half/bf16 fall back to the generic `NumericConverter` `static_cast` (`numeric_conversion.h:66-87`). The BF16 16x8x8 arch op is `#if 0` + `MCTLASS_NOT_IMPLEMENTED()` (`arch/mma_sm80.h:107`, `:128`). The Gaussian branch is consistent only with the f64 8x8x4 instruction. |
| `DefaultSparseMmaTensorOp` double-disable | `default_mma_sparse_tensor_op.h:92-157`; `mma_sparse_tensor_op.h:255-330`; `arch/mma_sparse_sm80.h:51` | public=SDK | `arch::SparseMma` support is inside `#if 0 //mctlass not support sparse mma` (`arch/mma_sparse_sm80.h:51`); `SparseMmaTensorOp::operator()`/`transform()` are also `#if 0` with only `assert(0)` (`mma_sparse_tensor_op.h:293`, `:330`). The factory yields a type only. |
| `DefaultMmaComplexTensorOp` | `default_mma_complex_tensor_op.h:49-72` | public=SDK | Six specializations: complex<T>/OpMultiplyAddComplex `:102-141`, Gaussian `:172-211`, complex<float>/OpMultiplyAddComplex `:236-276`, FastBF16 `:300-340`, FastF16 `:364-404`, ComplexFastF32 `:431-471`. |
| `DefaultSparseMmaTensorOp` | `default_mma_sparse_tensor_op.h:46-157` | public=SDK | float/TF32 spec `:92-116`, generic spec `:145-157`; both use `arch::SparseMma<InstructionShape_, 32, ...>`. |
| `DefaultMmaTensorOpWmma` | `default_mma_wmma_tensor_op.h:50-122` | public=SDK | Guarded by `MCTLASS_ARCH_WMMA_ENABLED` `:39`/`:130`; policy is `arch::Wmma<InstructionShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, Operator_>` `:99-109`. |
| `DefaultMmaWithReductionTensorOp` | `default_mma_with_reduction_tensor_op.h:70-82` | public=SDK | Factory for K-reduction GEMM; `Type` at `:79-81` is arity-mismatched (see failure modes). |
| `MacaDefaultMmaTensorOp` | `/opt/maca/include/mctlass/gemm/warp/maca_default_mma_tensor_op.h:17-90` | SDK-only | Same shape as `DefaultMmaTensorOp`, but `Type = MacaMmaTensorOp<...>` `:87-89`; included by `maca_default_mma_core.h:160-163`. |

### Warp MMA classes

| Symbol | path:line | Tree | Role |
|---|---|---|---|
| `MmaTensorOp<Shape_, EA, LA, EB, LB, EC, LC, Policy_, PartitionsK_=1, AccumulatorsInRowMajor=false, PartitionsM_=1, PartitionsN_=1>` | `mma_tensor_op.h:142-737` | public=SDK | Tensor-op warp MMA. `kThreadCount=32` `:220`; `ArchMmaOperator=Policy::Operator` `:199`; `InstructionShape=ArchMmaOperator::Shape` `:211`. |
| `MmaTensorOp::IteratorA/B/C`, fragments | `mma_tensor_op.h:228-259` | public=SDK | `FragmentA = IteratorA::Fragment` `:234`; `TransformedFragmentA = Array<ArchMmaOperator::ElementA, FragmentA::kElements>` `:237-238`; B analog `:247-251`; `FragmentC = IteratorC::Fragment` `:259`; `MmaIterations` is ceil-divided `:262-265`. |
| `MmaTensorOp::operator()` | `mma_tensor_op.h:283-369` | public=SDK | `D=C` `:295`; CUTLASS serpentine is `#if 0` `:302`; compiled `__MACA_ARCH__` serpentine (m outer, n inner, A reused) `:334-365`; `#else assert(0)` `:366-368`. |
| `frontHalfMma` / `frontHalfFrontMma` / `frontHalfLaterMma` / `laterHalfFrontMma` / `laterHalfLaterMma` / `laterHalfMma` | `mma_tensor_op.h:372-681` | public=SDK | Six quadrant/row-half variants; each re-does `D=C` and loops over half of `MmaIterations`. All six are called from `mma_multistage.h` with `accum` as both D and C. |
| `MmaTensorOp::transform` | `mma_tensor_op.h:684-736` | public=SDK | `kRoundA/B = PreferredRoundingMode<ArchElement, Element>::kRound` `:691-696`; CUTLASS split is `#if 0` `:698`; compiled branch `:716-732` converts B whole with `NumericArrayConverter` and A in two halves with `ConvertAndPack`; `#else assert(0)` `:733-735`. |
| `detail::ConvertAndPack<T,S,N,Round>` | `mma_tensor_op.h:68-79` | public=SDK | Generic: delegates to `NumericArrayConverter<T,S,N,Round>`. |
| `ConvertAndPack<T,T,N,Round>` | `mma_tensor_op.h:81-88` | public=SDK | Identity, no reorder. |
| `ConvertAndPack<bfloat16_t,float,N,Round>` | `mma_tensor_op.h:90-109` | public=SDK | Reorders adjacent float pairs (`idx = ((i<<1)&2) or ((i>>1)&1) or (i&~3)`) `:103` before conversion. |
| `ConvertAndPack<half_t,float,N,Round>` | `mma_tensor_op.h:111-130` | public=SDK | Same pair reorder (`:124`). |
| `FastF32<RoundBigA_,RoundSmallA_,RoundBigB_=BigA,RoundSmallB_=SmallA,Precision_=k3xTF32>` | `mma_tensor_op_fast_f32.h:71-92` | public=SDK | Carries the four rounding styles and `TensorFloat32Op` (`k3xTF32`, `k4xTF32`) `:66-69`, `:87-91`. |
| `detail::ConvertAndPackAccurateF32<N,RoundBig,RoundSmall>` | `mma_tensor_op_fast_f32.h:97-142` | public=SDK | Uses `NumericConverterFastF32<RoundBig,RoundSmall>` `:109`; `kBigIndex=0`, `kSmallIndex=1` `:121-122`; writes `dst_big[i]`, `dst_small[i]` `:138-139`. |
| `MmaTensorOpFastF32<...float...>` | `mma_tensor_op_fast_f32.h:197-463` | public=SDK | float-only specialization; `MathOperator=OpMultiplyAddFastF32` `:233`; `kThreadCount=32` `:251`; `MmaFastF32` = big RZ, small half-ulp-truncate, k3xTF32 `:260-266`; transformed fragments are 2x `:286-287`, `:309-310`. The class takes no `FastF32` template parameter, so the fourth `smallA*smallB` MMA at `:372-373` is compile-time unreachable. |
| `MmaTensorOpFastF32::operator()` | `mma_tensor_op_fast_f32.h:350-374` | public=SDK | Runs small*big `:366`, big*small `:368`, big*big `:370`, plus small*small only for `k4xTF32` `:372-373`. |
| `MmaTensorOpFastF32::transform` | `mma_tensor_op_fast_f32.h:427-462` | public=SDK | B whole into `[big,small]` `:445-448`; A in halves into `[A0big,A1big,A0small,A1small]` `:450-458`; `#else assert(0)` `:459-461`. |
| `MmaComplexTensorOp` primary / general spec | `mma_complex_tensor_op.h:232-541` | public=SDK | `complex<RealElementA/B/C>`; `kThreadCount=32` `:343`; iterators hardcode 32 threads and `PartitionsK=1` `:348-357`, `:366-375`; operand static_asserts require one element per instruction `:445-451`; four real mmas per complex product `:455-530`; `transform` is a no-op `:535-540`. |
| `MmaComplexTensorOp<complex<float>>` | `mma_complex_tensor_op.h:552-847` | public=SDK | 1688 TF32 path; static_assert `InstructionShape == GemmShape<16,8,8>` `:735-736`, A operand 4 / B operand 2 `:738-744`; transform uses `round_half_ulp_trunc_dntz` `:820-821` and `UnpackComplexConvertAndPackForMma` with `MatrixShape<2,2>`/`<2,1>` `:823-841`. |
| `detail::UnpackComplexConvertAndPackForMma` | `mma_complex_tensor_op.h:69-227` | public=SDK | A spec `:89-157` (ColumnMajor source, `kLdm = MmaIterations::kRow * MmaOperandShape::kRow` `:122`); B spec `:160-227` (RowMajor source, `kLdm = MmaIterations::kColumn * MmaOperandShape::kColumn` `:193`); conjugation negates only the imaginary slot `:151`, `:222`. |
| `MmaComplexTensorOpFastF32<complex<float>>` | `mma_complex_tensor_op_fast_f32.h:308-655` | public=SDK | 3x/4x TF32 complex; `kThreadCount=32` `:394`; `ComplexFastF32` `:401-407`; 4x transformed fragments `:433-434`, `:459-460`; same 16x8x8 and 4/2 static_asserts `:499-508`; three complex mmas `:547-551`, optional fourth `:553-554`. |
| `detail::UnpackComplexConvertAndPackForMmaFastF32` | `mma_complex_tensor_op_fast_f32.h:69-268` | public=SDK | A spec `:91-178`; B spec `:181-268`; big/small destination blocks offset by `MmaIterations::kRow*2` `:146-147` and `MmaIterations::kColumn*2` `:236-237`. |
| `MmaGaussianComplexTensorOp<complex<T>>` | `mma_gaussian_complex_tensor_op.h:119-358` | public=SDK | Three-part Gauss trick: `(a.r+a.i)*b.r` `:294-309`, `-a.r*(b.r-b.i)` `:312-327`, `a.i*(b.r+b.i)` `:330-345`; `FragmentC` is 3x `:244-246`; `transform` no-op `:350-357`. |
| `MmaSimt<Shape_,...,Policy_,PartitionsK=1,TransformA=kNone,TransformB=kNone>` | `mma_simt.h:58-258` | public=SDK | SIMT fallback; `ArchTag=arch::Sm50` hardcoded `:114`; `ThreadLayoutA/B` strip `*Interleaved<4>` to row/column `:123-135`; `use_dp4a` requires int8 A and B plus interleaved4 A `:137-140`; `InstructionShape=GemmShape<1,1,use_dp4a?4:1>` `:167`. |
| `MmaSimt::operator()` / `transform` | `mma_simt.h:229-257` | public=SDK | `group_idx=0` is an unused parameter `:233`; conjugate transforms `:237-245`; `transform` is a TODO no-op `:252-257`. |
| `MmaTensorOpWmma<...>` | `mma_tensor_op_wmma.h:67-214` | public=SDK | WMMA path; `OperatorClass=arch::OpClassWmmaTensorOp` `:134`; `kThreadCount=64` `:137`; no `transform()` method; `operator()` loops n outer, m inner and calls `wmma(D[m*kColumn+n], A[m], B[n], C[...])` `:204-212`. |
| `SparseMmaTensorOp<...>` | `mma_sparse_tensor_op.h:69-333` | public=SDK | `Base = MmaTensorOp<...>` `:121-123`; sparse metadata `kSparse` `:153`, `kMetaSizeInBits` `:156`, `kMaxID2` `:159`, `ElementE` `:162-164`, `kInterleaved=2` `:171`, `LayoutE=ColumnMajor` `:174`; `operator()` and `transform()` are entirely `#if 0 //mcTlass not support sparse` `:255`, `:303`, leaving `assert(0)` `:293`, `:330`. |
| `MmaWithReductionTensorOp<Shape_,...,Policy_,bool ReduceKForA_,PartitionsK_=1,...>` | `mma_with_reduction_tensor_op.h:67-445` | public=SDK | fp16/bf16-only `:149-155`, 16x8x16-only `:157-159`, column-major-only `:161-162`; `FragmentReduction = Array<ElementC, kReduceKForA ? Shape::kM/8 : Shape::kN/8>` `:206`; reduction updates `:261-307` (B) and `:310-382` (A). |
| `DefaultMmaWithReductionTensorOp::Type` arity shift | `default_mma_with_reduction_tensor_op.h:79-81`; `mma_with_reduction_tensor_op.h:85-90` | public=SDK | The op declares `bool ReduceKForA_` before `int PartitionsK_` and `bool AccumulatorsInRowMajor`, so the factory's `PartitionsK` binds to `ReduceKForA_`, its `AccumulatorsInRowMajor` binds to `PartitionsK_`, and the op's own `AccumulatorsInRowMajor` stays default-false. The header's preprocessor is also unbalanced (see failure modes). |
| `MmaVoltaTensorOp<...>` | `mma_tensor_op_sm70.h:63-274` | public=SDK | "work in progress" `:35`; `ArchTag=arch::Sm70` hardcoded `:113`; `kThreadCount=32` `:131`; `InterleavedTileShape=GemmShape<32,32,4>` `:134`; static_asserts `:136-138`, `:189-192`; unused/uninitialized `reorder_B_` `:205`; no `transform()`. |
| `MmaPlanarComplex<Operator_,TransformA,TransformB>` | `mma_planar_complex.h:55-174` | public=SDK | Wraps a real warp MMA; planar fragments `:79-99`; four real mmas `:162-172`; see failure modes for the uninitialized imaginary fragments. |
| `MmaPlanarComplex` image planes | `mma_planar_complex.h:134-153`; `tile_iterator_planar_complex.h:213-214` | public=SDK | Byte-identical to CUTLASS 2.10/2.11. `operator()` copies `A_in.real`/`B_in.real` but never assigns `.imag` (`:134-153`); the planar tile iterator's 3-arg load writes `frag.real` twice instead of `frag.imag` (`:213-214`). Inherited, not a MetaX regression. |
| `MacaMmaTensorOp<...>` | `/opt/maca/include/mctlass/gemm/warp/maca_mma_tensor_op.h:112-251` | SDK-only | Type-only shim: iterators A/B/C but only `FragmentB`/`FragmentC` `:198-222`; no `FragmentA`/`TransformedFragmentA`; `void operator()()` with an empty body `:246-250`. |
| `detail::MacaConvertAndPack<...>` | `maca_mma_tensor_op.h:38-100` | SDK-only | Copy of `detail::ConvertAndPack` with the same pair reorder; never called by `MacaMmaTensorOp`. |

### Fragment iterator and elementwise transforms

| Symbol | path:line | Tree | Role |
|---|---|---|---|
| `MmaTensorOpFragmentIterator` primary | `mma_tensor_op_fragment_iterator.h:31-48` | public=SDK | Declared for a `Layout_`; only ColumnMajor and RowMajor are specialized. |
| ColumnMajor spec | `mma_tensor_op_fragment_iterator.h:53-268` | public=SDK | `kThreads=32` `:98`; static_asserts `:101-118`; `Fragment=Array<Element,Shape::kCount/32>` `:147`; `ScaleBiasFragment=Array<ElementCompute,InstructionShape::kM*InstructionShape::kK/32>` `:156`; `load` asserts `output_op.is_source_needed()==false` `:216-217`; second overload applies per-column scale/bias `:239-264`. |
| RowMajor spec | `mma_tensor_op_fragment_iterator.h:272-520` | public=SDK | `kThreads=32` `:317`; tile constants 8x16 `:341-344`; `set_index` exists only here `:441-444`; offset arithmetic `:460-465` and `:495-500`; same beta-zero assert `:450-451`, `:483-484`. |
| `LayernormScaleBiasTransform` | `layernorm_scale_bias_transform.h:66-134` | public (SDK differs) | `MmaElements=2`, 2x2 mma geometry `:71-79`; `transform` `:85-115` has the `fma.rn.f16x2` asm behind `#if 0` `:91`; live branch prints (public `:112`) or comments the print (SDK `:112`) then `assert(0)` `:113`. |
| `SoftmaxScaleBiasTransform` | `softmax_scale_bias_transform.h:66-109` | public=SDK | `__half2`-based: `h2exp(x - norm_sum[0]) * norm_sum[1]` `:87-93`; `operator()` applies it per 2-element operand `:96-108`. |
| `ScaleBiasTileIterator` | `scale_bias_tile_iterator.h:65-80` primary; pitch-linear `:91-347`; RowMajor `:358-566` | public=SDK | Only 32-thread specializations. Pitch-linear `load` uses `arch::ldsm<RowMajor,4>` `:280-281`; `operator--` is `assert(0)` `:232-233`. RowMajor delegates to a pitch-linear Base `:403-408`, calls a `Base::add_tile_offset_negative` the Base does not define `:453-458`, and its 3-arg `load_with_byte_offset` uses `.strided()/.contiguous()` on `MatrixCoord` `:543-553`. Consumers are the fused conv/layernorm kernels only. |

### Conversion and rounding

| Symbol | path:line | Tree | Role |
|---|---|---|---|
| `FloatRoundStyle` | `mctlass/numeric_conversion.h:54-62` | public=SDK | `round_indeterminate`, `round_toward_zero`, `round_to_nearest`, `round_toward_infinity`, `round_toward_neg_infinity`, `round_half_ulp_truncate`, `round_half_ulp_trunc_dntz`; no stochastic mode. |
| `NumericConverter<T,S,Round>` | `numeric_conversion.h:66-87` | public=SDK | Generic `static_cast`; used by every generic array conversion. |
| float->int32/int8 MACA/RNE/RZ | `numeric_conversion.h:95-302` | public=SDK | `__MACA_ARCH__` branches use `__float2int_rn/rz` when `USE_BUILTIN` is defined, otherwise `roundf`/`fmod` logic; host branches use `std::nearbyint` plus saturation for int8. |
| `NumericConverter<half_t,float,...>` | `numeric_conversion.h:334-445` | public=SDK | float<-half `:335-354`; half<-float RNE `:357-376`; half<-float RZ `:379-445` (uses `__float2half_rz` under `USE_BUILTIN && __MACA_ARCH__` `:390-391`, else a bit-level truncating path; the comment at `:393` says nearest-even but no round bit is added). |
| `NumericConverter<bfloat16_t,float,...>` | `numeric_conversion.h:453-539` | public=SDK | RNE via `static_cast<bfloat16_t>` `:473-488`; `round_half_ulp_truncate` adds `0x8000` then truncates `:490-518`; RZ truncates `:520-539`. |
| `NumericConverter<tfloat32_t,float,...>` | `numeric_conversion.h:547-671` | public=SDK | RNE bit-level at bit 13 `:567-611`; half-ulp-truncate `:613-628`; `round_half_ulp_trunc_dntz` computes `d = s & 0xff800000; z = d/(1<<11)+s` `:632-653`; RZ masks `0xffffe000` `:655-671`. |
| `NumericConverterFastF32<RoundBig,RoundSmall>` | `numeric_conversion.h:678-714` | public=SDK | Returns `Array<tfloat32_t,2>`; `result[0]=convert_big(source)`, `result[1]=convert_small(source - float(result[0]))` `:694-707`. |
| `NumericArrayConverter<T,S,N,Round,Transform>` | `numeric_conversion.h:756-1048` | public=SDK | Element-wise `:773-795`; same-type fast path `:798-827`; half pair `:833-890`; half N `:895-973`; SDK-only bf16 vector paths under `__MACA_ARCH__` `:978-1050`. |
| int8/int4 packed converters | `numeric_conversion.h:1055-1496` | public=SDK | Guarded by `__MACA_ARCH__ && __CUDACC_VER_MAJOR__ > 10` `:1055-1057`; inside, the int8/int32 packed paths contain `printf` plus an uninitialized `out` `:1105-1107`, `:1230-1232`, and int4 is entirely `#if 0 //mcTlass not support int4b_t` `:1350-1496`. |
| `FastNumericArrayConverter` | `numeric_conversion.h:1503-1649` | public=SDK | Approximate fast paths; float<-int magic constant `:1535`; int8<-float uses `__byte_perm`/`__byte_perm_maca` `:1586-1613`. |
| `PreferredRoundingMode<T,S>` | `numeric_conversion.h:1653-1663` | public=SDK | Default `round_to_nearest` `:1655-1657`; `PreferredRoundingMode<tfloat32_t,float>` is `round_half_ulp_truncate` `:1660-1663`. |
| `NumericArrayConverter<half_t,int8_t,N>` | `/opt/maca/include/mctlass/numeric_conversion.h:1050-1075` | SDK-only | Converts each int8 through `__half(...)`; absent from the public snapshot. |
| `maca_bfloat16` array converters | `/opt/maca/include/mctlass/numeric_conversion.h:1679-1740` | SDK-only | `CVT_F32X2_TO_BF16X2` `:1679-1683`; `__MACA_ARCH__ == 1000` byte-perm path `:1697-1701`; `1500/1600` use `__builtin_mxc_cvt_f32tobf16` `:1707-1710`; N=2 uses `_fast` `:1734`. |
| `functional.h` scalar/array functors | `mctlass/functional.h:50-2248` | public=SDK (SDK adds functors) | `absolute_value_op` `:50-56`, `plus` `:58-65`, `minus` `:67-74`, `multiplies` `:76-83`, `divides` `:187-194`, `negate` `:197-203`, `conjugate` `:313-319`, `conjugate<complex<T>>` `:472-478`, `conjugate<Array<T,N>>` `:480-494`, array `negate` `:873-889`, array `multiply_add` `:891-936`, half_t array `plus` `:994-1093`, half_t array `negate` `:1410-1441`, bfloat16_t array `multiply_add` `:2039-2248`. Scalar `multiply_add` is `C(a)*C(b)+c`, not an FMA (`:275-282`). SDK adds `relu_backward` `:259`, `maca_multiplies` `:2292`, `maca_multiply_add` `:2302`, and `__builtin_mxc_pk_fma_f32` specializations `:2472-3080`. |
| `numeric_types.h` | `mctlass/numeric_types.h:44-94` | public (SDK differs) | `sizeof_bits` `:44-47`, `bin1_t` `:56`, `v4i` `:82` (`using` in SDK, `typedef` in public), includes half/bfloat16/tfloat32 `:90-94`; SDK additionally includes `float8.h` at `:95`. |
| `half_t::convert(float)` | `mctlass/half.h:212-216` | public/SDK (logic same; SDK adds fp8 ctors) | Under `__MACA_ARCH__` returns `half_t(__float2half(flt))`; constructor at `:393-395` calls it. |
| `bfloat16_t::convert(float)` / `bfloat16_t(float)` | `mctlass/bfloat16.h:77-79`, `:246-283` | public (SDK differs at `:156` only) | `convert` uses `__float2bfloat16` on MACA; the explicit constructor implements a software RNE bit path (its `cvt.rn.bf16.f32` asm is `#if 0` `:251-252`). |
| FP8 types and conversions | `/opt/maca/include/mctlass/float8.h` | SDK-only | `MACA_FP8_ENABLED` and `MACA_PTX_FP8_CVT_ENABLED` are both defined inside `#if 0` `:39-46`, so `from_float`/`from_half`/`to_float` use the software satfinite RNE path `:388-440`; `float8_base::convert_float_to_fp8` `:195-298` saturates to `FP8_MAX_FLT` (E4M3 `0x7e`, E5M2 `0x7b`) and maps NaN to `0x7f` `:212-231`. The public snapshot has no `float8.h`. |

## Vendored trees: FlashMLA @ b246af19, flashattn @ 8f27984, McFlashInfer @ 4d23f89

The deep3 A3 pass reports the vendor copies of this directory code-identical
across FlashMLA (`b246af19465084b1a97d4de480c3ea0c1b356e4c`), flashattn
(`8f279843ce18cb5c1c9e695267e28060d0b6273c`) and McFlashInfer over the 80
`gemm/{thread,threadblock,warp}` files: flashattn == McFlashInfer in 80/80, of
which 79/80 are sha256-identical (the one difference,
`warp/mma_tensor_op_tile_iterator.h`, is two author comments), and FlashMLA
differs only by comment deletions in 11 files.
Public 2.20.2 differs in 30 files and lacks `default_ell_mma.h`,
`ell_mma_multistage.h`, `ell_mma_pipelined.h`, `index_remat.h` and
`threadblock_swizzle_streamk.h`. Locators below are
`csrc/mctlass/include/mctlass/gemm/warp/...` in the named tree; they do not
match public 3d125cdd or SDK 3.8.2.6.

| Symbol | Vendor locator | Delta at the pin |
|---|---|---|
| `WarpSize` | flashmla `mma.h:50-51` | 64; the 32 assignment is commented at `:50` |
| `NumThreadsPerWarp` | flashmla `mctlass.h:202-204` | 64; `NumThreadsPerHalfWarp` is 32 |
| `MmaTensorOp` | flashmla `mma_tensor_op.h:215` | `kThreadCount=32`; operator is generic `#if 0` `:297` + MACA serpentine `:330-363` + `assert(0)` `:363`; transform `#if 0` `:382` / MACA `:400-418` |
| `DefaultMmaTensorOp` | flashmla `default_mma_tensor_op.h:101` | `arch::Mma<InstructionShape_, 32, ...>` |
| `DefaultMmaWithReductionTensorOp` | flashmla `default_mma_with_reduction_tensor_op.h:74` | `arch::Mma<..., 32, ...>` while `WarpSize` is 64 |
| `MmaTensorOpFastF32` | flashattn `mma_tensor_op_fast_f32.h` | 471 lines; `kThreadCount=32` `:251`; hard-coded k3xTF32 `:260-266`; ceil-divided `MmaIterations` `:329-332`; k4 branch dead `:372-373`; A two half-fragments vs B one pair `:445-458`; MACA-only bodies `:385-422`, `:433-461`; IteratorB `OpDelta::kRow` `:300` |
| `MmaGaussianComplexTensorOp` | flashattn `mma_gaussian_complex_tensor_op.h` | 643 lines; class heads `:119`, `:384`; `kThreadCount=32` `:178`, `:444`; three-part Gauss math; `transform()` no-op `:351-356`, `:628-632`; reached from `default_mma_complex_tensor_op.h:183-200` |
| `SparseMmaTensorOp` | flashmla `mma_sparse_tensor_op.h` | `operator()`/`transform()` behind `#if 0 //mcTlass not support sparse` `:255`, `:303`; `assert(0)` `:293`, `:330` |
| `MmaWithReductionTensorOp` | flashattn `mma_with_reduction_tensor_op.h` | 453 lines; `kThreadCount=32` `:142`; unbalanced preprocessor: 4 `#if` vs 6 `#endif`, depth -1 at `:382` (final -2), with `#endif` `:307`, `:382`; `#else`/`#endif` `:386`/`:388`; second block `:406-443`; same dead k-reduction chain |
| `MmaPlanarComplex` | flashmla `mma_planar_complex.h:135-152` | never reads `A_in.imag`/`B_in.imag`; self-assignments `:141`, `:152` |
| `tile_iterator_planar_complex` | flashmla `:213-214` | pointer-offset overload writes `frag.real` twice; imag never loaded |
| `LayernormScaleBiasTransform` | flashmla `layernorm_scale_bias_transform.h:90-112` | asm `#if 0` `:91`; live branch prints `:111` and `assert(0)` `:112` |
| `MmaTensorOpFragmentIterator` | flashattn `mma_tensor_op_fragment_iterator.h` | A3 reports no referrer in the tree; asserts when `output_op.is_source_needed()` `:216-217`, `:242-243`, `:450-451`, `:483-484` |
| `MmaSimtTileIterator` | flashmla `mma_simt_tile_iterator.h` | store loops use nonexistent `Iterations::kM/kN` `:263-267`, `:727-731`, `:978-982` |

### McFlashInfer `3rdparty/mcTlass` @ 4d23f89

Third lineage (92-file device+kernel slice: 21 identical / 51 changed / 20 added
vs public+SDK). On the warp side `WarpSize` stays 64 (`gemm/warp/mma.h:49-51`),
but the epilogue thread maps remain 32-lane: `kWarpSize=32` and
`kThreads = WarpCount::kCount * kWarpSize`
(`epilogue/threadblock/default_thread_map_tensor_op.h:74, :88`);
`kBlockThreads = 64 * WarpCount::kCount` with shfl-by-32 redistribution under
`if (__lane_id() < 32)` (`epilogue/threadblock/epilogue.h:181, :436-469`);
`kThreads` is defined at `predicated_tile_iterator.h:93`, and the store guard
`threadIdx.x < kThreads` is at `:456`. Treat the policy target as mixed-warp;
runtime semantics are unverified. Locators:
McFlashInfer `3rdparty/mcTlass` @ `4d23f89`.

## Mechanism

### Two-layer contract

`MmaTensorOpPolicy` only aliases `Operator`, `OpDelta` and `MmaShape`. Every
default factory builds that policy with an `arch::Mma` whose second template
argument is the literal `32` and whose operand instruction layouts are forced to
A row-major / B column-major / C row-major, regardless of the `LayoutA`/`LayoutB`
passed to the factory. Those factory layouts are shared-memory layouts consumed
by the tile iterators, not the instruction layouts.

`MmaTensorOp` then derives `IteratorA` from
`MatrixShape<Shape::kM, Shape::kK>` and `IteratorB` from
`MatrixShape<Shape::kK, Shape::kN>` with the instruction sub-shape and
`Policy::OpDelta::kRow`; `FragmentA`/`FragmentB` are the iterators' fragments and
`FragmentC` comes from `MmaTensorOpAccumulatorTileIterator`. `MmaIterations` is
`ceil(Shape::kM / instruction::kM) x ceil(Shape::kN / instruction::kN)`
(`:262-265`); unlike the complex and WMMA classes there is no static_assert that
the warp tile is an exact multiple.

`operator()` first executes `D = C`, then walks the instruction grid. The CUTLASS
"reuse Rb" order is compiled out (`#if 0` at `:302`); the compiled MACA order is
m outer / n inner with a serpentine `n_serpentine = (m % 2) ? kColumn-1-n : n`
(`:344-365`). The six `frontHalf*`/`laterHalf*` methods repeat the same pattern
over half of the row or column iterations and are designed to be called
sequentially with the accumulator passed as both `D` and `C` (all call sites in
`gemm/threadblock/mma_multistage.h:2597-2637` do this), so that `D=C` is a
self-assignment and each call accumulates into its quadrant.

`transform` is the conversion boundary. Both `kRoundA` and `kRoundB` come from
`PreferredRoundingMode` (`:691-696`), so fp16/bf16 source fragments use
`round_to_nearest` and a float source feeding a `tfloat32_t` instruction uses
`round_half_ulp_truncate`. In the compiled MACA branch, B is converted in one
`NumericArrayConverter<ArchElementB, ElementB, FragmentB::kElements, kRoundB>`
call, while A is split into two equal halves, each converted by
`ConvertAndPack<ArchElementA, ElementA, FragmentA::kElements/2, kRoundA>`
(`:716-732`). For float->fp16 and float->bf16 the `ConvertAndPack`
specializations permute adjacent pairs; the same-type specialization is a pure
copy. That asymmetry is intentional for the 16816 fragment order but means a
same-type bf16/fp16 path performs no reorder at all.

### FastF32

`MmaTensorOpFastF32` is a float-only partial specialization. Its
`TransformedFragmentA/B` are twice the base fragment, split into a big and a small
`tfloat32_t` copy. `transform` builds `dst_B = [B_big, B_small]` and
`dst_A = [A0_big, A1_big, A0_small, A1_small]` (`:445-458`), matching
`AccessTypeFragmentA/B` whose `kBigIndex=0`/`kSmallIndex=1` select the two
halves. `operator()` then issues `small_A*big_B`, `big_A*small_B`,
`big_A*big_B` and, only for `k4xTF32`, `small_A*small_B` (`:366-373`). The
default is `k3xTF32` with big parts rounded toward zero and small parts
half-ulp-truncated (`:260-266`). `MmaComplexTensorOpFastF32` applies the same
three-term decomposition to each of the four real complex products
(`mma_complex_tensor_op_fast_f32.h:547-554`).

### Complex and Gaussian complex

The general `MmaComplexTensorOp<complex<RealElement>>` does not convert
fragments: `TransformedFragmentA/B` are the same types as `FragmentA/B`
(`mma_complex_tensor_op.h:362-363`, `:380-381`) and `transform` is a no-op
(`:535-540`). `operator()` unpacks `A[m].real()/imag()` and `B[n].real()/imag()`
into one-element instruction operands and performs four real mmas per complex
product: real*real, real*imag, imag*imag (sign-adjusted), imag*real
(`:455-530`). This is why the class static_asserts that the arch instruction
operand holds exactly one element (`:445-451`) - a condition met by the 16x8x8
TF32/double instruction, not by the 16x8x16 fp16/bf16 operand (4 or 8 elements).

The `complex<float>` specialization is the usable TF32 path. It requires
`ArchMmaOperator::Shape == GemmShape<16,8,8>`, an A operand of 4 elements and a B
operand of 2 (`:735-744`), and its transform uses
`UnpackComplexConvertAndPackForMma` with `round_half_ulp_trunc_dntz`
(`:820-841`). The unpacker lays the converted real part at `dest[i]` and the
conjugated-or-not imaginary part at `dest[i + MmaIterations::kRow]` for A
(`:150-151`), and at `dest[i + MmaIterations::kColumn]` for B (`:221-222`).

`MmaGaussianComplexTensorOp` trades one multiply for the Gauss identity:
part1 `(a.r+a.i)*b.r`, part2 `-a.r*(b.r-b.i)`, part3 `a.i*(b.r+b.i)`, with the
accumulator fragment three times the real fragment (`:244-246`). Its transform is
also a no-op (`:350-357`).

### SIMT, WMMA, Volta, sparse, reduction, planar

`MmaSimt` delegates the arithmetic to `thread::Mma` built from
`GemmShape<Shape::kM/Policy::WarpShape::kRow, Shape::kN/Policy::WarpShape::kColumn,
Policy::LaneMmaShape::kK>`. Complex conjugates are applied to the input fragments
by `conjugate<FragmentA/B>` before the call (`:237-245`). `transform` is a TODO
that copies the fragments (`:252-257`), so any type change must have been done by
the iterators. `group_idx` is accepted and ignored (`:233`).

`MmaTensorOpWmma` uses WMMA-native fragments directly and therefore has no
`transform()`. It requires `Shape::kM/kN` to be a multiple of the WMMA operator
shape (static_assert `:170-173`), and its thread count is 64 (`:137`), unlike the
32 used by the tensor-op path.

`MmaVoltaTensorOp` iterates a 32x32x4 interleaved tile and a per-instruction mma
grid, with a column-major serpentine that reverses both inner and outer rows on
odd `op_col` (`:240-272`). It has no `transform()` and no MACA guard.

`SparseMmaTensorOp` composes the dense `MmaTensorOp` for B and C, builds a sparse
A iterator over `Shape::kK / kSparse`, and adds `IteratorE` over a ColumnMajor
metadata tile (`:179-219`). Both live methods are behind
`#if 0 //mcTlass not support sparse`, so the class can be named and have its
types inspected, but calling it always hits `assert(0)`.

`MmaWithReductionTensorOp` is a single-instruction-shape (16x8x16) fp16/bf16
column-major tensor op that also accumulates a per-row or per-column sum of the
multiplier operand into `FragmentReduction`. The `kReduceKForA` flag selects
whether A rows (`Shape::kM/8`) or B columns (`Shape::kN/8`) are reduced
(`:206`), and the reduction is updated inside the n loop (`:261-307`,
`:310-382`). The live `#if 1` branches use C++ `float(...)` casts; the inline
PTX `cvt.f32.f16`/bf16 bit tricks below `#else` are compiled out.

`MmaPlanarComplex` is a wrapper around a real warp MMA: it stores real and
imaginary planes in `ArrayPlanarComplex` fragments and calls the real operator
four times (`:162-172`), once per real/imag cross term.

### Fragment iterator

`MmaTensorOpFragmentIterator` re-reads a warp accumulator as the multiplicand
fragment of a following warp MMA. It is a random-access iterator over
`Shape::kCount/kThreads`-element fragments, with
`kIterations = AccumulatorShape::kCount / Shape::kCount` (`:117`, `:336`).
`load` asserts that the output op does not need the source (`assert(0)` when
`is_source_needed()`), clears the destination, and copies either the raw
accumulator access or `output_op(accumulator, scale, bias)` (`:214-264`,
`:448-518`). The `KBlocksColumn_` template parameter and the
`is_residual_tile_`/`kResidualIndex` bookkeeping implement "residual tile first"
K-block ordering (`:132-137`, `:190-196`). The row-major specialization has a
`set_index` method; the column-major one does not.

## Invariants

1. `MmaTensorOpPolicy::Operator` must expose `Shape`, `Operator`, `ArchTag`,
   `ElementA/B/C`, `FragmentA/B/C` and an `operator()` with the arch MMA
   signature. `MmaTensorOp` itself only adds `OperatorClass=OpClassTensorOp`.
2. `Shape_` must equal the warp tile used by the CTA policy; `PartitionsK_`,
   `PartitionsM_`, `PartitionsN_` must match the threadblock partition counts.
   `MmaTensorOp` does not static_assert divisibility; the tile iterators and the
   CTA core do.
3. `MmaTensorOp::operator()` assigns `D=C` first. A single call is safe
   out-of-place in the usual `D = C + A*B` sense, but the six
   `frontHalf*`/`laterHalf*` methods must be called sequentially with `D` and `C`
   aliased; with distinct buffers each call restarts `D` from `C` and silently
   discards earlier partial results.
4. `FragmentA/B` are iterator-defined; `TransformedFragmentA/B` have the same
   element count as `FragmentA/B` in `MmaTensorOp`, twice in
   `MmaTensorOpFastF32`, four times in `MmaComplexTensorOpFastF32`, and
   `FragmentC` is three times the real fragment in
   `MmaGaussianComplexTensorOp`. Code that reinterprets one as the other must use
   the exact chunking in `transform`.
5. A float->fp16/bf16 A fragment is pair-permuted inside each half; B is not.
   Same-type conversion performs no permutation. Mixing an iterator built for
   one convention with a transform built for the other produces wrong results
   with no diagnostic.
6. `MmaComplexTensorOp<complex<float>>` and
   `MmaComplexTensorOpFastF32<complex<float>>` only accept a 16x8x8 arch
   instruction with four A elements and two B elements. Any other instruction
   shape stops compilation at the static_assert.
7. `MmaWithReductionTensorOp` only accepts half_t/bfloat16_t A and B, a
   16x8x16 instruction, and `AccumulatorsInRowMajor == false`.
8. `MmaTensorOpWmma` requires WMMA-enabled compilation and warp shapes that are
   exact multiples of the WMMA shape; it uses 64 threads, not 32.
9. The fragment iterator is only valid for ColumnMajor and RowMajor accumulator
   layouts; any other `Layout_` is an incomplete specialization.
10. `PreferredRoundingMode` is the only rounding selector used by
    `MmaTensorOp::transform`; it maps `tfloat32_t`/float to
    `round_half_ulp_truncate` and every other pair to `round_to_nearest`. There
    is no call-site override in the default factories.
11. The elementwise half functors (`plus`, `minus`, `multiplies`, `negate`,
    `multiply_add`, ...) use `__half2` paths only under
    `USE_BUILTIN && __MACA_ARCH__`; otherwise they run scalar loops. The
    `__half2` intrinsics themselves (`__hadd2`, `__hneg2`, `h2exp`, `__hsub2`,
    `__hmul2`) are declared by the MACA `maca_fp16.h` common header.
12. FP8 conversion is SDK-only and software-emulated. The public snapshot has no
    `float8.h`; in the SDK the FP8 PTX helpers are disabled by `#if 0`, so
    `float_e4m3_t`/`float_e5m2_t` construction always runs the satfinite RNE
    software path.
13. The complex warp classes are single-K-partition: both
    `MmaComplexTensorOp` specializations hardcode `IteratorA/B` to 32 threads
    and `PartitionsK=1` (`mma_complex_tensor_op.h:348-357`, `:366-375`,
    `:640-649`, `:659-668`) and expose no `kPartitionsK`. `MmaSimt` likewise
    exposes no `kThreadCount`/`kPartitionsK`; only `MmaTensorOp`,
    `MmaTensorOpFastF32`, `MmaTensorOpWmma`, `SparseMmaTensorOp` and
    `MmaWithReductionTensorOp` publish `kPartitionsK`.
14. `PartitionsM_` (A) and `PartitionsN_` (B) are passed as the ninth template
    argument of each multiplicand iterator, after `PartitionsK_`
    (`mma_tensor_op.h:228-244`); the iterator template has no tenth parameter.
    Only the Maca 9-argument crosswise class and the precompute-backed wrappers
    pattern-match that argument; every other specialization forces 1, so a
    non-default M/N with an unmatched layout is an incomplete-type compile
    error.
15. The fragment ABI is iterator-defined, not policy-defined.
    `MmaTensorOpPolicy` only aliases `Operator`, `OpDelta` and `MmaShape`
    (`mma_tensor_op_policy.h:50-59`); swapping policies with the same operator
    does not change fragment order or size.
16. Public and SDK locators are not interchangeable for the Maca route:
    `default_mma.h:386-421` is `tfloat32_t` in public and `double` in the SDK,
    and `mma_tensor_op_tile_precompute_iterator.h:3376` is in the +512 SDK-shift
    region, not the +916 region (see `api-mctlass-warp-mma`).

## Failure modes

| Path | Behaviour |
|---|---|
| `mma_with_reduction_tensor_op.h` | Preprocessor-invalid: 4 `#if` vs 6 `#endif`, depth -1 at `:382` (final -2). `#if 1` at `:262` is closed by `:306`; `:307` closes the `#if 0` opened at `:244`; the second block's `#endif` at `:382` and the `#else`/`#endif` at `:386`/`:388` are then unmatched. `g++ -E` on a copy with includes stripped reports `#endif without #if` and `#else without #if`. Any TU including `default_mma_core_with_reduction.h` or `default_gemm_with_k_reduction.h` fails preprocessing, in both trees. |
| `DefaultMmaWithReductionTensorOp::Type` | Arity mismatch: `MmaWithReductionTensorOp<..., Policy, PartitionsK, AccumulatorsInRowMajor>` (`default_mma_with_reduction_tensor_op.h:79-81`) binds the factory's `int PartitionsK` to `bool ReduceKForA_` and its `bool AccumulatorsInRowMajor` to `int PartitionsK_`, leaving the op's `AccumulatorsInRowMajor` at its default. The intended arguments are shifted by one; the header cannot compile anyway. |
| `SparseMmaTensorOp::operator()` / `transform()` | Always `assert(0)`: `#if 0 //mcTlass not support sparse` at `mma_sparse_tensor_op.h:255` and `:303`, with only `assert(0)` in the `#else` (`:293`, `:330`). Constructing the type is fine; calling it aborts. |
| `LayernormScaleBiasTransform::transform` | On MACA the `fma.rn.f16x2` asm is disabled (`#if 0` `layernorm_scale_bias_transform.h:91`); the live branch prints (public `:112`) or skips the print (SDK) and calls `assert(0)` `:113`. Any use of the layernorm mainloop fusion aborts. |
| `MmaPlanarComplex::operator()` | `frag_A.real`/`frag_B.real` are copied but the imaginary arrays are never loaded from `A_in`/`B_in`: the conjugate branch negates the default-constructed `frag_A.imag` (`mma_planar_complex.h:137-139`, `:147-149`), the non-conjugate branch self-assigns it (`:140-142`, `:150-152`). `ArrayPlanarComplex()` (`array_planar_complex.h:71`) does nothing, and `Array`'s explicit default/copy constructors are compiled out (`array.h:352-363`), so the implicitly default-constructed storage is not initialized and results depend on stack garbage. The planar tile iterator's 3-arg load also writes both planes into `frag.real` (`tile_iterator_planar_complex.h:213-214`), so the imag plane is never loaded by that overload. |
| `MmaTensorOpFastF32::operator()` 4x term | The fourth `smallA*smallB` call (`mma_tensor_op_fast_f32.h:372-373`) tests `MmaFastF32::kPrecision`, which the class fixes to `k3xTF32` at `:260-266`. There is no template or factory path to `k4xTF32`; the branch is dead in this class. |
| Complex accumulator load/store asymmetry | The planar complex accumulator loads at `(mma_m*KM*OpDelta + row*kRowsPerTile, mma_n*kN*OpDelta + col)` (`mma_complex_tensor_op_tile_iterator_sm80.h:1032-1039`) and stores at a different map (`:1106-1124`); the Gaussian iterator does the same (`mma_gaussian_complex_tensor_op_tile_iterator_sm80.h:269-271` versus `:342-344`). Loading C and storing D through the same iterator is not a round trip; the warp classes use the `D=C` register path, but nothing enforces that. |
| Complex FastBF16/FastF16 rounding | `MmaComplexTensorOp<complex<float>>::transform` requests `round_half_ulp_trunc_dntz` (`mma_complex_tensor_op.h:820-821`), which exists only for `tfloat32_t` (`numeric_conversion.h:633`); half/bf16 fall back to the generic `static_cast` converter (`numeric_conversion.h:66-87`). The BF16 16x8x8 arch operator is also a `#if 0`/`MCTLASS_NOT_IMPLEMENTED` stub (`arch/mma_sm80.h:107`, `:128`). |
| Public diagnostics in SDK builds | Seven `printf` diagnostics in `mma_tensor_op_tile_iterator.h` are commented out in the SDK (public `:6095`, `:6325`, `:6336`, `:7818`, `:8114`, `:8378`, `:8615`); the complex tile iterator's `:941`/`:1115` prints and the layernorm `:112` print are also comments in the SDK. An unsupported-shape fallback that prints in public continues silently in an SDK build. |
| `MacaMmaTensorOp` | SDK-only shim with no `FragmentA`/`TransformedFragmentA` aliases and `void operator()()` with an empty body (`maca_mma_tensor_op.h:246-250`). It cannot satisfy the warp fragment contract. `MacaDefaultMmaCore` uses it only as a type in `MmaPolicy` (`maca_default_mma_core.h:160-163`); the MACA math in that lineage is emitted at threadblock level (for example `__builtin_mxc_mma_16x16x16bf16` in `maca_mma_multistage_w8a16_tn_16x64x128.h:172`). |
| `MmaVoltaTensorOp` | No `transform()`, an uninitialized `bool reorder_B_` member (`:205`), and `ArchTag=arch::Sm70`; the file is marked work-in-progress (`:35`). Instantiating it on MACA reaches `arch/mma_sm70.h`, whose PTX `mma.sync` asm is guarded by an always-defined `MCTLASS_ARCH_MMA_SM70_ENABLED` (`arch/mma_sm70.h:53`, `:114`). Header-read only; not compiled in this review. |
| `MmaTensorOpWmma` / `DefaultMmaTensorOpWmma` | Entire files are behind `MCTLASS_ARCH_WMMA_ENABLED`. On MACA the macro is defined by `arch/wmma.h:44` under `__MACA_ARCH__` and the arch path uses `mxmaca::wmma`, so this is not an NVIDIA-only dead file, but it was not run or compiled here. |
| `MmaSimt::transform` | No-op TODO (`mma_simt.h:252-257`); it cannot convert types. `group_idx` is dead (`:233`). |
| `MmaComplexTensorOp` general spec | `transform` is a no-op (`:535-540`) and the operand static_assert requires one element per instruction (`:445-451`); `MmaGaussianComplexTensorOp` has the same one-element requirement (`mma_gaussian_complex_tensor_op.h:281-287`). complex<half_t>/complex<bfloat16_t> instantiations therefore stop at the static_assert; only a one-element-per-instruction operator is usable through the general spec, while complex<float> uses the dedicated 16x8x8 specialization. |
| `DefaultMmaTensorOp` unsupported combinations | Primary template is declared at `default_mma_tensor_op.h:74` and never defined; a type/shape/layout/operator combination not matched by the generic or sm80 specializations is an incomplete type. |
| `NumericArrayConverter<int8_t,int,...>` packed paths | Guarded by `__MACA_ARCH__ && __CUDACC_VER_MAJOR__ > 10` (`numeric_conversion.h:1055-1057`). `mxcc -dM -E` does not predefine `__CUDACC_VER_MAJOR__`, so the broken bodies (`printf` plus uninitialized `out` at `:1105-1107`, `:1138-1139`) are normally excluded. If a compatibility build defines the macro, these paths return uninitialized data. |
| `bfloat16_t::convert(int)` | Public tree calls `__1int2bfloat16_rn` (`bfloat16.h:156`), which the MACA common headers do not define; the SDK changed it to `__int2bfloat16_rn`. The call sits behind `USE_BUILTIN && __MACA_ARCH__`; with `USE_BUILTIN` undefined both trees take `convert(float(n))`, so the public typo is latent. |
| FP8 asm | `MACA_FP8_ENABLED` and `MACA_PTX_FP8_CVT_ENABLED` are defined inside `#if 0` in `float8.h:39-46`; all `cvt.rn.satfinite.*` asm and the `__nv_fp8_*` constructors are therefore compiled out, leaving software conversion only. |

## MACA vs public/CUTLASS boundary

- Lineage baseline: 17/17 of the s03 warp files are byte-identical between
  public 2.20.2 and SDK 2.10.0. After normalizing `cutlass` -> `mctlass`,
  10/17 are byte-identical to NVIDIA CUTLASS v2.10.0; only seven carry MetaX
  deltas: `default_mma_tensor_op.h` (adds `PartitionsM/N`),
  `default_mma_tensor_op_sm80.h` (float operands plus an added tf32 spec),
  `mma_simt_tile_iterator.h` (two `#if 0` vector loads flipped to `#if 1`),
  `mma_tensor_op_tile_iterator_sm70.h` (two arch guards),
  `mma_tensor_op_tile_iterator_sm80.h` (lane remaps, new int8/tf32 specs,
  64-thread half wrappers), `mma_tensor_op_tile_iterator_wmma.h` (32->64
  threads, `nvcuda`->`mxmaca`) and `mma_with_reduction_tensor_op.h` (added
  unmatched `#endif`s). Defects in the ten unchanged files are inherited
  upstream, not MetaX regressions.
- The CUTLASS visitation order and the CUTLASS A/B conversion split in
  `MmaTensorOp` are both compiled out (`#if 0` at `mma_tensor_op.h:302` and
  `:698`); only the `__MACA_ARCH__` branches are live. On a non-MACA compiler the
  bodies degrade to `assert(0)`.
- Every `arch::Mma`-based default factory hardcodes `32` as the arch thread
  count and `MatrixShape<1,1>` as `OpDelta`, while `warp::WarpSize` returns `64`
  (`mma.h:51`) for CTA thread-count arithmetic. `DefaultMmaTensorOpWmma` builds
  `arch::Wmma` instead and `MmaTensorOpWmma` uses 64 threads
  (`mma_tensor_op_wmma.h:137`). The 32-lane fragment sizes and the 64-thread
  hardware wave must not be conflated.
- The SDK adds a separate Maca track: `MacaMmaTensorOp` (type-only shim),
  `MacaDefaultMmaTensorOp`, and `MacaDefaultMmaCore`. The classic `DefaultMmaCore`
  path (`default_mma_core_sm80.h`) still selects the public `DefaultMmaTensorOp`
  and therefore the working `MmaTensorOp` MACA branch; the Maca track is used by
  the `maca_default_*` kernels, and `frontend_op` headers include that kernel
  family. Both tracks exist in 3.8.2.6. Which kernels instantiate which is
  covered by `api-mctlass-arch-mma` and `api-mctlass-threadblock-mma`.
  Public 2.20.2 has no `maca_*` file, so its only route is the classic one:
  live Maca cores in `default_mma_core_sm80.h` (e.g. `:3870-3975`, with the
  `DefaultMmaTensorOp` instantiation at `:3968`) build Maca Smem layouts and
  select the public `MmaTensorOp`. The copies inside `#if 0` `:1338-1468` and
  `:3978-4106` are dead.
- The arch operators selected by some warp defaults are not all implemented on
  MACA. `arch::Mma<GemmShape<16,8,8>, 32, bfloat16_t, ...>` is a
  `MCTLASS_NOT_IMPLEMENTED()` stub (`arch/mma_sm80.h:128`), and
  `MCTLASS_NOT_IMPLEMENTED()` expands to `assert(0)` (`mctlass.h:55-65`), so with
  `NDEBUG` the stub writes nothing. The fp16 16x8x8 path is implemented through
  `__builtin_mxc_mma_16x16x16f16` (`arch/mma_sm75.h:196-200`), and the tf32
  16x8x8 path through `__builtin_mxc_mma_16x16x8tf32` (`arch/mma_sm80.h:264`).
  Header-read only; no GPU validation in this review.
- FP8 types and the `maca_bfloat16` array converters are SDK-only. The public
  snapshot's `numeric_types.h` does not include `float8.h`; the SDK's does
  (`numeric_types.h:95`), and SDK `half.h:393-402` adds explicit
  `float_e4m3_t`/`float_e5m2_t` constructors.
- `mma_sm80.h`'s comments inherited from CUTLASS still say "uses TF32
  internally" for the float/`OpMultiplyAdd` specialization
  (`default_mma_tensor_op_sm80.h:140-181`), but that spec passes `float` as the
  arch element type and the MACA arch operator is a native 16x16x4 f32 builtin;
  the warp layer performs no TF32 rounding for that specialization.

## Evidence locators

- Public snapshot root:
  `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/gemm/warp/`
  at `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` (branch 2.20.2).
- SDK root: `/opt/maca/include/mctlass/gemm/warp/` (MCTLASS 2.10.0, MACA 3.8.2.6).
- Byte comparison for this revision: of the 17 warp headers re-read, 14 are
  byte-identical to the SDK. Three differ: `layernorm_scale_bias_transform.h`
  (whitespace; SDK comments the `:112` printf, `assert(0)` at `:113` remains),
  `mma_complex_tensor_op_tile_iterator_sm80.h` (whitespace; SDK comments the
  `:941` and `:1115` printfs) and `mma_tensor_op_tile_precompute_iterator.h`
  (SDK-only 64-bit precompute classes; public 4,959 vs SDK 5,875 content
  lines). The wider s03 warp set is 17/17 identical and 10/17 byte-identical
  to NVIDIA CUTLASS v2.10.0 after renaming; see `api-mctlass-warp-mma` for the
  seven MetaX deltas.
- Reduction preprocessor failure: `mma_with_reduction_tensor_op.h:244`, `:262`,
  `:306-307`, `:311`, `:321`, `:381-382`, `:386-388`; reproduced with
  `g++ -E` on a copy with `#include` lines removed.
- `MacaMmaTensorOp` empty operator: `/opt/maca/.../maca_mma_tensor_op.h:246-250`;
  no `FragmentA` string occurs in the whole file (verified by grep).
- MACA real MMA builtin:
  `/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage/maca_mma_multistage_w8a16_tn_16x64x128.h:172`.
- `MacaDefaultMmaCore` selection: `/opt/maca/include/mctlass/gemm/threadblock/maca_default_mma_core.h:160-163`.
- Uninitialized planar fragments: `mma_planar_complex.h:135-152`,
  `array_planar_complex.h:71`, `array.h:354`.
- `sdk-maca-3-8-2-6` (installed-header manifest and environment),
  `repo-mctlass-readme-mx` (lineage), `repo-flashmla-kernel-traits`
  (64-thread consumer layout).
- Vendored roots: `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/mctlass/include/mctlass/gemm/warp/`
  @ `b246af19`; `/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/mctlass/include/mctlass/gemm/warp/`
  @ `8f27984`; `/mnt2/kezengxiang/inference/kerenl/McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm/warp/`
  @ `4d23f89`.

## Verbatim anchor

`/opt/maca/include/mctlass/gemm/warp/maca_mma_tensor_op.h:245-250`:

```cpp
  /// Performs a warp-level matrix multiply-accumulate operation
  MCTLASS_DEVICE
  void operator()(
  ) const {

  }
```

## Related

`api-mctlass-warp-mma`, `api-mctlass-arch-mma`, `api-mctlass-threadblock-mma`,
`api-mctlass-default-gemm`, `api-mctlass-layout`, `technique-wave-reduction`.
