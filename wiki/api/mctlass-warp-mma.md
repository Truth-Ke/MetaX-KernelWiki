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
(`api-mctlass-threadblock-catalog`). Locators below are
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
