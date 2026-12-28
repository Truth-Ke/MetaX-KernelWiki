---
id: technique-swizzling
title: Shared-memory swizzling and LDS transpose
type: technique
chips: [c500, c550, c600u]
tags: [maca, swizzling, bank-conflict-avoidance, shared-memory, tensorop-layout, mma, attention, flash-mla, xcore-1000, xcore-1500]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Shared memory is 32 banks x 4 B; a 64-lane wave is served in two 32-thread phases for b32"
  - "CuTe Swizzle<B,M,S> is an XOR address transform layered on a row-major tile"
related:
  - technique-shared-memory-tiling
  - technique-async-copy-maca
  - technique-double-buffering
  - technique-wave-reduction
sources:
  - doc-metax-gemm-optimization
  - doc-metax-kernel-optimization
  - doc-metax-mxmaca-language-compiler
  - repo-flashmla-kernel-traits
  - repo-flashattn-kernel-traits
  - repo-mcflashinfer-readme
  - repo-mctlass-readme-mx
  - sdk-maca-3-8-2-6
symptoms:
  - bank-conflict
  - shared-memory-pressure
  - low-throughput
evidence_basis: "Verbatim headers at explicit pins (FlashMLA csrc/mctlass @ repo b246af19 / content 82c9f1b; flashattn csrc/mctlass @ repo 8f27984 / content b04811c; McFlashInfer 3rdparty/mcTlass @ 4d23f89) plus vendor guides. No swizzle microbenchmark was run."
---

# Shared-memory swizzling and LDS transpose

## Problem

A GEMM or attention tile is written to shared memory in one layout and read by
MMA fragments in another. If the row stride and the 32-bank address mapping
align, many lanes in a wave hit the same bank but different addresses, and the
access is serialized `n`-way. On C500 the problem is sharper than on a 32-lane
NVIDIA GPU: a wave is 64 threads, so it is served in two 32-thread phases, and
even an odd row stride can conflict once the wave spans more than 32 lanes
(`doc-metax-mxmaca-language-compiler`). Padding (`BK+1`) fixes conflicts but
costs capacity and changes the transfer layout; XOR swizzling fixes them without
extra bytes.

## Mechanism

### Bank model

- 32 banks x 4 B. Same bank, different address: n-way conflict, throughput
  `1/n`. Same bank, same address: broadcast, no conflict.
- Conflict groups depend on access width: `b16`/`b32` are judged over contiguous
  32-thread groups, `b64` over 16-thread groups, and `b128` over 8-thread
  groups (`doc-metax-kernel-optimization`). A 64-lane wave with `b32` therefore
  has two independent phases; both must be conflict-free.
- 8-bit and 16-bit reads can fetch one 32-bit word and distribute it, but writes
  serialize (`doc-metax-kernel-optimization`).

### XOR swizzle

CuTe expresses the transform as `Swizzle<B, M, S>`: `B` bits starting at bit
`M` of the offset are XORed with `B` bits starting at bit `M+S`. The shorthands
`424`, `242` and `333` concatenate `(B,M,S)`:

- `424` = `Swizzle<4,2,4>`
- `242` = `Swizzle<2,4,2>`
- `333` = `Swizzle<3,3,3>`

The transform preserves the tile size while permuting which bank a lane reaches,
so a row-major tile becomes conflict-free for the intended fragment access
pattern. It can be composed with a non-swizzled view of the same storage when a
copy path cannot tolerate the permutation.

### LDS transpose

A transposed V tile is normally written row-major and read column-wise, which is
a bank-conflict generator. xcore1500 adds a shared-memory load that transposes a
4x16 block while loading 64 bits:
`__builtin_mxc_load_shared_trans_4x16_i64`. The CuTe atom is
`MACA_LDS_TRANS_4X16`, gated by `MACA_ARCH_LDS_TRANS_ENABLED`. In the FlashMLA
`csrc/mctlass` tree at repo `b246af19` / content `82c9f1b` the gate is defined
only for `__MACA_ARCH__ == 1500` (`cute/arch/copy_sm80.hpp:41-43`); the older
flashattn tree widens it to `1500 || 1600` (see the flashattn vendor-pin
observation below, including the open question). xcore1000 kernels use plain or
shuffle copies instead.

### flashattn vendor-pin observation

Tree label for this subsection only: **flashattn `csrc/mctlass` @ repo
`8f27984` / content `b04811c`** (flashattn repo HEAD
`8f279843ce18cb5c1c9e695267e28060d0b6273c`, vendored mctlass content commit
`b04811c0e4c50d54044716accebe35f2a10fdbf5`). These are vendor-tree facts, not
public 2.20.2 or SDK 2.10.0 claims.

- `MACA_ARCH_LDS_TRANS_ENABLED` is defined for `__MACA_ARCH__ == 1500` or
  `__MACA_ARCH__ == 1600` (`cute/arch/copy_sm80.hpp:43-45`); the same
  `1500 || 1600` condition appears in `CUTE_MACA_XCORE1500_ENABLED`
  (`cute/config.hpp:64-66`). The newer FlashMLA tree narrows both to `1500`.
- `MACA_LDS_TRANS_4X16` is at `cute/arch/copy_sm80.hpp:197-213`: under the gate
  it calls `__builtin_mxc_load_shared_trans_4x16_i64`, otherwise
  `CUTE_RUNTIME_ASSERT`. Its `Copy_Traits` specialization is
  `cute/atom/copy_traits_sm80.hpp:89-103` with `ThrID = Layout<_16>`,
  `SrcLayout = Layout<Shape<Shape<_4,_4>,_64>,Stride<Stride<_64,_256>,_1>>`
  and `DstLayout = Layout<Shape<_16,Shape<_16,_4>>,Stride<_16,Stride<_1,_256>>>`
  (a 1024-bit domain). flashattn exposes the atom as
  `Kernel_traits::LDSB64Trans4x16Atom = Copy_Atom<Copy_Traits<MACA_LDS_TRANS_4X16>, elem_type>`
  (`flash_kernel/kernel_traits/kernel_traits.h:47`) and uses it in xcore1500
  forward/backward kernels (e.g.
  `flash_kernel/fwd_kernel/xcore1500/flash_fwd_kernel_k64_xcore1500.h:179`).
- `cute::get_swizzle_offset<elementPerThread, BBits, MBase, SShift>` is a
  vendor-local addition at `cute/swizzle.hpp:510-527`. It computes
  `Mbase_thread = (1 << MBase) / elementPerThread`, returns 0 when that is
  `<= 0`, and otherwise returns `(col_id_new - col_id) * (1 << MBase)` with
  `col_id_new = col_id ^ (row_id % (1 << BBits))` and `row_id`/`col_id` derived
  from `tidx` by division/modulo against
  `thread_per_row = Mbase_thread * (1 << SShift)`. The arithmetic assumes
  `elementPerThread` divides `1 << MBase` and a row-major thread layout; that
  assumption is inferred from the code, not documented.
- The helper is byte-identical in FlashMLA `csrc/mctlass` @ repo `b246af19` /
  content `82c9f1b` at `cute/swizzle.hpp:509-525` (the two-line offset comes from
  removed comments). It is absent from McFlashInfer `3rdparty/mcTlass` @ repo
  `4d23f89` / content `4d23f89` (`cute/swizzle.hpp` is 499 lines there), and
  that older tree also has no `Copy_Traits<MACA_LDS_TRANS_4X16>` and no
  `MACA_ARCH_LDS_TRANS_ENABLED`; its `cute/arch/copy_sm80.hpp` is 193 lines,
  versus 201 (FlashMLA) and 215 (flashattn). So flashattn is newer than
  McFlashInfer and older than FlashMLA for this surface.
- flashattn call sites use the helper as a base-pointer offset into the
  no-swizzle view (14 call sites total):
  `flash_kernel/fwd_kernel/xcore1000/flash_fwd_kernel_k32.h:149`
  (`<8,2,3,3>`), `flash_kernel/fwd_kernel/xcore1000/flash_fwd_kernel_k64_tail_32.h:158`
  (`<8,2,3,3>`), `flash_kernel/fwd_kernel/xcore1500/flash_fwd_kernel_k64_xcore1500.h:143-144`
  (`<8,3,3,3>`, `<8,2,4,2>`),
  `flash_kernel/fwd_kernel/xcore1500/flash_fwd_split_kernel_k64_xcore1500.h:158-159,829-830`,
  `flash_kernel/fwd_kernel/xcore1500/flash_fwd_kernel_k32_xcore1500.h:153-154`,
  `flash_kernel/bwd_kernel/xcore1500/flash_bwd_kernel_k64_xcore1500.h:159-160`,
  and
  `flash_kernel/bwd_kernel/xcore1500/flash_bwd_kernel_hdim128_32x64_4waves_xcore1500.h:155-156`.
  For example `flash_fwd_kernel_k64_xcore1500.h:146` applies `swz333_offset` via
  `make_tensor(tQgQ_Noswizzle.data() + swz333_offset, layout(tQgQ_Noswizzle))`.
- Contrast for the xcore1000 path: the SM75 LDSM x4 emulations return early for
  lanes 32-63 (flashattn `cute/arch/copy_sm75.hpp:125,161,236`; FlashMLA
  `cute/arch/copy_sm75.hpp:123,159,234`), so half of a 64-lane wave writes no
  destination registers. This is a source-text fact; whether consumers only use
  the lower half-warp's registers is a layout contract not established here.

**Open question (1500 vs 1600).** flashattn content `b04811c` enables the `1600`
branch in both gates, while the newer FlashMLA content `82c9f1b` narrows them to
`1500` only, and McFlashInfer's older tree has no LDS-transpose gate at all.
Whether xcore1600 LDS transpose exists, and which chip it corresponds to, is
unresolved; this page claims no C550 or xcore1600 validation from either tree.

## MACA implementation

FlashMLA's `kernel_traits.h` declares separate swizzled layouts for K, Q and the
transposed V tile. The live selection is architecture-specific:

| Consumer | K layout | V load | Evidence |
|---|---|---|---|
| FlashMLA xcore1000 | `SmemLayoutK424` (`Swizzle<4,2,4>`) | `SmemLayoutVtransposed424` plus `lds4x4_with_swizzle424` | `csrc/flash_kernel/xcore1000/*` |
| FlashMLA xcore1500 | `SmemLayoutK242` (`Swizzle<2,4,2>`) | `SmemLayoutVtransposed242` plus `LDSB64Trans4x16Atom` | `csrc/flash_kernel/xcore1500/*` |
| flashattn xcore1500 fwd | `SmemLayoutK_k_stage`: `Swizzle<3,3,3>` for d=64, `Swizzle<2,3,3>` for d=32 (`kSwizzle` from `kBlockKSmem`) | `SmemLayoutV242` + `LDSB64Trans4x16Atom` | `flash_kernel/kernel_traits/kernel_traits.h:94,150-165,260-266`; `fwd_kernel/xcore1500/flash_fwd_kernel_k64_xcore1500.h:134,136` |
| flashattn xcore1500 bwd | `SmemLayoutKV_swz242` (`Swizzle<2,4,2>`) | V `SmemLayoutV_swz333` (`kernel_traits.h:1074-1076`) via `UniversalCopyAtomB128` (bwd k64:232,372); `LDSB64Trans4x16Atom` is for P/dS (:243), Q/dO (:248), K^T (:261) | `flash_kernel/kernel_traits/kernel_traits.h:860-862,884-886,1074-1076`; `bwd_kernel/xcore1500/flash_bwd_kernel_k64_xcore1500.h:122,232,243,248,261,372` |
| flashattn xcore1000 | `K324`/`K424`/`K242` by kernel (k256 uses K424, k32_blockN32 uses K324, k64 dequant uses K242) | plain/shuffle V copy | `fwd_kernel/xcore1000/*` |

The xcore1500 64x32 MLA kernel additionally applies a hand-computed
`cute::get_swizzle_offset<8,3,3,3>(tidx)` to the Q tensor and a `242` swap
offset to K/V. That is a live `333` offset calculation, not a claim that a
`SmemLayoutK333` full-tile instantiation is used in the hot path.

TileOPs-Metax uses `tilelang.layout.make_swizzled_layout(A_shared)` for grouped
GEMM, which is the TileLang equivalent; it is not a CuTe layout and its exact
MACA bank mapping is not documented in this corpus.

## Applicable chips and shapes

- C500/xcore1000: 424 layouts, 64 KiB shared cap, no LDS-transpose instruction.
- C600U/xcore1500: 242 layouts, 128 KiB shared cap, LDS-transpose available. The
  xcore1500-vs-xcore1600 split and the C600-vs-C600-U mapping are unresolved.
- C550: swizzle and bank-width behavior is family-inherited from C500;
  LDS_TRANS remains C600/xcore1500-only in the FlashMLA tree and is absent from
  McFlashInfer's older tree. The flashattn vendor pin also accepts
  `__MACA_ARCH__ == 1600` for LDS_TRANS. xcore1600 is a C600-family target
  (SDK `mctlass/maca_kernel_utils.hpp:12-15` groups 1600 with 1500/1501 under a
  "c600" TODO), not C550; do not map 1600 to C550. Confirm on a C550 build.

The need is strongest for 16x16 MMA atoms with a 64-wide K tile
(`kBlockKSmem = 64`, `kSwizzle = 3`) and for transposed V tiles. Small K tiles
(`kBlockKSmem = 32`) use a smaller swizzle (`kSwizzle = 2`). fp16 and bf16 are
the verified paths; int8 KV dequant exists in flashattn but has its own copy
atoms.

## Code example

Verbatim excerpt from FlashMLA `csrc/flash_kernel/kernel_traits.h:173-193` at
commit `b246af19465084b1a97d4de480c3ea0c1b356e4c`. Declaration context and the
`tile_to_shape` calls above/below are omitted.

```cpp
    using SmemLayoutAtomK424 = decltype(
        composition(Swizzle<4, 2, 4>{},
                    Layout<Shape<_16, Int<kBlockKSmem>>,
                           Stride<Int<kBlockKSmem>, _1>>{}));
    using SmemLayoutAtomK242 = decltype(
        composition(Swizzle<2, 4, 2>{},
                    Layout<Shape<_16, Int<kBlockKSmem>>,
                           Stride<Int<kBlockKSmem>, _1>>{}));
    using SmemLayoutAtomK333 = decltype(
        composition(Swizzle<3, 3, 3>{},
                    Layout<Shape<_16, Int<kBlockKSmem>>,
                           Stride<Int<kBlockKSmem>, _1>>{}));
    using SmemLayoutK424 = decltype(tile_to_shape(
        SmemLayoutAtomK424{},
        Shape<Int<kBlockN>, Int<kHeadDim>, Int<Num_Stages>>{}));
    using SmemLayoutK242 = decltype(tile_to_shape(
        SmemLayoutAtomK242{},
        Shape<Int<kBlockN>, Int<kHeadDim>, Int<Num_Stages>>{}));
    using SmemLayoutK333 = decltype(tile_to_shape(
        SmemLayoutAtomK333{},
        Shape<Int<kBlockN>, Int<kHeadDim>, Int<Num_Stages>>{}));
```

Verbatim excerpt from the FlashMLA `csrc/mctlass` tree at repo `b246af19` /
content `82c9f1b`, `cute/arch/copy_sm80.hpp:188-198`, showing the LDS-transpose
path and its 1500-only gate at that pin. The flashattn equivalent is at
`:197-213` with a `1500 || 1600` gate; see the flashattn vendor-pin observation
above:

```cpp
  CUTE_HOST_DEVICE static void
  copy(uint64_t& smem_src,
       uint64_t& dst)
  {
#if defined(MACA_ARCH_LDS_TRANS_ENABLED)
    int64_t *smem_src_ptr = reinterpret_cast<int64_t*>(&smem_src);
    dst = __builtin_mxc_load_shared_trans_4x16_i64(smem_src_ptr);
#else
    CUTE_RUNTIME_ASSERT("Trying to use lds_b64_trans_4x16 without MACA_ARCH_LDS_TRANS_ENABLED.");
#endif
  }
```

## Kernels that use it

- FlashMLA dense MLA decode, xcore1000: `SmemLayoutK424` and
  `SmemLayoutVtransposed424` with `lds4x4_with_swizzle424`.
- FlashMLA dense MLA decode, xcore1500: `SmemLayoutK242`,
  `SmemLayoutVtransposed242`, `LDSB64Trans4x16Atom`, plus `333`/`242` offset
  arithmetic in the 64x32 body
  (`csrc/flash_kernel/xcore1500/flash_fwd_mla_kernel_k64_64x32_8waves_xcore1500.h:185,191`
  at FlashMLA repo `b246af19` / content `82c9f1b`).
- flashattn forward/split/backward, both arches: swizzled K/V layouts and the
  xcore1500 LDS-transpose atom.
- McFlashInfer CuTe `decode_mla_cute_sm80` uses NVIDIA-named
  `SM75_U32x4_LDSM_N` copy atoms, which the MACA fork emulates; do not read that
  as native LDS transpose. The same file also selects `SM75_U32x2_LDSM_N`
  (`include/flashinfer/attention/decode_mla_cute_sm80.cuh:257`) and
  `SM75_U16x2_LDSM_T` (`:303`); those have no MACA branch and would
  `CUTE_RUNTIME_ASSERT` on MACA. (McFlashInfer `3rdparty/mcTlass` @ repo
  `4d23f89` / content `4d23f89`.)
- TileOPs-Metax grouped GEMM uses TileLang's `make_swizzled_layout`.

## Success and failure cases

Successes (source-reported):

- The swizzled K/V layouts are what allow 16x16 and 16x16x32 MMA fragments to
  read a 64-wide shared tile without n-way conflicts in the attention kernels.
- xcore1500's LDS transpose removes a separate shared-memory transpose step for
  V; the instruction is used directly by the `MACA_LDS_TRANS_4X16` copy atom.

Failures:

- Applying a swizzle to the transfer path but reading through a non-swizzled
  tensor produces wrong data, not just slow data; FlashMLA keeps explicit
  `SmemLayoutKNoswizzle` views for such paths.
- Padding (`BK+1`) conflicts with an async-copy layout that assumes a contiguous
  transfer; the optimization-pitfalls list calls this out.
- A swizzle tuned for 32-lane b32 phases can still conflict in the second
  32-thread phase of a 64-lane wave.
- Copying a 32-lane CUDA `ldmatrix` pattern to C500 does not fail to compile:
  the non-emulated SM75 atoms (`SM75_U32x1_LDSM_N`
  `cute/arch/copy_sm75.hpp:68-86`, `SM75_U32x2_LDSM_N` `:88-106`,
  `SM75_U16x2_LDSM_T` `:180-198`, `SM75_U16x4_LDSM_T` `:200-218`) compile and
  hit `CUTE_RUNTIME_ASSERT` on MACA; only the x4 variants are emulated. The
  activation gate is `#if 0` at `:59-62` (flashattn tree).

## Version dependencies

The `424`/`242`/`333` layouts, `MACA_ARCH_LDS_TRANS_ENABLED` and
`__builtin_mxc_load_shared_trans_4x16_i64` are properties of the vendor CuTe
forks and the MACA compiler. The installed SDK 3.8.2.6 ships
`/opt/maca/include/cute` (71 files / 40,863 lines) and provides the gate
(`cute/arch/copy_sm80.hpp:43-45`, `1500 || 1600`), the atom (`:178-194`) and
`Copy_Traits<MACA_LDS_TRANS_4X16>` (`cute/atom/copy_traits_sm80.hpp:89-103`);
only `cute::get_swizzle_offset` is absent from that tree (`cute/swizzle.hpp` is
499 lines). The SDK
mctlass manifest (`sources/sdk/3.8.2.6/header-manifest.sha256`, 653 entries) has
zero `cute/` paths, so the manifest does not record that tree. The
FlashMLA/flashattn bundles are still required for `cute::get_swizzle_offset` and
the consumer `SmemLayout` aliases. The public standalone mcTlass snapshot
(`3d125cdd`, README 2.10, branch 2.20.2) has no `cute/` directory at all.

Vendored bundle sizes differ: FlashMLA `csrc/mctlass` is 546 headers / 548 files
(+`.gitignore` and 1 repository metadata file), flashattn `csrc/mctlass` 546/546, and
McFlashInfer `3rdparty/mcTlass` 546/547 (+`.gitignore`). Re-verify on any SDK or
bundle update.

The three vendored cute trees are distinct pins and drift: FlashMLA
`csrc/mctlass` @ repo `b246af19` / content `82c9f1b` (71 files / 41,089 lines;
1500-only gates), flashattn `csrc/mctlass` @ repo `8f27984` / content `b04811c`
(71 files / 41,119 lines; 64/71 byte-identical to FlashMLA; `1500 || 1600`
gates), and McFlashInfer `3rdparty/mcTlass` @ repo `4d23f89` / content
`4d23f89` (61/71 byte-identical to FlashMLA, older/trimmed, no LDS-transpose
trait or `get_swizzle_offset`). Do not blend gate behavior across these pins.

## Evidence

- `repo-flashmla-kernel-traits` (repo `b246af19`, vendored `csrc/mctlass`
  content `82c9f1b`): 424/242/333 declarations, xcore-specific layout selection,
  64/128 KiB caps.
- `repo-flashattn-kernel-traits` (repo `8f279843`, vendored `csrc/mctlass`
  content `b04811c`): 16x64x16 atom, `LDSB64Trans4x16Atom`,
  `LDSTRANSBSizzle`, xcore guards.
- `doc-metax-gemm-optimization`: bank-conflict/swizzle rules and ldg width
  grouping (source-reported; `gemm-optimization.md:168-197`: 32 banks x 4 B,
  b16/b32 32-thread, b64 16-thread, b128 8-thread groups, XOR swizzle).
- `doc-metax-kernel-optimization`: occupancy, vectorization and bank-conflict
  checklist (source-reported); not a swizzle-API reference.
- `doc-metax-mxmaca-language-compiler`: 64-thread wave and the `warp <= 32/d`
  conflict condition that makes odd strides conflict on C500.
- `repo-mctlass-readme-mx`: public snapshot identity (no `cute/`).
- `sdk-maca-3-8-2-6`: installed SDK 3.8.2.6; `mctlass/maca_kernel_utils.hpp:12-15`
  groups `xcore1600` with 1500/1501 under a "c600" TODO; `/opt/maca/include/cute`
  is 71 files / 40,863 lines with the LDS gate/atom/trait but no
  `cute::get_swizzle_offset`.
- `repo-mcflashinfer-readme` (repo `4d23f89`): 547-file vendored tree (546
  headers + `.gitignore`); its CuTe copy is 61/71 byte-identical to FlashMLA and
  is older/trimmed (two MACA atoms, two traits, no `MACA_LDS_TRANS_4X16` trait,
  no `get_swizzle_offset`).
