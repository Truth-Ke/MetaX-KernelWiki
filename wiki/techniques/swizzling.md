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
  - repo-mctlass-readme-mx
  - sdk-maca-3-8-2-6
symptoms:
  - bank-conflict
  - shared-memory-pressure
  - low-throughput
evidence_basis: "Verbatim FlashMLA/flashattn/mcTlass headers; bank rules from vendor guides. No swizzle microbenchmark was run."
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
`MACA_LDS_TRANS_4X16`, gated by `MACA_ARCH_LDS_TRANS_ENABLED`, which is defined
only for `__MACA_ARCH__ == 1500`. xcore1000 kernels use plain or shuffle copies
instead.

## MACA implementation

FlashMLA's `kernel_traits.h` declares separate swizzled layouts for K, Q and the
transposed V tile. The live selection is architecture-specific:

| Consumer | K layout | V load | Evidence |
|---|---|---|---|
| FlashMLA xcore1000 | `SmemLayoutK424` (`Swizzle<4,2,4>`) | `SmemLayoutVtransposed424` plus `lds4x4_with_swizzle424` | `csrc/flash_kernel/xcore1000/*` |
| FlashMLA xcore1500 | `SmemLayoutK242` (`Swizzle<2,4,2>`) | `SmemLayoutVtransposed242` plus `LDSB64Trans4x16Atom` | `csrc/flash_kernel/xcore1500/*` |
| flashattn xcore1500 | `SmemLayoutK242` family | `SmemLayoutVtransposed` + `LDSB64Trans4x16Atom` | `flash_kernel/kernel_traits/kernel_traits.h:47` |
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
- C600U/xcore1500: 242 layouts, 128 KiB shared cap, LDS-transpose available.
- C550: swizzle and bank-width behavior is family-inherited from C500;
  LDS_TRANS remains C600/xcore1500-only. Confirm on a C550 build.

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

Verbatim excerpt from the same bundled library
`csrc/mctlass/include/cute/arch/copy_sm80.hpp:188-198`, showing the only
LDS-transpose path and its xcore1500-only gate:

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
  arithmetic in the 64x32 body.
- flashattn forward/split/backward, both arches: swizzled K/V layouts and the
  xcore1500 LDS-transpose atom.
- McFlashInfer CuTe `decode_mla_cute_sm80` uses NVIDIA-named `SM75_U32x4_LDSM_N`
  copy atoms, which the MACA fork emulates; do not read that as native LDS
  transpose.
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
- Copying a 32-lane CUDA `ldmatrix` pattern to C500 without the MACA atom
  fails to compile or falls back to a slow emulation.

## Version dependencies

The `424`/`242`/`333` layouts, `MACA_ARCH_LDS_TRANS_ENABLED` and
`__builtin_mxc_load_shared_trans_4x16_i64` are properties of the bundled
mcTlass/CuTe fork and the MACA SDK compiler. The public standalone mcTlass
snapshot (`3d125cdd`, README 2.10, branch 2.20.2) has no `cute/` directory and
therefore none of these atoms; the 546-header / 548-file bundles in FlashMLA/flashattn are
required. The local compile-time truth is the SDK 3.8.2.6 header manifest, not
the public repo. Re-verify on any SDK or bundle update.

## Evidence

- `repo-flashmla-kernel-traits` (commit `b246af19`): 424/242/333 declarations,
  xcore-specific layout selection, 64/128 KiB caps.
- `repo-flashattn-kernel-traits` (commit `8f279843`): 16x64x16 atom,
  `LDSB64Trans4x16Atom`, `LDSTRANSBSizzle`, xcore guards.
- `doc-metax-gemm-optimization`: bank-conflict rules, padding vs XOR swizzle,
  `ldg_b64`/`ldg_b128` grouping.
- `doc-metax-kernel-optimization`: 32 banks x 4 B, 32/16/8-thread conflict
  groups, BSM behavior.
- `doc-metax-mxmaca-language-compiler`: 64-thread wave and the `warp <= 32/d`
  conflict condition that makes odd strides conflict on C500.
- `repo-mctlass-readme-mx` and `sdk-maca-3-8-2-6`: the public snapshot vs the
  installed SDK header surface.
