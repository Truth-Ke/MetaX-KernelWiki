---
id: repo-flashattn-readme
repo: MetaX-MACA/flashattn
repo_sha: 8f279843ce18cb5c1c9e695267e28060d0b6273c
title: flashattn (MACA) README
source_category: repo-doc
chips: [c500, c600u]
tags: [maca, attention, flash-attention, prefill, decode, split-k, varlen]
url: https://github.com/MetaX-MACA/flashattn/blob/8f279843ce18cb5c1c9e695267e28060d0b6273c/README.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/flashattn/README.md
---

# flashattn (MACA) README

MetaX flashattn, branch `2.25.2`, code says 2.6.3. Contains fwd/bwd/splitkv,
xcore1000/xcore1500 kernels, varlen/paged KV, plus layer_norm, fused_dense,
fused_softmax, ft_attention.

Evidence limits:

- No tests in the snapshot despite README references.
- Bundled `csrc/mctlass` is a 546-header tree (475 mctlass + 71 cute); it is not
  the public 2.20.2 tree and not the SDK copy (census below).
- README still contains upstream CUDA environment text; code and build flags win.
- Branch name 2.25.2, upstream FA 2.6.3 and installed wheel 2.6.3+metax are three axes.

## Vendored mcTlass/CuTe bundle (pin `8f279843`)

Provenance (C1 commit audit, source-reported; tree state verified at the pin):

- Three 546-header variants exist, all 475 `mctlass/` + 71 `cute/` with no
  version marker: V1 FlashMLA (added by `d4d889`), V2 flashattn (root
  `3251083` adds `csrc/mctlass/include`; `b04811c`, merged as `8f279843`,
  modifies 17 headers), and V3 McFlashInfer (`4d23f89`, `3rdparty/mcTlass`).
  At the vendor-add snapshots C1 counts 498/546 headers identical across all
  three, 38 differing in both V2 and V3 from V1, 6 only in V2, and 4 in all
  three. Public mcTlass `3d125cdd` is byte-identical on 88 of 395 common paths
  with V2/V3 (80 with V1); the public tree has 1 path absent from the vendors
  and 80 vendor paths have no public counterpart. The vendor trees are a
  separate fork, not the public tree.
- V2 is not simply "older": `b04811c` re-adds `MACA_16x16x32_F32F16F16F32`/
  `BF16` (`csrc/mctlass/include/cute/arch/mma_sm80.hpp:174,555`),
  `MACA_LDS_TRANS_4X16` (`cute/arch/copy_sm80.hpp:197`) with its `Copy_Traits`
  (`cute/atom/copy_traits_sm80.hpp:89`), `get_swizzle_offset`
  (`cute/swizzle.hpp:511`), and XCORE1500 for `1500 || 1600`
  (`cute/config.hpp:64-66`). The xcore1500 kernels require them:
  `csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h:32-33,47` and
  `csrc/flash_attn/flash_kernel/fwd_kernel/xcore1500/flash_fwd_kernel_k64_xcore1500.h:143-144`.
- `csrc/mctlass/include/mctlass/matrix.h:7828,7848,14008,14028` calls
  `set_slice_3x3`, matching its definition (8 occurrences, no `set_slice3x3`);
  the undefined-call defect is in McFlashInfer and public, not here.

Tree census (verified by file walk at the pin):

- `csrc/mctlass/include` holds 546 headers: 475 under `mctlass/`, 71 under
  `cute/`; header-only (no `.cu/.cpp`); build wiring is `CMakeLists.txt:152`
  and the `setup.py:209-221` `include_dirs` (mctlass path at `:221`), both
  adding `csrc/mctlass/include`. Neither subtree has a version header or
  `MCTLASS_VERSION` macro.

Reachability (verified by include grep over non-vendored `csrc`):

- 58 non-vendored files include mctlass, and the complete include set is five
  names: `mctlass/mctlass.h` (34 files), `mctlass/array.h` (52),
  `mctlass/numeric_types.h` (56), `mctlass/numeric_conversion.h` (19), and
  `mctlass/layout/layout.h` (1).
- The closure of those five headers reaches only two files of the A4b 55-file
  slice: `csrc/mctlass/include/mctlass/gemm/gemm.h` (via `array.h:38` ->
  `functional.h:45`, guarded by `MCTLASS_ARCH_WMMA_ENABLED` defined at
  `arch/wmma.h:44` -> `arch/mma.h:41`) and
  `csrc/mctlass/include/mctlass/transform/thread/unary_op.h`
  (`numeric_conversion.h:43`). The other 53 slice files have no flashattn
  translation unit at the pin; `mctlass/mctlass.h:37-38` pulls only
  `mc_runtime_types.h`/`mc_runtime_api.h`.

Lineage versus public mcTlass 2.20.2 (`3d125cdd`):

- A4b slice (sha256 over the 55 paths): 38 present in public = 8
  byte-identical (all reduction files) + 22 comment/whitespace-only + 8
  substantive differences, plus 17 absent (8+22+8+17 = 55). The 17 absent
  are all nine `gemm/collective/*` files, `gemm/dispatch_policy.hpp`, both
  `pipeline/*` headers, `transform/collective/sm90_wgmma_transpose.hpp`, the
  three `ell_*` iterators, and the direct-conv pitch-linear access iterator.
- It is a late-CUTLASS-3.0/late-2.x hybrid, not public 2.20.2 and not the SDK
  3.8.2.6 copy: `gemm/collective/collective_mma.hpp:68-73` enables only the
  sm80 multistage mainloop, `pipeline/pipeline.hpp:35` includes only
  `sm90_pipeline.hpp`, and
  `gemm/collective/builders/sm90_gmma_builder.inl:39-42` gates the sm90
  builder on `__CUDACC_VER_MAJOR__ >= 12`.
- Substantive deltas: `PermuteLayout` on the predicated iterators
  (`transform/threadblock/predicated_tile_access_iterator.h:317-320`,
  `predicated_tile_iterator.h:137-141`), byte-scaled residue/Gather fixes
  (`predicated_tile_access_iterator.h:529-532,574-581`), the CUTLASS-3 tail in
  `gemm/gemm.h:426-477,574-614`, the MACA gate in
  `transform/thread/transpose.h:42`, and the unconditional MACA half path in
  `reduction/thread/reduce.h:104,178`.
- The Maca overlay is partial: public
  `include/mctlass/transform/threadblock/regular_tile_access_iterator_tensor_op.h`
  is 2,699 lines with 17 `Maca*` access-iterator specializations; the bundle's
  copy (`transform/threadblock/regular_tile_access_iterator_tensor_op.h:64-812`)
  is 820 lines with six specializations and no `Maca` token.

CuTe layer (F5):

- 71 files / 41,119 lines. Public mcTlass `3d125cdd` has no `cute/`, but the
  installed SDK 3.8.2.6 ships `/opt/maca/include/cute` with the same 71
  relative paths; the consumer trees carry SDK-derived copies with MACA/fork
  modifications. FlashMLA `b246af19` shares 64/71 files byte-for-byte; the SDK
  shares 62/71 (9 differ). The only semantic drift from FlashMLA is the
  XCORE1600 addition above.
- `<cute/tensor.hpp>` parses the dead SM90 surface:
  `cute/atom/mma_atom.hpp:1059-1062` includes the SM90 traits and
  `cute/arch/mma_sm90.hpp:337-338` includes the 12,780-line
  `cute/arch/mma_sm90_gmma.hpp`; TMA traits stay outside the default closure
  because `cute/atom/copy_atom.hpp:694-705` disables that include.

Confidence: file counts, include sets, slice hashes and working-tree contents
were re-read at the pin; commit-level provenance is source-reported from the
C1 audit because the vendor-add snapshots are not checked out. No compile or
run was performed.
