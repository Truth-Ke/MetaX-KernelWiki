---
id: repo-mcflashinfer-readme
repo: MetaX-MACA/McFlashInfer
repo_sha: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
title: McFlashInfer README
source_category: repo-doc
chips: [c500]
tags: [maca, attention, mla, paged-attention, sampling, sparse-attention, jit, build]
url: https://github.com/MetaX-MACA/McFlashInfer/blob/4d23f89fab846c48f40dc096a90fcb2b3ea3e006/README.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/McFlashInfer/README.md
---

# McFlashInfer README

McFlashInfer is a FlashInfer MACA port. README warns that JIT is unstable and recommends
AOT.

Evidence limits:

- Single squashed commit (2026-03-09).
- Bundled `3rdparty/mcTlass` is a non-submodule 547-file tree (546 headers plus
  `.gitignore`); its copy lacks some MACA atoms present in flashattn/FlashMLA.
- C++ tests are unwired; no CMake in snapshot.
- GroupGEMM's high-level SegmentGEMMWrapper falls back to torch.mm on non-sm90, so the
  presence of mcTlass code is not proof that the op runs it.

## Vendored mcTlass snapshot (pin `4d23f89`)

Provenance and identity (C1 commit audit, source-reported; tree state verified
at the pin):

- The repo vendors a plain (non-submodule) tree at `3rdparty/mcTlass`: there is
  no `.gitmodules`, and the directory is 547 files (546 headers plus
  `.gitignore`; 475 `mctlass/` + 71 `cute/`). It is 3.x variant V3, added by
  root commit `4d23f89`; it has no version header or `MCTLASS_VERSION` macro,
  so the parent-repo pin is its only identity. Public mcTlass `3d125cdd` is
  byte-identical on 88 of 395 common paths (1 public-only path; 80 vendor-only
  paths); it is a separate fork.
- C1's vendor-add-snapshot census over V1/V2/V3 is 498/546 identical, 38
  differing in both V2 and V3 from V1, 6 only in V2, and 4 in all three.
  Against the pinned trees (sha256), 504/546 are identical across all three;
  38 differ from V1 in both V2 and V3; 4 differ only in V3 (the trimmed CuTe
  atom set plus `matrix.h`).

Lineage versus FlashMLA/flashattn (sha256 over the 69-file I1a slice, all
under `3rdparty/mcTlass/include/mctlass/{root,arch,detail,platform}`; 45,592
lines):

- 60/69 files are byte-identical to both the FlashMLA `b246af19` and
  flashattn `8f27984` copies; 9 differ from at least one. Seven differ only
  from FlashMLA and are TODO/comment/doc-line drift
  (`arch/memory_sm75.h`, `arch/simd_sm60.h`, `complex.h`, `fast_math.h`,
  `platform/platform.h`, `quaternion.h`, `uint128.h`); two differ from both:
  - `matrix.h:7828,7848,14008,14028` keeps the broken call `set_slice3x3`
    while defining `set_slice_3x3`; FlashMLA/flashattn use the matching
    `set_slice_3x3` (4 definitions + 4 calls). No vendor build was run here.
  - `numeric_conversion.h` lacks FlashMLA's fast bf16 conversion (FlashMLA
    `numeric_conversion.h:469-476,1036-1043`) and half_t-from-int8 additions
    (FlashMLA `:1085-1110`).
- vs public `3d125cdd`: 7 byte-identical, 52 different, 10 absent. The 10
  absent are 3.x-era additions: `arch/barrier.h`, `arch/mma_sm90.h`,
  `arch/reg_reconfig.h`, `barrier.h`, `block_striped.h`, `cluster_launch.hpp`,
  `detail/dependent_false.hpp`, `float8.h`, `floating_point_nvrtc.h`,
  `kernel_hardware_info.hpp`.

Runtime reachability (open):

- Source-level include reachability exists: `include/flashinfer/cutlass_utils.cuh:22-41`
  includes CUTLASS-3 collective/builder headers and the 2.x
  `mctlass/gemm/device/gemm_grouped.h` (`:26`) and
  `mctlass/gemm/kernel/default_gemm_grouped.h` (`:30`). But `:36-43` also
  includes eight `mctlass/util/*` headers that do not exist under
  `3rdparty/mcTlass/include/mctlass/util/` (the directory is absent; the SDK
  provides seven of the eight, but `packed_stride.hpp` is absent from the SDK
  too), so this TU cannot compile from the vendored tree at the pin.
  Treat the 2.x path as source-level reachability only.
- The Python selector is `flashinfer/utils.py:261-266`: backend `sm90` only
  when the device reports compute-capability major 9, else `sm80`. The `sm80`
  branch of `flashinfer/gemm.py:574-589` is a per-segment `torch.mm` loop, not
  a 2.x mcTlass kernel; the `sm90` branch calls `cutlass_segment_gemm_sm90`
  (`:541-559`). Whether any entry point runs the 2.x atoms on MACA is
  therefore open (backend-selector question), not verified by a run.

CuTe layer (F5):

- 61/71 cute files are byte-identical to FlashMLA; the SDK 3.8.2.6 copy at
  `/opt/maca/include/cute` shares 62/71 (9 differ); public mcTlass `3d125cdd`
  has no `cute/`. This copy is trimmed: only two MACA atoms
  (`cute/arch/mma_sm80.hpp:147,382`, f16/bf16 16x16x16), two MACA traits
  (`cute/atom/mma_traits_sm80.hpp:123,166`), no `XCORE` macros, no
  `MACA_LDS_TRANS_4X16` `Copy_Traits`, and no `get_swizzle_offset`
  (`cute/swizzle.hpp` is 499 lines vs 527).

Confidence: tree counts, include lines and sha256 were re-read at the pin;
commit-level provenance is source-reported from the C1 audit. The 60/9
consumer-copy count is measured at the pins: only `matrix.h` and
`numeric_conversion.h` differ in code, while the other seven differences are
comments.
