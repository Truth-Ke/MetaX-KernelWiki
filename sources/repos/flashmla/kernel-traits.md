---
id: repo-flashmla-kernel-traits
repo: MetaX-MACA/FlashMLA
repo_sha: b246af19465084b1a97d4de480c3ea0c1b356e4c
title: FlashMLA kernel traits and xcore specializations
source_category: upstream-code
chips: [c500, c600u]
tags: [maca, mma, attention, mla, xcore-1000, xcore-1500, swizzling]
url: https://github.com/MetaX-MACA/FlashMLA/blob/b246af19465084b1a97d4de480c3ea0c1b356e4c/csrc/flash_kernel/kernel_traits.h
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/flash_kernel/kernel_traits.h
---

# FlashMLA kernel traits and xcore specializations

Source evidence for MACA MMA atoms in FlashMLA:

- MACA_16x16x16 / MACA_16x16x32 atoms; TiledMmaS/O.
- Dense tiles xcore1000: 64x16/8 warps, 32x16/4 warps, 16x16/4 warps (1 stage);
  xcore1500: 64x32/8 warps.
- Shared-memory swizzles 424/242/333; xcore1500 uses LDS_TRANS + K242, xcore1000 plain
  copies.
- Smem cap 64 KiB on xcore1000, 128 KiB on xcore1500.

These are template/atom facts, not a C550 guarantee. `Sm80` is an ArchTag.
