---
id: repo-flashattn-kernel-traits
repo: MetaX-MACA/flashattn
repo_sha: 8f279843ce18cb5c1c9e695267e28060d0b6273c
title: flashattn kernel traits and tile tables
source_category: upstream-code
chips: [c500, c600u]
tags: [maca, mma, attention, flash-attention, xcore-1000, xcore-1500, swizzling]
url: https://github.com/MetaX-MACA/flashattn/blob/8f279843ce18cb5c1c9e695267e28060d0b6273c/csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/flashattn/csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h
---

# flashattn kernel traits and tile tables

flashattn's 1171-line traits file adds a 16x64x16 atom beyond FlashMLA, plus dequant
atoms and V-tail support. `__MACA_ARCH__ == 1000/1500` guards appear in
`flash_global/*.h`. Int8 KV dequant exists; no FP8 KV path.

fwd/splitkv/bwd per-head-dim tile tables are documented in the consumer audit.
This is source evidence for the variant pages, not a benchmark.
