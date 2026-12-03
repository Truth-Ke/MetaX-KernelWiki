---
id: repo-flashmla-readme
repo: MetaX-MACA/FlashMLA
repo_sha: b246af19465084b1a97d4de480c3ea0c1b356e4c
title: FlashMLA (MACA) README
source_category: repo-doc
chips: [c500, c600u]
tags: [maca, attention, mla, decode, xcore-1000, xcore-1500, kv-cache]
url: https://github.com/MetaX-MACA/FlashMLA/blob/b246af19465084b1a97d4de480c3ea0c1b356e4c/README.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/FlashMLA/README.md
---

# FlashMLA (MACA) README

FlashMLA is a forward-only MLA decode/sparse-prefill implementation. README claims
C500/C600; code has `xcore1000` and `xcore1500` specializations. C550 is not mentioned.

Key evidence from the consumer audit:

- `csrc/flash_kernel/kernel_traits.h` defines MACA_16x16x16/16x16x32 atoms.
- xcore1000 dense tiles 64x16/8w, 32x16/4w, 16x16/4w (1 stage); xcore1500 64x32/8w.
- FP8 KV is rejected in `flash_api.cpp`; do not infer FP8 support from GEMM FP8 support.
- Bundled `csrc/mctlass` is a 546-header superset of the public 396-header snapshot.
