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
- Bundled `csrc/mctlass` is a 546-header superset; it is not the SDK copy.
- README still contains upstream CUDA environment text; code and build flags win.
- Branch name 2.25.2, upstream FA 2.6.3 and installed wheel 2.6.3+metax are three axes.
