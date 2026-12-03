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
- Bundled 3rdparty/mcTlass is 546 headers; its copy lacks some MACA atoms present in
  flashattn/FlashMLA.
- C++ tests are unwired; no CMake in snapshot.
- GroupGEMM's high-level SegmentGEMMWrapper falls back to torch.mm on non-sm90, so the
  presence of mcTlass code is not proof that the op runs it.
