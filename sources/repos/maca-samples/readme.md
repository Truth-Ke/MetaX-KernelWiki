---
id: repo-maca-samples-readme
title: MACA samples (compiled/run on C500)
repo: MetaX-MACA/maca-samples
repo_sha: e6de14cc4d9248768d066a1475450ed7705fd766
url: https://github.com/MetaX-MACA/maca-samples/tree/e6de14cc4d9248768d066a1475450ed7705fd766
source_category: repo-doc
chips: [c500]
tags: [maca, build, hardware, async-copy, stream, shared-memory, benchmark-suite]
retrieved_at: '2026-11-30'
---

16 samples compiled with `make` (`-x maca --maca-path=/opt/maca`) and several ran on C500:
vectorAdd, sharedMemory, asyncExec, asyncMemcpy, vectorAdd_mcrtc.

mxcc resource report observed: vectorAdd 6 MT/12 ST registers, 0 shared; sharedMemory
48 MT/24 ST, 2048 B shared, staticMaxWarps/PEU = 8.

There is no reduction, MMA/wmma, cp.async/pipeline or shuffle sample. This repo proves
runtime/memory basics, not MMA or async-copy semantics.
