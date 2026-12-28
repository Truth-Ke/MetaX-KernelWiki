---
id: doc-maca-vs-a100-mma-notes
title: MACA vs A100 MMA raw notes (predicator, arrive counts, sync tables)
source_category: guide
chips: [c500]
tags: [maca, mma, builtin, shared-memory, barrier, async-copy, optimization-guide]
url: local:metax_agent4kernel_all-master/metax_kernelopt_wiki/raw/maca_vs_a100_mma.md
retrieved_at: '2026-12-22'
---

# MACA vs A100 MMA raw notes (predicator, arrive counts, sync tables)

Raw local Markdown notes covering `__builtin_mxc_ldg_b128_bsm_predicator`
parameter lists, `arrive_gvmcnt`/`arrive_bsmcnt` encodings, LDS/STS and
async-fence tables, and Example 2 double-buffering pseudocode. The raw table
labels `cp_async_fenc()` as a proxy fence, but the handwritten templates define
it as an empty `asm(";--------------")` placeholder; see the synced
`technique-maca-async-copy-predicator-and-template-stubs` page for the
correction.

The notes are source material only; no SDK builtin header lookup, compile or
device run is included in this page.
