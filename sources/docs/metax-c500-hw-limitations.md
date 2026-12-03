---
id: doc-metax-c500-hw-limitations
title: C500 software/hardware limitations
source_category: guide
chips: [c500]
tags: [maca, register-pressure, private-memory, uncoalesced-access, atomic, benchmarking, limitations]
url: local:metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/hw-limitations.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/hw-limitations.md
---

# C500 software/hardware limitations

Source: `metax_kernelopt_wiki/wiki/arch/hw-limitations.md`.

## Claims

- Private Memory is off-chip despite the name; per-warp max 256 MTREG, per-thread max 256.
  Spills are visible as `ld.local` / `st.local` or `ldp` in Compiler Explorer.
- Mitigations: `__forceinline__`, native vector types instead of stack arrays, shorter
  variable lifetimes, concrete loop bounds, `__launch_bounds__`.
- Thread throughput ~85 threads/cycle; 16 B/thread yields only ~50% effective bandwidth;
  use 2-4x thread coarsening.
- Partial 128 B cache line writes cause read-modify-write; prefer full 128 B aligned writes.
- High shuffle latency; avoid unnecessary cross-lane operations.
- Page-size knobs (`xcore_page_size=16`) are documented inconsistently; unresolved.

## Use

This page feeds `pattern-register-pressure`, `pattern-uncoalesced-access` and
`technique-thread-coarsening`. Claims are source-reported/experience, not re-measured here.
