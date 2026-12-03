---
id: doc-metax-c500-architecture
title: MetaX C500 architecture (optimization wiki)
source_category: guide
chips: [c500]
tags: [maca, metax, hardware, wave64, shared-memory, l2-cache, hbm, register-file, peu, vpg, mte]
url: local:metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/c500-architecture.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/c500-architecture.md
---

# MetaX C500 architecture

Source: `metax_kernelopt_wiki/wiki/arch/c500-architecture.md` (vendor-deck prose plus
microbenchmark programs under `wiki/code/microbenchmark`).

## Key claims

- Execution hierarchy: Grid -> Block -> Warp (64 threads on C500) -> Thread; hardware
  mapping Block -> AP, Warp -> PEU, Thread -> Lane (16 lanes/PEU).
- 104 AP per GPU, 4 PEU/AP, 8 resident waves/PEU. 8 DPC, 13-14 AP each.
- PEU = 4 VPG; each VPG = 8 DPE + 4 CPE + 4 SPE + 8 MPE + 1 TPE.
- 5 issue slots/cycle: scalar ALU/memory; MMA or vector ALU; vector memory; shared memory; MISC/branch.
- Memory: MTREG 2048 + STREG 3200 per AP; shared 64 KB/AP, ~60 cycles, 128 B/cycle;
  Vector L1 32 KB/AP (default off); Scalar L1 32 KB shared by 2 AP; L2 8 MB shared,
  ~200 ns, 4096 B/cycle; HBM 64 GB, >400 ns, ~1843 GB/s.
- C500 microbenchmark vs A100: shared latency 64 vs 28 cycles; L2 170 vs 220 cycles;
  DRAM 420 vs 400 cycles; DRAM bandwidth 1843 vs 1950 B/cycle.

## Conflicts (do not publish as verified)

- HBM bandwidth appears as ~1843 GB/s, ~1.55 TB/s, 1.2 TB/s theoretical, 600-800 GB/s
  effective across different workbench documents.
- Shared memory appears as 64 KB/AP and "max 16 KB per block".
- Clock appears as 955 MHz and 1125 MHz.
- C500 runtime query on 2026-11-30 reported 65536 B shared/AP, 104 AP, wave 64, L2 8 MiB.

## Use

Use this page for architecture concepts and as a pointer to microbenchmark code. For
numeric constraints, prefer `exp-c500-device-query` and measured experiments.
