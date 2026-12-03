---
id: hw-memory-hierarchy
title: "MACA memory hierarchy: registers, shared, L1, L2 and HBM"
type: hardware
chips: [c500, c550]
tags: [maca, metax, xcore, hardware, shared-memory, l1-cache, l2-cache, hbm, register-file, private-memory, bank-conflict-avoidance, limitations]
confidence: source-reported
related: [hw-c500, hw-c550, hw-maca-execution-model, hw-matrix-compute, hw-compiler-targets]
sources: [exp-c500-device-query, doc-metax-c500-architecture, doc-metax-c500-hw-limitations, doc-metax-kernel-optimization, doc-mcoplib-c500-optimization-guide, doc-mcoplib-c600-optimization-guide, repo-flashattn-kernel-traits, repo-mctlass-readme-mx]
aliases: [MACA memory hierarchy, C500 shared memory, MTREG STREG, VL1, 64 KiB shared, 8 MiB L2]
evidence_basis: >-
  C500 capacities for shared memory, registers, L2 and HBM are runtime-verified.
  Latencies, per-cycle bandwidths, cache geometry, bank counts, L1 organization and
  per-wave register caps are source-reported from the C500 architecture page and
  microbenchmark table. HBM GB/s is inferred from the memory clock and bus width.
  C550 shares the XCORE 1.0 family, so C500-class capacities are family-inherited
  starting points, not C550 measurements; a C550 query is required before a measured claim.
---

# MACA memory hierarchy: registers, shared, L1, L2 and HBM

## Overview

C500 presents a five-level memory path: registers, shared memory (BSM/WSM) and the
private L1 caches inside or near the AP, a shared 8 MiB L2, and HBM. The runtime
device query establishes the capacities; the per-cycle latency and bandwidth numbers
come from a microbenchmark table and must not be treated as measured for a specific
kernel without repeating the protocol.

```text
HBM (64 GB, runtime)
  |
L2 (8 MiB, runtime; ~170 cycles, 4096 B/cycle source-reported)
  |\
  | +-- Vector L1 32 KiB/AP, default OFF
  | +-- Scalar L1 32 KiB shared by 2 AP
  | +-- Instruction L1 32 KiB, D-cache L1 16 KiB
  |
MTREG / STREG (131072 x 32-bit per AP, runtime)
Shared memory BSM/WSM (64 KiB per AP, runtime; 32 banks x 4 B source-reported)
```

## Hardware Model

### Runtime-verified capacities

| Level | Value | Evidence | Locator |
|---|---|---|---|
| Registers per AP | 131072 x 32-bit | runtime-verified | `exp-c500-device-query`, `regs_per_multiprocessor` |
| Shared memory per AP | 65536 B (64 KiB) | runtime-verified | `shared_memory_per_multiprocessor` |
| Shared memory per block | 65536 B (64 KiB) | runtime-verified | `shared_memory_per_block` |
| L2 cache | 8388608 B (8 MiB) | runtime-verified | `L2_cache_size` |
| HBM capacity | 68283269120 B (mx-smi 65536 MiB; 63.6 GiB usable) | runtime-verified | device properties and `mx-smi` |
| Memory clock | 1800 MHz | runtime-verified | `memory_clock_rate` |
| Memory bus width | 4096 bit | runtime-verified | `memory_bus_width` |
| Derived HBM bandwidth | 1843.2 GB/s | inferred from `2 x 1800 MHz x 4096 bit / 8`, DDR factor 2 assumed | not measured; pending |

### Registers: MTREG and STREG

| Register class | Capacity/AP | Per PEU | Width / access | Evidence |
|---|---|---|---|---|
| MTREG (vector) | 2048 | 512 | 2048-bit per MTREG (32 bit x 64 lanes); each thread accesses its own 32-bit slice; thread-private | source-reported |
| STREG (scalar) | 3200 | 800 | 32-bit; only LDU-accessible; exchangeable with MTREG | source-reported |
| TTMP | 16 | - | 32-bit; trap mode only; physically STREG | source-reported |
| Per-wave cap | 256 MTREG and 104 STREG | - | limits per wave, not per thread pool | source-reported |

The runtime `regs_per_multiprocessor` of 131072 x 32-bit matches the MTREG arithmetic
(`2048 x 2048 bit = 131072 x 32-bit`). The STREG scalar file (3200/AP) is reported
separately; the runtime property is not documented as including it, so do not add the
two blindly when checking occupancy. The architecture table gives the MTREG width as
`32 x 64 = 2048-bit`, i.e. a 32-bit slice per lane across 64 lanes.

Per-wave caps drive occupancy: a wave can use at most 256 MTREG and 104 STREG. The
source-reported occupancy formula is `min(floor(2048/mtreg), floor(800/streg))`; at
104 STREG/wave it yields 7 waves/PEU, below the hardware residency maximum of 8. That
7-wave result is an inference from the formula, not a measurement.

### Shared memory (BSM/WSM)

| Property | Value | Evidence |
|---|---|---|
| Capacity | 64 KiB per AP and per block | runtime-verified |
| Banking | 32 banks x 4 B; 512 x 32 two-port RAM; 1R/1W per cycle; 32 bit/cycle/bank | source-reported |
| Bandwidth | 128 B/cycle/AP | source-reported |
| Latency | ~60 cycles prose; 64 cycles microbenchmark | source-reported |
| Access width rules | b16/b32 conflict check over 32-thread groups; b64 over 16-thread groups; b128 over 8-thread groups | source-reported |
| Same address | broadcast | source-reported |
| Same bank, different address | n-way conflict, 1/n throughput | source-reported |
| BSM buffer | 16 entries, two channels (PEU0/1 and PEU2/3); `sts` cannot issue on consecutive cycles | source-reported |
| Async staging | global -> shared path can use BSM plus `arrive_gvmcnt`; a direct global -> SM (`GvmFlBsm`) path also exists | source-reported |

The runtime property `shared_memory_per_block = 65536` is a per-block cap. It does not
mean that every resident block can receive 64 KiB at the same time: multiple blocks on
one AP share the 64 KiB AP capacity. The workbench also contains a conflicting "max
16 KB per block" claim; that is a per-block allocation statement, not the AP capacity,
and is unreconciled (see the conflict summary below).

### L1 caches and default-off behavior

| Cache | Size | Behavior | Evidence |
|---|---|---|---|
| Vector L1 (VL1) | 32 KiB per AP | **Default off**. Global vector loads are served by L2 unless VL1 is enabled. Geometry: 128 B x 64-way x 4 sets. | source-reported |
| Scalar L1 (SL1) | 32 KiB shared by 2 AP | Read-only constant + code; supports invalidate. | source-reported |
| Instruction L1 (IL1) | 32 KiB | Subset of SL1; independent ATUL1 unit. | source-reported |
| D-cache L1 | 16 KiB | Constant cache; 64 B x 4-way x 32-set x 2-bank. | source-reported |

The default-off VL1 is a first-order performance fact: an access that would hit in an
L1 on a GPU with L1 enabled goes to L2 on C500. Do not describe C500 as having a
transparent 32 KiB vector L1 without stating that it is disabled by default. L1 line
size claims are not consistent across workbench documents; the line size recorded here
is the 128 B L2 line (source-reported). Do not conflate an L1 line claim with the L2
line.

### L2

| Property | Value | Evidence |
|---|---|---|
| Capacity | 8 MiB, shared by all APs | runtime-verified |
| Line | 128 B | source-reported |
| Geometry | 128 B x 16-way x 128-set x 32 L2C block | source-reported |
| Latency | 170 cycles microbenchmark; ~200 ns prose | source-reported |
| Bandwidth | 4096 B/cycle | source-reported |
| Duplex | DRAM <-> L2 is half duplex | source-reported |

### HBM

| Property | Value | Evidence |
|---|---|---|
| Capacity | 64 GB (68283269120 B usable) | runtime-verified |
| Latency | 420 cycles microbenchmark; >400 ns prose | source-reported |
| Bandwidth, per-cycle table | ~1843 B/cycle | source-reported microbenchmark; unit conflicts with the GB/s rendering |
| Bandwidth, derived | 1843.2 GB/s from 1800 MHz x 4096-bit, DDR factor 2 | inferred |
| Memory clock / bus | 1800 MHz / 4096 bit | runtime-verified |

### Latency and bandwidth claims with evidence tags

| Claim | Value | Evidence tag | Source / locator |
|---|---|---|---|
| Shared memory latency | 64 cycles | source-reported microbenchmark | `doc-metax-c500-architecture`, "Microbenchmark 参考值" |
| Shared memory bandwidth | 128 B/cycle/AP | source-reported | `doc-metax-c500-architecture`, storage table |
| L2 latency | 170 cycles | source-reported microbenchmark | same, microbenchmark table |
| L2 bandwidth | 4096 B/cycle | source-reported | same, storage and microbenchmark tables |
| DRAM latency | 420 cycles | source-reported microbenchmark | same, microbenchmark table |
| DRAM bandwidth | 1843 B/cycle | source-reported microbenchmark, unit conflict | same, microbenchmark table |
| HBM bandwidth from clock/bus | 1843.2 GB/s | inferred | `exp-c500-device-query` results |
| HBM bandwidth, alternative | ~1.55 TB/s | source-reported guide | `doc-mcoplib-c500-optimization-guide`, L23 |
| HBM bandwidth, alternative | ~1800 GB/s | source-reported workbench | `metax_kernelopt_wiki/wiki/guide/kernel-sgemm.md:109` (not a source page) |
| HBM bandwidth, alternative | 1.2 TB/s theoretical; 600-800 GB/s effective | source-reported workbench | `vllm_opt_skill/.../maca-c500-optimization-guide.md:30` (not a source page) |
| Shared memory capacity, conflicting | 164 KB | conflict, unsupported | `doc-mcoplib-c500-optimization-guide`, L124-129 code comment |

### Conflict summary

| Topic | Values in the material | Resolution |
|---|---|---|
| Shared memory | 64 KiB/AP and /block (runtime); "164 KB max" code comment; 16 KB/block workbench spec | Use 64 KiB. 164 KB is unsupported and appears A100-derived; 16 KB is an unreconciled per-block allocation claim. |
| HBM bandwidth | 1843.2 GB/s inferred; 1843 B/cycle microbench; ~1800 GB/s; ~1.55 TB/s; 1.2 TB/s theoretical / 600-800 GB/s effective | No single measured value. Use the runtime-derived 1843.2 GB/s only as an inferred ceiling and state the DDR assumption. |
| Clock | 955 MHz vs 1125 MHz core clock | Runtime query exposes only memory clock 1800 MHz. Neither core clock is verified. |
| L2 line vs L1 line | 128 B L2 line; separate workbench spec claims a 1024 B L1 line | Different cache levels; do not conflate. |

## Supported Instructions/APIs

| Operation | Supported forms / rules | Evidence |
|---|---|---|
| Global load/store widths | 1, 2, 4, 8, 16 B; natural alignment required; vector types auto-align | source-reported |
| Wide loads | `ldg.b32`, `ldg.b64`, `ldg.b128`; consecutive `b32` pairs may merge to `b64`, max `b128`; sub-`b32` loads never merge | source-reported |
| Struct alignment | use `__align__(n)`; non-natural 8/16 B access can read the wrong neighboring word | source-reported |
| Read-only hint | `__ldg()` only for read-only data; one MACA cu-bridge ReLU case failed host compilation with `__ldg` (`maca_kernel_optimize_assistant/skills/maca_operator_skill/references/cases/relu_float4_grid_opt.md`, Round 7) | source-reported / experience |
| Shared access | typed LDS/STS; async copy staging via BSM and `arrive_gvmcnt` | source-reported |
| Cache control | Vector L1 is off by default; global path goes to L2 | source-reported |

Minimal query for the capacities that matter to occupancy:

```python
import torch
p = torch.cuda.get_device_properties(0)
smem_ap = p.shared_memory_per_multiprocessor      # C500: 65536
smem_block = p.shared_memory_per_block            # C500: 65536
regs = p.regs_per_multiprocessor                  # C500: 131072 (32-bit)
l2 = p.L2_cache_size                              # C500: 8388608
waves = p.max_threads_per_multi_processor // p.warp_size  # 2048/64 = 32
print(smem_ap, smem_block, regs, l2, waves)
```

## Memory/Execution Constraints

| Constraint | Rule | Evidence |
|---|---|---|
| Occupancy | `min(floor(2048/mtreg), floor(800/streg))` waves; at 104 STREG/wave, 7 waves/PEU | source-reported formula; 7 is inferred |
| Shared budget | 64 KiB per AP, shared by resident blocks; one 64 KiB block can exclude others | runtime-verified capacity; allocation behavior inferred |
| Per-wave registers | 256 MTREG, 104 STREG maximum | source-reported |
| Private memory | Off-chip; spills show as `.local`/`ld.local`/`st.local` or `ldp`; far slower than registers | source-reported |
| Partial write | A partial 128 B cache-line write triggers read-modify-write; GVM store-to-arrive >600 ns is the trace symptom | source-reported |
| Coalescing | 16-thread groups align into 128 B transactions; 32 B minimum, 128 B optimal | source-reported |
| L2 reuse | Depends on block dispatch order (x, y, z); swap grid x/y when M >> N | source-reported / experience |
| Half duplex | DRAM <-> L2 is half duplex; mixed read/write streams can lose bandwidth | source-reported |
| Page size | `xcore_page_size=16` selects a 256 MB page; the same section says use a 2 MB page for ranges <=64 MB; the two statements are unreconciled | source-reported, unresolved |
| Atomics | Limited; avoid hot-path global atomics | source-reported / experience |

## C500/C550 Differences

| Property | C500 | C550 | Rule |
|---|---|---|---|
| Shared memory | 64 KiB/AP, runtime-verified | 64 KiB/AP (family-inherited) | Starting tile budget for C550; confirm on a C550 query. |
| Registers | 131072 x 32-bit/AP, runtime-verified | 131072 x 32-bit/AP (family-inherited) | Starting point; confirm the C550 register model. |
| L2 | 8 MiB, runtime-verified | 8 MiB (family-inherited) | Starting point; confirm. |
| HBM capacity | 68283269120 B, runtime-verified | 64 GB HBM2e, product-level | Capacity only. |
| HBM bandwidth | 1843.2 GB/s inferred; 1558 GB/s measured read-only | 1600-1800 GB/s product class; 896 GB/s is an 8-card interconnect aggregate | Product class vs measured; not directly comparable. |
| L1 organization | source-reported default-off VL1 | family-inherited (C500-class) | Confirm on C550. |
| Shared-memory threshold behavior | 65536 B reported by torch | family-inherited 65536 B; workbench TileLang stage thresholds are not C550-specific | Use as a starting point, then verify. |

## Compiler and SDK Requirements

| Item | C500 | C550 |
|---|---|---|
| Runtime shared-memory property | 65536 B for both AP and block | 65536 B (family-inherited); confirm with a C550 query |
| Dynamic shared memory | request within the 64 KiB per-block cap; `cudaFuncSetAttribute` used in workbench code | same family-inherited cap; confirm |
| C600 comparison | mcoplib probes `sharedMemPerBlock > 65536` to detect C600-class devices (`mcoplib/op/vllm/layernorm_kernels.cu:2534`); this uses the same property axis | C500/C550 use xcore1000; the C600 probe is separate |
| Registers | `__launch_bounds__` can cap registers and prevent spills; per-wave caps 256 MTREG / 104 STREG | family-inherited C500-class caps; confirm |
| SDK | MACA 3.8.2.6, mxcc 1.0.0 on the verified C500 host | record the C550 SDK before a measured claim |

See `hw-compiler-targets` for the target and version mapping.

## Evidence

| Source ID | Exact path or locator | Supports |
|---|---|---|
| `exp-c500-device-query` | `sources/experiments/exp-c500-device-query.md`, results table | shared 65536 B, regs 131072, L2 8388608 B, HBM capacity, 1800 MHz, 4096-bit bus |
| `doc-metax-c500-architecture` | `/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/c500-architecture.md`, "存储子系统", "寄存器类型详解", "缓存层级关系", "数据通路类型", "Microbenchmark 参考值" | MTREG/STREG, shared/L1/L2/HBM latency and bandwidth, cache geometry, half duplex |
| `doc-metax-c500-hw-limitations` | `/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/hw-limitations.md`, "Private Memory", "Partial Write", "Page Size Dilemma" | private memory, partial write, page-size unresolved note |
| `doc-metax-kernel-optimization` | `/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md` | occupancy, bank-conflict widths, GVM/BSM buffers, coalescing, load-width merging |
| `doc-mcoplib-c500-optimization-guide` | `/mnt2/kezengxiang/inference/kerenl/mcoplib/Skills/optimized-cuda-kernels/references/c500-optimization-guide.md:16-26,124-129` | 1.55 TB/s claim, L1/L2 32 KB/8 MB, 164 KB comment |
| `doc-mcoplib-c600-optimization-guide` | `/mnt2/kezengxiang/inference/kerenl/mcoplib/Skills/optimized-cuda-kernels/references/c600-optimization-guide.md:43-48` | C600-U 128 KB/AP, 32 KB L1, 2 MB L2 as a contrast, not a C500/C550 fact |
| `repo-flashattn-kernel-traits` | `sources/repos/flashattn/kernel-traits.md`; header `/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h` | xcore1000 shared-memory cap 64 KiB vs xcore1500 128 KiB in consumer kernels |

## Related Techniques

This page is the basis for:

- `technique-shared-memory-tiling` and `technique-swizzling` — bank-conflict-free staging.
- `technique-vectorized-loads` — coalesced global access and transaction widths.
- `technique-double-buffering` and `technique-async-copy-maca` — BSM staging and overlap.
- `technique-persistent-kernels` — L2-aware tile scheduling.
- `technique-register-budgeting` — register/private-memory trade-offs.

On C550, start from the family-inherited capacities; require a C550 capacity query
before publishing a measured claim.

## Related Kernels

Memory-hierarchy assumptions are visible in these kernel pages:

- FlashMLA and flashattn attention kernels: shared-memory staging and 64 KiB/128 KiB
  xcore caps (`repo-flashattn-kernel-traits`).
- mcTlass GEMM templates: shared-memory multistage pipelines (`repo-mctlass-readme-mx`).
- mcoplib normalization, cache and quantization kernels: the C500/C600 case studies in
  `doc-mcoplib-c500-optimization-guide` and `doc-mcoplib-c600-optimization-guide`.
