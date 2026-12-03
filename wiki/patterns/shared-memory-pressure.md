---
id: pattern-shared-memory-pressure
title: Shared-memory pressure and BSM limits
type: pattern
chips: [c500, c550]
tags: [maca, shared-memory-pressure, shared-memory, shared-memory-tiling, bank-conflict-avoidance, swizzling, occupancy-tuning, bsm, profiling, limitations]
symptoms: [shared-memory-pressure, bank-conflict, low-occupancy, low-throughput]
confidence: source-reported
candidate_techniques:
  - technique-shared-memory-tiling
  - technique-swizzling
  - technique-double-buffering
  - technique-async-copy-maca
  - technique-split-k
  - technique-epilogue-fusion
related:
  - pattern-low-occupancy
  - pattern-register-pressure
  - pattern-pipeline-stalls
  - pattern-compute-bound
  - hw-memory-hierarchy
  - hw-c500
  - kernel-flashmla
sources:
  - doc-metax-c500-architecture
  - doc-metax-kernel-optimization
  - doc-metax-gemm-optimization
  - doc-metax-trace-report
  - exp-c500-device-query
  - repo-flashmla-kernel-traits
evidence_basis: >-
  Runtime 64 KiB shared/AP, architecture bank and BSM facts, trace metric rules, and
  verbatim FlashMLA shared-memory caps. Bank-conflict evidence in the source is a
  profiler-defined signature; no C500 trace in the corpus demonstrates a named kernel.
---

# Shared-memory pressure and BSM limits

## Symptom

A GEMM, attention or transpose kernel whose tile fits on paper but runs at low
occupancy, stalls on shared-memory issue, or shows bank conflicts. Typical
complaints: "the 4-stage tile uses all 64 KiB", "shared access efficiency is 60%",
"BSM stall is 35%", "the kernel is slower after increasing BK".

Shared memory is a three-way constraint on C500: capacity per AP (64 KiB), issue
bandwidth/entry count of the BSM (16 entries, two channels), and the bank mapping
(32 banks x 4 B). A change that fixes one can break another. This page separates
capacity, conflict and issue pressure.

## Diagnostic evidence

### Capacity

- **64 KiB (65536 B) per AP**, runtime-verified (`exp-c500-device-query`;
  `doc-metax-c500-architecture` reports 64 KB/AP, 32 banks, 128 B/cycle).
- One block maps to one AP; the shared allocation of a block is what caps
  residency. `shared_memory_occupancy_pct` and
  `effective_occupancy_pct = min(mtreg, shared)` expose the cap
  (`doc-metax-trace-report`).
- Per-stage cost is `(BM*BK + BN*BK) * element_bytes`; a 128x128x32 bf16 tile is
  16 KiB per stage, so 4 stages exactly fill 64 KiB before any epilogue or
  padding. A 128x64x32 bf16 tile is 12 KiB per stage; 4 stages = 48 KiB.
- FlashMLA records the chip split: **64 KiB on xcore1000, 128 KiB on xcore1500**
  (`repo-flashmla-kernel-traits`). The 128 KiB value is a C600U/xcore1500 fact
  and must not be used for C500.
- The "max 16 KB per block" figure that appears in one vendor guide is
  unreconciled with the 64 KiB/AP value; the runtime query and architecture page
  agree on 65536 B, so use 64 KiB and flag the 16 KB claim as a conflict.

### Bank conflicts

- 32 banks x 4 B; same bank + different address = n-way conflict (1/n
  throughput); same bank + same address = broadcast (`doc-metax-kernel-optimization`).
- Width groups: `b16`/`b32` are judged over 32-thread phases, `b64` over 16 threads,
  `b128` over 8. A 64-thread wave with 32-bit data is served in two 32-thread
  phases, so a pattern that is conflict-free in one phase can still conflict in
  the other.
- Conflict metrics: `avg_conflict_cycles_per_inst > 0.5`, or
  `0 < shared_memory_efficiency_pct < 80` (80-95 is medium). `shared_efficiency = 0`
  with conflict cycles = 0 is **unavailable**, not a conflict
  (`doc-metax-trace-report`).
- A BSM/WSM stall is shared-issue pressure, **not proof of a bank conflict**. The
  trace contract says to use mcProfiler conflict cycles, plus mcTracer shared
  bytes/occupancy or CycleTrace BSM/WSM presence as secondary evidence only.

### BSM issue

- The BSM buffer has **16 entries** and two channels: PEU0/1 share one channel and
  PEU2/3 the other. Four PEUs issuing four consecutive BSM instructions can
  saturate the buffer; `sts` cannot issue on consecutive cycles
  (`doc-metax-kernel-optimization`, `doc-metax-gemm-optimization`).
- `bsm_pct > 30` is the trace playbook's shared-issue signal. It says shared issue
  pressure; it does not distinguish conflict from raw instruction count.
- Over-wide shared vectors raise WSM/BSM pressure; treat that as a regression
  candidate when a vector-width change slows the kernel.

## Confirmed root causes in source

No C500 profiler trace in the collected material shows a named kernel whose
limiter was shared-memory pressure, so no cause is profiler-confirmed. The source
does establish:

- **The capacity and bank geometry** (64 KiB/AP, 32 banks x 4 B, 128 B/cycle,
  ~60-cycle shared latency) from the runtime query and architecture page.
- **The BSM 16-entry / two-channel issue rule** and the `sts` consecutive-cycle
  restriction (`doc-metax-gemm-optimization`, `doc-metax-kernel-optimization`).
- **The bank-conflict measurement contract**: conflict cycles per instruction and
  shared efficiency, with the 0/0 unavailability caveat (`doc-metax-trace-report`).
- **A measured shared-tile loading rule**: when `LOAD_VEC = BK / (THREADS / BM) >= 8`,
  scalar loads must become `int4`, and the best BK is the one that makes
  `LOAD_VEC = 8` (`doc-metax-gemm-optimization`). This is a measured static A/B,
  not a profiler case.
- **FlashMLA's xcore1000 shared cap** of 64 KiB, with tile/stage choices derived
  from it (`repo-flashmla-kernel-traits`).

## Possible root causes (hypothesis)

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **Tile x stage exceeds the budget**: 4-stage 128x128 bf16 fills 64 KiB, leaving no room for padding/epilogue and forcing 1 block/AP | Compute `(BM*BK+BN*BK)*bytes*stages`; compare with 65536 and with `shared_memory_occupancy_pct` |
| 2 | **Too many stages for the shape**: shallow K never amortizes the pipeline; a single stage wins | Measure stages 1-4 on the same shape; the source says shallow K can prefer single buffering |
| 3 | **Bank conflicts on a row-major A tile**: row stride aligns lanes to the same bank | `avg_conflict_cycles_per_inst > 0.5`; try padding `BK+1` or an XOR swizzle A/B |
| 4 | **Padding breaks the async-copy layout**: the transfer layout and compute layout diverge | Correctness first; the source warns padding plus async copy can read wrong addresses |
| 5 | **Over-wide shared vector**: one instruction's vector spans banks badly or raises BSM pressure | Compare `b128` vs `b64`/`b32` variants; watch `bsm_pct` and shared efficiency |
| 6 | **Narrow stores fill the BSM queue**: a stage copy split into many `b32` `sts` | `bsm_pct > 30` with no conflict cycles; widen the copy and reduce instruction count |
| 7 | **Shared memory used without reuse**: staging a value read once | Reuse count per staged byte; if 1, read directly to registers |
| 8 | **Dynamic shared request too large**: launch fails or occupancy drops to zero | Host-side request vs 65536; source examples use `smem_size >= 32*1024` for a legal dynamic request |
| 9 | **Barrier scope/serialization**: a barrier per stage or a wide `__syncthreads()` | Barrier count and NOP; see `pattern-pipeline-stalls` |
| 10 | **Blaming shared when it is the epilogue**: output staging or an intermediate write dominates | Shared duty low; global write bytes high; `pattern-memory-bound` |

## Candidate techniques

- `technique-shared-memory-tiling` — the primary lever: size the tile and stage
  count to the 64 KiB budget and the reuse count.
- `technique-swizzling` — remove bank conflicts without padding; row-major A needs
  a swizzle, while column-major A (row-major B) is essentially conflict-free in the
  source's GEMM notes.
- `technique-double-buffering` — overlap transfer and MMA; costs one stage of
  capacity per extra buffer.
- `technique-async-copy-maca` — move global -> shared without burning registers;
  verify the intrinsic path and 16 B alignment before relying on it.
- `technique-split-k` — reduces the per-block K range and can allow a smaller tile
  or fewer stages when K is deep.
- `technique-epilogue-fusion` — removes a separate shared/global staging step for
  bias, activation or quant.

## Verified / attempted cases

- **`128_512_1124` BF16 GEMM** (`doc-metax-gemm-optimization`): BK=16 scalar 7.10x,
  BK=32 scalar 2.88x, BK=64 scalar 5.91x, BK=64 + `int4` 1.44x. Increasing BK
  raises the shared tile per stage; without wide loads it doubles the scalar load
  count and cancels the barrier reduction. This is the measured case behind the
  `LOAD_VEC = 8` rule.
- **FlashMLA shared caps** (`repo-flashmla-kernel-traits`): xcore1000 dense tiles
  include 64x16/8 warps, 32x16/4 warps and 16x16/4 warps (1 stage); xcore1500 uses
  64x32/8 warps. The 64 KiB cap forces the small-tile/1-stage choice on xcore1000
  for some head dimensions.
- **TileOPs-Metax** sizes its MACA grouped-GEMM stage count from a 64 KiB
  shared budget (`repo-tileops-readme`).
- **C600-U, adjacent only** (`doc-mcoplib-c600-optimization-guide`): 128 KB/AP,
  used by cases that stage larger tiles. Do not port those tile shapes to C500.
- **No C500 conflict trace** is present in the corpus; the conflict metrics above
  are the contract to collect, not a reproduced result.

## What NOT to conclude

- **"BSM stall means bank conflict."** The trace contract explicitly separates
  shared-issue pressure from conflict; require `avg_conflict_cycles_per_inst` or
  low shared efficiency in the 0-80 range.
- **"`shared_efficiency = 0` means all conflicts."** With zero conflict cycles it
  is unavailable; re-collect.
- **"64 KiB is per block on every MetaX chip."** It is per AP on this C500, and
  FlashMLA records 128 KiB on xcore1500. The "16 KB per block" claim in one guide
  is unreconciled; do not use it as a second cap.
- **"Bigger tiles are always better."** A 4-stage 128x128 tile can monopolize the
  AP and drop occupancy; the source's edge-tile/tail note and the measured BK
  regression both cut against it.
- **"Padding is free."** Padding changes the transfer layout and can break async
  copy assumptions; swizzle instead when the copy path must stay layout-compatible.
- **"Shared-memory tuning is C550-verified."** C550 has no measurement; 64 KiB
  and 32-bank behavior are family-inherited starting points, to confirm on C550.
- **"A shared-memory kernel is automatically faster than a register kernel."**
  Staging pays only when reuse is at least 2 and the occupancy loss is smaller
  than the traffic saved.

## Minimal instrumentation

```python
# Stage budget for a bf16 GEMM tile on C500 (65536 B/AP).
def stages(BM, BN, BK, elt=2, budget=65536):
    per_stage = (BM * BK + BN * BK) * elt
    return per_stage, budget // per_stage

for tile in [(128, 128, 32), (128, 64, 32), (64, 64, 32)]:
    per, n = stages(*tile)
    print(tile, "per_stage", per, "max_stages", n)

# (128,128,32) -> 16384 B/stage, 4 stages
# (128,64,32)  -> 12288 B/stage, 5 stages (4 leaves room for padding/epilogue)
# (64,64,32)   ->  8192 B/stage, 8 stages
```

```bash
# Collect the shared-memory view for one shape.
/opt/maca/bin/mcTracer --odname trace_smem ./bench_gemm --shape 4096x4096x4096
# Read: shared_memory_occupancy_pct, avg_conflict_cycles_per_inst,
#       shared_memory_efficiency_pct, bsm_pct.
```

If capacity is the cap, reduce stages or tile. If conflicts dominate at acceptable
occupancy, swizzle/pad. If BSM issue dominates with no conflicts, widen and
coalesce the shared stores before changing the tile.

## Related pages

`pattern-low-occupancy` (capacity vs residency), `pattern-register-pressure` (the
other resource cap), `pattern-pipeline-stalls` (BSM/arrive waits), `hw-memory-hierarchy`
(banks and BSM), and `kernel-flashmla` (64 KiB staging under a real head dimension).
