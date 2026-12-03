---
id: pattern-pipeline-stalls
title: Pipeline stalls and GVM/BSM congestion
type: pattern
chips: [c500, c550]
tags: [maca, pipeline-stalls, software-pipeline, async-copy, double-buffering, gvm, bsm, barrier, profiling, optimization-guide, limitations]
symptoms: [pipeline-stalls, low-throughput, low-occupancy]
confidence: source-reported
candidate_techniques:
  - technique-double-buffering
  - technique-async-copy-maca
  - technique-shared-memory-tiling
  - technique-swizzling
  - technique-persistent-kernels
  - technique-ping-pong-scheduling
related:
  - pattern-memory-bound
  - pattern-shared-memory-pressure
  - pattern-low-occupancy
  - pattern-wave-tail
  - hw-memory-hierarchy
  - hw-c500
  - kernel-flash-attention
sources:
  - doc-metax-kernel-optimization
  - doc-metax-gemm-optimization
  - doc-metax-c500-architecture
  - doc-metax-trace-report
  - doc-mcoplib-c500-optimization-guide
  - repo-flashattn-kernel-traits
evidence_basis: >-
  GVM/BSM buffer rules, issue latencies and async-copy substitution from the vendor
  guides; trace stall/issue metrics. No C500 profiler trace in the corpus confirms a
  named kernel's stall was a pipeline bubble.
---

# Pipeline stalls and GVM/BSM congestion

## Symptom

A multistage mainloop that should overlap load and compute runs at the speed of
the load plus the compute, not their maximum. The classic signs:

- `nop_pct > 10` or `real_ipc < 10` with **no** memory-pressure signal.
- `gvm_pct > 25`, `gvm_600cy_peak >= 13`, or `bsm_pct > 30`.
- A wait/barrier immediately after issuing a copy, so nothing overlaps.
- Increasing stages makes it slower, not faster (GVM/BSM congestion or occupancy
  loss).

On C500 the pipeline is not the NVIDIA `cp.async` pipeline. The MACA path uses
BSM plus an arrive counter, and the NVIDIA PTX `cp.async` path is compiled out in
the mcTlass/CuTe MACA branch (see `technique-async-copy-maca` for the verbatim
header evidence). Porting the synchronization without checking the substitution
produces both stalls and wrong results.

## Diagnostic evidence

### Buffers and issue limits

| Resource | Limit | Source |
|---|---|---|
| GVM buffer | <= 12 in-flight entries normal; **13-16 congested; >= 17 severe** | `doc-metax-kernel-optimization` |
| GVM severe signal | `gvm_600cy_peak >= 13` (entries waiting >= 600 cycles) | `doc-metax-trace-report` |
| GVM duty | `gvm_pct > 25` = queue pressure | `doc-metax-trace-report` |
| BSM buffer | **16 entries**, two channels (PEU0/1, PEU2/3); `sts` cannot issue on consecutive cycles; four consecutive BSM instructions can saturate | `doc-metax-kernel-optimization`, `doc-metax-gemm-optimization` |
| BSM duty | `bsm_pct > 30` | `doc-metax-trace-report` |
| Shared latency | ~60-64 cycles | `doc-metax-c500-architecture` |
| L2 latency | ~170-200 cycles | `doc-metax-c500-architecture` |
| DRAM latency | ~420 cycles | `doc-metax-c500-architecture` |
| Instruction issue | most instructions every 4 cycles; `fmma` 32 cycles | `doc-metax-gemm-optimization` |
| S-register channel | STE and GVM share the S-register access channel; GVM congestion stalls STE | `doc-metax-kernel-optimization` |

### Stall readout

- The ISU stall layout is **issue-side**, not NVIDIA per-warp stall reasons; MACA
  has no `warp_issue_stalled_*` equivalent (`doc-metax-trace-report`).
- CycleTrace categories (`MTE`, `STE`, `MMA`, `BSM`, `GLOBAL`, `ARRIVE`, `LDU`)
  give instruction distribution, not latency. `dur=4` is an issue slot; the
  source-line model uses MTE transcendental 16 cycles, other MTE/STE/ARRIVE 4,
  LDU 64, MMA 16. Do not read a bubble duration from `dur`.
- mcProfiler replay can inflate kernel wall time 10-100x; use counter ratios, not
  absolute replay time.
- A barrier/arrive count is not a wait time: the NCU mapping notes that MACA's
  barrier proxy does not expose wait cycles, and `drain` maps only approximately
  to WIF quartiles.

## Confirmed root causes in source

No C500 profiler trace in the collected material confirms a named kernel's stall
as a pipeline bubble, so no cause is profiler-confirmed. The source establishes:

- **The GVM 12/13/17 and BSM 16-entry/two-channel limits** and the `sts`
  consecutive-cycle restriction (`doc-metax-kernel-optimization`).
- **The async substitution**: MACA uses BSM plus `__builtin_mxc_arrive_gvmcnt` /
  `__builtin_mxc_arrive(64)` and a barrier; NVIDIA uses `cp.async` plus
  commit/wait groups (`doc-metax-gemm-optimization`). The mctlass path reports
  `MACA_CP_ASYNC_ACTIVATED 0` under `__MACA_ARCH__` (recorded verbatim in
  `technique-async-copy-maca`); a direct `cp.async.wait_group` port is not valid
  on MACA.
- **Wait placement is both a correctness and a throughput issue**: the workbench's
  async-copy experience notes record that waiting too early gives no overlap,
  waiting too late reads incomplete data, and a barrier per tiny operation or a
  too-wide barrier scope creates bubbles. This is experience-level evidence, not
  a profiler trace.
- **The measured BK regression**: `128_512_1124` BK=64 scalar 5.91x versus BK=32
  scalar 2.88x. Doubling BK without widening loads doubled scalar loads and
  cancelled the barrier reduction (`doc-metax-gemm-optimization`).
- **The C500 guide's double-buffer cases** (dsv3 fused-A GEMM with mbarrier,
  Marlin W4A16 with commit groups, QServe W4A8 with `__pipeline_*`;
  `doc-mcoplib-c500-optimization-guide`) show that
  Hopper-style source can be compiled through cucc, but this is source-reported,
  not a C500 profiler result.

## Possible root causes (hypothesis)

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **Wait too early**: the copy is awaited immediately after issue | Inspect placement; the source rule is wait immediately before the first read |
| 2 | **Wait too late**: the compute reads before arrival | Correctness check first; a race can look like a "fast" kernel |
| 3 | **Too few stages** for the latency: 1-2 stages cannot cover 420-cycle DRAM | Increase stages and see whether `nop_pct` and time fall together |
| 4 | **Too many stages**: GVM entries >= 13 or shared footprint kills occupancy | `gvm_600cy_peak`, `gvm_pct`, shared occupancy; reduce stages |
| 5 | **Narrow copies**: many `b32` stores fill the 16-entry BSM buffer | `bsm_pct > 30` with no conflict cycles; widen to 64/128-bit and coalesce |
| 6 | **Barrier overuse**: barrier per stage/per tiny op, or wide `__syncthreads()` scope | Count barriers; `__syncwarp()` is cheaper; narrow the scope |
| 7 | **STE/GVM channel contention**: base-address arithmetic competes with the copy | High STE + GVM; keep MTREG offsets instead of repeated STE address adds |
| 8 | **Dependency chain, not buffering**: too few independent MMAs | `nop_pct` high but GVM/BSM clean; unroll/reorder |
| 9 | **`__ldg`/cache-hint assumption**: hint failed to compile or was ignored | One measured case failed host compilation in the MACA cu-bridge environment; use a fallback |
| 10 | **Prefetch is counterproductive**: the kernel is already at the memory roof | Achieved bandwidth near 1558 GB/s read; adding overlap cannot exceed it |

## Candidate techniques

- `technique-double-buffering` — the core fix for 1/3/4: ring stages with a
  prologue and a wait immediately before use.
- `technique-async-copy-maca` — use the MACA builtin path, not the NVIDIA PTX
  path; verify 16 B alignment and the arrive/barrier pairing.
- `technique-shared-memory-tiling` — size the stage tile so stages fit 64 KiB and
  leave occupancy headroom.
- `technique-swizzling` — remove shared bank conflicts that stall the MMA feed.
- `technique-persistent-kernels` — amortize prologue/epilogue and keep the
  pipeline full across tiles.
- `technique-ping-pong-scheduling` — alternate producer/consumer work so one
  side's wait is the other side's issue.

## Verified / attempted cases

- **`128_512_1124` BF16 GEMM** (`doc-metax-gemm-optimization`): BK=16 scalar 7.10x,
  BK=32 scalar 2.88x, BK=64 scalar 5.91x, BK=64 + `int4` 1.44x. The BK=64 scalar
  regression is the measured "more stages worth of work, same narrow copies"
  failure: the barrier count fell but the load count doubled.
- **dsv3_fused_a_gemm** (`repo-mcoplib-readme`; source-level): a Hopper-style
  pipeline with `cp.async.cg.shared.global.L2::128B`, `ldmatrix`, `mbarrier` and
  `griddepcontrol`, executed on MACA via cucc. This is a source-portability fact,
  not evidence that the pipeline is optimal on C500.
- **FlashMLA / flashattn tile tables** (`repo-flashmla-kernel-traits`,
  `repo-flashattn-kernel-traits`): stage counts are part of the per-head-dim tile
  choice (e.g. 16x16/4-warp with 1 stage on xcore1000); the cap, not a universal
  "4 stages", decides.
- **C600-U case D** (`doc-mcoplib-c600-optimization-guide`): `moe_swiglu`
  101 -> 593 GB/s, and a removal-of-exp probe reached 940 GB/s. Adjacent chip;
  it illustrates that a transcendental/latency chain, not just the copy, can be
  the bubble.
- **No C500 bubble trace** exists in the corpus; all GVM/BSM thresholds are the
  measurement contract to collect.

## What NOT to conclude

- **"High NOP means add stages."** NOP can come from a dependency chain, a
  barrier, low occupancy or a tail. Rule out those first.
- **"BSM stall means bank conflict."** It means shared-issue pressure; require
  conflict cycles or shared efficiency in the 0-80 range
  (`pattern-shared-memory-pressure`).
- **"`dur=4` in CycleTrace is a 4-cycle stall."** It is an issue slot; MMA is
  shown as 4 cycles even though its latency is longer.
- **"cp.async works on MACA because the source compiles."** The NVIDIA PTX path is
  disabled in the mcTlass/CuTe MACA branch; the MACA path is BSM + arrive/barrier.
- **"More stages always improve overlap."** At >= 13 GVM entries the buffer is
  congested, and each stage costs shared memory and occupancy.
- **"A barrier count reduction is always a win."** Removing a barrier can create a
  race; correctness precedes the performance claim.
- **"GVM 12/13/17 is C550-verified."** It is a C500 source-reported rule; use it
  as the family-inherited starting rule and verify the C550 buffer model before a
  stall diagnosis.

## Minimal instrumentation

```cpp
// MACA multistage shape (conceptual): issue the copy ahead, arrive on it,
// then barrier before the first read of that stage. The exact builtin
// sequence is kernel-specific; see technique-async-copy-maca.
for (int k = 0; k < k_tiles; ++k) {
    if (k + kStages - 1 < k_tiles) {
        copy_global_to_bsm(stage(k + kStages - 1));   // ldg_b128_bsm...
        __builtin_mxc_arrive_gvmcnt(64);              // record the in-flight copy
    }
    __builtin_mxc_barrier_inst();                     // wait for the stage to be present
    mma_on_stage(stage(k));
}
```

```bash
# Stall and buffer view for one shape.
/opt/maca/bin/mcTracer --odname trace_pipe ./bench_gemm --shape 4096x4096x4096
# Read: nop_pct, real_ipc, gvm_pct, gvm_600cy_peak, bsm_pct.
# Cross-check with CycleTrace categories (ARRIVE/GLOBAL/BSM/MMA), not dur.
```

If `gvm_600cy_peak >= 13` and `bsm_pct > 30` together, reduce outstanding stages
and widen each copy before adding another stage. If both are low and `nop_pct`
is high, look at the dependency chain or occupancy instead.

## Related pages

`pattern-memory-bound` (when the stall is really the roof), `pattern-shared-memory-pressure`
(BSM capacity/conflict), `pattern-low-occupancy` (latency hiding across warps),
`hw-memory-hierarchy` (latencies), and `kernel-flash-attention` (a real staged
attention pipeline).
