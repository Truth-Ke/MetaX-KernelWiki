---
id: pattern-low-occupancy
title: Low occupancy and latency hiding
type: pattern
chips: [c500, c550]
tags: [maca, low-occupancy, occupancy-tuning, latency, wave64, register-budgeting, shared-memory, profiling, optimization-guide, limitations]
symptoms: [low-occupancy, low-throughput, pipeline-stalls]
confidence: source-reported
candidate_techniques:
  - technique-occupancy-tuning
  - technique-thread-coarsening
  - technique-persistent-kernels
  - technique-split-k
  - technique-shared-memory-tiling
  - technique-vectorized-loads
related:
  - pattern-register-pressure
  - pattern-shared-memory-pressure
  - pattern-wave-tail
  - pattern-pipeline-stalls
  - pattern-memory-bound
  - hw-maca-execution-model
  - hw-c500
  - kernel-rmsnorm
sources:
  - doc-metax-kernel-optimization
  - doc-metax-c500-architecture
  - doc-metax-c500-hw-limitations
  - doc-metax-trace-report
  - exp-c500-device-query
  - doc-mcoplib-c600-optimization-guide
evidence_basis: >-
  Runtime AP/thread/shared/register query, the source-reported occupancy formula and
  the trace contract's low-occupancy rule. No C500 profiler trace in the corpus shows a
  kernel whose limiter was occupancy; the C600-U case is adjacent-chip evidence only.
---

# Low occupancy and latency hiding

## Symptom

Few resident waves per AP, visible idle PEUs, and a kernel that cannot hide memory
or MMA latency. The usual complaint is "the GPU is only 20% utilized" or "the
kernel has 2 waves per AP". The number may be real, but occupancy is a *resource
measurement*, not a performance verdict: a kernel at 1 wave/AP can be at the
roofline if it has enough instruction-level parallelism, and a kernel at 8
waves/AP can still stall on a dependency chain.

## Diagnostic evidence

### The occupancy formula

The source-reported static occupancy for C500 is:

```
StaticActiveWarp = min(floor(2048 / mtreg), floor(800 / streg))
```

where `mtreg` is the vector registers per wave and `streg` the scalar registers
per wave (`doc-metax-kernel-optimization`, `doc-metax-c500-architecture`). The
two terms use different budgets (2048 MTREG per AP, 800 STREG per PEU), so treat
the result as a conservative wave count, not an exact per-AP residency. With the
per-wave caps of 256 MTREG and 104 STREG the formula yields 7, one below the
8-wave/PEU residency maximum.

C500 runtime capacities (`exp-c500-device-query`): 104 AP, 4 PEU/AP, wave 64,
2048 threads/AP, 1024 threads/block, 65536 B shared/AP, 131072 x 32-bit
registers/AP, 8 MiB L2. The execution model adds 8 resident waves per PEU and
5 issue slots per cycle (`doc-metax-c500-architecture`).

### What to read

| Signal | Rule in the source | Caveat |
|---|---|---|
| `effective_occupancy_pct` | `0 < value < 25` triggers the low-occupancy rule (`doc-metax-trace-report`) | It is `min(mtreg_occupancy, shared_memory_occupancy)` and **excludes streg**; `0` means unavailable/contradictory, not low |
| `mtreg_occupancy_pct`, `shared_memory_occupancy_pct` | Which resource caps residency | Kernel type and achieved waves decide whether that cap matters |
| `achieved waves`, `dispatched waves`, `Average Wave life cycles` | Whether the grid actually fills the machine | Compare with the wave math below |
| `wif_p75 / wif_p25 > 2` | Wave-in-flight quartile spread = tail | A tail can look like low occupancy; see `pattern-wave-tail` |
| `dpc_compute_imbalance > 20%` | DPC-level imbalance | 8 DPCs, 13-14 APs each |
| `nop_pct > 10` or `real_ipc < 10` without memory pressure | Latency hiding is failing | That is the *consequence*; occupancy may or may not be the cause |
| `private_per_thread > 0` | Compile-time spill report | `0` does not prove no runtime spill (`pattern-register-pressure`) |

Recommended operating point in the source: **at least 8 active warps/AP (25%)**
for throughput kernels; compute-bound kernels should have at least `AP count x 4`
active warps; memory-bound kernels should have at least 64 blocks
(`doc-metax-kernel-optimization`). These are experience rules, not hardware
limits.

### Occupancy is not latency hiding

Occupancy supplies *candidate* warps to issue; latency hiding is whether the
scheduler finds independent work when the current warp stalls. A kernel with 1-2
waves per AP and 8 independent MMAs in flight can beat a 8-wave kernel with a
serial dependency chain. The measured ReLU case makes the point from the other
side: a persistent 104-block grid (one block per AP) reached ratio 0.472 versus
0.455 for a full 8192-block grid on the same 16.7M-element tensor
(`doc-mcoplib-c500-optimization-guide`). More blocks did not help a streaming
kernel that was already bandwidth-limited.

## Confirmed root causes in source

No C500 profiler trace in the collected material pins a kernel's limiter to
occupancy, so no cause is profiler-confirmed. The source does establish:

- **The formula and the per-wave caps** (`doc-metax-kernel-optimization`,
  `doc-metax-c500-architecture`): 256 MTREG and 104 STREG per wave; the STREG
  cap alone can keep a wave below the 8-wave PEU maximum.
- **A 128-thread block is 2 waves on a 4-PEU AP**, using only 2 of 4 PEUs; the
  source recommends block >= 512 for elementwise kernels (`doc-metax-kernel-optimization`,
  `doc-metax-c500-hw-limitations`).
- **`effective_occupancy_pct == 0` is not a measurement of low occupancy**
  (`doc-metax-trace-report`); the mcTracer field name `shared_memeory_occupancy`
  contains a known typo, so parse by position/alias, not by the misspelled name.
- **Private memory is off-chip and spills are the first-priority diagnosis**, ahead
  of bank conflicts and occupancy, in the trace playbook (`doc-metax-trace-report`,
  `doc-metax-c500-hw-limitations`).

## Possible root causes (hypothesis)

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **Block too small**: 128 threads = 2 waves, 2 PEUs idle | Grid/block report; changing to 512 should raise achieved waves and duty without changing work |
| 2 | **MTREG cap**: large accumulators/fragments use up to 256 MTREG/wave | `mtreg_occupancy_pct` is the minimum; lowering registers should raise residency |
| 3 | **STREG cap**: 104 STREG/wave limits to 7 waves even when registers look free | `streg` per-wave report; source advice is to prefer more MTREG offsets over repeated STE base-address adds |
| 4 | **Shared-memory footprint**: tile x stages exceeds a comfortable fraction of 64 KiB/AP | `shared_memory_occupancy_pct`; reduce tile or stages (`pattern-shared-memory-pressure`) |
| 5 | **Grid too small**: fewer blocks than APs (decode, small M/N, one block per row) | Achieved << dispatched waves or grid < 104; `pattern-wave-tail` |
| 6 | **Dependency chain**: full occupancy but no independent instructions | High NOP with high occupancy; unroll, reorder, or increase ILP |
| 7 | **Long-latency loads not overlapped**: DRAM ~420 cycles, L2 ~170, shared ~60 (source microbench) | Occupancy may be adequate but in-flight loads per warp are too few; raise ILP or pipeline depth |
| 8 | **Barrier scope**: a wide `__syncthreads()` serializes warps and makes occupancy irrelevant | Barrier count/scope; `__syncwarp()` is cheaper than `__syncthreads()` |
| 9 | **Launch tail**: the last wave has few blocks | `wif` quartiles; fix with scheduling, not occupancy |
| 10 | **Misread field**: `effective_occupancy_pct == 0` treated as low, or the misspelled mcTracer field parsed as zero | Re-collect or cross-check with `mtreg`/shared/achieved waves before editing |

## Candidate techniques

- `technique-occupancy-tuning` — choose block size, per-thread work and launch
  bounds against the formula; raise residency only when the kernel is latency-limited.
- `technique-thread-coarsening` — fewer, fatter threads can reduce scheduling and
  instruction overhead; it also raises registers, so verify both directions.
- `technique-persistent-kernels` — decouples grid size from work size; useful when
  a small grid underpins occupancy or the tail dominates.
- `technique-split-k` — adds blocks along K when the MxN plane cannot fill 104 APs.
- `technique-shared-memory-tiling` — can *lower* occupancy; use only when reuse
  gains exceed the residency loss.
- `technique-vectorized-loads` — more bytes per instruction gives each warp more
  useful work per issue slot, which is latency hiding by another name.

## Verified / attempted cases

Source-measured, no profiler counters:

- **ReLU `[1024, 16384]` fp32 on C500**: block 512 + float4 + full grid was best
  (0.455); block 256 0.462; block 1024 0.471; persistent 104 blocks 0.472; 8
  elements/thread regressed to 0.671 from register pressure
  (`doc-mcoplib-c500-optimization-guide`). Block 512 beat both smaller and larger
  blocks, consistent with the >=512 recommendation, but the persistent grid shows
  that "one block per AP" is not automatically best.
- **C600-U `fused_add_rmsnorm`** (`doc-mcoplib-c600-optimization-guide`): NT=128
  with 4 registers per thread was the sweet spot; NT=64 with 8 registers per
  thread collapsed to 423 GB/s. Adjacent chip only: this is an ILP/occupancy
  trade-off illustration, not a C500 threshold.
- **GEMM shape rules in the workbench's static A/B case library**: deep-K
  shapes keep a ~64-block grid for occupancy, and a block covering 8 warps is the
  rationale for block >= 512. These are tuning heuristics, not measured C500
  limits.

## What NOT to conclude

- **"Low occupancy is the bottleneck."** Check the roofline first. If the kernel is
  near its ceiling, raising occupancy will not help and may hurt.
- **"`effective_occupancy_pct == 0` means zero occupancy."** It means
  unavailable/contradictory; only `0 < value < 25` triggers the rule.
- **"Occupancy == latency hiding."** Warps are candidates, not overlap. A
  dependency-bound kernel needs ILP/pipelining even at full occupancy.
- **"More blocks always help."** The persistent 104-block ReLU result and the
  8192-block result differ by 4%; block count is not a proxy for performance.
- **"The formula is exact."** It is source-reported, mixes AP and PEU budgets, and
  excludes streg from `effective_occupancy`. Use it to compare configurations,
  not to predict a wave count to the unit.
- **"C500's 2048/800 formula is C550-verified."** C550 has no register/shared
  measurement; compute a family-inherited estimate from C500 constants, then
  re-measure the limits on C550.
- **"Block 1024 is always better because it is the maximum."** The measured ReLU
  case ranked block 512 above block 1024.

## Minimal instrumentation

```python
# Static occupancy estimate, C500 formula (source-reported).
def waves_per_ap(mtreg, streg):
    return min(2048 // mtreg, 800 // streg)

for mt, st in [(64, 24), (128, 40), (256, 104)]:
    print(f"mtreg={mt:3d} streg={st:3d} -> {waves_per_ap(mt, st)} waves")

# mtreg=256 streg=104 -> 7, one below the 8-wave/PEU residency maximum.
```

```bash
# Runtime capacities and achieved residency.
python3 -c "import torch;p=torch.cuda.get_device_properties(0);print(p.multi_processor_count,p.warp_size,p.max_threads_per_multi_processor,p.max_threads_per_block,p.shared_memory_per_multiprocessor,p.regs_per_multiprocessor)"
# 104 64 2048 1024 65536 131072
```

Cross-check the static estimate against mcProfiler `achieved waves`,
`mtreg_occupancy_pct`, `shared_memory_occupancy_pct` and the `wif` quartiles.
Only if the kernel is latency-limited *and* a resource cap is the reason should
occupancy tuning be the first edit.

## Related pages

`pattern-register-pressure` (the MTREG/STREG side), `pattern-shared-memory-pressure`
(the shared side), `pattern-wave-tail` (grid geometry), `pattern-pipeline-stalls`
(latency hiding inside a warp), `hw-maca-execution-model` (AP/PEU/wave mapping),
and `kernel-rmsnorm` (a real row-wise kernel where one-block-per-row occupancy
decisions are visible).
