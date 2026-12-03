---
id: pattern-reduction-bottleneck
title: Reduction bottlenecks (shuffle, shared partials, atomics)
type: pattern
chips: [c500, c550]
tags: [maca, reduction-bottleneck, reduction, wave-reduction, warp-shuffle, shared-memory, atomic, normalization, softmax, profiling, limitations]
symptoms: [reduction-bottleneck, low-throughput, atomic-contention, numerical-mismatch]
confidence: source-reported
candidate_techniques:
  - technique-wave-reduction
  - technique-vectorized-loads
  - technique-thread-coarsening
  - technique-shared-memory-tiling
  - technique-persistent-kernels
  - technique-epilogue-fusion
related:
  - pattern-atomic-contention
  - pattern-memory-bound
  - pattern-low-occupancy
  - pattern-shared-memory-pressure
  - hw-c500
  - hw-maca-execution-model
  - kernel-rmsnorm
sources:
  - doc-metax-c500-architecture
  - doc-metax-c500-hw-limitations
  - doc-metax-kernel-optimization
  - doc-metax-trace-report
  - doc-mcoplib-c500-optimization-guide
  - exp-c500-gpubenchmark-memory
  - repo-mcoplib-readme
evidence_basis: >-
  Runtime wave 64, architecture shuffle/latency facts, the vendor reduction guidance,
  the trace contract, and measured gpuBenchmark reduction bandwidth. No C500 profiler
  trace in the corpus isolates a reduction's limiter; measured cases are benchmarks.
---

# Reduction bottlenecks (shuffle, shared partials, atomics)

## Symptom

A reduction-heavy kernel (RMSNorm/LayerNorm, softmax, sum/mean/argmax, attention
LSE/combine, MoE token sums) takes far longer than its bytes suggest, or a
reduction change produces wrong values in half of a wave. The usual complaints:
"the shuffle chain is serial", "shared partials are slow", "the atomic epilogue
dominates", "cosine similarity dropped after the reduction rewrite".

Three different problems share this symptom and must be separated:

1. **Wrong width** — a 32-lane implementation on a 64-lane wave (correctness plus
   performance).
2. **A long dependency chain** — log2 steps, shared round-trips and barriers.
3. **Contention** — global atomics or a shared hot spot, which is its own pattern
   (`pattern-atomic-contention`).

## Diagnostic evidence

### Hardware shape

- C500 wave = **64 threads**, confirmed at runtime (`exp-c500-device-query`);
  a wave maps to a PEU, a thread to a lane (16 lanes/PEU)
  (`doc-metax-c500-architecture`).
- Shuffle width must be a power of two and at most 64; the mask is 64-bit
  (`0xFFFFFFFFFFFFFFFF`). `__ballot_sync`, `__activemask` and the vote intrinsics
  are 64-bit too.
- The 16-lane subgroup is the practical unit: four subgroups per wave. A 16-lane
  reduction is 4 steps (`8,4,2,1`); a 64-lane reduction is 6 steps.
- C500 shuffle latency is high, and the source recommends the builtin
  `__warp_reduce_sum()` where available (`doc-metax-c500-hw-limitations`,
  `doc-metax-c500-architecture`).

### What to measure

| Signal | Reading |
|---|---|
| `avg_cycles_per_instruction`, `real_ipc`, `nop_pct > 10` | A serial cross-lane chain or barrier wait, not bandwidth |
| `bsm_pct > 30`, `shared_memory_efficiency_pct < 80` | Shared partials are the cost; check bank conflicts |
| `gvm_pct`, `vls_duty_pct` | Whether the kernel is actually memory-bound; a reduction with AI 0.25 FLOP/B is usually memory-bound at large rows |
| `avg_conflict_cycles_per_inst > 0.5` | Partial-array conflicts (pad or swizzle) |
| `dpc_compute_imbalance > 20%`, `wif` quartiles | Row-per-block scheduling leaves APs idle; tail, not shuffle |
| Numerical mismatch, half-wave garbage | 32-bit mask/width on a 64-lane wave |

The trace contract says a single metric is a signal, not a root cause, and
`dur=4` is an issue slot (`doc-metax-trace-report`). Do not derive a shuffle
latency from CycleTrace durations.

### Roofline context

The workbench's reduction tutorial records a reduction arithmetic intensity of
**0.25 FLOP/Byte**, far below C500's compute/bandwidth ratio, so a large-row
reduction is memory-bound by roofline. That does not mean every reduction is
bandwidth-bound: small rows, one block per row, and a short dependency chain can
be latency- or occupancy-bound. The measured `thrust reduce i32` at **1464 GB/s**
(`exp-c500-gpubenchmark-memory`) shows a library reduction can reach 94% of the
1558 GB/s read envelope; the hardware is not inherently shuffle-limited.

## Confirmed root causes in source

No C500 profiler trace in the collected material confirms a named reduction
kernel's limiter, so no cause is profiler-confirmed. The source establishes:

- **The wave is 64 and the mask is 64-bit** (runtime query plus the language
  notes). A `__shfl_down_sync(0xffffffff, ...)` example in the reduction tutorial
  is NVIDIA-derived and covers only half a C500 wave; the precision-guard material
  records "half of a C500 wave is abnormal" as a real failure
  (`doc-metax-c500-hw-limitations`).
- **The 16-lane subgroup pattern** (offsets 8/4/2/1, width 16) is used across
  mcoplib reductions (`repo-mcoplib-readme`) and is the source-reported efficient
  shape.
- **C500 shuffle latency is high**, and the source says to prefer
  `__warp_reduce_sum()` over a hand-rolled tree (`doc-metax-c500-architecture`).
- **Global atomics are partly software-emulated on C500** and should be avoided on
  the hot path (`doc-metax-c500-hw-limitations`; see `pattern-atomic-contention`).
- **A measured library reduction reaches 1464 GB/s** (`exp-c500-gpubenchmark-memory`),
  which is the envelope to beat before blaming shuffle latency.

## Possible root causes (hypothesis)

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **32-lane mask/width on a 64-lane wave** | Half the output is stale/garbage or cos similarity drops; inspect the mask literal and `width` |
| 2 | **64-lane tree instead of 16-lane subgroups** | 6 steps plus a 4-way merge versus 4 steps; A/B the subgroup version |
| 3 | **Shared-memory tree with many barriers** | `bsm_pct`, barrier count; a 16-lane subgroup merge needs one small shared array and one barrier, or none with xor merges |
| 4 | **Bank conflicts on partials** | `avg_conflict_cycles_per_inst > 0.5`; pad the partial array or use a swizzle |
| 5 | **Global atomics per block/thread** | Atomic count per output; replace with block partials + one final atomic or a second kernel |
| 6 | **One element per thread / narrow loads** | Low bytes per thread; vectorize 2-4 elements and coarsen |
| 7 | **Divergent reduction loop** (`tid % (2*s) == 0`) | High NOP/divergence; use a decreasing stride `s = blockDim/2; s >>= 1` (`doc-metax-kernel-optimization`) |
| 8 | **One block per row on a small row count** | Grid < 104 or one wave per row; use warp-per-row / persistent scheduling |
| 9 | **Two-pass structure where one suffices** | Extra global round trip; fuse mean/rstd or use the discard variant when the statistic is not needed |
| 10 | **The kernel is already at the memory roof** | Achieved GB/s near 1558; stop optimizing the shuffle |

## Candidate techniques

- `technique-wave-reduction` — 64-bit masks, 16-lane subgroups, leader merge by
  shared partials or `xor 16/32`.
- `technique-vectorized-loads` — 2-4 elements per thread before the reduction;
  the tutorial's 2-element vectorized load is the recorded starting point.
- `technique-thread-coarsening` — fewer threads each reducing more elements cuts
  the cross-lane work per byte.
- `technique-shared-memory-tiling` — one small partials array per block; keep it
  conflict-free.
- `technique-persistent-kernels` — for many short rows, keep the grid resident
  instead of launching one block per row.
- `technique-epilogue-fusion` — fuse the reduction into the consumer (norm +
  residual + quant, softmax + write) so the partial does not round-trip through
  global memory.

## Verified / attempted cases

- **`thrust reduce i32`, C500** (`exp-c500-gpubenchmark-memory`): 1464 GB/s,
  94% of the measured read envelope. A well-implemented reduction is limited by
  memory, not by the shuffle chain.
- **C500 warp-shuffle vs shared tree** (`doc-mcoplib-c500-optimization-guide`):
  the guide reports warp-shuffle subgroup reduction as 2-3x faster than a
  shared-memory tree reduction. Source-reported; no trace is included.
- **mcoplib reductions** (`repo-mcoplib-readme`): the RMSNorm/QK-Norm kernels use
  16-lane shuffles (`__shfl_down_sync_16` / `__shfl_xor_sync_16`) with a 64-bit
  mask, `kMinBlocksPerAP = 8`, and `__builtin_mxc_rcpf`; the QK-Norm C600-U case
  measured 285 -> 929 GB/s at a 1195 GB/s RMW wall (adjacent chip,
  `doc-mcoplib-c600-optimization-guide`).
- **C600-U `fused_add_rmsnorm`** (`doc-mcoplib-c600-optimization-guide`):
  924 -> 1257 GB/s against a 1276 GB/s wall, NT=128/reg4 sweet spot. Adjacent
  chip; do not use as a C500 threshold.
- **C600-U `moe_softmax_topk`** (`doc-mcoplib-c600-optimization-guide`):
  192 -> 277 GB/s by replacing a serial 8x argmax with a bitonic network,
  reducing critical-path shuffles from 32 to 3. This is the clearest measured
  "reduction chain, not bandwidth" case, but it is C600-U only.
- **No C500 reduction trace** is present; the metric thresholds above are the
  contract to collect.

## What NOT to conclude

- **"Reductions are slow because shuffle latency is high."** The measured thrust
  reduction hits 94% of the read envelope; check the dependency chain and bytes
  first.
- **"A 32-bit mask is fine because it compiles."** On a 64-lane wave it leaves
  lanes 32-63 out; this is a correctness bug and a performance loss.
- **"Low GB/s on a reduction means memory-bound."** Small rows can be
  latency/occupancy/tail-bound; use the roofline and the grid shape.
- **"Global atomics are always wrong."** One atomic per block can be negligible;
  the problem is atomics per element or per token under contention. Quantify.
- **"Shared partials are faster than shuffles."** The source's 16-lane shuffle
  path exists precisely because the shared tree costs barriers and bank-conflict
  risk; choose per shape.
- **"The 16-lane subgroup is a C550-measured fact."** It is a C500/C600-U
  pattern; for C550 it is family-inherited, not verified.
- **"A faster reduction is numerically equivalent."** Reordering changes rounding;
  the source requires a precision check after every optimization.

## Minimal instrumentation

```cpp
// 64-lane wave, 16-lane subgroup: four leaders, then merge by lane 0 of each group.
float v = ...;                                   // per-lane partial
for (int off = 8; off > 0; off >>= 1)
    v = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, v, off, 16);

__shared__ float part[16];                       // only one entry per subgroup used
if ((threadIdx.x & 15) == 0) part[threadIdx.x >> 4] = v;
__syncthreads();
if (threadIdx.x < 4) {
    float s = part[threadIdx.x];
    s += __shfl_down_sync(0x0000000FULL, s, 2, 4);
    s += __shfl_down_sync(0x0000000FULL, s, 1, 4);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}
```

Verify the mask/width against `warpSize` at runtime (64 on C500), and test a
non-divisible row length (31/33/1023/1025) for the tail path.

## Related pages

`pattern-atomic-contention` (the contention branch), `pattern-memory-bound` (the
large-row roofline), `pattern-low-occupancy` (one block per row), `hw-maca-execution-model`
(wave/lane mapping), `kernel-rmsnorm` (row-wise reduction in a production kernel),
and `kernel-quantization` (reduction + scale in quant kernels).
