---
id: pattern-launch-bound
title: Launch-bound workloads and small-kernel overhead
type: pattern
chips: [c500, c550]
tags: [maca, launch-bound, low-throughput, slow-small-shape, kernel-fusion, epilogue-fusion, persistent-kernels, benchmarking, profiling, stream]
symptoms: [launch-bound, low-throughput, slow-small-shape]
confidence: source-reported
candidate_techniques:
  - technique-persistent-kernels
  - technique-epilogue-fusion
  - technique-thread-coarsening
  - technique-grouped-gemm-persistent
  - technique-ping-pong-scheduling
  - technique-load-balancing
related:
  - pattern-low-occupancy
  - pattern-wave-tail
  - pattern-memory-bound
  - hw-c500
  - hw-maca-execution-model
  - kernel-rope
  - kernel-paged-attention
sources:
  - doc-metax-trace-report
  - doc-metax-kernel-optimization
  - exp-c500-device-query
  - doc-metax-gemm-optimization
  - repo-tileops-readme
  - repo-mcoplib-readme
  - doc-mcoplib-c500-optimization-guide
evidence_basis: >-
  Trace workflow and metric contract, grid/tile guidance, runtime AP count and operator
  case timing. The corpus contains no measured C500 kernel-launch latency; the C600-U
  Triton launch numbers are out of scope and are not used.
---

# Launch-bound workloads and small-kernel overhead

## Symptom

A model step or operator sequence spends a large fraction of wall time with the
GPU **idle between kernels** rather than inside them. Typical shapes: decode
loops made of many tiny elementwise/reduction/GEMM launches, a batch of small
ops, a chain of RoPE + cache write + norm + quant, or a graph of 1-10 us kernels
separated by Python/dispatch/synchronization gaps.

The tell is a timeline, not a single-kernel SOL number: many short kernels with
gaps, or one kernel whose duration is a small fraction of the step. A single
small kernel can also be tail-bound or bandwidth-bound; those are different
patterns.

## Diagnostic evidence

### Timeline first

Use mcTracer and read `traceEvents` durations and the gaps between them
(`doc-metax-trace-report`). mcProfiler counters answer "what happened inside a
kernel"; they do not answer "why was the GPU idle between kernels".

| Observation | Reading |
|---|---|
| Many kernels each with a duration comparable to the inter-kernel gap | Launch/dispatch bound |
| One large kernel dominates and the rest are < 5% | Not launch-bound; optimize the large kernel |
| GPU idle gaps at the start/end of a step | Host dispatch, synchronization or dependency, not kernel code |
| Kernel duration << step time with no large kernel | A sequence of small kernels; consider fusion or a persistent/grouped launch |
| Gaps only in a benchmark with `MACA_LAUNCH_BLOCKING=1` or `MXLOG=...` | Measurement artifact: those flags distort timing and are for shape capture only |

### Distinguish from the look-alikes

| Pattern | Signature | Different fix |
|---|---|---|
| Launch-bound | GPU idle between kernels; many short kernels | Fuse, batch, persistent/grouped launch |
| Low occupancy | GPU busy inside one kernel but few resident waves | `pattern-low-occupancy` |
| Wave tail | One kernel's last wave has little work | `pattern-wave-tail` |
| Memory-bound | Kernel time ~ bytes / measured bandwidth | `pattern-memory-bound` |
| Tail of a sequence | The last kernel is small and the step ends with a sync | Same as launch-bound, but may be unavoidable latency |

The C500 AP count is 104 (`exp-c500-device-query`); a kernel with 1-4 blocks is
often both small and low-occupancy, but the fix depends on whether the time is
inside the kernel (occupancy/tail) or between kernels (launch).

## Confirmed root causes in source

No collected source contains a measured C500 kernel-launch latency or a C500
trace showing launch-bound behavior, so no cause is profiler-confirmed. The
source establishes:

- **The profiling workflow**: mcTracer timeline first, mcProfiler for kernel
  counters, CycleTrace for instruction behavior (`doc-metax-trace-report`).
- **The benchmark hygiene rules**: correctness before performance; warmup; same
  shape/input/flags for A/B; never time a compile or a JIT; one shape per run
  (`doc-metax-trace-report`, `doc-metax-kernel-optimization`).
- **The grid guidance**: 104 APs, block >= 512 for elementwise, grid multiples
  of 104, >= 64 blocks for memory-bound kernels (`doc-metax-kernel-optimization`).
  These are throughput rules, not launch rules.
- **A concrete C500 small-operator timing**: the ReLU case is 0.103-0.227 ms for
  16.7M elements (`doc-mcoplib-c500-optimization-guide`), far above any plausible
  launch cost; it is not a launch-bound example. The decode `gate_up_proj` GEMM
  (M=10, K=1536, N=17920) is 52.63 us in mcBLAS in a captured vLLM GEMM case; a
  chain of such ops can become launch-dominated, but a single op is not.
- **The operator surface is large**: TileOPs declares 206 manifest entries
  (`repo-tileops-readme`) and mcoplib ships 197 operator manual pages
  (`repo-mcoplib-readme`). Fusion opportunity is a design property of that
  surface, not a measured launch cost.

## Possible root causes (hypothesis)

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **Per-op Python/dispatch overhead** dominates a tiny kernel | Timeline gap vs kernel duration; a C++/graph or batched entry should shrink the gap |
| 2 | **No fusion**: elementwise chain (norm + residual + scale + quant) issues one kernel per op | Count kernels per layer; fuse producer+consumer and re-measure |
| 3 | **Many small launches in decode** (rope, cache write, attention, norm, GEMM) | Timeline: decode step is a sequence of short kernels |
| 4 | **Synchronization between kernels** (device sync, stream sync, `.item()`) | Gap after a sync; remove the sync and compare |
| 5 | **Grid too small and kernel too short** | Kernel duration < gap and grid < 104; both launch and tail may apply |
| 6 | **JIT/compile in the timed region** | First-iteration spike; warmup should remove it (source rule) |
| 7 | **Benchmark artifact** (`MACA_LAUNCH_BLOCKING`, `MXLOG`, profiler replay) | Re-run without the distorting flags |
| 8 | **A single large kernel is the real cost** | One kernel dominates; not this pattern |
| 9 | **Host-side allocation/copy** between kernels | Timeline shows memcpy/H2D instead of compute; not a kernel fix |
| 10 | **Persistent launch is unavailable for the shape** | A persistent kernel still needs a bounded tile set and a scheduler (`technique-persistent-kernels`) |

## Candidate techniques

- `technique-persistent-kernels` — replace many per-tile launches with one
  resident grid; does not remove Python per-op dispatch.
- `technique-epilogue-fusion` — fuse the epilogue into the producer (bias,
  activation, scale, quant) so an intermediate kernel disappears.
- `technique-thread-coarsening` — fewer, larger blocks for tiny elementwise work;
  also reduces the number of blocks to launch.
- `technique-grouped-gemm-persistent` — one kernel across grouped GEMMs/experts
  instead of one launch per group.
- `technique-ping-pong-scheduling` — overlap producer/consumer phases so a gap in
  one stream is filled by the other.
- `technique-load-balancing` — combine small ops into balanced batches when
  fusion is not legal.

## Verified / attempted cases

- **C500 ReLU `[1024, 16384]` fp32** (`doc-mcoplib-c500-optimization-guide`):
  0.103-0.227 ms for 16.7M elements. This is large enough that launch overhead is
  not the limiter; the measured differences (0.455 vs 0.472) are grid/register
  effects.
- **Decode `gate_up_proj`** (M=10, K=1536, N=17920, mcBLAS 52.63 us; a captured
  vLLM GEMM case in the workbench): a single 52 us kernel is not launch-bound, but a decode layer that issues dozens of such kernels plus norms
  and cache writes can be. The case is a reminder to measure the **step**, not
  just the GEMM.
- **TileOPs grouped persistent GEMM** (`repo-tileops-readme`): one persistent
  kernel across groups is the intended launch-reduction strategy; the MACA
  persistent file is orphaned in the pinned snapshot, so it is not a measured win.
- **mcoplib operator coverage** (`repo-mcoplib-readme`): 197 operator manual
  pages, but no launch-overhead benchmark. The corpus has no C500 launch
  measurement; adjacent-chip Triton/CUDA-graph microsecond figures are not C500
  facts.

## What NOT to conclude

- **"A small kernel is launch-bound."** A 3 us kernel with 104 blocks may be
  bandwidth- or tail-bound. Measure the gap and the kernel duration separately.
- **"Low occupancy means launch-bound."** Occupancy is inside the kernel; launch
  overhead is between kernels. The fixes are different.
- **"Fuse everything."** Fusion can raise registers/shared memory, lower
  occupancy, and make the fused kernel slower; fusing across a dependency that
  needs a global sync is illegal.
- **"A persistent kernel removes all launch overhead."** It removes per-tile
  launches, not per-op host dispatch, Python overhead or stream synchronization.
- **"C600-U launch numbers apply to C500."** The C600-U Triton guide's
  microsecond figures are not C500 measurements and are not used here. The C500
  launch cost must be measured on the target host/SDK.
- **"Benchmark gaps are real."** `MACA_LAUNCH_BLOCKING=1` and `MXLOG` inflate
  timing; profiler replay can inflate a kernel 10-100x. Re-measure without them.
- **"C550 launch behavior is measured to equal C500."** No C550 measurement
  exists; the C500 launch budget is a family-inherited starting point, not a fact.

## Minimal instrumentation

```bash
# Timeline: durations AND gaps. Do not use MACA_LAUNCH_BLOCKING or MXLOG here.
/opt/maca/bin/mcTracer --odname trace_launch ./bench_decode_step
# Inspect tracer_out-<pid>.json: for each kernel event, duration and
# (next.start - this.end); sum the gaps inside one step.
```

```python
# Quick split of a profile: time inside kernels vs time between them.
events = [...]  # (name, start, end) in microseconds, sorted by start
busy = sum(e - s for _, s, e in events)
span = events[-1][2] - events[0][1]
print("busy_us", busy, "span_us", span, "gap_us", span - busy,
      "gap_pct", 100.0 * (span - busy) / span)
```

If `gap_pct` is small, the workload is not launch-bound; go to the kernel that
dominates. If it is large, count kernels per step and fuse or batch the smallest
producer/consumer pairs first.

## Related pages

`pattern-low-occupancy` (busy but under-resident), `pattern-wave-tail` (last-wave
imbalance), `pattern-memory-bound` (single-kernel bandwidth limit),
`hw-maca-execution-model` (grid/block/wave geometry), `kernel-rope` and
`kernel-paged-attention` (decode-path kernels that are frequently fused or
batch-launched).
