---
id: technique-thread-coarsening
title: Thread coarsening
type: technique
chips: [c500, c550]
tags: [maca, thread-coarsening, vectorized-loads, coalescing, occupancy-tuning, optimization-guide]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Elementwise or reduction kernel with enough parallelism to give each thread multiple elements."
  - "Aligned, contiguous data so vector loads are legal."
related: [technique-vectorized-loads, technique-occupancy-tuning, technique-wave-reduction, pattern-memory-bound, technique-ppl-thread-coarsening-patterns]
sources: [doc-metax-kernel-optimization, doc-metax-c500-hw-limitations, doc-metax-c500-architecture, exp-c500-gpubenchmark-memory, doc-metax-kernelopt-wiki-operator-notes]
---

# Thread coarsening

C500 has a high thread-issue rate but limited per-thread memory efficiency. The
workbench guidance is to give each thread **2-4 elements** (or 32+ bytes) instead of
one 1/2/4-byte element.

## Why

- The C500 issue model can sustain ~85 threads/cycle (512 threads / 6 cycles).
- At 16 B/thread, effective bandwidth is only ~50-70% of peak; 32+ B/thread is the
  recommended starting point.
- Fewer threads per element also reduces index arithmetic and launch/scheduling
  overhead.

Measured C500 envelope (this wiki): read-only 1558 GB/s, copy 1358 GB/s counting
read+write. A 1-element-per-thread kernel rarely approaches these.

## Pattern

```cpp
// Process 4 contiguous elements per thread with one vector load.
using Vec = __NATIVE_VECTOR_(4, float);
const int tid = blockIdx.x * blockDim.x + threadIdx.x;
const int base = tid * 4;
if (base + 3 < n) {
    Vec v = *reinterpret_cast<const Vec*>(input + base);
    // ... compute 4 elements ...
    *reinterpret_cast<Vec*>(output + base) = v;
} else {
    for (int i = base; i < n; ++i) output[i] = f(input[i]);
}
```

The `__NATIVE_VECTOR_` spelling is the one used by the MetaX workbench; verify the
exact builtin in the target SDK.

## Trade-offs

- Coarsening reduces the number of blocks; keep enough blocks to fill 104 AP.
- Too much per-thread work reduces latency hiding and can increase register pressure.
- For reductions, coarsening changes the partial-sum tree; re-check the 64-lane
  reduction.
- Vector alignment: a `float4` load requires 16 B alignment; tail handling must be
  scalar.

## When not to use

- Tiny tensors where the tail dominates.
- Kernels already limited by shared memory or MMA, not by load issue.
- Irregular/gather access where vectorization is impossible.

## Evidence

- `doc-metax-kernel-optimization` — 85 threads/cycle, 2-4x coarsening, 32+ B/thread.
- `doc-metax-c500-hw-limitations` — 16 B/thread gives ~50% efficiency.
- `exp-c500-gpubenchmark-memory` — measured bandwidth envelope.

## Related

`technique-vectorized-loads`, `technique-occupancy-tuning`,
`technique-wave-reduction`, `pattern-memory-bound`.

## Source-repo supplement

Operator-specific coarsening variants (`thread_capacity` byte ladder, channel coarsening and the two VPT meanings) are in `technique-ppl-thread-coarsening-patterns`; they are documentation design points, not measurements.
