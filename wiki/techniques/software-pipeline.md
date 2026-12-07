---
id: technique-software-pipeline
title: Software pipelining and multistage mainloops
type: technique
chips: [c500, c550]
tags: [maca, software-pipeline, double-buffering, multistage, async-copy, tile-scheduling]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "A loop with independent load and compute phases (GEMM, attention, scan)."
  - "Enough shared memory for multiple stages; 64 KiB/AP on C500."
related: [technique-double-buffering, technique-async-copy-maca, api-mctlass-threadblock-mma, pattern-pipeline-stalls]
sources: [sdk-maca-3-8-2-6, doc-metax-c500-architecture, doc-metax-gemm-optimization, repo-flashmla-kernel-traits, repo-tilelang-metax-maca-backend]
evidence_basis: "The `MACA_CP_ASYNC_ACTIVATED=0` no-op path is header-verified in the installed SDK 3.8.2.6; stage-count guidance and multistage shapes are source-reported from vendor guides and consumer code. No pipeline microbenchmark was run for this page."
---

# Software pipelining and multistage mainloops

Software pipelining overlaps data movement with compute by using multiple buffers
(stages). On MACA, the mechanism is **not** NVIDIA `cp.async` — see
`technique-async-copy-maca` for the builtin path.

## Concept

```text
stage 0: load tile 0
stage 1: load tile 1 | compute tile 0
stage 2: load tile 2 | compute tile 1
...
```

In mcTlass this is `MmaMultistage<..., Stages>`; in TileLang it is `num_stages`; in
mcTriton it is `num_stages` plus a pipeline mode. The names match, the lowering does
not.

## mcTlass shape

```cpp
using Mma = mctlass::gemm::threadblock::MmaMultistage<
  ThreadblockShape, IteratorA, SmemIteratorA, CacheOpA,
  IteratorB, SmemIteratorB, CacheOpB,
  ElementC, LayoutC, WarpMmaPolicy, /*Stages=*/3>;
```

Each stage needs `A_tile + B_tile` shared memory. C500 has 64 KiB/AP; 3 stages of a
128×32 A tile + 32×128 B tile in half precision already consume a large fraction.

## What to verify

1. Is the copy actually asynchronous? Check the generated code for
   `__builtin_mxc_ldg_b*_bsm` or `memcpy_async`, not just a `stages` parameter.
2. Is there a real wait/arrive pairing? `__builtin_mxc_arrive(64+N)` +
   `__builtin_mxc_barrier_inst()` in the SDK path.
3. Does the kernel overlap, or does a barrier serialize every stage? Use a trace
   (mcTracer/CycleTrace) or an A/B benchmark.
4. Does increasing stages hurt occupancy more than it helps latency hiding?

## Measured context

The gpuBenchmark copy measurement (1358 GB/s read+write) and the read-only
1558 GB/s give an envelope; a pipelined GEMM that is far below these may be
compute-bound or barrier-bound, not copy-bound. Do not infer overlap from a single
throughput number.

## Pitfalls

- `cp_async_fence`/`cp_async_wait` are no-ops when `MACA_CP_ASYNC_ACTIVATED=0`;
  relying on them for correctness is a bug.
- Stage count is not comparable across mcTlass, TileLang and mcTriton.
- `num_stages` on a small kernel may increase register pressure and reduce occupancy.
- A pipeline that only prefetches the first iteration is not a pipeline.

## Evidence

- `sdk-maca-3-8-2-6` — `MmaMultistage`, builtin copy/arrive.
- `doc-metax-gemm-optimization` — multistage case studies.
- `repo-flashmla-kernel-traits`, `repo-tilelang-metax-maca-backend` — real stage
  choices.

## Related

`technique-double-buffering`, `technique-async-copy-maca`,
`api-mctlass-threadblock-mma`, `pattern-pipeline-stalls`.
