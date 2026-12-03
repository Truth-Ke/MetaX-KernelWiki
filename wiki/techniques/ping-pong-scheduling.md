---
id: technique-ping-pong-scheduling
title: Ping-pong and warp-specialized scheduling
type: technique
chips: [c500, c550]
tags: [maca, ping-pong-scheduling, pipeline, double-buffering, tile-scheduling]
confidence: inferred
reproducibility: snippet
prerequisites:
  - "Multiple producer/consumer roles or two tile streams."
  - "Independent buffers/barriers for each role."
related: [technique-double-buffering, technique-software-pipeline, technique-persistent-kernels, pattern-pipeline-stalls]
sources: [doc-metax-gemm-optimization, doc-metax-kernel-optimization, sdk-maca-3-8-2-6, repo-mcoplib-readme]
---

# Ping-pong and warp-specialized scheduling

Ping-pong scheduling alternates two tile streams (A/B) so one computes while the other
loads, or two warps/groups alternate to hide barrier latency. It is a scheduling
pattern, not a specific instruction.

## Verbatim anchor

`kernel/utils.cuh:146-153` at `39511c53f37e309128284b5fd0097cbe3ee721de`:

```cpp
    #define FENCE__ asm volatile(";")
    #define arrive_gvmcnt(num) __builtin_mxc_arrive(64 + num)
    #define arrive_bsmcnt(num) __builtin_mxc_arrive(4096 + 128 * num)
    #define arrive_gvm_bsmcnt(gvm, bsm) __builtin_mxc_arrive(4096 | (128 * bsm) | 64 | gvm)
    #define barrier __builtin_mxc_barrier_inst
    #define barrier_all __builtin_mxc_barrier_ex(0)
    #define barrier_bsm __builtin_mxc_barrier_ex(1)
    #define barrier_inst __builtin_mxc_barrier_ex(2)
```

These are the MACA arrive/barrier macros under `__MACA_ARCH__` in mcoplib; the
excerpt shows the primitive names and wait masks, not a ping-pong schedule, a
producer/consumer phase assignment, or a measured overlap on C500.

## Shape

Derived sketch (not verbatim):

```text
group 0: load tile i   -> compute tile i
group 1: compute tile i-1 <- load tile i-1
```

The two groups need separate shared buffers and a barrier discipline; a single
`__syncthreads()` between all threads collapses the overlap.

## MACA caveats

- C500 computes in 64-thread waves; a "warp-specialized" design must use the right
  wave granularity, not 32-thread CUDA warps.
- The SDK async path uses `__builtin_mxc_arrive` / `__builtin_mxc_barrier_inst`,
  not only `__syncthreads`.
- There is no verified ping-pong kernel in the collected repos; this technique is
  **inferred** from the pipeline/barrier mechanism. Mark any implementation
  experimental until measured.

## When to try

- The current pipeline alternates load and compute with a full-block barrier.
- Two independent tiles can be in flight without doubling register pressure.
- Shared memory can hold both buffers (C500: 64 KiB/AP).

## When not to try

- A simple multistage loop already saturates the bottleneck.
- Buffers cannot be duplicated without reducing occupancy.
- The kernel is launch-bound or tail-bound, not pipeline-bound.

## Evidence

- `doc-metax-gemm-optimization` — pipeline/barrier discussion.
- `doc-metax-kernel-optimization` — BSM/GVM buffer pressure.
- `sdk-maca-3-8-2-6` — arrive/barrier primitives.
- `repo-mcoplib-readme` — `kernel/utils.cuh` arrive/barrier macros at `39511c53`.

## Related

`technique-double-buffering`, `technique-software-pipeline`,
`technique-persistent-kernels`, `pattern-pipeline-stalls`.
