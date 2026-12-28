---
id: technique-occupancy-tuning
title: Occupancy tuning on C500
type: technique
chips: [c500, c550]
tags: [maca, occupancy-tuning, register-budgeting, shared-memory-tiling, launch-bound, optimization-guide]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Kernel resource usage is known (registers/thread, shared memory/block)."
  - "A profiler or compiler resource report is available."
related: [technique-register-budgeting, technique-shared-memory-tiling, pattern-low-occupancy, pattern-register-pressure, technique-maca-gemm-shape-patterns]
sources: [doc-metax-kernel-optimization, doc-metax-c500-architecture, doc-metax-c500-hw-limitations, exp-c500-device-query, repo-maca-samples-readme]
---

# Occupancy tuning on C500

Occupancy is a resource-fit question, not a target by itself. On C500 the useful
formula from the workbench is:

```text
estimated active waves/AP = min(floor(2048 / mtreg_per_wave),
                                floor(800 / streg_per_wave))
```

where `mtreg`/`streg` are the vector/scalar registers allocated **per wave**,
matching the documented per-wave caps of 256 MTREG and 104 STREG. Each MTREG is
a 64-lane × 32-bit register (`32×64 = 2048-bit`); each lane accesses its own
32-bit slice, so the per-thread view and the per-wave count use the same 256/104
numbers. Do not multiply by 64 again. The two terms use different budgets — 2048 MTREG per AP
and 800 STREG per PEU — so the minimum is a conservative source heuristic, not
an exact waves/AP prediction. (`StaticActiveWarp` in the source is best read as
a wave count on MACA; the hardware wave is 64 lanes, not a 32-lane NVIDIA warp.)
The workbench recommends **>=8 active waves/AP (25%)** as a starting point, not
a universal goal.

## Hardware envelope

- 104 AP, 4 PEU/AP, 8 resident waves/PEU.
- 2048 max threads/AP; 1024 max threads/block.
- 65536 B shared/AP and per block.
- 131072 × 32-bit registers/AP.

These values are runtime-verified in `exp-c500-device-query`.

## Practical steps

1. Get the resource report (`mxcc` can emit registers/shared; the samples show
   `staticMaxWarps/PEU: 8`).
2. Compute the register-limited and shared-limited wave counts; take the minimum.
3. If occupancy is below target, reduce registers (`__launch_bounds__`, shorter
   lifetimes, smaller unroll) or shared memory (smaller tile/stages).
4. Re-measure; higher occupancy can be slower if it increases spills or reduces
   per-thread work.

```cpp
__global__ void __launch_bounds__(256, 8) kernel(...) {
    // 256 threads/block, at least 8 blocks/AP target
}
```

`__launch_bounds__` is a compiler hint, not a guarantee; verify the resource report.

## Common false conclusions

- "Occupancy 100% is best" — false for memory-bound and MMA-bound kernels.
- "Shared memory 64 KB means 64 KB per block is free" — the epilogue and other
  buffers also consume it.
- "More blocks always helps" — beyond 104 AP multiples, tail effects dominate.
- "Low occupancy is the root cause" — it may be a symptom of register pressure or a
  deliberate tile choice.

## Evidence

- `doc-metax-kernel-optimization` — formula and 8-wave recommendation.
- `exp-c500-device-query` — AP/thread/shared/register limits.
- `repo-maca-samples-readme` — compiler resource report examples.

## Related

`technique-register-budgeting`, `technique-shared-memory-tiling`,
`pattern-low-occupancy`, `pattern-register-pressure`.

## Source-repo supplement

C500 BF16 MMA GEMM shape heuristics (block/warp counts, `LOAD_VEC` and shared padding) are collected in `technique-maca-gemm-shape-patterns`; the hardware limits there are source-reported and should be checked against `hw-c500` and `exp-c500-device-query`.
