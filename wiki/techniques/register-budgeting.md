---
id: technique-register-budgeting
title: Register budgeting and spill avoidance
type: technique
chips: [c500, c550]
tags: [maca, register-budgeting, register-pressure, occupancy-tuning, private-memory, optimization-guide]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Registers per thread and per-wave limits are known."
  - "Compiler resource report or disassembly is available."
related: [technique-occupancy-tuning, technique-thread-coarsening, pattern-register-pressure, pattern-low-occupancy]
sources: [doc-metax-c500-architecture, doc-metax-c500-hw-limitations, doc-metax-kernel-optimization, exp-c500-device-query]
---

# Register budgeting and spill avoidance

C500 has two register files per AP and a per-wave cap. Exceeding the cap spills to
off-chip Private Memory (`ldp`/`stp`), which is much slower than registers.

## Limits

- MTREG: 2048/AP, 512/PEU; each MTREG is 2048-bit (32 bits × 64 lanes), and a
  thread accesses one 32-bit slice.
- STREG: 3200/AP, 800/PEU, 32-bit.
- Max 256 MTREG and 104 STREG per wave (source-reported; a conflicting 256 STREG
  claim exists in a stale quick reference).
- 131072 × 32-bit registers/AP (runtime-verified).

## Practical rules

- Keep live values short-lived; reuse accumulators.
- Prefer native vector types over stack arrays; avoid indexed local arrays.
- Use `__launch_bounds__` to cap registers and raise occupancy, then verify the
  resource report.
- `__forceinline__` small helpers to avoid call-frame spills.
- Replace loop-condition variables with concrete bounds where possible.

```cpp
__global__ void __launch_bounds__(256, 8) reduce_kernel(const float* in, float* out, int n) {
    // 256 threads, target 8 blocks/AP; compiler must fit the register budget
}
```

## Detection

- Compiler resource report: registers/thread, shared bytes, `staticMaxWarps/PEU`.
- Disassembly: `ld.local` / `st.local` or `ldp` indicates Private Memory.
- Profiler: high local-memory traffic or long stalls without global-memory pressure.

## Trade-offs

- Capping registers can increase instruction count or spills; measure both.
- More threads per block reduces per-thread register budget if the total is fixed.
- `__launch_bounds__` is a hint; it does not guarantee the requested occupancy.

## Evidence

- `doc-metax-c500-architecture` — MTREG/STREG budgets and per-wave limits.
- `doc-metax-c500-hw-limitations` — Private Memory, spill detection, mitigations.
- `exp-c500-device-query` — 131072 registers/AP.

## Related

`technique-occupancy-tuning`, `technique-thread-coarsening`,
`pattern-register-pressure`, `pattern-low-occupancy`.
