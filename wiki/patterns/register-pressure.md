---
id: pattern-register-pressure
title: Register pressure, spills and private memory
type: pattern
chips: [c500, c550]
tags: [maca, register-pressure, register-budgeting, private-memory, occupancy-tuning, uncoalesced-access, profiling, optimization-guide, limitations]
symptoms: [register-pressure, low-throughput, low-occupancy]
confidence: source-reported
candidate_techniques:
  - technique-thread-coarsening
  - technique-occupancy-tuning
  - technique-vectorized-loads
  - technique-split-k
  - technique-double-buffering
  - technique-epilogue-fusion
related:
  - pattern-low-occupancy
  - pattern-shared-memory-pressure
  - pattern-pipeline-stalls
  - pattern-memory-bound
  - hw-c500
  - hw-memory-hierarchy
  - kernel-flash-attention
sources:
  - doc-metax-c500-hw-limitations
  - doc-metax-c500-architecture
  - doc-metax-trace-report
  - doc-metax-kernel-optimization
  - exp-c500-device-query
  - doc-mcoplib-c500-optimization-guide
evidence_basis: >-
  Vendor limitation guide (spill detection and five mitigations), architecture register
  table and runtime register count, trace playbook's private-memory priority. Spill
  evidence in the source is compiler-visible (`ldp`/`.local`), not profiler-confirmed.
---

# Register pressure, spills and private memory

## Symptom

A kernel gets slower after it is made "more parallel": more elements per thread,
wider unrolling, two accumulator sets, or a larger MMA fragment. The regression is
often not a cache or occupancy effect but **private memory**: the compiler ran out
of vector registers and spilled values to off-chip memory. On C500 the name is
misleading — Private Memory is off-chip despite living in the per-thread address
space, with latency in the global-memory class.

The second symptom is occupancy: the register budget caps resident waves, and a
kernel with 256 MTREG per wave can be limited to a handful of waves per AP even
when shared memory is free.

## Diagnostic evidence

### Register model (C500)

| Item | Value | Evidence |
|---|---|---|
| Registers per AP | 131072 x 32-bit | `exp-c500-device-query`, runtime |
| MTREG per AP / per PEU | 2048 / 512; each MTREG is 2048-bit (32 bit x 64 lanes) | `doc-metax-c500-architecture` |
| STREG per AP / per PEU | 3200 / 800, 32-bit, only LDU-accessible | `doc-metax-c500-architecture` |
| Per-wave cap | **256 MTREG, 104 STREG** | `doc-metax-c500-architecture`, `doc-metax-c500-hw-limitations` |
| Per-thread cap | 256 MTREG | `doc-metax-c500-hw-limitations` |
| Occupancy | `min(floor(2048/mtreg), floor(800/streg))` waves | `doc-metax-kernel-optimization` |

The 131072 runtime count matches `2048 MTREG x 2048 bit / 32 bit`; the STREG file
is a separate scalar budget and is not counted by `effective_occupancy_pct`
(`doc-metax-trace-report`).

### Detection

| Evidence | Meaning | Strength |
|---|---|---|
| `ldp` / `stp` in the ISA | Private Memory load/store | compiler-visible; the canonical detection in `doc-metax-c500-hw-limitations` |
| `.local`, `ld.local`, `st.local` | Local-memory symbols/instructions | compiler-visible |
| `private_per_thread > 0` in mcTracer/mcProfiler | Compile-time private-memory report | report only; `0` does not prove no runtime spill |
| `mtreg_occupancy_pct` low while shared is free | Registers are the occupancy limiter | metric, but does not prove a spill |
| `avg_cycles_per_load/store > 2`, high DNOC latency | Spilled accesses behave like global loads | indirect; correlate with `ldp` |
| NOP/`real_ipc < 10` after a coarsening change | Latency of spill loads, not necessarily occupancy | indirect |

Compiler Explorer is the practical tool: inspect the generated ISA for `ldp`,
check load/store widths, and read the occupancy report in the assembly comments
(`doc-metax-c500-hw-limitations`, `doc-metax-trace-report`). The compiler can cap
registers (and `__launch_bounds__` derives such a cap), but the collected material
does not record a measured register-cap sweep.

## Confirmed root causes in source

The collected material has **no profiler trace** that confirms a C500 spill as a
kernel's root cause, so no cause is profiler-confirmed. What is source-confirmed:

- **Private Memory is off-chip**, and a per-warp maximum of 256 MTREG with a
  per-thread maximum of 256 means overflow goes to Private Memory
  (`doc-metax-c500-hw-limitations`). This is an official-doc/experience claim, not
  a counter.
- **Spills are compiler-visible** as `ldp`/`st.local`/`.local`, and the source's
  five mitigations are `__forceinline__`, native vector types instead of stack
  arrays, shorter variable lifetimes, eliminating loop-induced private memory, and
  `__launch_bounds__` (`doc-metax-c500-hw-limitations`).
- **The trace playbook ranks private memory as the first-priority diagnosis**,
  ahead of bank conflicts, memory traffic and occupancy
  (`doc-metax-trace-report`). That is a prioritization rule, not a case result.
- **A measured C500 regression is consistent with register pressure**:
  8 elements/thread (2x float4) in the ReLU kernel regressed to ratio 0.671 versus
  0.455 for 4 elements/thread (`doc-mcoplib-c500-optimization-guide`). The source
  attributes it to register pressure; there is no `ldp` dump in the corpus, so
  treat the attribution as measured-but-not-profiler-confirmed.

## Possible root causes (hypothesis)

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **Too many live accumulators**: e.g., 8 float4 elements = 8-plus live vectors, plus addresses | Assembly register count; `ldp` present; reduce to 4 elements/thread and re-measure |
| 2 | **Stack arrays / dynamic indexing**: `float tmp[N]` indexed by a runtime value goes to local memory | Look for `.local` symbols; replace with a native vector type or unrolled scalars |
| 3 | **Long variable lifetimes**: epilogue values stay live across the mainloop | Shorten scope; fuse or recompute instead of carrying values |
| 4 | **Loop-induced private memory**: a loop-condition variable or array kept across iterations | Replace with a concrete bound; inspect the loop body for `ldp` |
| 5 | **Over-unrolling**: `#pragma unroll` multiplies live values | Compare `unroll 1/2/4`; the source warns that ILP unrolling gives no gain when memory is saturated |
| 6 | **`__launch_bounds__` too aggressive**: a low register cap forces spills to raise occupancy | A/B with and without; the source says use it only after confirming pressure |
| 7 | **MMA fragments + epilogue coexist**: accumulator and output staging live together | Move the epilogue after the last MMA; reuse fragment registers |
| 8 | **STREG pressure**: scalar address arithmetic and loop bookkeeping fill 104 STREG/wave | Prefer MTREG offsets over repeated STE base-address adds (source advice); inspect scalar register count |
| 9 | **Vector types increase width, not count**: `__NATIVE_VECTOR__(4, float)` is one 128-bit value but still four registers | Check total bytes live, not the number of declarations |
| 10 | **Register pressure is the wrong diagnosis**: the real cost is occupancy, bank conflict or a dependency chain | If no `ldp` and register count is moderate, go to `pattern-low-occupancy` / `pattern-pipeline-stalls` |

## Candidate techniques

- `technique-thread-coarsening` — the usual reason registers run out, and also the
  usual fix when done at 2x rather than 8x; coarsen until `ldp` appears, then back off.
- `technique-occupancy-tuning` — set `__launch_bounds__` deliberately; a lower
  occupancy with zero spills can beat a higher occupancy that spills.
- `technique-vectorized-loads` — replaces four scalar values with one vector value
  and cuts address registers, but a wider vector still occupies more registers.
- `technique-split-k` — reduces the K work per block and can shorten accumulator
  lifetimes; it does not reduce the accumulator tile itself.
- `technique-double-buffering` — improves overlap, but register staging competes
  with occupancy; the source notes each register buffer costs residency.
- `technique-epilogue-fusion` — consumes the accumulator in place instead of
  materializing an intermediate, shortening the live range.

## Verified / attempted cases

- **ReLU `[1024, 16384]` fp32, 16.7M elements, C500**
  (`doc-mcoplib-c500-optimization-guide`): float4 + 4 elements/thread, block 512,
  full grid = ratio 0.455; the same kernel at 8 elements/thread = 0.671. The
  8-element variant halves thread count and doubles per-thread live values; the
  measured regression is the canonical "coarsening traded bandwidth for
  registers" case.
- **`128_512_1124` BF16 GEMM** (`doc-metax-gemm-optimization`): BK=64 scalar loads
  regressed to 5.91x while BK=64 + `int4` reached 1.44x. The wide-load variant
  also reduces address/loop registers; the source's rule is to switch to `int4`
  when `LOAD_VEC >= 8`, not to keep widening the tile.
- **C600-U `fused_add_rmsnorm`** (`doc-mcoplib-c600-optimization-guide`): NT=64
  with 8 registers per thread collapsed to 423 GB/s, while NT=128 with 4 was the
  sweet spot. Adjacent chip; use it as an illustration of the trade-off, not a
  C500 register rule.
- **No C500 spill trace exists in the corpus.** The claims above are benchmark
  measurements or compiler-guidance, not profiler-confirmed spill counts.

## What NOT to conclude

- **"`private_per_thread == 0` means no spills."** The trace contract says it is a
  compile-time report only; runtime spill is still possible.
- **"Spills are always fatal."** A spill that buys a large occupancy increase can
  win; measure both variants on the same shape.
- **"High register use is a bug."** Compute-bound GEMMs deliberately run at 1-2
  waves/AP with large accumulators; the cost is occupancy, not correctness.
- **"`__launch_bounds__` always helps."** It derives a register cap and can force
  local memory/extra instructions; the source says apply it only after confirming
  pressure.
- **"The 256 MTREG/wave cap is a per-thread limit on every chip."** It is C500
  source-reported; for C550 it is family-inherited, and C600-U has its own 255
  per-thread claim that must not be merged.
- **"A vector type is free."** `__NATIVE_VECTOR__(4, float)` still occupies four
  32-bit register slots; it removes stack-array addressing, not capacity.
- **"`ldp` in the ISA proves the kernel is slow because of it."** Confirm the
  access frequency and latency contribution; a spill outside the hot loop may be
  irrelevant.

## Minimal instrumentation

```cpp
// Prefer a native vector type over a runtime-indexed stack array.
using f4 = __NATIVE_VECTOR__(4, float);
f4 v = *reinterpret_cast<const f4*>(src + i);   // one 128-bit value
// Avoid: float tmp[4]; for (int j = 0; j < n; ++j) tmp[j] = ...;  // may become .local
```

```cpp
// Cap registers only after a spill is observed; the second argument is min blocks/AP.
__global__ void __launch_bounds__(512, 2) k(const float* __restrict__ in, float* out);
```

```bash
# Compile with line info and inspect the ISA: search for ldp / .local / st.local.
mxcc -lineinfo -c kernel.cu -o kernel.o
# Or open the kernel in Compiler Explorer and read the occupancy report comments.
```

A practical edit loop: remove one coarsening factor, recompile, confirm `ldp`
disappeared, then re-measure. Do not combine a register fix with a tile change in
the same A/B.

## Related pages

`pattern-low-occupancy` (the residency consequence), `pattern-shared-memory-pressure`
(the other resource cap), `pattern-pipeline-stalls` (latency that spills create),
`hw-memory-hierarchy` (MTREG/STREG detail), and `kernel-flash-attention` (a kernel
where fragments, softmax state and output staging compete for registers).
