---
id: pattern-atomic-contention
title: Atomic contention and emulated atomics
type: pattern
chips: [c500, c550]
tags: [maca, atomic-contention, atomic, reduction, split-k, epilogue-fusion, load-balancing, profiling, optimization-guide, limitations]
symptoms: [atomic-contention, low-throughput, reduction-bottleneck]
confidence: source-reported
candidate_techniques:
  - technique-wave-reduction
  - technique-split-k
  - technique-epilogue-fusion
  - technique-persistent-kernels
  - technique-thread-coarsening
  - technique-load-balancing
related:
  - pattern-reduction-bottleneck
  - pattern-wave-tail
  - pattern-memory-bound
  - pattern-moe-expert-imbalance
  - hw-c500
  - hw-memory-hierarchy
  - kernel-quantization
sources:
  - doc-metax-c500-hw-limitations
  - doc-metax-gemm-optimization
  - doc-metax-kernel-optimization
  - doc-metax-trace-report
  - doc-mcoplib-c500-optimization-guide
  - repo-mcoplib-readme
evidence_basis: >-
  C500 limitation guide (atomics partly emulated), split-K atomic/reduction modes, and
  the trace contract. No C500 profiler trace or atomic microbenchmark exists in the
  corpus; the emulation claim is source-reported, not profiler-confirmed.
---

# Atomic contention and emulated atomics

## Symptom

A kernel with atomic operations is much slower than its byte and FLOP counts
predict, and the gap grows with the number of threads/partitions writing the same
address. Typical sites: GEMM split-K epilogues, MoE scatter/combine, histogram or
top-k accumulators, bias/scale accumulation, persistent tile counters, and any
"add partial result" step.

On C500 there is an extra hazard: **atomics are partly software-emulated**
(`doc-metax-c500-hw-limitations`). An atomic that is one instruction on a
different architecture may become a compare-exchange loop or a runtime call,
multiplying the L2 traffic and serialization. The symptom is atomic-shaped, but
the mechanism must be confirmed before rewriting the kernel.

## Diagnostic evidence

### What to count first

| Quantity | Why it matters |
|---|---|
| Atomics per output element | The dominant scaling factor; one per block is usually negligible, one per element is not |
| Number of distinct hot addresses | A single counter or bias vector serializes; per-tile buffers do not |
| Number of writers per address | Contention scales with writers; block partials reduce it by the block size |
| Atomic width/dtype | 32-bit integer is the cheapest; fp32/bf16 adds/depends on emulation and is more expensive |
| Kernel phase | Epilogue atomics vs scheduling atomics vs scatter atomics have different fixes |

### What the profiler can and cannot show

- The collected trace contract has **no atomic-specific counter**. Atomics show
  up indirectly in `l2c_duty_pct`, DNOC write requests, long-latency
  (`dnoc_read_avg_latency`), and `nop_pct`/`real_ipc` if warps wait on the
  returned value.
- `avg_cycles_per_load/store > 2` with a store-heavy epilogue is consistent with
  atomic serialization, but it is not proof.
- The decisive test is an **A/B**: same kernel with atomics replaced by block
  partials plus a deterministic combine. If the time drops, contention was real;
  if it does not, look at memory or occupancy first.
- The source's priority order puts private memory and bank conflicts ahead of
  memory traffic and occupancy (`doc-metax-trace-report`); atomic contention is a
  hypothesis to test, not a default.

## Confirmed root causes in source

No C500 profiler trace or atomic microbenchmark in the collected material
confirms an atomic-contention case, so no cause is profiler-confirmed. The source
establishes:

- **C500 atomics are partly software-emulated, so avoid them on the hot path**
  (`doc-metax-c500-hw-limitations`). This is an experience/official-doc claim, not
  a measured instruction cost.
- **GEMM split-K has two modes** (`doc-metax-gemm-optimization`): AtomicAdd mode
  (`C0 = C0*beta`, then `C0 += partial*alpha`) and Reduction mode (separate
  `C[1..nk]` buffers plus `CalcDstReduction`). Atomic mode has no workspace but
  nondeterministic order and contention that grows with partitions; reduction
  mode is deterministic and contention-free but costs buffers and a pass.
- **The block-reduction rule**: prefer shuffle/shared partials and avoid global
  atomics on the hot path (`doc-metax-kernel-optimization`). A block-level
  reduction followed by one atomic per block is the standard compromise.
- **A real kernel uses an atomic cache in its epilogue**: mcoplib's
  `gptq_marlin` uses `pack_atomic_cache` / `pack_atomic_cache_const` (recorded in
  `kernel-quantization`; mcoplib's operator surface is summarized in
  `repo-mcoplib-readme`). It is an existence proof of the pattern, not a
  performance claim.

## Possible root causes (hypothesis)

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **One global atomic per token/element** (scatter, top-k, bias) | Count atomics / outputs; block-partial variant vs atomic variant |
| 2 | **Single hot address** (one counter, one bias entry, one output) | Writers per address; the cost should scale with block count if serialization is real |
| 3 | **Split-K atomic epilogue** with many K partitions | Partitions vs time; switch to reduction mode and compare |
| 4 | **fp32/bf16 atomic add emulated by CAS** | Dtype/width; int32 atomic variant vs fp32 variant |
| 5 | **Atomic used for scheduling** at a high tile rate | Tiles per second vs atomic cost; a static schedule or metadata parts removes it |
| 6 | **False sharing / partial-line atomics** | Addresses within one 128 B line; pad per-writer outputs |
| 7 | **Fences/ordering too wide** | Memory-order scope; narrower scope if correctness allows |
| 8 | **Contention is not the limiter**: the epilogue is bandwidth-bound | Achieved bytes near the envelope; atomics per block low |
| 9 | **Determinism requirement misread**: atomic mode is acceptable for a benchmark but not for a precision test | Compare bitwise/rounded results across runs; atomic order changes rounding |
| 10 | **Emulation claim over-applied**: the specific atomic is a single instruction | Inspect the ISA for a CAS loop or call; do not rewrite based only on the guide |

## Candidate techniques

- `technique-wave-reduction` — reduce within the wave/subgroup first so one
  block emits one atomic, not 64.
- `technique-split-k` — choose reduction mode over atomic mode when determinism
  and contention matter; the combine pass replaces the atomics.
- `technique-epilogue-fusion` — fuse the accumulate/scale/activation into the
  epilogue so the number of atomic sites and round trips falls.
- `technique-persistent-kernels` — remove the scheduling atomic or amortize it
  over many tiles.
- `technique-thread-coarsening` — fewer threads doing more work reduces the number
  of atomic instructions per output.
- `technique-load-balancing` — partition outputs so writers do not collide; pad
  per-writer buffers when false sharing is the issue.

## Verified / attempted cases

- **Split-K GEMM** (`doc-metax-gemm-optimization`): atomic mode vs reduction mode
  is the corpus's explicit contention trade-off. Atomic mode: no workspace,
  nondeterministic, contention grows with partitions. Reduction mode: `C[1..nk]`
  buffers, `CalcDstReduction`, deterministic, extra traffic and a pass. No timing
  is given, so the crossover is unmeasured.
- **`gptq_marlin` atomic cache** (`kernel-quantization`): the kernel family has
  `pack_atomic_cache` / `pack_atomic_cache_const` in the epilogue; the unit test
  uses `error_ave < 0.05` with no performance assertion. It is a real atomic site
  but not a measured contention case.
- **MoE token sums**: `kernel-moe` records the `moe_sum` / `moe_sum_reduce`
  reduction path and the TileKernels `reduce_fused` kernel; a reduction tree is
  the alternative to per-token atomics for the combine step. No measurement
  isolates the atomic cost.
- **C500 ReLU/quantization cases** (`doc-mcoplib-c500-optimization-guide`): the
  fast variants write per-block outputs and avoid atomics; the measured speedups
  are from vectorization/grid shape, not from atomic removal.
- **No C500 atomic microbenchmark** exists in the corpus. The emulation claim
  should be treated as a reason to measure, not as a measured cost.

## What NOT to conclude

- **"Atomics are slow."** One atomic per block can be irrelevant. Count atomics
  per output and writers per address before changing anything.
- **"Atomic contention explains a slow epilogue."** The epilogue may simply be
  writing a partial 128 B line (RMW) or reading the output first; check the write
  pattern.
- **"Replace every atomic with a second kernel."** The extra launch, workspace and
  traffic can be worse for a small output; the split-K reduction mode has exactly
  this cost.
- **"Atomic mode is fine because it passes the benchmark."** Atomic order changes
  rounding; a precision gate may pass on one run and fail on another. Determinism
  is a separate requirement.
- **"The emulation claim applies to every atomic."** It is a source-reported
  general statement; inspect the specific operation's ISA before rewriting.
- **"fp32 atomics cost the same as int32."** Emulation and width matter; measure
  per dtype.
- **"C500 atomic behavior is a C550-measured fact."** C550 has no atomic model
  measurement; the C500 model is family-inherited as a starting point, not a C550 fact.

## Minimal instrumentation

```cpp
// Replace per-thread atomics with a block reduction and one atomic per block.
__shared__ float part[16];
float v = per_thread_value();
for (int off = 8; off > 0; off >>= 1)
    v = __shfl_down_sync(0xFFFFFFFFFFFFFFFFULL, v, off, 16);
if ((threadIdx.x & 15) == 0) part[threadIdx.x >> 4] = v;
__syncthreads();
if (threadIdx.x == 0) {
    float s = part[0] + part[1] + part[2] + part[3];  // 4 subgroup leaders
    atomicAdd(out, s);                                // 1 atomic per block
}
```

```bash
# A/B the same shape with atomics vs deterministic partials; compare time and
# Global Memory Write bytes, l2c_duty_pct, dnoc_read_avg_latency.
/opt/maca/bin/mcTracer --odname trace_atomic ./bench_splitk --shape 4096x4096x4096
```

If the atomic variant is slower and the byte count is similar, contention is
plausible. If both are near the memory envelope, atomics are not the limiter.

## Related pages

`pattern-reduction-bottleneck` (the shuffle/partials side), `pattern-wave-tail`
(scheduling atomics and partition count), `pattern-memory-bound` (write traffic),
`pattern-moe-expert-imbalance` (scatter/combine atomics), `hw-memory-hierarchy`
(RMW and line behavior), and `kernel-quantization` (epilogue scale/quant sites).
