---
id: pattern-memory-bound
title: Memory-bound kernels (HBM/L2 saturation)
type: pattern
chips: [c500, c550]
tags: [maca, memory-bound, low-throughput, hbm, l2-cache, coalescing, vectorized-loads, roofline, profiling, optimization-guide, limitations]
symptoms: [memory-bound, low-throughput, uncoalesced-access]
confidence: source-reported
candidate_techniques:
  - technique-vectorized-loads
  - technique-thread-coarsening
  - technique-shared-memory-tiling
  - technique-double-buffering
  - technique-persistent-kernels
  - technique-epilogue-fusion
  - technique-fine-grained-quantization
related:
  - pattern-compute-bound
  - pattern-low-occupancy
  - pattern-pipeline-stalls
  - pattern-wave-tail
  - hw-memory-hierarchy
  - hw-c500
  - kernel-quantization
sources:
  - doc-metax-kernel-optimization
  - doc-metax-c500-architecture
  - doc-metax-c500-hw-limitations
  - doc-metax-trace-report
  - doc-metax-gemm-optimization
  - exp-c500-gpubenchmark-memory
  - exp-c500-device-query
evidence_basis: >-
  Runtime device query plus measured gpuBenchmark bandwidth envelope on C500, and the
  vendor optimization/trace guides' metric definitions. No collected source contains a
  C500 profiler trace of a memory-bound kernel; every "confirmed" item below is
  source-measured or profiler-rule, not profiler-confirmed for a named kernel.
---

# Memory-bound kernels (HBM/L2 saturation)

## Symptom

A kernel whose run time tracks bytes moved rather than FLOPs issued: vector add,
copy, concat, transpose, quantization, KV-cache writes, RMSNorm/LayerNorm on long
rows, and decode GEMMs where `M` is a handful of tokens and all weights must be
read. The kernel may look "slow" (low SOL, low apparent utilization), but that is
the symptom, not the diagnosis. On C500 the same wall time can come from an
uncoalesced stream, a partial-line write, L2 thrash, an occupancy cap, or a wave
tail.

**Do not treat `low throughput = memory bound`.** A kernel at 30% of the bandwidth
envelope can be latency-bound, tail-bound or occupancy-bound. This page lists the
measurements that separate those cases before any technique is applied.

## Diagnostic evidence

Use the trace pipeline (`doc-metax-trace-report`): mcTracer for the timeline and
global bytes, mcProfiler for duty/hit counters, CycleTrace for instruction mix.
One shape per run; correctness before profiling.

### Primary metrics

| Signal | Where it comes from | What it supports |
|---|---|---|
| `case_flops`, `case_bandwith`, `case_I`, `MAX_Bandwith` | mcProfiler Roofline fields | Arithmetic intensity `I = FLOPs / bytes` and the roofline ceiling; `bound.method` is a `c500-heuristic`, not a hardware bound |
| `hbm_usage_pct` | mcProfiler | Fraction of the modeled HBM roof actually used |
| `vls_duty_pct > 50`, `l2c_duty_pct > 50` | mcProfiler | Vector-load/store or L2 pipe is busy; the source's `memory_pressure` rule |
| `gvm_pct > 25` | mcProfiler | Many in-flight global vector memory operations (queue pressure, not proof of DRAM saturation) |
| `l2c_hit_rate_pct < 80` with GVM/VLS/L2C activity | mcProfiler | Reuse is failing; go back to block order / tile reuse before widening loads |
| `dnoc_read_avg_latency > 500` cycles, or >512-cycle share > 10% | mcProfiler | Reads are going to DRAM rather than L2 |
| `avg_cycles_per_load/store > 2` | mcProfiler | Loads/stores are slow, not merely frequent |
| `mte_pct > 30` or `ap_mte_duty_pct > 15` | CycleTrace / mcProfiler | Time is in the memory-transfer engine |
| `roofline_bound == under-roof` | mcProfiler | The kernel misses `min(peak FLOPs, I * peak BW)`; look for latency/occupancy/tail before adding bandwidth tricks |

`effective_occupancy_pct` is `min(mtreg_occupancy_pct, shared_memory_occupancy_pct)`
and **0 means unavailable/contradictory, not low**. A bandwidth diagnosis does not
need occupancy to be high, but an occupancy cap can be the reason bandwidth is
never reached (`pattern-low-occupancy`).

### Achieved vs peak, the caveat that matters

C500 runtime facts (`exp-c500-device-query`): 104 AP, wave 64, 65536 B shared/AP,
8 MiB L2, 131072 x 32-bit registers/AP, 1024 threads/block.

Measured on one C500 with gpuBenchmark (`exp-c500-gpubenchmark-memory`):

| Pattern | Measured | vs 1843 GB/s arithmetic peak |
|---|---|---|
| read-only global load | 1558 GB/s | 84% |
| D2D copy, read+write counted together | 1358 GB/s | 74% |
| thrust reduce i32 | 1464 GB/s | 79% |

The 1843 GB/s figure is `2 x 1800 MHz x 4096 bit / 8`, an arithmetic derivation
from the memory clock and bus width, not a microbenchmark. The measurements are
means of per-case iterations, with no clock lock, one run, on a shared host. Use
them as an **envelope for judging a kernel**, never as a pass/fail threshold, and
never compare a copy's counted-both-directions number with a read-only number.

## Confirmed root causes in source

No collected source contains a profiler trace of a C500 memory-bound kernel, so no
cause below is profiler-confirmed. The source does establish these mechanisms with
non-profiler evidence:

- **The bandwidth envelope is real and below the arithmetic peak** — measured
  read 1558 GB/s and copy 1358 GB/s (`exp-c500-gpubenchmark-memory`). A kernel at
  ~90% of 1558 GB/s has essentially no bandwidth headroom left.
- **Partial 128 B line writes force read-modify-write**, and the source's detection
  signature is CycleTrace GVM Store -> Arrive > 600 ns (`doc-metax-c500-hw-limitations`).
  This is a source-documented mechanism, not a profiler-confirmed case.
- **The 128 B L2 line sets the coalescing granularity**: 16 contiguous threads
  fill one line with `b64`, 8 with `b128`; `ldg_b32` pairs merge at most to
  `ldg_b64`, and sub-`b32` loads never merge (`doc-metax-kernel-optimization`).
- **C500 sustains ~85 threads/cycle of issue**; a 16 B/thread stream demands
  ~1360 B/cycle, above the ~1200 B/cycle the hardware can read/write, so narrow
  streams leave issue slots underused (`doc-metax-c500-hw-limitations`, which
  suggests 2-4x thread coarsening). This is an issue-rate argument, not a
  measured kernel result; the source's own "about 50% efficiency" estimate is
  not reproducible from those two numbers alone.
- **VL1 is off by default**, so `l2c_hit_rate` is the cache signal to read, not
  VL1 hit rate (`doc-metax-trace-report`, `doc-metax-c500-architecture`).

## Possible root causes (hypothesis)

Each row is a mechanism to test, with the check that would promote it from
hypothesis to evidence.

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **Uncoalesced access**: lanes stride across lines, so each 128 B line is fetched for a few useful bytes | Compare `Global Memory Read bytes` with the algorithm's minimum; inspect stride and per-thread width; try a contiguous variant A/B |
| 2 | **Too narrow per thread**: 1-4 B per thread, many loads, GVM queue saturated | `avg_cycles_per_load > 2` plus high `gvm_pct`; widening to 8/16 B and coarsening should move both |
| 3 | **Partial-line stores**: masked epilogue or N/C-tail writes touch part of a 128 B line | GVM Store -> Arrive > 600 ns; full-line aligned variant vs masked variant |
| 4 | **No reuse / L2 thrash**: tile or block order defeats the 8 MiB L2 | `l2c_hit_rate < 80`; reorder grid so the `m >> n` case swaps `gridx/gridy`, or enlarge the K tile |
| 5 | **Bytes are irreducible**: decode GEMM reads all weights, KV write reads+writes full cache lines | Compute minimum bytes from shape; if achieved bytes ~= minimum and time ~= bytes / 1558 GB/s, the kernel is at the envelope |
| 6 | **Latency, not bandwidth**: few in-flight loads, dependency chain, low occupancy | No memory-pressure signal but `nop_pct > 10` or `real_ipc < 10`; increasing in-flight work/occupancy should help without changing bytes |
| 7 | **Wave tail**: bytes are fine but the last wave is nearly empty | `wif_p75/wif_p25 > 2` or `dpc_compute_imbalance > 20%` (`pattern-wave-tail`) |
| 8 | **Wrong cache assumption**: tuning for VL1 when it is disabled | VL1 hit rate is 0/unavailable while L2C duty is high; enable only if the build actually turns VL1 on |
| 9 | **Cache hints do not exist**: `__ldg` or PTX cache operators assumed to work | Compile/run probe; in one measured case `__ldg` failed host compilation in the MACA cu-bridge environment, so a fallback path is required |
| 10 | **Benchmark artifact**: warmup, clock state, allocator, or including a compile step | Re-run with warmup and the same entry; check the measured envelope's own caveats before believing a "bandwidth wall" |

## Candidate techniques

- `technique-vectorized-loads` — widen per-thread access to 8/16 B, align it, and
  make consecutive threads cover complete 128 B lines. This is the first move for
  rows 1-4 and 7.
- `technique-thread-coarsening` — give each thread 2-4x more elements so the
  ~85 threads/cycle issue rate is not spent on one 4 B access; watch registers
  (`pattern-register-pressure`).
- `technique-shared-memory-tiling` — only when reuse is at least 2; it converts
  repeated global reads into one staged read, at the cost of 64 KiB/AP occupancy.
- `technique-double-buffering` / `technique-async-copy-maca` — overlap the next
  tile's bytes with the current tile's compute; useful only if the kernel is
  compute-bearing (GEMM/attention), not for pure streaming.
- `technique-epilogue-fusion` — remove an intermediate global write+read when the
  producer and consumer can share a block (e.g. norm+quant, silu+mul+quant).
- `technique-fine-grained-quantization` — reduce bytes by construction: fp8/int8
  weights or activations cut the stream 2-4x relative to bf16/fp16.
- `technique-persistent-kernels` — only for tail/launch effects, not for raw
  bandwidth; a persistent grid does not raise the HBM roof.

## Verified / attempted cases

These are source-measured benchmarks, not profiler traces. None is C500
profiler-confirmed.

- **ReLU, `[1024, 16384, 1, 1]` fp32, 16,777,216 elements, C500**
  (`doc-mcoplib-c500-optimization-guide`, single container): float4 + grid-stride,
  block 512, grid 1664 -> ratio 0.463; float4 + full-coverage grid (no stride
  loop), block 512, grid 8192 -> ratio 0.455 (2.20x). 8 elements/thread (2x
  float4) regressed to 0.671 because of register pressure; block 1024 gave 0.471;
  a persistent 104-block grid gave 0.472. The lesson is that vector width helped,
  but more per-thread work and fewer blocks did not.
- **BF16 GEMM `128_512_1124` vs cuBLAS** (`doc-metax-gemm-optimization`):
  BK=16 scalar 7.10x; BK=32 scalar 2.88x; BK=64 scalar 5.91x (regression);
  BK=64 + `int4` 1.44x. Doubling the K tile without widening the load doubled the
  scalar load count and cancelled the barrier reduction. The rule recorded there:
  when `LOAD_VEC = BK / (THREADS / BM) >= 8`, switch to `int4`, and pick BK so
  `LOAD_VEC = 8`.
- **Measured envelope** (`exp-c500-gpubenchmark-memory`): read 1558 GB/s, copy
  1358 GB/s (counted read+write), thrust reduce 1464 GB/s. A same-shape baseline
  should be placed against this envelope, not against 1843 GB/s.
- **C600-U only, not C500** (`doc-mcoplib-c600-optimization-guide`):
  `fused_add_rmsnorm` 924 -> 1257 GB/s against a 1276 GB/s wall; `qk_rms_norm`
  285 -> 929 GB/s; `store_kv_cache` ~10 -> 569 GB/s and 331 -> 940 GB/s;
  `reshape_and_cache` 210 -> 647 GB/s; `moe_swiglu_dynamic_quantize`
  101 -> 593 GB/s. These are adjacent-chip measurements that suggest which
  transformations pay off, not C500 thresholds.

## What NOT to conclude

- **"Low throughput means memory bound."** Require at least one of: achieved
  bandwidth near the measured envelope, high VLS/L2C duty, high `hbm_usage_pct`,
  or a roofline `I` below the ridge **and** an under-roof result.
- **"Achieved 1000 GB/s is bad because peak is 1843."** The measured read
  envelope is 1558 GB/s, the copy count is 1358 GB/s, and the derivation has no
  clock lock. Compare like with like, on the same SDK and shape.
- **"High bandwidth utilization proves memory bound."** A kernel can be at 90% of
  the envelope and still be compute- or latency-limited if the remaining time is
  in another pipe; check duty and the roofline bound together.
- **"L2 bytes/requests prove coalescing quality."** The trace contract explicitly
  says DNOC/global byte and request counts are **not** NCU sectors/request and
  cannot prove coalescing quality (`doc-metax-trace-report`).
- **"Partial writes are a bandwidth problem only."** They are RMW correctness
  hazards too; a masked epilogue can read stale neighbors.
- **"C500 numbers are measured C550 thresholds."** C550 has no microarchitecture
  measurement. Use this page's method and the C500 thresholds as family-inherited
  starting points; label them measured only after a C550 run.
- **"A persistent 104-block grid fixes bandwidth."** In the measured ReLU case it
  was slightly worse than a full grid (0.472 vs 0.455).

## Minimal instrumentation

```bash
# Runtime capacities that bound any bandwidth estimate (C500, MACA 3.8.2.6).
python3 - <<'PY'
import torch
p = torch.cuda.get_device_properties(0)
print("AP", p.multi_processor_count, "wave", p.warp_size,
      "smem", p.shared_memory_per_multiprocessor,
      "regs", p.regs_per_multiprocessor,
      "L2", p.L2_cache_size, "clock", p.memory_clock_rate,
      "bus", p.memory_bus_width)
PY
# -> AP 104, wave 64, smem 65536, regs 131072, L2 8388608, clock 1800, bus 4096

# Trace one shape (one shape per run; correctness first).
/opt/maca/bin/mcTracer --odname trace_membound ./bench_kernel --shape 4096x4096
```

Then read `Global Memory Read/Write bytes`, `vls_duty_pct`, `l2c_duty_pct`,
`l2c_hit_rate_pct`, `gvm_pct`, `dnoc_read_avg_latency` and `hbm_usage_pct` from
the mcProfiler report before choosing a technique. If the kernel has high VLS
duty but low L2 hit rate, fix reuse; if it has low VLS duty and high NOP, go to
`pattern-pipeline-stalls` or `pattern-low-occupancy` instead.

## Related pages

`pattern-compute-bound` (the other side of the roofline), `pattern-wave-tail`
(bytes are fine but the last wave is empty), `pattern-pipeline-stalls` (bytes are
fine but the load is never overlapped), `hw-memory-hierarchy` (capacities and
latencies), and `kernel-quantization` (byte reduction by dtype).
