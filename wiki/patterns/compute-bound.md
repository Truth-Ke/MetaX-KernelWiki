---
id: pattern-compute-bound
title: Compute-bound kernels (GEMM roofline and MMA utilization)
type: pattern
chips: [c500, c550]
tags: [maca, compute-bound, gemm, mma, matrix-core, roofline, profiling, optimization-guide, wave64, l2-cache]
symptoms: [compute-bound, low-throughput, slow-small-shape]
confidence: source-reported
candidate_techniques:
  - technique-shared-memory-tiling
  - technique-double-buffering
  - technique-swizzling
  - technique-async-copy-maca
  - technique-split-k
  - technique-epilogue-fusion
  - technique-fine-grained-quantization
  - technique-persistent-kernels
related:
  - pattern-memory-bound
  - pattern-register-pressure
  - pattern-shared-memory-pressure
  - pattern-pipeline-stalls
  - pattern-wave-tail
  - hw-matrix-compute
  - hw-c500
  - kernel-grouped-gemm
sources:
  - doc-metax-gemm-optimization
  - doc-metax-c500-architecture
  - doc-metax-trace-report
  - exp-c500-gpubenchmark-matmul
  - exp-c500-device-query
evidence_basis: >-
  MMA instruction table and tiling notes from the vendor GEMM guide; a measured FP32
  matmul (7.37 TFLOPS) that is a library/implementation number, not a peak; trace
  metric rules. No collected source has a profiler trace of a C500 compute-bound kernel.
---

# Compute-bound kernels (GEMM roofline and MMA utilization)

## Symptom

Time scales with FLOPs, not bytes: prefill GEMMs with large `M`, attention prefill
with a long query, convolution, and any kernel that already sits near the memory
roofline but still misses the compute roof. The failure mode is not "too many
bytes"; it is that the arithmetic units are not issuing, or are issuing the wrong
instruction for the dtype.

A low SOL number alone does not prove this. The kernel must show **compute-pipe
duty** (MMA for tensor paths, vector ALU/FMA for FP32 paths), an arithmetic
intensity above the machine ridge, and a compute gap that is not explained by
memory, occupancy or tail.

## Diagnostic evidence

### Roofline on C500

- `I = FLOPs / bytes`; `roofline ceiling = min(peak FLOPS, I * peak BW)`;
  `compute gap = 1 - measured/peak`; `roofline gap = 1 - measured/ceiling`
  (`doc-metax-trace-report`, `doc-metax-gemm-optimization`).
- The trace tool's fields are `case_flops`, `case_bandwith` (tool spelling),
  `case_I`, `case_VL1_I`, `case_L2C_I`, `MAX_Flops_base`, `MAX_Bandwith`, and
  `hbm_ridge_intensity = selected_peak_tflops * 1000 / MAX_Bandwith`.
  `selected_peak` is MMA-FP16 if the kernel is tensor-like **with MMA evidence**,
  otherwise FMA.
- The measured FP32 matmul on C500 is **7.37 TFLOPS** (`exp-c500-gpubenchmark-matmul`,
  `matrixMulti-f32`, 0.291439 ms, PASS). The tool's printed `flops` unit is
  mislabeled; the value is a library/implementation measurement, **not a C500
  FP32 peak**. Against the measured 1558 GB/s read envelope it implies a ridge of
  `7.37e12 / 1.555e12 = 4.74 FLOP/B` (inferred). The reduction tutorial elsewhere
  quotes 8.53 FLOP/Byte for C500; that number uses a different peak assumption
  and is source-reported, not reconciled with the measurement. Do not mix them in
  one comparison.

### Pipe-duty metrics

| Signal | Meaning | Threshold in the source |
|---|---|---|
| `cycle_mma_pct`, `ap_mma_duty_pct` | MMA instruction share / MMA duty | `mma_pct < 1` **and** `ap_mma_duty < 3` on a tensor-path kernel = tensor core unused |
| `mte_pct > 30` or `ap_mte_duty > 15` | Time in the memory-transfer engine | `mte_path` diagnosis, not compute |
| `vls_duty_pct`, `l2c_duty_pct` | Vector load/store and L2 pipe | > 50 = memory pressure |
| `real_ipc`, `nop_pct` | Issue rate and bubbles | `nop_pct > 10` or `real_ipc < 10` without memory pressure = latency signal |
| `dpc_compute_imbalance > 20%` | DPC-level imbalance | Load/tail problem, not raw compute |
| `case_flops` / measured time | Achieved FLOP/s | Compare with a **same-shape** library baseline, not with a datasheet |

The trace contract warns that `dur=4` in CycleTrace is an issue slot, not latency,
and that MMA instructions may be shown as 4 cycles. Do not compute an MMA
efficiency from those durations.

## Confirmed root causes in source

No collected source contains a profiler trace of a C500 compute-bound kernel, so
no cause is profiler-confirmed. The source establishes:

- **The MMA menu and its per-instruction economics** (`doc-metax-gemm-optimization`):
  `16x16x4f32` (2048 FLOP, `fmma` 32 cycles), `16x16x16f16`, `16x16x16bf16`,
  `16x16x8tf32`, `16x16x16i8`, `16x16x32i8`, `16x16x32bf8`, `16x16x32f8`,
  `16x16x4f64`. One C500 wave (64 threads) executes one MMA; this differs from
  A100, where a 32-thread warp issues two `m16n8k16` for the same 16x16 tile.
- **C500 has 104 AP x 4 PEU** (`exp-c500-device-query`, `doc-metax-c500-architecture`),
  so peak scales with 416 PEUs, not with a 108-SM assumption. One vendor guide's
  "108" and its 6,912 CUDA-core count are A100 leftovers and must not be used.
- **Most instructions issue every 4 cycles and `fmma` takes 32**; a loop needs
  enough independent MMAs to cover that latency (`doc-metax-gemm-optimization`).
- **F32 -> BF16 conversion is software on MACA** (RNE plus `byte_perm`), whereas
  NVIDIA has a hardware `cvt.rn.bf16.f32`. A BF16 GEMM that converts in the inner
  loop pays an instruction tax that a BF16-native path does not.
- **FP32 GEMM is not the bf16 tensor-op path.** The `16x16x4f32` MMA is a
  matrix instruction with K=4 versus K=16 for bf16/f16, and TF32
  (`16x16x8tf32`) is the intermediate option. Treating an FP32 SIMT kernel as if
  it could reach bf16 MMA throughput is a category error.

## Possible root causes (hypothesis)

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **Wrong pipe**: the kernel issues scalar/vector FMA where an MMA exists (bf16 GEMM written as dot products, FP32 GEMM without TF32) | `mma_pct < 1`, `ap_mma_duty < 3`, high `ste`/VALU share; inspect the inner loop for builtin MMA calls |
| 2 | **Operand reuse too low**: no block/thread tiling, so each FMA re-reads operands | `I` far below the tile formula: naive GEMM 0.25, block tiling `BM*BN/(2*(BM+BN))`, thread tiling `TM*TN/(2*(TM+TN)) = 2` FLOP/B (`doc-metax-gemm-optimization`); shared-memory and L2 duty saturated |
| 3 | **MMA feed stalls**: shared -> register path is the limiter, not the MMA | MMA duty high but `bsm_pct > 30` or bank-conflict signals; see `pattern-shared-memory-pressure` |
| 4 | **Dependency/issue bubbles**: too few independent MMAs per loop, `fmma` 32-cycle latency not hidden | `nop_pct > 10`, `real_ipc < 10`, no memory pressure; unroll or double-buffer should move MMA duty |
| 5 | **Instruction tax**: conversions, DivModFast missing, narrow loads, branchy epilogue, repeated STE address arithmetic | Assembly/instruction mix; `avg_cycles_per_instruction` high; replace divide/modulo with the Granlund-Montgomery form (source: ~5 instructions vs ~20 + ~20) |
| 6 | **Bank conflicts on the operand tile** | `avg_conflict_cycles_per_inst > 0.5` or `0 < shared_efficiency < 80`; row-major A needs a swizzle, column-major A (row-major B) is nearly conflict-free |
| 7 | **Occupancy too low to cover MMA latency** | `0 < effective_occupancy < 25`; but do not trade away a near-roofline result for occupancy (`pattern-low-occupancy`) |
| 8 | **Tail / small shape**: too few tiles to fill 104 APs, or an edge tile dominates | `wif_p75/wif_p25 > 2`, achieved << dispatched waves; `pattern-wave-tail` |
| 9 | **Baseline mismatch**: comparing a custom kernel with a differently tuned library kernel on another shape | Same shape, dtype, layout, SDK, warmup and measurement entry; the ratio table below shows 0.66x to 1.98x on the same library |
| 10 | **True hardware limit**: a same-shape library kernel also misses the roof | cuBLAS/mcBLAS A/B on the identical shape; if both are equal, stop optimizing the inner loop |

## Candidate techniques

- `technique-shared-memory-tiling` — raise operand reuse before touching the MMA.
- `technique-double-buffering` / `technique-async-copy-maca` — overlap the next
  K tile with the current MMA so the 32-cycle `fmma` is not exposed to memory.
- `technique-swizzling` — remove shared-memory bank conflicts on the A/B tiles.
- `technique-split-k` — recover parallelism when the MxN plane cannot fill 104 APs
  (deep K, narrow N); choose reduction mode when determinism matters.
- `technique-fine-grained-quantization` — move to bf16/fp8/int8 MMA shapes when
  accuracy allows; this changes the peak, not just the bytes.
- `technique-epilogue-fusion` — keep the accumulator in registers and fuse bias,
  activation, scale or quant so the store does not become the new roof.
- `technique-persistent-kernels` — only for tile scheduling/tail, not for FLOPS.

## Verified / attempted cases

Source-measured, no profiler counters:

- **BF16 GEMM vs cuBLAS on C500** (`doc-metax-gemm-optimization`; ratio =
  MACA builtin time / cuBLAS time, <1 is faster):

  | Shape (M_N_K) | Ratio | Reading |
  |---|---|---|
  | 1500_256_40 | 0.68 | small K, custom wins |
  | 5000_128_32 | 0.66 | narrow N, custom wins |
  | 64_64_64 | 0.69 | tiny, custom wins |
  | 4096_256_64 | 0.84 | custom wins |
  | 1024_512_64 | 0.88 | custom wins |
  | 512_512_144 | 0.97 | parity |
  | 128_512_1124 | 1.06 | deep K, near parity |
  | 800_4096_80 | 1.14 | wide N |
  | 2048_2048_64 | 1.36 | library wins |
  | 1024_16_4096 | 1.85 | extreme narrow N |
  | 300_5000_256 | 1.98 | extreme wide N |

  The spread on one library is the point: a "compute-bound GEMM" claim must name
  the shape class. Small/deep-K shapes can be beaten by a custom kernel; large
  square and extreme-aspect shapes are where the library's tuning wins.
- **`128_512_1124` load-width interaction**: BK=16 scalar 7.10x, BK=32 scalar
  2.88x, BK=64 scalar 5.91x, BK=64 + `int4` 1.44x. This is a compute-kernel case
  whose limiter was the operand load, not the MMA — evidence that "compute-bound"
  must be demonstrated, not assumed.
- **FP32 matmul** (`exp-c500-gpubenchmark-matmul`): 0.291439 ms, 7.37 TFLOPS.
  Library/implementation measurement; cannot be compared with mctlassEx GEMM
  numbers unless shape and library match.
- **Decode GEMM `gate_up_proj`** (M=10, K=1536, N=17920, bf16, mcBLAS 52.63 us):
  a shape where arithmetic intensity is low and the correct pattern is
  `pattern-memory-bound`, not this page.

## What NOT to conclude

- **"High FLOPs or high arithmetic intensity means compute-bound."** A high-AI
  kernel can be latency-bound (dependencies), tail-bound (few tiles), or
  bank-conflict-bound. Require compute-pipe duty and a compute gap.
- **"7.37 TFLOPS is the C500 FP32 peak."** It is a measured library matmul. Do
  not compute percent-of-peak from it, and do not compare it with C550/C588 OPS
  threshold tables (those are pass thresholds in a different unit).
- **"BF16 GEMM is compute-bound."** If `mma_pct < 1` and `ap_mma_duty < 3`, the
  tensor core is not being used at all; the kernel is instruction/memory bound
  until the MMA path is actually taken.
- **"An FP32 kernel should reach bf16 MMA throughput."** FP32 MMA has K=4 per
  instruction and a software BF16 conversion path; FP32 SIMT code has no MMA at
  all. Peak comparisons must be per-dtype and per-instruction.
- **"More FLOPS per instruction always wins."** `16x16x32i8` halves instruction
  count versus `16x16x16i8`, but only if the data and accumulator widths fit; the
  MMA menu is a constraint set, not a free upgrade.
- **"C500 compute numbers are measured C550 facts."** C550 has no measurement.
  Use 104 AP, the MMA table and the 8.53 FLOP/Byte ridge as family-inherited
  starting points; re-measure before a percent-of-peak claim.
- **"The 108-SM value in one guide is the AP count."** Use 104 (`exp-c500-device-query`);
  108 is an A100 leftover also visible in a "round up to 108" grid comment.

## Minimal instrumentation

```python
# Roofline sanity check for one shape. The 7.37 TFLOPS number is an FP32
# library measurement, so this example uses fp32 element size; for bf16/fp16
# substitute a same-dtype peak when one is available.
measured_tflops = 7.37          # FP32 matmul library measurement, not peak
read_gbps = 1558.0              # measured read-only envelope
ridge = measured_tflops * 1000.0 / read_gbps   # ~4.74 FLOP/byte
M, N, K, elt = 4096, 4096, 4096, 4             # fp32 example
flops = 2 * M * N * K
bytes_min = (M * K + K * N + M * N) * elt
print("AI", flops / bytes_min, "ridge", ridge)
print("compute roof (s)", flops / (measured_tflops * 1e12))
print("memory roof  (s)", bytes_min / (read_gbps * 1e9))
```

If the compute roof is the smaller number, the kernel is a compute-bound
candidate; then check `mma_pct`/`ap_mma_duty_pct` and the instruction mix before
changing tiles. A tensor-path kernel with `mma_pct < 1` needs an MMA-path fix,
not a bigger tile.

## Related pages

`pattern-memory-bound` (the other roof), `pattern-shared-memory-pressure` (MMA
feed), `pattern-register-pressure` (fragments and spills), `pattern-wave-tail`
(tile count), `hw-matrix-compute` (MMA atoms), and `kernel-grouped-gemm` (GEMM
variants across repos).
