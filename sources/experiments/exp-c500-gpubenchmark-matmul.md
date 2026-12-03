---
id: exp-c500-gpubenchmark-matmul
title: C500 gpuBenchmark FP32 matmul measurement
chip: c500
maca_version: "3.8.2.6"
compiler_version: "mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: 'export PATH=/opt/maca/tools/cu-bridge/bin:$PATH; cd gpuBenchmark/benchmarks/Compute/matrixMulti-f32 && make CC=cucc && MACA_VISIBLE_DEVICES=2 ./matrixMulti'
date: '2026-11-30'
results:
  - metric: matrix_multi_f32_latency
    unit: ms
    statistic: mean
    value: 0.291439
  - metric: matrix_multi_f32_throughput
    unit: TFLOPS
    statistic: mean
    value: 7.37
artifact_dir: artifacts/compile/gpubenchmark-c500
related_techniques: [technique-vectorized-loads, technique-double-buffering]
---

FP32 matmul case: 0.291439 ms and 7.37 TFLOP/s, PASS against its reference. The tool's
printed "flops" and YAML unit are mislabeled; the value is MFLOP/s, converted here to
7.37 TFLOP/s.

This is a library/implementation measurement, not a C500 FP32 peak. It cannot be compared
with mctlassEx GEMM numbers unless shapes and libraries match.
