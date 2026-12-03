---
id: exp-c500-gpubenchmark-memory
title: C500 gpuBenchmark memory measurements
chip: c500
maca_version: "3.8.2.6"
compiler_version: "mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: 'export PATH=/opt/maca/tools/cu-bridge/bin:$PATH; cd gpuBenchmark/benchmarks/Memory/d2d-memcpy && make CC=cucc && MACA_VISIBLE_DEVICES=2 ./d2d-memcpy; repeat for global_load_full_block, Algorithm/thrust_reduce, Compute/matrixMulti-f32'
date: '2026-11-30'
results:
  - metric: d2d_memcpy_one_way
    unit: GB/s
    statistic: mean
    value: 679
  - metric: d2d_memcpy_read_write
    unit: GB/s
    statistic: mean
    value: 1358
  - metric: global_load_read_only
    unit: GB/s
    statistic: mean
    value: 1558
  - metric: thrust_reduce_i32
    unit: GB/s
    statistic: mean
    value: 1464
artifact_dir: artifacts/compile/gpubenchmark-c500
related_techniques: [technique-vectorized-loads, technique-double-buffering]
---

Measured on one C500 (device 2 in the run) with gpuBenchmark; raw transcripts are in `artifacts/compile/gpubenchmark-c500/`. One-way copy is 679 GB/s;
counting both read and write gives 1358 GB/s, about 74% of the 1843 GB/s arithmetic peak.
Read-only global load reaches 1558 GB/s (84%). Thrust reduce i32 reaches 1464 GB/s.

Limits: mean of per-case iterations, no clock lock, single run, shared host. These are
medium-confidence measurements, not an official peak. Use them as a bandwidth envelope
when judging memory-bound kernels, not as a pass/fail threshold.
