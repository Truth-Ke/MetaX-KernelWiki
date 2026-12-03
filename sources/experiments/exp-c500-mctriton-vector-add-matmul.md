---
id: exp-c500-mctriton-vector-add-matmul
title: C500 mcTriton vector add and FP16 matmul
chip: c500
maca_version: "3.8.2.6"
compiler_version: "mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: "python3 artifacts/examples/mctriton/vector_add_matmul/triton_lab.py  # vector add 1<<20 fp32; 256^3 fp16 matmul"
date: "2026-11-30"
results:
  - metric: vector_add_latency
    unit: ms
    statistic: median
    value: 0.02330
  - metric: matmul_latency
    unit: ms
    statistic: median
    value: 0.02022
  - metric: matmul_max_abs_error
    unit: absolute
    statistic: max
    value: 0.03125
artifact_dir: artifacts/examples/mctriton/vector_add_matmul
related_kernels: [kernel-grouped-gemm, kernel-quantization]
related_techniques: [technique-software-pipeline, technique-vectorized-loads]
---

# C500 mcTriton vector add and FP16 matmul

Sanity runs with the installed `triton 3.6.0+metax3.8.2.2` on C500.

## Results

- Vector add, 1<<20 fp32: exact (max diff 0.0), median 0.02330 ms.
- 256³ fp16 matmul: max abs 0.03125, mean rel 6e-7, median 0.02022 ms.

Reproduction (`artifacts/examples/mctriton/vector_add_matmul`): vector add
repeats exactly. The matmul median 0.02022 ms reproduces with the inferred
32x32x32 / num_warps=4 / num_stages=2 configuration; the build default
num_stages=3 is ~6% faster. `max_abs` is seed-dependent (seed 0 gives
0.015625; a 100-seed sweep spans 0.0078125–0.0625), and the page's `6e-7`
is a clamped relative metric, not `mean_abs/mean|ref|` (which is 1.63e-7).

TTGIR contained `#ttg.maca_mma versionMajor=2, warpsPerCTA=[2,2],
elementsMNK=[1,1,4]`; LLIR contained 3×
`llvm.mxc.mma.f32.16x16x16f16`. Artifact keys: `ttir`, `ttgir`, `mlir`, `llir`,
`mcfatbin`.

`do_bench` defaults to mean in this build; medians were remeasured with
`return_mode=\"median\"`.

## Limits

One shape, one build, one host. It proves the MACA backend runs and lowers to
`llvm.mxc.mma`, not a peak-performance claim.

## Related

`lang-mctriton`, `technique-software-pipeline`.
