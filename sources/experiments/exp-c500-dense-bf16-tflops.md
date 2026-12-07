---
id: exp-c500-dense-bf16-tflops
title: C500 observed dense BF16 and FP16 GEMM throughput
chip: c500
maca_version: "3.8.2.6"
compiler_version: "mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: "CUDA_VISIBLE_DEVICES=7 MACA_VISIBLE_DEVICES=7 python3 artifacts/experiments/c500-dense-gemm/measure.py --output /tmp/dense-gemm.json"
date: "2026-12-05"
artifact_dir: artifacts/experiments/c500-dense-gemm
results:
  - {metric: torch_bf16_8192, unit: TFLOPS, statistic: median, value: 225.45}
  - {metric: torch_fp16_8192, unit: TFLOPS, statistic: median, value: 225.84}
  - {metric: tilelang_bf16_4096, unit: TFLOPS, statistic: median, value: 37.53}
  - {metric: tilelang_fp16_4096, unit: TFLOPS, statistic: median, value: 37.34}
related_kernels: [kernel-dense-gemm]
---
# C500 observed dense BF16 and FP16 GEMM throughput

One MXC500, physical GPU 7, at an observed XCORE clock of 1125 MHz before
and after each timing group. The library path uses preallocated output via
`torch.mm(out=...)`. The TileLang 0.1.9+maca path is a 64×64×64 tiled matrix
kernel with 128 threads, two stages, FP32 accumulation and same-dtype stores.
Both take contiguous row-major inputs. No bias. The library's internal
accumulation path was not profiled.

Correctness checks 8 sampled rows × 8 sampled columns against a CPU FP64
reference rounded to the output dtype. Both paths passed at every size.
Timing uses device events, a 1.5 s warm-up per path, calibrated bursts and
seven ABBA groups. Throughput uses `2MNK / seconds / 1e12` and median
latency. A/A compares each path's first and second positions. Timing includes
the backend's normal call path, with JIT compilation and host reference
outside the windows.

| Input/output | M=N=K | torch TFLOPS | TileLang TFLOPS | Torch / TileLang A/A |
|---|---:|---:|---:|---:|
| BF16 | 512 | 30.81 | 12.35 | 1.33% / 1.17% |
| BF16 | 2048 | 154.19 | 35.90 | 0.54% / 0.63% |
| BF16 | 4096 | 224.50 | 37.53 | 0.05% / 0.04% |
| BF16 | 8192 | 225.45 | 34.61 | 0.09% / 0.83% |
| FP16 | 512 | 30.31 | 11.72 | 4.92% / 4.35% |
| FP16 | 2048 | 152.47 | 35.84 | 0.75% / 0.56% |
| FP16 | 4096 | 223.34 | 37.34 | 0.15% / 0.09% |
| FP16 | 8192 | 225.84 | 34.83 | 0.03% / 0.85% |

The 512³ FP16 samples had 4.92% and 4.35% timing drift. Use the larger,
more stable shapes for throughput comparisons. The highest observed points
are measurements of these specific paths. Product estimates and theoretical
ceilings require their own sources. Round-9 fused MLA BMM uses other layouts,
reuse and launch patterns.

[Raw timings, clock samples and implementation hashes](../../artifacts/experiments/c500-dense-gemm/results.json) ·
[Measurement runner](../../artifacts/experiments/c500-dense-gemm/measure.py)
