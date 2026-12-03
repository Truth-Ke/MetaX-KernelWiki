---
id: exp-c500-tilelang-bf16-gemm
title: C500 TileLang BF16 GEMM (installed 0.1.9+maca)
chip: c500
maca_version: "3.8.2.6"
compiler_version: "mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: "python3 artifacts/examples/tilelang/bf16_gemm_512/gemm_bf16_512.py  # M=N=K=512, blocks 64/64/64, 128 threads"
date: "2026-11-30"
results:
  - metric: compile_plus_jit
    unit: s
    statistic: value
    value: 5.11
  - metric: max_abs_error
    unit: absolute
    statistic: max
    value: 0.125
  - metric: max_rel_error
    unit: relative
    statistic: max
    value: 0.0011
  - metric: latency
    unit: ms
    statistic: median
    value: 0.0387
  - metric: throughput
    unit: TFLOPS
    statistic: mean
    value: 6.944
artifact_dir: artifacts/examples/tilelang/bf16_gemm_512
related_kernels: [kernel-grouped-gemm]
related_techniques: [technique-shared-memory-tiling, technique-software-pipeline]
---

# C500 TileLang BF16 GEMM (installed 0.1.9+maca)

Scratch lab run on C500 with the installed TileLang `0.1.9+maca`, MACA 3.8.2.6,
torch 2.10.0+metax3.8.2.2.

## Configuration

- M=N=K=512, BF16.
- Blocks 64/64/64, 128 threads.
- `assert_close(2e-2)` PASS: max abs 0.125, max rel 1.10e-3.
- Compile + JIT: 5.11 s (original cold cache); a later cold-cache reproduction measured 4.86 s. Warm-cache runs take ~1.7 s and are not comparable.
- Median 0.0387 ms = 6.944 TFLOPS.
- `torch.matmul`: 0.0223 ms = 12.053 TFLOPS; TileLang is 0.576×.
- The script prints `max_rel_err` as `max_abs / max|ref|`, not a per-element
  maximum relative error.

Generated kernel: 0 `memcpy_async`, 2 `__builtin_mxc_mma_16x16x16bf16`. An
explicit single-barrier `maca_async_copy` variant PASSed and emitted 1
`memcpy_async`. `alloc_maca_barrier(2)` + `bar[0]/bar[1]` crashed with SIGFPE.

## Limits

One shape, one wheel, one host. This is a correctness/latency sanity check, not a
TileLang peak claim. The dev/pinned TileLang versions were not built.

## Related

`lang-tilelang-maca`, `technique-software-pipeline`.
