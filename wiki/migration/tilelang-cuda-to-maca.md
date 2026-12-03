---
id: migration-tilelang-cuda-to-maca
title: "Migrating TileLang CUDA kernels to the MACA target"
type: migration
from: "TileLang CUDA target (ptx cp.async / TMA assumptions)"
to: "TileLang MACA target (Target(\"maca\"), xcore1000, 64-lane warp)"
chips: [c500, c550]
tags: [tilelang, maca, lowering, codegen, pipeline, async-copy, mma, gemm, autotune, build, version, limitations, migration, porting, compiler, benchmarking]
related: [lang-tilelang-maca, lang-mctlass, technique-async-copy-maca, kernel-flash-attention, hw-c500, migration-cuda-to-maca, migration-cutlass-to-mctlass]
sources: [repo-tilelang-metax-maca-backend, sdk-maca-3-8-2-6, exp-c500-device-query, doc-metax-mxmaca-language-compiler]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "MACA SDK present; TileLang built with USE_MACA=ON or the installed 0.1.9+maca wheel"
  - "The exact TileLang version is recorded (installed wheel, pinned gitlink or dev HEAD differ)"
  - "A torch reference and a fixed shape are available for correctness"
---

# Migrating TileLang CUDA kernels to the MACA target

TileLang keeps the same Python tile DSL on MACA, but the target, warp width,
shared-memory budget and async-copy API are version-specific. A CUDA TileLang
kernel that relies on `ptx_cp_async`, TMA or 32-lane warps does not become a
MACA kernel by changing a string. This page records the verified BF16 path and
the API boundaries between the installed wheel, the TileOPs pin and dev HEAD.

Status vocabulary: `verified` = compiled/run with recorded commands;
`source-reported` = source-read or vendor evidence without a local run;
`pending` = no compile or run evidence.

## Original implementation (TileLang CUDA)

A portable CUDA TileLang GEMM uses `T.copy`, `T.Pipelined` and `T.gemm`. On
NVIDIA, the pipeline planner may lower `T.copy` to `cp.async` and Hopper-class
targets may use TMA:

```python
import tilelang
import tilelang.language as T

@tilelang.jit(target="cuda", out_idx=[-1])
def matmul(M, N, K, block_M=64, block_N=64, block_K=64,
           dtype="bfloat16", accum_dtype="float", threads=128, num_stages=2):
    @T.prim_func
    def main(A: T.Tensor((M, K), dtype),
             B: T.Tensor((K, N), dtype),
             C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M),
                      threads=threads) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), dtype)
            B_s = T.alloc_shared((block_K, block_N), dtype)
            C_l = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_l)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, k * block_K], A_s)
                T.copy(B[k * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, C[by * block_M, bx * block_N])
    return main
```

The CUDA version assumes 32-lane warps, a larger shared-memory budget, and an
async-copy mechanism (`cp.async` or TMA) supplied by the backend.

## Target implementation (TileLang MACA)

The same program targets MACA. On a host with the MACA SDK, target
auto-detection selects MACA; explicit selection is also supported:

```python
# explicit
@tilelang.jit(target="maca", out_idx=[-1])

# or rely on detection (requires torch.version.hip is None and MACA SDK found)
@tilelang.jit(out_idx=[-1])
```

The registered target is not just a label:

```text
maca -keys=maca,gpu -mcpu=xcore1000 -mtriple=mxc-metax-macahca -thread_warp_size=64
max_num_threads=1024, max_shared_memory_per_block=65536
```

The measured BF16 GEMM below is the same tile program with no explicit target
(auto-detected MACA) on the installed wheel. It compiles to native MACA MMA,
not PTX.

## Actual code differences

### Target and build switch

```diff
- @tilelang.jit(target="cuda", out_idx=[-1])
+ @tilelang.jit(target="maca", out_idx=[-1])

- # nvcc backend; cp.async / TMA available
+ # TileLang built with USE_MACA=ON; mxcc -x maca --offload-arch=xcore1000
```

`USE_MACA` is a build-system gate, not a device-code macro. In dev it is
resolved by `cmake/BackendOptions.cmake` (ON/OFF or an SDK path), with
`cmake/FindMACA.cmake` looking for `$MACA_PATH/lib/libmcruntime.so` or
`/opt/maca/lib/libmcruntime.so`. At the TileOPs pin it is an ON/OFF environment
variable. Building without it produces the historical failure
`Target kind "maca" is not defined`; clean stale build directories before
retrying.

### Warp and shared-memory assumptions

- `thread_warp_size=64`: `num_warps = block_size / 64`, not `/ 32`. A 128-thread
  block is 2 warps. Warp partition in `src/maca/op/gemm.cc` requires
  `M % 16 == 0` and `N % 16 == 0`.
- `max_shared_memory_per_block=65536`: the measured 64x64x64 BF16 kernel uses
  two 8192 B tiles, double-buffered to 32768 B, which fits. A CUDA tile chosen
  for 100+ KiB shared memory will not.
- The dense `T.gemm` path uses the 64-lane MMA emitter. It does not assume
  `ldmatrix` PTX; the emitter's `ldmatrix_a/b` are vectorized shared-memory
  loads through MACA index maps.
- Do not add Hopper/Blackwell TMA, `wgmma` or `tcgen05` assumptions. They are
  not part of the MACA dense path.

### Async-copy API: three generations

The API changed between the installed wheel and dev, and the pin sits in
between:

| Surface | Installed `0.1.9+maca` | Pinned `eeb2c9d` (0.1.11) | Dev HEAD `d023287` (0.1.15) |
|---|---|---|---|
| `T.maca_async_copy` signature | `(src, dst, barrier, *, annotations)` | `(src, dst, barrier, *, annotations)` | `(src, dst, *, annotations)` (barrierless) |
| `T.alloc_maca_barrier` / `T.maca_barrier_arrive_and_wait` | yes | yes | yes |
| `T.mxc_barrier_inst` / `T.mxc_arrive_gvmcnt` | absent | absent | yes |
| `T.maca_mma` | no (uses `T.tvm_mfma`) | no (uses `T.tvm_mfma`) | yes |
| `TL_ENABLE_MACA_ASYNC_COPY_SWIZZLE_STRATEGY` | absent | absent | yes |
| `T.async_copy` | exists; MACA mapping not verified | exists; not verified | maps through copy analysis to `memcpy_async` |
| Generated async code | `mbar = memcpy_async<N>(...); barrier_arrive_and_wait(mbar)` | same style | `memcpy_async<N>(dst, src[, pred])` + separate MXC wait |

There is no `T.maca_memcpy_async`: `maca_memcpy_async` is the internal TIR op
`tl.maca_memcpy_async`; the user-facing name is `T.maca_async_copy`.
`T.async_copy`'s docstring still describes CUDA `ptx_cp_async` + commit; on
MACA it becomes `memcpy_async` only for global-to-shared, same-dtype copies, and
it does not add an automatic wait.

Installed-wheel form, which was compiled and run:

```python
bar = T.alloc_maca_barrier()
T.clear(C_l)
for k in T.serial(T.ceildiv(K, block_K)):
    T.maca_async_copy(A[by * block_M, k * block_K], A_s, bar)
    T.maca_barrier_arrive_and_wait(bar)      # wait before consuming A_s
    T.copy(B[k * block_K, bx * block_N], B_s)
    T.gemm(A_s, B_s, C_l)
```

Dev form, source-read only (`pending` run):

```python
T.maca_async_copy(A[by * block_M, k * block_K], A_s)  # no barrier argument
T.mxc_arrive_gvmcnt(0)                                 # wait for global-mem ops
T.mxc_barrier_inst()                                   # barrier/ordering fence
```

The dev example `examples/gemm/example_gemm_with_maca_async_copy.py` fails on
the installed wheel with
`AttributeError: type object 'PassConfigKey' has no attribute
'TL_ENABLE_MACA_ASYNC_COPY_SWIZZLE_STRATEGY'`. It is not a portable example
across versions.

## Compile differences

| Item | CUDA route | MACA route |
|---|---|---|
| Compiler | nvcc/NVRTC | `mxcc` via `tilelang/contrib/mxcc.py`; `mxcc -x maca` |
| Build flag | `USE_CUDA` | `USE_MACA=ON` (dev: ON/OFF or SDK path); `src/maca/CMakeLists.txt` |
| Target | `Target("cuda")`, sm_80/sm_90 | `Target("maca")`, `mcpu=xcore1000`, `mtriple=mxc-metax-macahca` |
| Device output | cubin/fatbin | `mcbin`; `target.build.tilelang_maca` |
| Include | CUDA/CUTLASS | `$MACA_PATH/include`, `tl_templates/maca/*` |
| Flags | `-arch=sm_*` | `--offload-arch=xcore1000`; do not pass `-arch=sm_80` |
| Runtime | CUDA driver API | `device_api.maca`, `profiling.timer.maca` (mcEvent) |

The installed wheel is `0.1.9+maca` built for torch
`2.10.0+metax3.8.2.2`; its exact git SHA is not recorded. The TileOPs pin is
`eeb2c9d` (0.1.11) and dev is `d023287` (0.1.15). Do not describe a compile
result without naming the artifact; the three trees differ by thousands of
files, and the MACA subtree alone by 47 files / 6,776 insertions between pin and
dev.

A dev-tree defect observed by reading, not run: `tilelang/language/__init__.py`
uses `if check_maca_availability:` (the function object) instead of calling it,
which would select the MACA dialect unconditionally in a tree containing the
module. Treat it as a source observation; `pending`.

## Runtime limits

| Limit | Value | Scope |
|---|---|---|
| Warp size | 64 | target registration; C500 runtime |
| Shared memory per block | 65536 B | target registration; C500 runtime |
| Max threads per block | 1024 | target registration |
| MMA tile | 16x16 per atom; emitter `M_DIM = N_DIM = 16` | MACA dense path |
| M/N divisibility | M % 16 == 0, N % 16 == 0 | `src/maca/op/gemm.cc` |
| BF16 K atom | 16 | dtype dispatch |
| FP8 K atom | 32 (if it worked) | fatal-path TODO; unverified |
| INT8 K atom | 16 on xcore1000-1499; 32 on xcore1500-1699 | emitter source |

The installed wheel's generated BF16 kernel used `__launch_bounds__(128, 1)`,
128 threads, and shared buffers double-buffered by `(k & 1) * 4096` with
`uint4` loads and `__syncthreads()`.

## Correctness status

Measured on C500 with installed `0.1.9+maca`, one shape `M=N=K=512`:

| Check | Result |
|---|---|
| Compile + JIT wall time | 5.11 s (warning: "Should support PDL for maca target") |
| Dtype/shape | BF16 output `(512, 512)` |
| max_abs_err | 0.125 |
| mean_abs_err | 3.4672e-06 |
| max_rel_err | 1.1013e-03 |
| `assert_close(rtol=2e-2, atol=2e-2)` | PASS |
| Generated MMA | 2 x `__builtin_mxc_mma_16x16x16bf16` |
| Generated async copy in baseline | 0 `memcpy_async`, 0 `barrier_arrive_and_wait` |
| Explicit single-barrier variant | PASS; 1 `memcpy_async`, max_abs_err 0.125 |
| `alloc_maca_barrier(2)` with `bar[0]/bar[1]` | compiler SIGFPE (exit 136, core dump) |

What this does **not** establish:

- Pinned `eeb2c9d` and dev HEAD were not built or run; their compile, codegen
  and performance are `pending`.
- FP16, FP8, INT8, TF32, FP64, sparse, grouped, MoE and attention kernels were
  not run on MACA; `pending`. FP8 has a contradiction in source: `AllowMacaMMA`
  accepts e4m3/e5m2, while `FatalMacaFp8MmaUnavailable` says the MACA arch has
  no FP8 MMA and would compile then trap. Treat FP8 as unverified.
- Automatic pipeline `memcpy_async` (`tl.enable_async_copy`,
  `IsPipelineManagedMemcpyAsyncCopy`) was not exercised; the measured kernel
  used synchronous copies.
- Multi-barrier async copy is unsupported/untested on `0.1.9+maca`; `pending`.

The baseline uses synchronous `uint4` copies plus `__syncthreads()`. That is
correct but not overlapped; a CUDA kernel that "looks pipelined" is not evidence
of MACA copy/compute overlap.

## Performance status

Measured on C500, installed `0.1.9+maca`, BF16 `512x512x512`, block 64/64/64,
128 threads, 2 stages, median of 100 event-timed iterations:

| Path | Latency | Throughput |
|---|---|---|
| TileLang kernel | 0.0387 ms (min 0.0371) | 6.944 TFLOPS |
| `torch.matmul` | 0.0223 ms | 12.053 TFLOPS |
| TileLang / torch | 0.576x | TileLang **slower** |

This is not a performance improvement, and not a steady-state GEMM verdict: the
512-cube is small and launch-bound. No dev/pin benchmark exists. The C500
gpuBenchmark FP32 matmul (0.291439 ms, 7.37 TFLOPS) uses a different dtype,
library and shape and is not comparable. Any claim that MACA TileLang is faster
or slower in general requires a larger shape sweep with the same wheel, flags
and host.

## Applicability

| Case | Recommendation |
|---|---|
| BF16 dense GEMM, 64x64x64 tiles, 128 threads, 2 stages | Verified correct on installed 0.1.9+maca; performance is shape-limited |
| Larger/autotuned GEMM | Source-supported; `pending` measurement and shared-memory budget check |
| Explicit single-barrier async copy | Verified; use installed/pin signature with a barrier argument |
| Dev-only `T.mxc_*` / barrierless API | Requires a dev build; `pending` |
| FP8 / INT8 / TF32 / FP64 | `pending`; FP8 contradictory and possibly unavailable |
| Attention / MLA / MoE / grouped GEMM | Examples exist but were not run on MACA; `pending` |
| CUDA kernel relying on TMA or `wgmma` | Not portable; redesign for the MACA MMA/copy path |

## Pending checks before production

1. Build or install a known-SHA TileLang and record the wheel/source identity;
   `pending`.
2. Run a larger BF16 GEMM sweep (e.g. 4096-cube and decode shapes) with
   warmup, repetitions and the full compile record; `pending`.
3. Exercise the dev async pipeline (`T.mxc_arrive_gvmcnt`,
   `T.mxc_barrier_inst`) and confirm overlap with a trace; `pending`.
4. Test FP16 and INT8 `T.gemm`; test FP8 only if the SDK documents the
   instruction; `pending`.
5. Re-test multi-barrier allocation; it crashed the compiler on 0.1.9+maca;
   `pending`.

## Related

`lang-tilelang-maca`, `lang-mctlass`, `technique-async-copy-maca`,
`kernel-flash-attention`, `hw-c500`, `migration-cuda-to-maca`,
`migration-cutlass-to-mctlass`.
