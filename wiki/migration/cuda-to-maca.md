---
id: migration-cuda-to-maca
title: "Migrating CUDA C++ kernels to MACA"
type: migration
from: "CUDA C++ (nvcc, sm_80)"
to: "MACA C++ (mxcc, xcore1000)"
chips: [c500, c550]
tags: [maca, metax, cuda-cpp, mxcc, porting, migration, wave64, shared-memory, builtin, async-copy, mma, limitations, compiler]
related: [lang-cuda-cpp-maca, lang-mxcc, lang-mctlass, hw-c500, hw-maca-execution-model, technique-async-copy-maca, technique-wave-reduction, migration-cutlass-to-mctlass, migration-tilelang-cuda-to-maca]
sources: [exp-c500-device-query, sdk-maca-3-8-2-6, doc-metax-mxmaca-language-compiler, doc-metax-c500-architecture, doc-metax-c500-hw-limitations, repo-maca-samples-readme, repo-flashmla-kernel-traits, repo-flashattn-kernel-traits]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Target C500 host with MACA 3.8.2.6 and mxcc 1.0.0, or a newer SDK recorded with its own evidence"
  - "The CUDA source is available, not only a compiled cubin"
  - "A correctness reference and a benchmark shape are fixed before porting"
---

# Migrating CUDA C++ kernels to MACA

CUDA-compatible C++ compiles on MACA, but a successful `mxcc` compile is not a
port. The C500 execution model (64-lane wave), the builtin instruction set, the
64 KiB shared budget and the disabled NVIDIA PTX paths change both correctness
and performance. This page records what changes, what is already verified on
C500, and what remains `pending`.

Status vocabulary used below: `verified` means compiled or run with recorded
commands; `source-reported` means header/vendor evidence without a local run;
`pending` means no compile or run evidence in this wiki.

## Original implementation (CUDA)

A typical CUDA reduction and async-copy kernel assumes 32-lane warps, NVIDIA
`cp.async`, and `-arch=sm_80`:

```cpp
// CUDA, nvcc -arch=sm_80
__global__ void reduce32(const float* __restrict__ x, float* out) {
  float v = x[blockIdx.x * blockDim.x + threadIdx.x];
  for (int off = 16; off > 0; off >>= 1)                 // 32-lane warp
    v += __shfl_down_sync(0xffffffffu, v, off);
  if ((threadIdx.x & 31) == 0) out[blockIdx.x] = v;
}

__device__ void stage(float* smem, const float* gmem) {
  __pipeline_memcpy_async(smem, gmem, 16);               // cp.async 16 B
  __pipeline_commit();
  __pipeline_wait_prior(0);                              // commit/wait group
}
```

The same source may contain `ldmatrix`, `mma.sync`, `mbarrier` and inline PTX.
Those are NVIDIA-ISA contracts, not portable language features.

## Target implementation (MACA)

The target is CUDA-compatible C++ compiled by `mxcc` (or the `cucc` bridge) for
the `xcore1000` device image on C500. A correct first port changes the wave
width, guards the device path with `__MACA_ARCH__`, and replaces or verifies
every PTX path:

```cpp
// MACA, mxcc -x maca --offload-arch=xcore1000
__global__ void reduce64(const float* __restrict__ x, float* out) {
  float v = x[blockIdx.x * blockDim.x + threadIdx.x];
  for (int off = 32; off > 0; off >>= 1)                 // 64-lane wave
    v += __shfl_down_sync(0xffffffffffffffffULL, v, off);
  if ((threadIdx.x & 63) == 0) out[blockIdx.x] = v;
}
```

The 64-lane mask form is the intended port. Whether the SDK's `__shfl_*_sync`
accepts a 64-bit mask with this codegen is `pending`; verify it with a
wave-reduction unit test before trusting block reductions.

## Actual code differences

| Area | CUDA original | MACA target | Status |
|---|---|---|---|
| Warp/wave | 32 lanes; masks `0xffffffff`; offsets 16..1 | 64 lanes; full-wave mask; offsets 32..1; `threadIdx.x % 64` | `verified` wave size, port `pending` |
| Device guard | `#if defined(__CUDACC__)` | `#if defined(__MACA_ARCH__)`; values 1000/1008 (C500 family), 1500 (C600/xcore1500), 1600 (C600-U in mcoplib) | `source-reported` |
| Build flag | `-arch=sm_80`, `-gencode ...` | `--offload-arch=xcore1000` (or `xcore1500`); `-x maca` | `verified` flags; per-kernel build `pending` |
| Shared memory | architecture-dependent on NVIDIA | 65536 B per AP and per block on C500 | `verified` |
| Async copy | `cp.async` + commit/wait groups | NVIDIA path disabled in mcTlass; use `__builtin_mxc_ldg_b*_bsm` / `_vmov_cp_async` + arrive/barrier | `source-reported`, live path `pending` |
| Matrix load | `ldmatrix` / `ldmatrix.trans` | `MCTLASS_LDMATRIX_ACTIVATED 0`; shared loads through layout maps | `source-reported` |
| MMA | 32-lane `mma.sync.m16n8k16`, `wgmma`, TMA | 64-thread wave per 16x16 tile; `__builtin_mxc_mma_16x16x16bf16`, `...f16`, `...tf32`, `...i8`, `...f64` | `source-reported` |
| Barrier | `__syncthreads`, `mbarrier` | `__syncthreads`; MACA `__builtin_mxc_arrive` + `__builtin_mxc_barrier` in mcTlass mainloops | `source-reported` |

Minimal async-copy replacement, showing why a mechanical rename fails:

```cpp
// CUDA: asynchronous, hardware-managed commit/wait
__pipeline_memcpy_async(&smem[i], &gmem[i], 16);
__pipeline_commit();
__pipeline_wait_prior(0);

// Installed SDK 3.8.2.6, generic CacheOperation::Always path:
// MACA_CP_ASYNC_ACTIVATED == 0, so the cp.async asm is compiled out and the
// fallback is a synchronous element copy.
smem[i] = gmem[i];
// __syncthreads() before the first read

// Installed SDK 3.8.2.6, CacheOperation::Global/Builtin path: explicit builtin
// __builtin_mxc_ldg_b{32,64,128}_bsm[_predicator](dst_smem, src_gmem, ...);
// __builtin_mxc_arrive_gvmcnt(0);
// __builtin_mxc_barrier();

// Public MetaX-MACA/mcTlass 2.20.2 (background snapshot, NOT the installed SDK):
// cp_async<..., Builtin> calls the _vmov_cp_async builtin, not a synchronous copy.
// _vmov_cp_async(smem, gmem, 0, SizeInBytes);
```

The synchronous fallback is specific to the installed SDK's generic
`CacheOperation::Always` specialization; do not label all public mcTlass copies
as synchronous.

The builtin signature and arrival count are ABI details, not language
documentation. Audit the installed SDK header and record the exact call; do not
copy a count from another kernel. See `technique-async-copy-maca` for the full
wait/barrier chain.

## Compile differences

- **Driver.** Replace `nvcc` with `mxcc`; the observed environment is
  `mxcc version 1.0.0 (890c70f3aa)`, LLVM 19.1.3, MACA 3.8.2.6. The `cucc`
  bridge accepts CUDA-shaped sources, but the tool names `cucc`, `mxcc` and
  `mxgpu_llvm` are not interchangeable; record which one compiled the binary.
- **Target flags.** `-arch=sm_80` is an NVIDIA flag and must not be reused.
  Use `--offload-arch=xcore1000` for C500. C500 reports compute capability 8.0
  through torch, but that is a MACA compatibility number, not NVIDIA SM 8.0
  feature parity.
- **Device macro.** `__MACA_ARCH__` is the device-code switch. `USE_MACA` is a
  build-system flag. `__MACA__` is tested by some mcTlass host/device macro
  plumbing (`defined(__MACA__) && defined(__clang__)`), but it is **not** a
  blanket backend marker and is not used by mcoplib or the attention kernels;
  do not guard device code with it.
- **PTX and NVRTC.** PTX/NVRTC support is limited. An inline-PTX block that
  compiles through the CUDA bridge is not proof of native MACA support. The
  mcoplib tree retains `cp.async`, `mbarrier` and `mma.sync` PTX in some
  upstream-derived files; treat those as a separate compilation path.
- **No fast syntax gate.** The recorded `mxcc` 1.0.0 environment does not offer
  `-fsyntax-only`/`-dM`; a real compile is required. A successful device
  compile is still not a correctness result.
- **Artifacts.** Save `mxcc --version`, target, include paths and full command
  with any performance number. The SDK header manifest is the compile-time
  truth for mcTlass; the public repository is not.

## Runtime limits (C500)

| Limit | Value | Evidence |
|---|---|---|
| APs per GPU | 104 | `verified`, device query |
| Wave size | 64 threads | `verified`, device query |
| Threads per AP / block | 2048 / 1024 | `verified`, device query |
| Shared memory | 65536 B per AP and per block | `verified`, device query |
| Registers | 131072 x 32-bit per AP | `verified`, device query |
| L2 | 8 MiB | `verified`, device query |
| HBM bandwidth | 1843.2 GB/s arithmetic from clock/bus | `inferred`; gpuBenchmark reached 1558 GB/s read-only |
| Per-wave register caps | 256 MTREG, 104 STREG | `source-reported` |
| 4 PEU/AP, 8 resident waves/PEU, 32 banks x 4 B | microarchitecture detail | `source-reported` |

Two source conflicts matter for sizing:

- A secondary optimization guide says "max 16 KB shared per block"; the runtime
  query says 65536 B per block. Use the runtime value for C500 and do not
  propagate the 16 KiB claim.
- HBM is quoted as 1.2, 1.55 and ~1.8 TB/s in different workbench files. The
  verified clock/bus arithmetic gives 1843.2 GB/s, but that is not a measured
  ceiling. Use measured throughput for a roofline.

Private memory is off-chip despite the name: spills are expensive, and the
per-wave MTREG cap is a hard constraint. C500's occupancy formula
`min(floor(2048/mtreg), floor(800/streg))` is a family-inherited starting
heuristic for C550; re-measure the register/shared limits on a C550 host.

## Correctness status

| Item | Status | Basis |
|---|---|---|
| Vector add, shared-memory, stream, async-memcpy samples | `verified` on C500 | maca-samples compiled with `-x maca --maca-path=/opt/maca`; several ran |
| 64-lane reduction / shuffle mask | `pending` | No local compile/run in this wiki; mask variant must be tested |
| `cp.async` -> builtin replacement | `pending` | Builtin path is header/source evidence only; arrival counts are ABI-sensitive |
| `ldmatrix` replacement | `pending` | Public mcTlass disables it; fallback shared-load correctness not tested here |
| MMA builtin port (`16x16x16bf16`) | `source-reported` | Emitted by TileLang; mcTlass maps it; per-kernel result not re-run |
| Attention kernels with MACA atoms | `source-reported` | FlashMLA/flashattn traits compile in their vendor environments, not re-run here |

Every ported kernel must pass all-zero, mixed-sign, extreme-value, NaN/Inf,
unaligned/tail and strange-stride cases. A cosine-similarity check is not
sufficient; compare an error distribution.

## Performance status

There is **no measured CUDA-to-MACA migration speedup** in this corpus. Do not
claim one. The available C500 reference measurements are baselines, not port
results:

| Measurement | C500 value | Locator | Caveat |
|---|---|---|---|
| FP32 matmul (gpuBenchmark `matrixMulti-f32`) | 0.291439 ms, 7.37 TFLOPS | `sources/experiments/exp-c500-gpubenchmark-matmul.md` | library/implementation number, not peak |
| d2d memcpy | 679 GB/s one-way; 1358 GB/s read+write | `sources/repos/gpuBenchmark/readme.md` | 74% of the inferred 1843 GB/s |
| Read-only global load | 1558 GB/s | `sources/repos/gpuBenchmark/readme.md` | 84% of inferred peak |
| `thrust_reduce` i32 | 1464 GB/s | `sources/repos/gpuBenchmark/readme.md` | single-run methodology |

The gpuBenchmark runner does 10 warmups and event-mean timing, advises clock
locking but does not implement it, and does not pin a device. Treat single-run
numbers as medium confidence. After a port, benchmark the same shapes on the
same host with warmup, repetitions and the full compile record.

## Applicability

| Kernel class | Recommendation |
|---|---|
| Elementwise, reduction, transpose, normalization | Port the wave width and masks, then verify; good candidate, `pending` until tested |
| GEMM/attention using MMA | Rebuild through mcTlass/TileLang/mcTriton; do not hand-port `mma.sync`; `pending` |
| Pipe using `cp.async` | Replace with a MACA builtin path and explicit wait; `pending` until tested |
| Kernel relying on TMA, `wgmma`, `ldmatrix`, `mbarrier` | Not a source-compatible port; redesign the data movement |
| Kernel relying on inline PTX | Recompile and verify each block, or rewrite with builtins; `pending` |

## Pending checks before production

1. Compile and run the 64-lane reduction with the installed SDK; record the
   shuffle mask variant that works.
2. Compile one `cp.async`-style stage against `__builtin_mxc_ldg_b128_bsm` and
   witness copy/compute overlap with a cycle trace; `pending`.
3. Confirm the `ldmatrix` replacement produces the same fragments as the CUDA
   path for one tile; `pending`.
4. Re-run the gpuBenchmark memory and FP32 matmul cases on the same host used
   for the port; record medians, not single runs; `pending`.

## Related

`lang-cuda-cpp-maca`, `lang-mxcc`, `lang-mctlass`, `hw-c500`,
`hw-maca-execution-model`, `technique-async-copy-maca`,
`technique-wave-reduction`, `migration-cutlass-to-mctlass`,
`migration-tilelang-cuda-to-maca`.

## Standalone mcoplib extension notes

The round-9 fenced build pinned mcoplib
`39511c53f37e309128284b5fd0097cbe3ee721de`. Include its
`fused_mla_impl.cuh` once per translation unit. The dependent
`rms_norm.cuh`, `rotary_emb.cuh`, `bmm.cuh` and `mma_common.cuh` at that
revision lack include guards. In `torch.utils.cpp_extension.load` default
module mode, provide the `PYBIND11_MODULE` entry point even when dispatch uses
`TORCH_LIBRARY`. If the KDA build log directory also contains the runner and
hashes, preserve those files across the following validation and benchmark
stages. The round-9 build record is external to this wiki; the MLA overflow
experiment is a separate result.
