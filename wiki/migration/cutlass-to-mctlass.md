---
id: migration-cutlass-to-mctlass
title: "Migrating CUTLASS 2.x kernels to mcTlass"
type: migration
from: "NVIDIA CUTLASS 2.10.0 (cutlass::, Sm80)"
to: "MetaX mcTlass 2.10.0 (mctlass::, Sm80 tag, xcore1000)"
chips: [c500, c550]
tags: [mctlass, mctlass-base, template-programming, arch-tag, tensorop-layout, threadblock-mma, warp-mma, async-copy, mma, builtin, porting, migration, limitations, version, sdk-header, compile-artifact]
related: [lang-mctlass, api-mctlass-device-gemm, api-mctlass-arch-mma, api-mctlass-threadblock-mma, technique-async-copy-maca, hw-c500, migration-cuda-to-maca, migration-tilelang-cuda-to-maca]
sources: [repo-mctlass-readme-mx, sdk-maca-3-8-2-6, repo-flashmla-kernel-traits, repo-flashattn-kernel-traits, exp-c500-device-query, doc-metax-mxmaca-language-compiler]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "CUTLASS 2.x kernel source or a concrete GEMM configuration (dtypes, layouts, tile shapes)"
  - "MACA SDK headers at $MACA_PATH/include and a working mxcc"
  - "A correctness reference for the same GEMM shape"
---

# Migrating CUTLASS 2.x kernels to mcTlass

mcTlass is a CUTLASS 2.x derivative, not a new template design. The mechanical
part of a port (include path, namespace, runtime types) is small. The dangerous
part is architectural: `Sm80` is a template tag rather than a chip, the library
mixes 32-lane and 64-lane thread models, and both `ldmatrix` and `cp.async` are
compiled out on MACA. This page separates those layers.

Status vocabulary: `verified` = compiled/run with recorded commands;
`source-reported` = header or vendor evidence without a local run; `pending` =
no compile or run evidence in this wiki.

## Original implementation (CUTLASS 2.10.0)

A CUTLASS 2.x dense GEMM names the NVIDIA header tree, the `cutlass` namespace,
and an `Sm80` architecture tag:

```cpp
#include <cutlass/gemm/device/gemm.h>

using Gemm = cutlass::gemm::device::Gemm<
  cutlass::half_t, cutlass::layout::RowMajor,
  cutlass::half_t, cutlass::layout::ColumnMajor,
  cutlass::half_t, cutlass::layout::RowMajor,
  float,
  cutlass::arch::OpClassTensorOp,
  cutlass::arch::Sm80,
  cutlass::gemm::GemmShape<128, 256, 64>,   // CTA
  cutlass::gemm::GemmShape<64, 64, 64>,     // warp
  cutlass::gemm::GemmShape<16, 8, 16>,      // instruction
  cutlass::epilogue::thread::LinearCombination<
      cutlass::half_t, 8, float, float>>;
```

On NVIDIA, `Sm80` selects Ampere tensor-core paths, 32-lane `mma.sync`
instructions, `ldmatrix`, and optionally `cp.async` staging.

## Target implementation (mcTlass)

The same configuration is expressed with `<mctlass/...>` and `mctlass::`:

```cpp
#include <mctlass/gemm/device/gemm.h>

using Gemm = mctlass::gemm::device::Gemm<
  mctlass::half_t, mctlass::layout::RowMajor,
  mctlass::half_t, mctlass::layout::ColumnMajor,
  mctlass::half_t, mctlass::layout::RowMajor,
  float,
  mctlass::arch::OpClassTensorOp,
  mctlass::arch::Sm80,
  mctlass::gemm::GemmShape<128, 256, 64>,
  mctlass::gemm::GemmShape<64, 64, 64>,
  mctlass::gemm::GemmShape<16, 8, 16>,
  mctlass::epilogue::thread::LinearCombination<
      mctlass::half_t, 8, float, float>>;
```

This compiles only if the include path points at the installed SDK (or a
bundled consumer copy), and it does not yet prove the selected kernel is
correct on C500. The public repo has no build system, examples or tests, so the
compile configuration must be supplied by the caller.

## Actual code differences

### Mechanical rename surface

| CUTLASS original | mcTlass target | Notes |
|---|---|---|
| `#include <cutlass/...>` | `#include <mctlass/...>` | All 396 public headers live under `include/mctlass/` |
| `namespace cutlass` | `namespace mctlass` | Header analysis found 0 remaining `cutlass`/`CUTLASS` tokens |
| `CUTLASS_*` macros | `MCTLASS_*` macros | e.g. `MCTLASS_HOST_DEVICE`, `MCTLASS_DEVICE` |
| `cudaStream_t`, `cudaError_t`, `cudaFuncSetAttribute` | `mcStream_t`, `mcError_t`, `mcFuncSetAttribute` | MACA runtime replacements |
| `<cutlass/cutlass.h>` umbrella | `<mctlass/mctlass.h>` | `mctlass_ex.h` requires C++17 |
| `cutlass::arch::Sm80` | `mctlass::arch::Sm80` | The tag still means "MACA tensor-op path", not Ampere |

Some consumers hide the rename with a symlink: McFlashInfer maps
`3rdparty/mcTlass` to a package directory named `cutlass` and adds
`data/cutlass/include` to the include path, then aliases dtypes through
`cutlass_dtype<T>`. That is a build convenience, not evidence of NVIDIA
CUTLASS.

### Lineage and the two artifacts

| Artifact | Content | What it is good for |
|---|---|---|
| Public `MetaX-MACA/mcTlass` branch `2.20.2`, commit `3d125cdd` | 396 headers, 227,859 LOC; no CMake/examples/tests; README says "MCTLASS 2.10 - August 2022" | Template structure and history |
| Installed SDK 3.8.2.6 `include/mctlass` | 652 mctlass files (650 `.h` + 2 `.hpp`) plus 1 `mctlassEx` header; many MACA-specific files | Compile-time truth |

The public tree is a CUTLASS **2.10.0 lineage** snapshot (file set at the
CUTLASS 2.10/2.11 boundary); the SDK `version.h` reports 2.10.0. Branch
`2.20.2` is a packaging branch label, not a newer library generation.
393 of 396 public headers retain the NVIDIA BSD-3-Clause copyright.

The three attention consumers bundle a **newer fork**: 546 include files
(475 `mctlass/` + 71 `cute/`), with 315/307/307 of the 395 common `mctlass/`
headers differing from the public tree (FlashMLA/flashattn/McFlashInfer).
FlashMLA's and flashattn's copies add
`MACA_16x16x32_*` and `MACA_16x64x16_*` atoms that McFlashInfer's copy does
not have. The copies are not interchangeable; name the copy when documenting
behavior.

### ArchTag is not a chip

There are no `xcore` tags in the public tree. `Sm80` is forced on for MACA:

```cpp
#if defined(__MACA_ARCH__)
#define MCTLASS_ARCH_MMA_SM80_ENABLED
#include "__clang_maca_mma_functions.h"
#endif
```

Chip selection is external: `--offload-arch=xcore1000` or `xcore1500` from the
build. `mctlass::arch::Sm80` selects the MACA tensor-op template family and
does not tell you whether the chip is C500, C550 or C600. A `Sm80` header or
kernel name is not chip evidence.

### Mixed 32/64-lane model

The port changed the hardware wave to 64 threads but did not convert every
CUTLASS primitive:

```cpp
// 64-lane side
// warp::WarpSize<OpClassTensorOp>::value = 64
// kThreadCount = 64 * WarpCount
lane_idx = threadIdx.x % 64;

// 32-lane remnants
// NUM_THREADS_PER_WARP = 32  (mctlass.h)
// MmaTensorOp::kThreadCount = 32
```

Shared-memory thread maps often model one 64-thread wave as two 32-lane
halves, and 10 kernel classes still launch `32 * WarpCount` threads (including
`gemm_batched`, `gemm_splitk_parallel`, `sparse_gemm` and two conv kernels).
Any port that carries `% 32`, `0xffffffff` masks or 32-element shuffles into
warp-level code can silently compute half a wave or the wrong fragment.

### Disabled `ldmatrix` and `cp.async`

Both NVIDIA primitives are explicitly off:

```cpp
// include/mctlass/arch/memory_sm75.h:84-89
#define MCTLASS_LDMATRIX_ACTIVATED 0
#define MCTLASS_LDMATRIX_SUPPORTED 0

// include/mctlass/arch/memory_sm80.h:44-46
#if defined(__MACA_ARCH__) //mctlass not support cp_async now
  #define MACA_CP_ASYNC_ACTIVATED 0
#endif
```

Consequences:

- `arch::ldsm<>` falls back to a print plus `MCTLASS_NOT_IMPLEMENTED()`; a
  kernel reaching it does not load a matrix fragment.
- `arch::cp_async<Size, ...>` falls back to `*dst = *src` or zero fill;
  `cp_async_fence()` and `cp_async_wait<N>()` are empty. A pipeline built on
  them is synchronous even if the source still looks asynchronous.
- `MmaMultistage` replaces the cp.async pipeline with
  `__builtin_mxc_arrive` / `__builtin_mxc_barrier` and hard-coded arrival
  counts, plus `__builtin_mxc_load_global_async128` register staging in some
  paths.

### Vendored-tree traps (FlashMLA b246af1, flashattn 8f279843)

Both attention vendors bundle their own `csrc/mctlass`; it is not SDK 3.8.2.6
and not public 2.20.2. The locators below are **vendor-tree lines**
(source-read; no port was compiled or run for this page).

- `MCTLASS_NOT_IMPLEMENTED()` on MACA is **printf plus
  `asm(";maca not implemented;\n")`**, not the `assert(0)` of the SDK
  (`mctlass.h:80-92`). Every "not implemented" fallback therefore prints and
  continues if MXCC accepts that asm as a statement; whether it does is an open
  compile question. Do not describe these paths as asserts in a vendor build.
- `arch/memory_sm80.h:44-46` forces `CUDA_CP_ASYNC_ACTIVATED 0` under
  `__MACA_ARCH__`; `cp_async`/`cp_async_zfill` degrade to synchronous copies,
  `cp_async_fence`/`cp_async_wait` are empty (`:429-452`), and
  `cp_async_nan<16,...>` calls `MCTLASS_NOT_IMPLEMENTED` (`:216-219`,
  `:418-421`).
- `arch/memory.h` `shared_load<2/4/8/16>` (`:549-602`) and
  `shared_store<2/4/8/16>` (`:612-672`) are printf-only stubs: the asm is
  `#if 0` and neither function reads or writes the destination. A caller gets
  stale shared data, not an error.
- `mctlass::Barrier` is non-functional on MACA: `ld_acquire` returns 0 and
  `red_release` is empty (`barrier.h:62-96`), so `wait_lt`/`wait_eq` can spin
  forever and `arrive_inc` never increments.
- flashattn's copy is content-equivalent for the root/arch slice except
  comment-only diffs; the one behavioral delta is `numeric_conversion.h:471`,
  which adds `__MACA_ARCH__ == 1600` to the fast bf16 conversion. 61/69 files
  in that slice are byte-identical between the two vendors.

Practical rule: replace `cp_async`/`ldsm` with a live MACA primitive and do not
rely on `Barrier`/`Semaphore` for ordering in either vendor tree.

### `_vmov_cp_async` vs `__builtin_mxc_ldg_b*_bsm`

These are two generations of the same idea and must not be mixed:

| Path | Where it lives | Form | Activation |
|---|---|---|---|
| `_vmov_cp_async` | Public mcTlass 2.10 `arch/memory_sm80.h:51-53` | Extern device function with asm label `llvm.mxc.cp.async.global.to.shared`; args `(shared dst, global src, 0, bytes)` | Only through `CacheOperation::Builtin`; absent from the installed SDK |
| `__builtin_mxc_ldg_b32/b64/b128_bsm[_predicator]` | Installed SDK headers and newer consumer/CuTe fork | Compiler builtin; global-to-shared copy, optional predicate | What TileLang's `memcpy_async` lowers to; the live path in current consumers |

The public declaration is:

```cpp
extern __device__ void
_vmov_cp_async(__attribute__((address_space (3)))int8_t *,
               __attribute__((address_space (1)))int8_t *,
               int32_t, int32_t)
 __asm("llvm.mxc.cp.async.global.to.shared");
```

A port written against `_vmov_cp_async` is tied to the public 2.10 header; the
declaration is absent from the installed SDK, so a port targeting the SDK must
switch to the `__builtin_mxc_ldg_b*_bsm` family (compile check `pending`). Use
that builtin family (or a CuTe MACA copy atom) together with
`__builtin_mxc_arrive_gvmcnt`/barrier; neither form supplies an automatic wait.
Confirm the exact builtin signature and arrival count on the target SDK; that
part is `pending`.

## Compile differences

- **Header root.** `$MACA_PATH/include` provides `<mctlass/...>` and the CuTe
  path used by `src/tl_templates/maca/gemm.h`. The public clone provides only
  `include/mctlass/`.
- **Compiler.** `mxcc -x maca -std=c++17`; `mctlass_ex.h` fails without C++17.
  `mxcc` 1.0.0 (LLVM 19.1.3) is the recorded local compiler.
- **Target.** `--offload-arch=xcore1000` for C500, `xcore1500` for the
  xcore-1.5 target; no `-arch=sm_80`.
- **Consumer flags are not portable.** FlashMLA/flashattn add a long list of
  `-mllvm -metaxgpu-*` flags (`-metaxgpu-mmasched=true`,
  `-metaxgpu-disable-bsm-offset=0`, `-metaxgpu-prefer-scsel=true`, ...).
  Copying them without the matching SDK/compiler version is `pending`.
- **No build surface.** Public mcTlass has no CMake, Makefile, examples or
  tests. Consumer CMake/setup.py is the only build evidence, and it belongs to
  the consumer, not the library.
- **No fast syntax gate.** `mxcc` 1.0.0 has no `-fsyntax-only`/`-dM`; use a
  real compile and record it.

## Runtime limits

| Limit | Value | Scope |
|---|---|---|
| Wave size | 64 threads | C500 runtime-verified |
| Shared memory | 64 KiB per AP/block | C500 runtime-verified |
| Dynamic smem cap used by FlashMLA | 64 KiB on xcore1000, 128 KiB on xcore1500 | source-reported consumer policy |
| APs | 104 | C500 runtime-verified |
| Threads per block | 1024 | C500 runtime-verified |
| MMA geometry | one 64-thread wave per 16x16 tile | source-reported |

Stage count is a real constraint, not a free tuning knob. McFlashInfer's
grouped GEMM chooses 4 stages when shared memory per SM is at least 147968 B,
otherwise 2. On a 64 KiB part, multi-stage f16 tiles at the CUTLASS default
`128x256x64` do not fit without shrinking the CTA shape. Recompute the stage
budget from `GemmShape` and the C500 65536 B limit before copying a CUTLASS
configuration.

## Correctness status

| Item | Status | Evidence |
|---|---|---|
| Public-tree compile and GEMM run | `pending` | No compile attempted in the research snapshot; no build files exist |
| SDK `device::Gemm` compile | `pending` | SDK headers exist; this page records no end-to-end run |
| FlashMLA/flashattn attention kernels | `source-reported` | Vendor build flags and traits in-tree; not re-run here |
| f16 `GemmShape<16,8,16>` | `source-reported` risk | Calls the 16x16x16 builtin and copies only `results[0..3]` |
| Sparse MMA | unavailable | Entire `arch/mma_sparse_sm80.h` body is `#if 0` |
| int1/binary MMA | unavailable | Disabled in `arch/mma_sm75.h` |
| 26 int8/int4/binary `Mma` bodies | unavailable | `#if 0` in `arch/mma_sm80.h` |
| Sm70 MMA | NVIDIA PTX | Still emits `mma.sync.m8n8k4.*`; assert/printf fallback |

The half-MMA scheduling methods (`frontHalfMma`, `laterHalfMma`, and four more)
exist because the hardware MMA is 16x16 while CUTLASS shapes are often
16x8. This is coherent enough to compile native shapes, but it is the highest-
risk area for silent wrong results. Treat lane-mask, `% 32` and shuffle changes
as correctness changes, not style.

## Performance status

There is **no measured mcTlass `device::Gemm` benchmark** in this corpus. Do
not claim a speedup from the port. Two measured numbers are sometimes confused
with mcTlass performance:

- TileLang 0.1.9+maca BF16 512x512x512: 0.0387 ms = 6.944 TFLOPS versus
  `torch.matmul` 0.0223 ms = 12.053 TFLOPS on C500. That path emits
  `__builtin_mxc_mma_16x16x16bf16` and does not call mcTlass `gemm_ss`; it is a
  TileLang measurement, not an mcTlass GEMM measurement.
- gpuBenchmark FP32 matmul: 0.291439 ms = 7.37 TFLOPS (C500 run recorded in
  `sources/experiments/exp-c500-gpubenchmark-matmul.md`). Different dtype,
  library and shape; not comparable.

After a port, benchmark the exact configuration (dtype, layouts, M/N/K, tile,
stages, epilogue) with warmup and repetitions, and record `mxcc`, SDK, driver
and the selected kernel instantiation.

## Applicability

| Case | Recommendation |
|---|---|
| Dense f16/bf16 GEMM, explicit `GemmShape<16,16,16>`, tile fits 64 KiB | Best-supported path; compile/run `pending` |
| Dense GEMM with CUTLASS default `16x8x16` | Intended to compile via half-MMA bridging; high correctness risk; `pending` |
| INT8 GEMM | Inspect the `#if 0` set and the SDK's i8 specializations; several shapes are unavailable; `pending` |
| Sparse / int1 / binary GEMM | Not supported |
| Conv / reduction / transform modules | Present but largely unmodified NVIDIA code; per-module validation `pending` |
| xcore1500-specific feature (LDS transpose) | Only in the newer bundled CuTe fork; not in public 2.10 |

## Pending checks before production

1. Compile one `device::Gemm` instantiation against SDK 3.8.2.6
   (`-std=c++17 --offload-arch=xcore1000`) and run against a CPU/torch
   reference; `pending`.
2. Verify the f16 `16x8x16` path's truncated-result behavior with a nontrivial
   K loop; `pending`.
3. Replace any `cp_async`/`ldsm` call in the port and confirm the wait chain;
   `pending`.
4. Confirm which `MmaMultistage` specialization the configuration selects and
   that it is implemented for the target dtype; several shapes are stubs or
   disabled; `pending`.
5. Benchmark with a recorded shape and stage count; no performance claim until
   then; `pending`.

## Related

`lang-mctlass`, `api-mctlass-device-gemm`, `api-mctlass-arch-mma`,
`api-mctlass-threadblock-mma`, `technique-async-copy-maca`, `hw-c500`,
`migration-cuda-to-maca`, `migration-tilelang-cuda-to-maca`.
