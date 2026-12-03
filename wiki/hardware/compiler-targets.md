---
id: hw-compiler-targets
title: "MACA compiler targets: mxcc, __MACA_ARCH__ and xcore device images"
type: hardware
chips: [c500, c550, c600u]
tags: [maca, metax, xcore, xcore-1000, xcore-1500, hardware, build, codegen, version, sdk-header, limitations]
confidence: source-reported
related: [hw-c500, hw-c550, hw-maca-execution-model, hw-memory-hierarchy, hw-matrix-compute]
sources: [exp-c500-device-query, sdk-maca-3-8-2-6, doc-metax-mxmaca-language-compiler, doc-mcoplib-build-summary, doc-mcoplib-c500-optimization-guide, doc-metax-public-release-notes, repo-mctlass-readme-mx, repo-flashmla-kernel-traits, repo-flashattn-kernel-traits, repo-flashmla-readme, doc-metax-c550-profile, doc-mcoplib-operator-manual, doc-mcoplib-c600-optimization-guide, doc-metax-gemm-optimization]
version_sensitive: vs-mxcc-1.0.0-target
aliases: [mxcc target, xcore1000, xcore1500, MACA_ARCH, compute capability 8.0, MACA device image]
evidence_basis: >-
  The local SDK, mxcc and torch versions are runtime-verified on C500. The mapping from
  product to xcore device image and __MACA_ARCH__ value is source-reported from
  consumer build files and code comments; no vendor product-to-target table exists in
  the collected material. xcore1500 = C600 is source-reported, and C600-U is conflicted
  between xcore1500 and xcore1600/__MACA_ARCH__ 1600. C500/C550 use xcore1000;
  there is no separate C550 target.
---

# MACA compiler targets: mxcc, __MACA_ARCH__ and xcore device images

## Overview

"Which chip am I compiling for?" has four separate answers in MACA:

| Axis | Example | What it controls |
|---|---|---|
| SDK / compiler release | MACA 3.8.2.6, mxcc 1.0.0 (890c70f3aa) | available language features and builtins |
| Offload device image | `--offload-arch=xcore1000` | which device code image is emitted |
| Preprocessor architecture | `__MACA_ARCH__ == 1000` | which `#if` branch is compiled |
| Runtime device properties | 104 AP, wave 64, compute capability 8.0 | dispatch and occupancy at run time |

These axes are related but not interchangeable. In particular, compute capability
`8.0` is a MACA compatibility number, not the `xcore1000` target and not NVIDIA SM 8.0.

## Hardware Model

### Product-to-target mapping

No vendor table maps product names to `--offload-arch` strings. The table below is
reconstructed from consumer build files and code comments; every row is
source-reported unless marked otherwise.

| Product | `--offload-arch` | `__MACA_ARCH__` | Evidence | Status |
|---|---|---|---|---|
| C500 | `xcore1000` | 1000 | FlashMLA `enum Arch { xcore1000 = 1000, xcore1500 = 1500 }`; mcoplib comments call 1000/1008 the C500 device branch; build files compile xcore1000 kernels for C500 projects | source-reported, strongly corroborated |
| C500 alternate image | `xcore1008` | 1008 | mcoplib `op/chunk_gated_delta_rule_fwd_h_native.cu:44-50` and `op/mhc_pre_big_fuse_kernel.cuh:345-348` say xcore1000/xcore1008 are both C500 | source-reported |
| C600 | `xcore1500` | 1500 | mcoplib CV CMake maps `BUILD_MACA_PLATFORM=C600` to `--offload-arch=xcore1500`; FlashMLA/flashattn compile xcore1500 kernels and their READMEs claim C500/C600 | source-reported; no C600 runtime on this host |
| C600-U | `xcore1500` (registry) or `xcore1600` (mcoplib build) | 1600 per mcoplib comment | `data/chip-capabilities.yaml` says xcore1500 for c600u; `mcoplib/op/scale_dynamic_quant.cu:67-79` says "arch 1600 = C600-U"; mcoplib CMake emits xcore1600 | **conflict**, unresolved |
| C550 | `xcore1000` (family-inherited) | 1000 (xcore1000) | C500/C550 both use xcore1000; no separate C550 offload-arch target appears in FlashMLA, flashattn, mcTlass or mcoplib build files. flashattn's `tuning_table_mxc550.cpp`/`Platform.MXC550` is a C550-named codegen artifact; it does not establish an offload target. | family-inherited; tuning table source-reported |
| `xcore1089`, `xcore1501` | none | none | Appear only in stale README/CLAUDE text; no CMake or setup target uses them | refuted as build targets |

### `__MACA_ARCH__` values seen in code

| Value | Meaning | Evidence | Status |
|---|---|---|---|
| 1000 | C500 / xcore1000 | FlashMLA `Arch` enum; mcoplib xcore1000 branch; consumer `#if __MACA_ARCH__ == 1000` | source-reported |
| 1008 | C500 alternate device image | mcoplib comment "Both xcore1000 and xcore1008 belong to the C500 device branch" | source-reported |
| 1500 | xcore1500 / C600 | FlashMLA/flashattn `#if __MACA_ARCH__ == 1500`; mcoplib CV CMake C600 -> xcore1500 | source-reported |
| 1600 | C600-U per mcoplib comment | `mcoplib/op/scale_dynamic_quant.cu:67-79`; `doc-mcoplib-c600-optimization-guide` L1019 | source-reported, conflicts with C600U -> xcore1500 |
| 800 | not a device image | Would be `major*100+minor` for a torch compute-capability 8.0 reading | do not use as a target |

### Compute capability is not SM 8.0

The runtime device query reports compute capability `8.0` for C500
(`exp-c500-device-query`). The MCTlass public headers still define NVIDIA-derived
`Sm50`..`Sm86` tags with `kMinComputeCapability` values
(`mcTlass/include/mctlass/arch/arch.h:67-90`), and `Sm80` means 80 in that table.
These are **template policy tags**, not MACA chip IDs.

FlashMLA does not dispatch on `Sm80`. It reads MACA device properties and computes
`arch = major * 100 + minor` (`FlashMLA/csrc/flash_api/flash_api.cpp:115,292,368`) before
`ARCH_SWITCH` selects `Arch::xcore1000` (1000) or `Arch::xcore1500` (1500). The code
therefore expects the MACA property call to yield 1000/1500, while torch reports the
CUDA-compatibility number 8.0. The two APIs expose different version axes; do not
feed torch's `major/minor` into a MACA arch switch. The exact population of
`mcGetCurrentDeviceProperties().major/minor` is not recorded by the runtime query and
must be checked on the target.

## Supported Instructions/APIs

### Target-selection mechanisms

| Mechanism | Example | Notes |
|---|---|---|
| Offload arch | `--offload-arch=xcore1000` | Emits a device image per target. mcoplib emits all four: xcore1000, xcore1008, xcore1500, xcore1600 (`CMakeLists.txt:307`). |
| Per-file target | `_xcore1000.cu` compiled with `--offload-arch=xcore1000`, `_xcore1500.cu` with `--offload-arch=xcore1500` | FlashMLA setup.py Ninja rules; flashattn static xcore kernel targets |
| Preprocessor guard | `#if defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1000)` | Selects code inside a translation unit; not a replacement for the offload target |
| Project switch | `FLASHATTN_BUILD_PROJECTS` = C500 or C600 | Consumer build front-end; maps to xcore1000/xcore1500 in those repos |
| CUDA compatibility level | `-arch=sm_80` | Accepted by the cu-bridge; not the same axis as `--offload-arch=xcore1000` |

Build flag snippet from mcoplib `CMakeLists.txt:307` (exact device-image list):

```bash
--offload-arch=xcore1000 --offload-arch=xcore1008 \
--offload-arch=xcore1500 --offload-arch=xcore1600
```

Guard snippet used by consumer kernels:

```cpp
#if defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1000)
    // xcore1000 device image: C500 (source-reported mapping)
#elif defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1500)
    // xcore1500 device image: C600 per consumer build mapping (source-reported)
    // C500/C550 use xcore1000, not this branch.
#elif defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1600)
    // C600-U per mcoplib comment; conflicts with the xcore1500 C600U registry entry
#endif
```

### `-arch=sm_80` versus `--offload-arch`

| Observation | Source | Interpretation |
|---|---|---|
| C500 guide compiles with `cucc -std=c++17 -arch=sm_80 -O3 ...` | `doc-mcoplib-c500-optimization-guide`, L520 | CUDA-compatibility level accepted by the bridge; not the MACA device image |
| mcoplib builds with `--offload-arch=xcore1000/xcore1008/xcore1500/xcore1600` | `mcoplib/CMakeLists.txt:307` | Actual MACA device images |
| FlashMLA and flashattn also emit `-gencode arch=compute_80,code=sm_80` and `compute_90/sm_90` | consumer `setup.py`/`CMakeLists.txt` | cu-bridge compatibility; not a second MACA device path |
| flashattn's `kernel_traits_sm90.h` includes an unavailable `cutlass/cutlass.h` | Pin `8f27984`; `flashattn/csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits_sm90.h:9-11` (the `repo-flashattn-kernel-traits` source page points at `kernel_traits.h`, not this file) | NVIDIA path, not used by xcore kernels |

An agent must not conclude "C500 = sm_80" from `-arch=sm_80`, and must not conclude
"the build has an SM90 path" from `-gencode sm_90` emitted for bridge compatibility.

## Vendored-tree compiler gates (consumer snapshots)

FlashMLA and flashattn each vendor a `csrc/mctlass` copy that includes the
`cute/` layer. The gate locators below are consumer-tree lines; the SDK copy
is compared separately and no SDK line numbers are substituted. These gates
are the code-level counterpart of the `-gencode sm_90` caveat above: bridge
gencode and a vendored SM90 header do not mean an enabled gate.

| Tree label | Pin | Vendored root |
|---|---|---|
| FlashMLA | `b246af19465084b1a97d4de480c3ea0c1b356e4c` (2026-07-06) | `csrc/mctlass/include/`; 71-file `cute/` tree |
| flashattn | repo `8f279843ce18cb5c1c9e695267e28060d0b6273c` (2026-05-20); `csrc/mctlass` content `b04811c0e4c50d54044716accebe35f2a10fdbf5` (ancestor of HEAD) | `csrc/mctlass/include/`; 71-file `cute/` tree |

Except for the compile probe below, findings are header reads at those pins;
each cited file was re-opened for this page. "Verified" means the cited line or
probe output was read, not that the gate was executed on a device.

**Compile-probe baseline (mxcc 1.0.0 only).** A compile-only probe (no device
run) used mxcc 1.0.0 (`890c70f3aa`), C++17, with include roots set to the
McFlashInfer `3rdparty/mcTlass` vendor tree (pin
`4d23f89fab846c48f40dc096a90fcb2b3ea3e006`) plus `/opt/maca-3.8.2/include`.
In xcore1000 device mode the compiler defines `__MACA_ARCH__` only. Host-only
mode defines none of `__MACA_ARCH__`, `__CUDA_ARCH__` or
`__CUDACC_VER_MAJOR__`; neither mode defines the last two. Do not generalize
this result to other mxcc versions.

**SDK baseline.** `/opt/maca/include/cute` (the installed MACA 3.8.2.6 tree)
carries the same 71 relative paths. It is byte-identical to the FlashMLA copy
for 60/71 paths and to the flashattn and McFlashInfer copies for 62/71. In
particular `arch/copy_sm90.hpp`, `arch/cluster_sm90.hpp`, `arch/mma_sm90.hpp`
and `atom/copy_atom.hpp` are byte-identical to the SDK headers, so the
dead-SM90 gate findings are not consumer-only. The consumer-only pieces in
the facts below are the
`CUTE_MACA_XCORE1000_ENABLED`/`CUTE_MACA_XCORE1500_ENABLED` macros in
`config.hpp` and `mctlass/arch/barrier.h` (absent from
`/opt/maca/include/mctlass/arch/`); the SM90 kernel/builder and depthwise
files cited in points 4 and 6 are likewise absent from the SDK tree. Consumer
`config.hpp` also drops the SDK's `_NVHPC_CUDA` arms. `path:line` locators
throughout this section are the consumer-tree lines; do not substitute SDK
line numbers.

1. **XCORE macros — verified.** FlashMLA defines
   `CUTE_MACA_XCORE1000_ENABLED` only when `__MACA_ARCH__ == 1000` and
   `CUTE_MACA_XCORE1500_ENABLED` only when `__MACA_ARCH__ == 1500`
   (`FlashMLA csrc/mctlass/include/cute/config.hpp:60-66`). flashattn defines
   the 1000 macro the same way but widens XCORE1500 to
   `__MACA_ARCH__ == 1500 || __MACA_ARCH__ == 1600`
   (`flashattn csrc/mctlass/include/cute/config.hpp:60-66`; the 1600 arm is
   line 64). No C550-specific macro exists in either cute tree: neither
   71-file tree contains the token `550` at all. `XCORE1500` is a macro name
   here, not evidence that `__MACA_ARCH__ == 1600` is an xcore1500 device
   image.

2. **`MACA_ARCH_LDS_TRANS_ENABLED` — verified cross-tree difference.**
   FlashMLA enables it only for `__MACA_ARCH__ == 1500`
   (`FlashMLA csrc/mctlass/include/cute/arch/copy_sm80.hpp:41-43`);
   flashattn enables it for `1500 || 1600`
   (`flashattn csrc/mctlass/include/cute/arch/copy_sm80.hpp:43-45`). This is
   the same 1600 arm as the config macro: one cross-tree difference, two
   headers.

3. **Dead SM90 gates and their fallbacks — verified.** In both trees the
   SM90 enable macros are commented out or forced off: STSM/TMA
   (`cute/arch/copy_sm90.hpp:38-41`), cluster and elect-one
   (`cute/arch/cluster_sm90.hpp:36-43`), SM90 MMA
   (`cute/arch/mma_sm90.hpp:39-41`), and the TMA copy-atom traits behind
   `#if 0` (`cute/atom/copy_atom.hpp:696-705`). STSM/TMA and SM90 MMA call
   sites fall back to `CUTE_RUNTIME_ASSERT`, which on MACA is
   `assert(0 && x);__brkpt()` (`cute/config.hpp:130-134`; the macro is two
   statements, so under `NDEBUG` `__brkpt()` still fires). The cluster
   fallbacks are mixed: `cluster_arrive_relaxed()`, `cluster_arrive()`,
   `cluster_wait()` and `cluster_sync()` call `CUTE_RUNTIME_ASSERT` outside
   the gate (`cute/arch/cluster_sm90.hpp:52,61,70,80`), so they trap on MACA.
   The remaining fallbacks do not trap: `cluster_grid_dims()` -> `gridDim`,
   `cluster_id_in_grid()` -> `blockIdx`, `block_id_in_cluster()` -> `{0,0,0}`,
   `cluster_shape()` -> `{1,1,1}`, `elect_one_sync()` ->
   `(threadIdx.x % 64) == 0`, `elect_one_leader_sync()` -> `{same, 0}`, and
   `store_shared_remote()` is a no-op
   (`:93-95,112-114,131-133,145-147,193-194,223-224,233-241`; this header is
   byte-identical in both trees). A separate case is `cp_async_fence()` /
   `cp_async_wait<N>()`: their bodies
   are guarded only by the never-defined `CUTE_ARCH_CP_ASYNC_SM80_ENABLED`, so
   they are silent no-ops
   (`FlashMLA csrc/mctlass/include/cute/arch/copy_sm80.hpp:146-171`;
   `flashattn csrc/mctlass/include/cute/arch/copy_sm80.hpp:163-193`). A
   consumer reaching STSM/TMA traps via `__brkpt()`; one reaching fence/wait
   gets neither synchronization nor a diagnostic.

4. **Four SM90 TMA kernels gate on `__MACA_ARCH_FEAT_SM90_ALL` — verified
   code, compiler support open.** Each FlashMLA kernel body starts with
   `#if !defined(__MACA_ARCH_FEAT_SM90_ALL)` and rejects only a TiledMma atom
   with `size<0>(AtomShape_MNK) == 64` (print + return; other atom shapes
   continue):
   `mctlass/gemm/kernel/sm90_gemm_tma.hpp:226-231`,
   `sm90_gemm_tma_warpspecialized.hpp:234-239`,
   `sm90_gemm_tma_warpspecialized_cooperative.hpp:254-259`,
   `sm90_gemm_tma_warpspecialized_pingpong.hpp:262-267` (all under
   `FlashMLA csrc/mctlass/include/`). The FlashMLA tree contains no `#define`
   of that macro (four uses only) and no `#include` naming any of the four
   kernel files: `mctlass/gemm/kernel/gemm_universal.hpp:68` includes only
   `sm70_gemm.hpp`. flashattn still carries the four includes but comments
   them out with `// TODO(qili)`
   (`flashattn csrc/mctlass/include/mctlass/gemm/kernel/gemm_universal.hpp:69-73`).
   Whether mxcc predefines `__MACA_ARCH_FEAT_SM90_ALL` is open — the probe
   above did not test it. Do not claim these kernels execute on MACA.

5. **mctlass cluster/mbarrier gate — verified header; off under the probed
   compiler.** `mctlass/arch/barrier.h` is byte-identical in both trees. It
   enables `NamedBarrier` `bar.sync`/`bar.arrive` and the `ClusterBarrier`
   cluster/mbarrier PTX (`mapa.shared::cluster`, `mbarrier.arrive`,
   `mbarrier.ival`) only under
   `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && (__CUDACC_VER_MAJOR__ >= 12)`
   (`barrier.h:45-49`; bodies at `:86-99` and `:251-297`). For mxcc 1.0.0 the
   probe shows this condition is false in xcore1000 device mode (neither
   `__CUDA_ARCH__` nor `__CUDACC_VER_MAJOR__` is defined), so the bodies are
   empty; the `#elif defined(__CUDA_ARCH__)` `brkpt` arm is not taken either.
   The header has no MACA branch; nothing in it provides an SM90
   cluster/mbarrier pipeline on MACA. Do not read the vendored CUTLASS-style
   cluster code as MACA SM90 support.

6. **mxcc-predefine consequences — verified compile probe (mxcc 1.0.0
   only).** With `__CUDACC_VER_MAJOR__` undefined, the vendored SM90 gemm
   collective builder compiles out: `MCTLASS_SM90_COLLECTIVE_BUILDER_SUPPORTED`
   is defined only under `#if (__CUDACC_VER_MAJOR__ >= 12)`
   (`mctlass/gemm/collective/builders/sm90_gmma_builder.inl:40-41`), so an
   instantiated builder specialization fails the
   `static_assert(dependent_false<ElementA> == 0, "Unsupported Toolkit for SM90 Collective Builder")`
   (`:435-437`; also `:529-531`, `:623-625`, `:708-710`, `:793-795`).
   Include wiring does not disable it:
   `mctlass/gemm/collective/collective_builder.hpp:81` actively includes
   `builders/sm90_gmma_builder.inl` in all three vendor trees, and
   McFlashInfer's `include/flashinfer/cutlass_utils.cuh:25` includes that
   gemm builder directly (I2a2 records the TU failing for unrelated missing
   headers, so no successful build follows). The commented builder include is
   the epilogue one: `mctlass/epilogue/collective/collective_builder.hpp:76`
   comments `builders/sm90_builder.inl`, which would otherwise route to the
   gemm builder via `builders/sm90_builder.inl:39`. With `__CUDA_ARCH__`
   undefined, any
   `__CUDA_ARCH__`-gated fast path is dead as well; for example
   `mctlass/conv/thread/depthwise_mma.h:120` selects an `__hfma2` half2 path
   only under `__CUDA_ARCH__ >= 600`, so MACA takes the scalar loop at
   `:131-134` (silent fallback; the audit found no consumer repo using this
   conv path). Both files are byte-identical across the McFlashInfer,
   FlashMLA and flashattn vendor trees. This does not settle
   `__MACA_ARCH_FEAT_SM90_ALL`, which the probe did not test.

### Open questions

- **1600 arm: removed or never validated?** FlashMLA `b246af19` (2026-07-06)
  is the newer tree, yet it narrows both gates to 1500; flashattn content
  `b04811c` (2026-05-20) keeps the 1600 arm. The audit cannot determine
  whether 1600 support was deliberately removed or never validated. The 1600
  arm is **not** C550 coverage: C550 is `xcore1000`/`__MACA_ARCH__ == 1000`
  in the mapping above, while 1600 is C600-U per the mcoplib comment (itself
  unresolved against xcore1500). Do not use either cute gate to claim C550 or
  C600-U support.
- **`__MACA_ARCH_FEAT_SM90_ALL`:** is it a compiler-predefined macro in mxcc?
  The 1.0.0 probe did not test it (it reported only `__MACA_ARCH__`,
  `__CUDA_ARCH__` and `__CUDACC_VER_MAJOR__`). Needs a predefine dump or build
  record; until then the four kernels are header-level print-and-return
  stubs.
- **`__CUDA_ARCH__` / `__CUDACC_VER_MAJOR__` under other mxcc versions:** the
  1.0.0 probe shows neither is defined, so the barrier gate and every
  `__CUDA_ARCH__` fast path are off there. Other versions were not probed.
  Even if a compiler supplied values satisfying the gate, the bodies are
  NVIDIA PTX; backend acceptance is unverified.

These gates refine code reachability only; the device-image mapping and
C500/C550 rows above are unchanged.

## Memory/Execution Constraints

| Constraint | Consequence | Evidence |
|---|---|---|
| Compute capability 8.0 | Compatibility level only; do not assume NVIDIA SM80 features such as `cvt.rn.bf16.f32` or `cp.async` group semantics | `exp-c500-device-query`; `doc-metax-gemm-optimization` |
| `Sm80` ArchTag | Selects a template policy, not a chip; `kMinComputeCapability = 80` is a CUDA number | `mcTlass/include/mctlass/arch/arch.h:82-86` |
| `__MACA_ARCH__` 1000 | C500 device branch; 1008 is also C500 | mcoplib comments; FlashMLA `Arch` enum |
| `__MACA_ARCH__` 1500 | xcore1500/C600 source-reported; not C550 | mcoplib CV CMake; FlashMLA/flashattn guards |
| `__MACA_ARCH__` 1600 | C600-U per mcoplib; unresolved against xcore1500 | mcoplib code and C600 guide |
| C550 | `xcore1000` family-inherited (same XCORE 1.0); no C550-specific target string found | family-inherited; confirm with a C550 build |

### Conflict table

| Topic | Claim A | Claim B | Assessment |
|---|---|---|---|
| C600-U target | `xcore1500` / `__MACA_ARCH__` 1500 (chip-capabilities registry, source-reported) | `__MACA_ARCH__ == 1600` = C600-U (mcoplib comment and C600 guide); mcoplib emits xcore1600 | Likely two product variants or an unmerged mapping, not a transcription error. Unresolved; do not use either for C550. |
| Stale target strings | `xcore1089`, `xcore1501` in README/CLAUDE text | Build files emit xcore1000, xcore1008, xcore1500, xcore1600 | No build target uses 1089/1501. Treat as stale documentation. |
| Runtime arch source | torch compute capability 8.0 | FlashMLA computes `major*100+minor` and expects 1000/1500 | Different APIs/axes. Verify `mcGetCurrentDeviceProperties()` on target; never reuse torch's 8.0 as an arch switch. |
| CUDA level vs device image | `-arch=sm_80` in the C500 guide | `--offload-arch=xcore1000` in mcoplib | Both appear in real builds but control different things. xcore1000 is the MACA image. |

## C500/C550 Differences

| Property | C500 | C550 | Rule |
|---|---|---|---|
| Device image | `xcore1000`; alternate `xcore1008` | `xcore1000` (family-inherited) | Starting target for C550; confirm with a C550 build. |
| `__MACA_ARCH__` | 1000 (1008 alternate) | 1000 (xcore1000) | No C550-specific branch exists in collected code; xcore1500/1600 are C600/C600U. |
| Compute capability | 8.0, runtime-verified | 8.0 (family-inherited) | Confirm with a C550 device query. |
| Verified compiler stack | MACA 3.8.2.6, mxcc 1.0.0, KMD 2.15.9 | not present on host | C550 must be verified separately. |
| API support strings | mcoplib manual lists C500/C550 | manual lists C550 | API-level claim only; not a compile-target fact. |

## Compiler and SDK Requirements

| Item | Verified value | Evidence |
|---|---|---|
| MACA SDK | 3.8.2.6 | `sdk-maca-3-8-2-6`; `exp-c500-device-query` |
| Compiler | mxcc 1.0.0 (890c70f3aa) | same |
| Driver / KMD | 2.15.9 | same |
| Torch | 2.10.0+metax3.8.2.2 | same |
| MCTlassEx package | 0.1.1+metax3.8.2.2torch2.10 | `sdk-maca-3-8-2-6` |
| TileLang | 0.1.9+maca | `sdk-maca-3-8-2-6` |
| Triton | 3.6.0+metax3.8.2.2 | `sdk-maca-3-8-2-6` |
| Public release notes | 3.10.x exists publicly | `doc-metax-public-release-notes`; not evidence for the local 3.8.2.6 install |

Tool names are related but not synonyms:

- `mxcc` is the MACA compiler driver reported by `mxcc --version`.
- `cucc` is the CUDA-bridge driver used by many consumer builds; its version is not
  recorded in the SDK page.
- `mxgpu_llvm` is a toolchain path/backend (`$MACA_PATH/mxgpu_llvm`), not a driver version.

Verification commands before trusting a target claim:

```bash
mxcc --version        # mxcc version 1.0.0 (890c70f3aa) on the verified host
mx-smi --show-version # driver/KMD and device names
```

## Evidence

| Source ID | Exact path or locator | Supports |
|---|---|---|
| `exp-c500-device-query` | `sources/experiments/exp-c500-device-query.md`, results table | compute capability 8.0, MACA 3.8.2.6, mxcc 1.0.0, KMD 2.15.9, torch 2.10.0+metax3.8.2.2 |
| `sdk-maca-3-8-2-6` | `sources/sdk/3.8.2.6/environment.md`; `sources/sdk/3.8.2.6/header-manifest.sha256` | SDK/compiler/driver/torch/mctlassEx/TileLang/Triton versions |
| `doc-metax-mxmaca-language-compiler` | `/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/mxmaca-language-compiler.md` | `mxcc` flow, `__MACA_ARCH__`, CUDA-compatible language model, limited PTX/NVRTC |
| `doc-mcoplib-build-summary` | `sources/docs/mcoplib-build-summary.md`; `mcoplib/CMakeLists.txt:307` | `--offload-arch` device-image list and build flags |
| `doc-mcoplib-c500-optimization-guide` | `/mnt2/kezengxiang/inference/kerenl/mcoplib/Skills/optimized-cuda-kernels/references/c500-optimization-guide.md:520` | `-arch=sm_80` compile line, CUDA-compatibility axis |
| `doc-metax-public-release-notes` | `sources/docs/metax-public-release-notes.md` | public 3.10.x releases are not the local 3.8.2.6 install |
| `repo-flashmla-kernel-traits` | `sources/repos/flashmla/kernel-traits.md`; `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/utils/arch.h`; `FlashMLA/csrc/flash_api/flash_api.cpp:115,292,368`; `FlashMLA/setup.py` | `Arch::xcore1000 = 1000`, `xcore1500 = 1500`, runtime `major*100+minor`, per-file xcore build rules and bridge gencode |
| `repo-flashattn-kernel-traits` | `sources/repos/flashattn/kernel-traits.md`; `flashattn/CMakeLists.txt`; `flashattn/setup.py` | `__MACA_ARCH__ == 1000/1500` guards; xcore static targets; bridge gencode; Sm90 header is NVIDIA-only |
| `repo-mctlass-readme-mx` | `sources/repos/mctlass/README_MX.md`; `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/arch/arch.h:67-90` | Sm50..Sm86 ArchTags and kMinComputeCapability values |
| `repo-flashmla-readme` | `sources/repos/flashmla/README.md` | FlashMLA README claims C500/C600 chips |
| `doc-metax-c550-profile` | `sources/docs/metax-c550-profile.md`, "计算约束" | C550 compile target not listed; verify on site |
| `doc-mcoplib-operator-manual` | `sources/docs/mcoplib-operator-manual.md` | API-level C500/C550 support strings, not target evidence |
| Build/code locators, not source pages | `/mnt2/kezengxiang/inference/kerenl/mcoplib/op/cv/CMakeLists.txt:51-54` (C600 -> xcore1500); `mcoplib/op/chunk_gated_delta_rule_fwd_h_native.cu:44-50` (1000/1008 = C500); `mcoplib/op/scale_dynamic_quant.cu:67-85` (1600 = C600-U); `mcoplib/op/mhc_pre_big_fuse_kernel.cuh:345-348` (C500 images); `mcoplib/README.md:70` and `mcoplib/CLAUDE.md:55` (stale xcore1089/xcore1501 text); `mcoplib/CMakeLists.txt:307` (actual offload-arch list) | product-to-target reconstruction, stale-target refutation, conflicts |
| Vendored consumer trees (deep3 F5/A5/F2/I2a2) | FlashMLA `csrc/mctlass/include/` @ `b246af19`; flashattn `csrc/mctlass/include/` @ `8f27984` (content `b04811c`); per-claim `path:line` in "Vendored-tree compiler gates" | XCORE gate differences, SM90 stub fallbacks, mctlass barrier gate |
| Compile probe (local mxcc 1.0.0, 2026-12-03) | `mxcc -x maca` probes against the installed SDK; raw log not retained | mxcc 1.0.0 `xcore1000` device mode defines only `__MACA_ARCH__`; SM90 builder static_assert; depthwise half2 scalar fallback |

## Related Techniques

Target selection is a prerequisite for cross-compilation,
architecture-specific kernel dispatch, and build-flag audits. Related technique pages:
`technique-software-pipeline`, `technique-async-copy-maca`,
`technique-double-buffering`, and `technique-occupancy-tuning`. The main rule for
agents is to keep the four axes separate and to verify the actual device property
call on the target rather than inferring from compute capability or an ArchTag.

## Related Kernels

Target guards appear in these kernel pages:

- FlashMLA xcore1000/xcore1500 dense, sparse and split-KV MLA kernels
  (`repo-flashmla-kernel-traits`).
- flashattn xcore1000/xcore1500 forward, split-KV and backward kernels
  (`repo-flashattn-kernel-traits`).
- mcoplib per-architecture kernels and C500-image compaction
  (`doc-mcoplib-build-summary`; mcoplib code locators above).
