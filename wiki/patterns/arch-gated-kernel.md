---
id: pattern-arch-gated-kernel
title: "Architecture-gated kernels and MACA refusals"
type: pattern
chips: [c500, c550, c600u]
tags: [maca, metax, attention, gemm, moe, runtime-error, low-throughput, debugging, kernel-selection]
symptoms:
  - runtime-error
  - low-throughput
  - numerical-mismatch
candidate_techniques:
  - technique-occupancy-tuning
  - technique-async-copy-maca
  - technique-persistent-kernels
related:
  - kernel-dense-gemm
  - kernel-flash-attention
  - kernel-moe
  - pattern-silent-no-launch
  - hw-compiler-targets
sources:
  - commit-tileops-metax-955cdbc1adf5
  - commit-tileops-metax-38344c5b8f25
  - commit-flashattn-b04811c0e4c5
  - commit-flashmla-d4d889febbf6
  - exp-c500-device-query
confidence: source-reported
---

# Architecture-gated kernels and MACA refusals

Many kernels are written for SM89/SM90/Hopper or xcore1500 and are selected
away on C500/C550 (xcore1000). The call may fall back to a slower path, refuse
with a string, or return without launching. The gate can be in
`supported_archs`, an `arch == 89/90` branch, a `__CUDA_ARCH__ >= 900` guard, or
a compile-time filename suffix.

## Symptom

- A “new” kernel shows no speedup because a fallback ran.
- `unsupported_arch`/refusal message, or no kernel name in the profiler.
- The same Python call works on H200 but returns unchanged output on MACA.
- A file exists and is imported, but is not built (`setup.py`/CMake target
  missing) or is gated by an arch list.

## Confirmed cases

| Case | Gate | Evidence |
|---|---|---|
| TileOPs GEMM/TMA/WS | `supported_archs=[80,86,89,90]`; MACA warp-specialized path refuses with an mbarrier message; only `gemm_maca` is registered | `commit-tileops-metax-955cdbc1adf5`; `wiki/kernels/dense-gemm.md` |
| TileOPs GDN/chunk-prefill | `supported_archs=[89]`, `call.arch == 89`; contributes nothing on C500/C550 | `commit-tileops-metax-38344c5b8f25` |
| flashattn xcore1500 | Build/runtime maps C600 to xcore1500; dense hdim512 prints and returns without launching | `commit-flashattn-b04811c0e4c5`; `wiki/kernels/flash-attention.md` |
| FlashMLA xcore1500 | Dense decode blockM=64 only; xcore1000 has 16/32/64 | `commit-flashmla-d4d889febbf6` |
| mcoplib Hopper PTX | `dsv3_fused_a_gemm.cu` raw PTX guarded by `__CUDA_ARCH__ >= 900` | `wiki/kernels/dense-gemm.md` |

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-occupancy-tuning` | Re-plan tiles for the target's wave/shared-memory budget |
| `technique-async-copy-maca` | Use the target's builtin copy instead of a compiled-out path |
| `technique-persistent-kernels` | Keep a fallback computation on device |

## Detection

1. Find the selection predicate (`supported_archs`, `is_maca()`, `arch ==`,
   `__CUDA_ARCH__`, filename suffix, CMake project).
2. Confirm the kernel that actually ran in a profiler; compare its name to the
   one you intended.
3. Check that the file is in a build target (`setup.py` ext_modules, CMake
   `add_subdirectory`/glob).
4. Treat SM89/SM90/C600 numbers as non-MACA evidence; C600U is xcore-2.0.

## Stop condition

Do not attribute a speedup to a kernel that was gated away. A path is usable on
C500/C550 only when it selects an xcore1000-compatible kernel and a launch is
observed.
