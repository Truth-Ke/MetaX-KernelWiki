---
id: lang-cuda-cpp-maca
title: CUDA-compatible C++ on MACA
type: language
chips: [c500, c550]
tags: [maca, cuda-cpp, mxcc, wave64, builtin, porting, async-copy, mma, limitations]
related: [lang-mxcc, lang-mctlass, migration-cuda-to-maca, technique-wave-reduction, hw-maca-execution-model]
sources: [sdk-maca-3-8-2-6, exp-c500-device-query, doc-metax-mxmaca-language-compiler, doc-metax-c500-hw-limitations, repo-maca-samples-readme, repo-mcoplib-readme]
reproducibility: snippet
confidence: verified
evidence_basis: "The C500 runtime device query plus installed SDK and mxcc versions are the primary evidence; language and compiler behavior claims are source-reported from vendor docs. No C550 host."
---

# CUDA-compatible C++ on MACA

MACA accepts a large CUDA-compatible C++ subset, but the execution model and
intrinsics differ. Porting is not a pure `nvcc → mxcc` swap.

## Execution model reminders

- C500: 104 AP, four PEU/AP, hardware wave **64 threads** (runtime-verified).
- Max 1024 threads/block, 2048 threads/AP.
- 64 KiB shared/AP; 32 banks × 4 B.
- Warp-level code written for 32 lanes is wrong or half-idle on C500.

## Backend guards

```cpp
#if defined(__MACA_ARCH__)
  // MACA device code
#else
  // NVIDIA device code
#endif
```

- `__MACA_ARCH__` values: 1000/1008 (C500 family), 1500 (C600/xcore1500), 1600
  (C600-U in mcoplib).
- `__MACA__` is not used by mcoplib or the attention repos; do not rely on it.
- `USE_MACA` is a build-system flag, not a reliable device-code macro.

## Warp reduction

```cpp
// C500: shadow the full 64-lane wave, not a 32-lane CUDA warp
for (int offset = 32; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffffffffffULL, val, offset);
}
```

Verify the mask width and the `__shfl_*_sync` variant supported by the SDK. mcoplib
also uses 16-lane subgroup shuffles for head-wise reductions; those are local
patterns, not a replacement for a 64-lane block reduction.

## MACA builtins

Observed in SDK/consumers:

- `__builtin_mxc_ldg_b32/b64/b128_bsm[_predicator]` — global→shared builtin copies.
- `__builtin_mxc_arrive`, `__builtin_mxc_barrier`, `__builtin_mxc_barrier_inst`.
- `__builtin_mxc_rcpf`, `__builtin_mxc_cvt_pk4_f32tof8`,
  `__builtin_mxc_stg_b32_predicator`.
- `__builtin_mxc_mma_16x16x16bf16` emitted by TileLang for BF16 GEMM.

There is no blanket guarantee that an NVIDIA inline-PTX block compiles or behaves
identically. Some mcoplib files still contain `mma.sync`, `cp.async`,
`mbarrier` and `griddepcontrol` PTX (e.g. `dsv3_fused_a_gemm.cu`); those are
NVIDIA-style paths executed via the CUDA bridge, not proof of native MACA support.

## Porting checklist

1. Replace 32-lane assumptions with 64-lane wave logic.
2. Replace `__shfl_*_sync` masks and offsets; test reduction correctness.
3. Replace `cp.async` with the MACA builtin path or a synchronous load.
4. Replace `mma.sync`/`wgmma` with mcTlass/TileLang/mcTriton, or verify the bridge.
5. Check shared-memory budget (64 KiB/AP) and stage count.
6. Check `__launch_bounds__`, register pressure and private-memory spills.
7. Rebuild with `mxcc`, record target and flags; do not reuse `-arch=sm_80`.
8. Re-run correctness with abs/relative/RMS error, not cosine alone.

## Code locators

- `sources/sdk/3.8.2.6/environment.md`
- `sources/repos/maca-samples/readme.md` (compiled examples)
- `sources/docs/metax-c500-hw-limitations.md`
- `sources/repos/mcoplib/README.md`

## Related

`lang-mxcc`, `lang-mctlass`, `migration-cuda-to-maca`,
`technique-wave-reduction`, `hw-maca-execution-model`.
