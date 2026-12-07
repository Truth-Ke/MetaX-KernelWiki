---
id: lang-mxcc
title: mxcc compiler and MACA targets
type: language
chips: [c500, c550]
tags: [maca, mxcc, build, compile-artifact, codegen, porting, limitations]
related: [lang-mctlass, lang-cuda-cpp-maca, hw-compiler-targets, lang-tilelang-maca]
sources: [sdk-maca-3-8-2-6, exp-c500-device-query, doc-metax-mxmaca-language-compiler, repo-maca-samples-readme, repo-mcoplib-readme]
reproducibility: snippet
confidence: verified
evidence_basis: "The installed mxcc version, SDK target headers, and C500 runtime query are the primary evidence; product-to-target mapping is source-reported. No C550 host."
version_sensitive: vs-mxcc-1.0.0-target
---

# mxcc compiler and MACA targets

`mxcc` is the MACA device compiler driver. It accepts CUDA-compatible C/C++ and
`.maca` sources, targets xcore architectures and produces MACA fat binaries.

## Observed environment

- `mxcc version 1.0.0 (890c70f3aa)`, LLVM 19.1.3.
- Installed under `/opt/maca-3.8.2/mxgpu_llvm/bin`.
- MACA 3.8.2.6, KMD 2.15.9.
- C500 torch device properties report compute capability **8.0** (a MACA
  compatibility number, not NVIDIA SM 8.0).

## Basic usage

```bash
mxcc --version
mxcc -x maca --maca-path=/opt/maca kernel.maca -o kernel
mxcc -x maca --maca-path=/opt/maca -I include -std=c++17 kernel.cu -o kernel
```

The MACA samples build with `-x maca --maca-path=/opt/maca`; `make` targets emit
`xcore1000` on C500. mcoplib adds `$ENV{MACA_PATH}/include` and uses the SDK
mctlass headers.

## Targets and macros

- `__MACA_ARCH__` values observed: 1000/1008 (C500 family), 1500 (C600/xcore1500),
  1600 (C600-U in mcoplib).
- `__MACA_ARCH__ == 1000` is the value seen in FlashMLA/flashattn xcore1000 paths.
- `xcore1500` is selected with `--offload-arch=xcore1500`; C550 is
  xcore1000 family-inherited, with no C550-specific target string found;
  confirm with a C550 build.
- Under `__MACA_ARCH__`, mcTlass enables `MCTLASS_ARCH_MMA_SM80_ENABLED` and
  `MCTLASS_ARCH_WMMA_ENABLED` (including `MCTLASS_ARCH_WMMA_SM70_ENABLED`). The
  `MCTLASS_ARCH_MMA_SM70_ENABLED` / `SM75_ENABLED` macros also require
  `__CUDACC_VER_MAJOR__`, which mxcc does not define, so they are off in MACA
  builds. `Sm80` is a template tag, not a chip identity.

## Portable-code guard

```cpp
#if defined(__MACA_ARCH__)
  // MACA path
#else
  // CUDA/NVIDIA path
#endif
```

Do not use `__MACA__` as a backend marker; it does not appear in mcoplib or the
attention repos. `USE_MACA` appears in build systems, but it is a build flag, not a
device-code macro.

## Compile checks and artifacts

For mismatched build hashes or a frozen benchmark replay, see
[compiler build reproducibility](../patterns/build-reproducibility.md).

- Save the exact command, `mxcc --version`, include paths and target.
- `mxcc` does not support `-fsyntax-only` or `-dM`; a real compile is required.
- `mctlass_ex.h` requires `-std=c++17`; without it the compile fails in cute.
- The compiler can emit a resource report (registers/shared) used by the samples:
  `vectorAdd` 6 MT/12 ST regs, 0 shared; `sharedMemory` 48 MT/24 ST, 2048 B shared,
  `staticMaxWarps/PEU: 8`.

## Pitfalls

- Tool names `cucc`, `mxcc`, `mxgpu_llvm` are related but not interchangeable; record
  versions.
- A successful compile is not a correctness or performance result.
- `-arch=sm_80` in old Makefiles is an NVIDIA flag; modern MACA builds use
  `--offload-arch=xcore1000` (or the `cucc` bridge).
- Compiled binaries may embed an architecture string; verify with `mx-smi`/device
  query, not assumptions.

## Code locators

- `sources/sdk/3.8.2.6/environment.md`
- `artifacts/compile/sdk-3.8.2.6/mxcc-version.txt`
- `sources/repos/maca-samples/readme.md`
- `sources/docs/metax-mxmaca-language-compiler.md`

## Related

`lang-mctlass`, `lang-cuda-cpp-maca`, `hw-compiler-targets`, `lang-tilelang-maca`.
