---
id: exp-c500-mctlass-base-gemm-mismatch
title: C500 mcTlass Base device::Gemm negative lab
chip: c500
maca_version: "3.8.2.6"
compiler_version: "mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: "mxcc -x maca -std=c++17 -O0 -I/opt/maca/include gemm_256.cu -o gemm_256 --maca-path=/opt/maca -lmcruntime && CUDA_VISIBLE_DEVICES=2 ./gemm_256"
date: "2026-11-30"
results:
  - metric: max_abs_error
    unit: absolute
    statistic: max
    value: 0.0554119
  - metric: rmse
    unit: absolute
    statistic: mean
    value: 0.0173312
  - metric: c00_match
    unit: boolean
    statistic: value
    value: 1
artifact_dir: artifacts/examples/mctlass/base_gemm_mismatch
related_kernels: [kernel-grouped-gemm]
related_techniques: [technique-shared-memory-tiling]
---

# C500 mcTlass Base device::Gemm negative lab

A minimal `mctlass::gemm::device::Gemm<half, RowMajor, ..., OpClassTensorOp,
Sm80, 128x128x32, 64x64x32, 16x8x16>` with `LinearCombination<half,8,float,float>`
compiled and launched on C500, but produced incomplete output.

## Result

- `can_implement` = 0, launch = 0, kernel executed.
- C[0,0] matched the CPU reference; C[1,1] and other elements did not.
- max_abs 0.0554, rmse 0.0173.
- At `-O2/-O3`, the `Gemm` constructor segfaulted; `-O0` was required.

## Interpretation (bounded)

The SDK header audit found `MacaMmaTensorOp::operator()` empty and the primary
`MacaMmaMultistage` a no-op; only specific specializations exist. The mismatch is
consistent with selecting an unimplemented/partial specialization, not with a
correctness bug in the math. Root cause was not proven with a disassembly trace.

**Do not use this as a Base reference implementation.** Use MCTlassEx or a
consumer-vetted kernel, and verify the
selected specialization before trusting `Status::kSuccess`.

## Artifact

`artifacts/examples/mctlass/base_gemm_mismatch/README.md` records the command and
result.
