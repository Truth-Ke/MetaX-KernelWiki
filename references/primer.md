# MetaX KernelWiki Primer

## What this KB covers

MACA kernels on MetaX C500 / C550, with adjacent evidence for C600U. The
primary routes are mcTlass Base, mcTlassEx, TileLang-MACA and mcTriton. The
primary repositories are mcoplib, TileOPs-Metax, TileKernels-Metax,
McFlashInfer, FlashMLA, flashattn and mcTlass.

## Canonical entry points

| Question | Start at |
|---|---|
| Which API should I use for a GEMM/MoE? | `wiki/api/`, `data/mctlass-api-index.yaml` |
| How is an mcTlass GEMM instantiated? | `wiki/languages/mctlass.md`, `references/mctlass-reading-guide.md` |
| Which kernel variant fits C500 BF16? | `queries/by-kernel-type.md`, `queries/by-chip.md` |
| Why is my kernel slow? | `queries/by-problem.md` then the pattern page |
| What does a source file contain? | `get_code.py`, variant record with commit + path |
| Which SDK supports an API? | API page `sdk_versions` + `data/sdk-versions.yaml` |
| What changed between commits? | `sources/commits/`, `candidates/commit-ledgers/` |
| What are the hardware limits? | `wiki/hardware/c500.md`, `c550.md` |

## Hardware in one page

C500 runtime-verified facts (2026-11-30, MACA 3.8.2.6, torch 2.10):

- 104 AP (multi-processor count), wave/warp size 64.
- 2048 max threads/AP, 1024 max threads/block.
- 64 KiB shared memory per AP / per block.
- 131072 32-bit registers per AP.
- 8 MiB L2; 64 GiB class HBM; memory clock 1800 MHz, bus 4096 bit.
- Derived HBM bandwidth ≈ 1843 GB/s (marked inferred until microbenchmarked).

C550 is a C500-class iterative upgrade in the same XCORE 1.0 family: OAM
1.5/2.0 form factor, 64 GB HBM2e, FP32 ~15 TFLOPS, FP16/BF16 ~280 TFLOPS,
INT8 ~560 TOPS, HBM bandwidth ~1600-1800 GB/s class, 450 W (250 W also cited),
896 GB/s 8-card aggregate interconnect. Microarchitecture values that the
product summary does not state (AP count, wave, shared memory, register file,
L2, MMA matrix, compile target) are **family-inherited C500 defaults**: allowed
as a starting point when labeled `family-inherited`, but not C550 measurements.
Verify on a C550 host before publishing a measured C550 claim.

## Three routes, one contract

```text
Operator Contract (semantics, shapes, dtypes, layouts, tolerances)
   ├── mcTlassEx  (SDK specialized kernels, reuse first)
   ├── mcTlass    (C++ templates, GEMM/conv/reduction/epilogue)
   ├── TileLang-MACA (Python tile DSL, MACA codegen)
   └── mcTriton   (Triton DSL, MACA backend/autotune)
```

Contract, workloads and tests are shared. Thread mapping, MMA lowering,
shared layouts, async copy, barriers and pipeline stages are NOT shared.

## Key distinctions

- **mcTlass Base vs mcTlassEx**: template library vs SDK specialized API.
- **Public mcTlass vs installed SDK**: 2022/2.10 historical snapshot vs
  `/opt/maca/include/mctlass` (3.8.2.6 local, 653 headers across Base+Ex).
- **ArchTag vs chip**: `Sm70/75/80` are template tags, not MetaX products.
- **Template warp vs hardware wave**: template may use 32; C500 hardware wave
  is 64. mcTriton/TileLang may use 64-lane logical warps.
- **CUDA `cp.async` vs MACA builtin**: MACA uses `_vmov_cp_async` and
  `__builtin_mxc_arrive/barrier` in `CacheOperation::Builtin` paths.
- **Kernel selection vs execution**: `get_kernel_m` / `gemm_kernel_mnk` choose
  a kernel shape; a separate call constructs arguments and launches it.

## Evidence vocabulary

- `verified` — SDK header/official doc + code (and test/benchmark for behavior).
- `source-reported` — authoritative source says it, not reproduced here.
- `inferred` — derived from multiple facts; reasoning must be stated.
- `experimental` — unverified, never a default recommendation.
