---
id: lang-tilelang-maca
title: TileLang on MACA
type: language
chips: [c500, c550]
tags: [tilelang, maca, build, codegen, pipeline, async-copy, mma, autotune]
related: [lang-mctlass, lang-mctriton, technique-async-copy-maca, kernel-grouped-gemm, kernel-moe]
sources: [repo-tilelang-metax-maca-backend, repo-tileops-readme, sdk-maca-3-8-2-6, exp-c500-device-query, repo-op-optimization-tilelang-build, exp-c500-tilelang-bf16-gemm]
reproducibility: snippet
confidence: verified
evidence_basis: "The pinned TileLang-MACA source tree, installed 0.1.9+maca wheel, and a C500 TileLang lab are the primary evidence; 0.1.11/0.1.15 behavior is unverified."
version_sensitive: vs-tilelang-0.1.9-maca
---

# TileLang on MACA

TileLang is the Python tile DSL route. It is not mcTlass and not Triton: it has its
own target registration, codegen, layout algebra and runtime.

## Three versions you must not merge

| Version | Source | Notes |
|---|---|---|
| installed `0.1.9+maca` | `/opt/conda/.../tilelang` | older layout, no `tilelang/maca`, lacks some async intrinsics |
| TileLang-Metax `dev` `0.1.15` | clone `d0232872` | current source; `tilelang/maca` package |
| TileOPs pinned `0.1.11` | gitlink `eeb2c9d0` | what TileOPs CI installs; differs from dev by ~1,520 files |

`TileOPs-Metax` pip pins `tilelang==0.1.12` in `pyproject.toml`, but its CI script
force-builds the pinned submodule wheel. Treat the wheel, the submodule SHA and the
`pyproject` pin as three separate facts.

## Target and build

```python
import tilelang
from tilelang import language as T

@tilelang.jit(target="maca")
def kernel(...):
    ...
```

- Target kind `maca` is registered by `src/maca/runtime/maca_target_kind.cc`
  (`xcore1000`, warp 64).
- Build: `USE_MACA=ON` (or a SDK path) in `cmake/BackendOptions.cmake`,
  `cmake/FindMACA.cmake`, `src/maca/CMakeLists.txt`; `mxcc` is invoked through
  `tilelang/contrib/mxcc.py`.
- On the installed 0.1.9+maca wheel, `Target("maca")` works and prints the MACA
  target string.
- Historical failure: without `USE_MACA`, `Target kind "maca" is not defined`
  (`repo-op-optimization-tilelang-build`). Clean stale build dirs before rebuilding.

## Intrinsics (version-sensitive)

- `T.async_copy` maps to MACA `memcpy_async` through copy analysis.
- `T.maca_async_copy` is **barrierless in dev**, but requires a barrier positional
  argument at the pinned/installed version.
- `T.alloc_maca_barrier`, `T.maca_barrier_arrive_and_wait` exist in all versions.
- `T.mxc_barrier_inst` / `T.mxc_arrive_gvmcnt` are dev-only.
- The internal op is `tl.maca_memcpy_async`; there is **no** `T.maca_memcpy_async`
  and no `T.allc_maca_barrer`; the actual APIs are `T.alloc_maca_barrier` and
  `T.maca_barrier_arrive_and_wait`.
- `T.gemm` on dense tiles emits `__builtin_mxc_mma_16x16x16bf16` via the macro
  emitter; it does not call `gemm_ss` from `src/tl_templates/maca/gemm.h`.
- `tl.warpgroup_arrive/commit_batch/wait` and `tl.set_max_nreg` are emitted as
  `tl::warpgroup_*` / `tl::warpgroup_reg_alloc|dealloc` calls
  (`src/maca/codegen/codegen_maca.cc:2635-2650`), but every one of those
  definitions is `assert(false)` (`src/tl_templates/maca/intrin.h:60-78,130-136`).
  The negative form `tl.no_set_max_nreg` is dropped as a no-op instead
  (`codegen_maca.cc:2631-2632`).
  Warp-specialized or register-hint IR therefore has no MACA implementation: it
  trips the assert, or becomes a silent no-op if `NDEBUG` is set. The default
  dense `T.gemm` path may not emit it (source-read; runtime trigger
  conditional).
- The warp helpers disagree on width: `canonical_warp_idx_sync` uses a 32-bit
  shuffle mask (`__shfl_sync(0xffffffff, ...)`, `intrin.h:83`) in a 64-lane wave
  (`intrin.h:8`), while `tl_shuffle_elect` uses `UINT64_MAX` (`intrin.h:120`).
  No hardware run here tests which helper is correct.
- The C++ `gemm_sp.h` template path is dead and 32-lane:
  `src/tl_templates/maca/gemm_sp.h:4` includes
  `mctlass/gemm/threadblock/default_mma_core_sparse_sm80.h`, which tilelang-metax
  does not vendor; it resolves from the MACA SDK include path, and the same
  header exists byte-identically in public mcTlass 2.20.2 `3d125cdd`
  (sha256 `a8105028...`). `gemm_sp_ss` computes `threadIdx.x / 32` and `% 32`
  (`:263-264`), and `enable_sparse_gemm_{false}`
  (`src/maca/codegen/codegen_maca.h:149`) is never set, so the header is emitted
  only under that dead flag (`codegen_maca.cc:741-743`). This does not make
  `T.gemm_sp` dead: it is exported at `tilelang/language/__init__.py:32` and
  dispatches to the `maca.GemmSPMMA` tileop
  (`tilelang/maca/op/gemm_sp/__init__.py:10`; `gemm_sp_mma.py:12`), whose MMA
  macro emits `T.maca_mma`
  (`tilelang/maca/intrinsics/macro/mma_sp_macro_generator.py:395`) lowered to
  `__builtin_mxc_mma_*` (`codegen_maca.cc:2744-2822`), not this header.
  Source-live only; no runtime verification here.

## Measured example (installed 0.1.9+maca, C500)

BF16 `M=N=K=512`, blocks 64/64/64, 128 threads:

- compile + JIT: 5.11 s.
- `max_abs_err` 0.125, `max_rel_err` 1.10e-3, `assert_close(2e-2)` PASS.
- median 0.0387 ms = 6.944 TFLOPS.
- `torch.matmul`: 0.0223 ms = 12.053 TFLOPS; TileLang is 0.576×.
- Generated kernel had 0 `memcpy_async` and 2 `__builtin_mxc_mma_16x16x16bf16`;
  an explicit single-barrier `maca_async_copy` variant PASSed and emitted 1
  `memcpy_async`.
- `alloc_maca_barrier(2)` with `bar[0]/bar[1]` crashed with SIGFPE.

This is one shape on one wheel; it is not a general performance claim.

## Pitfalls

- `@requires_cuda` in the TileLang-Metax fork means "MACA target", not NVIDIA-only
  (`tilelang/testing/__init__.py`).
- Dev-only APIs fail on the installed wheel with missing `PassConfigKey`.
- `src/tl_templates/maca/gemm.h` is CUTE/mctlass-based and byte-identical across
  versions, but the dense `T.gemm` path may bypass it.
- FP8 has a fatal-path TODO in `src/maca/op/gemm.cc`; do not assume it works.
- The installed wheel's exact git SHA is unknown; record the wheel version.

## Code locator

- `https://github.com/tile-ai/tilelang-metax/tree/d0232872e3c748f99ef81cd64200a5bcdb55955a/src/maca`
- `src/tl_templates/maca/gemm.h`, `intrin.h`, `gemm_sp.h`,
  `src/maca/codegen/codegen_maca.cc`, `tilelang/maca/backend.py`,
  `tilelang/maca/pipeline.py`
- Installed package: `/opt/conda/lib/python3.12/site-packages/tilelang`

## Related

`lang-mctlass`, `lang-mctriton`, `technique-async-copy-maca`,
`kernel-grouped-gemm`.
