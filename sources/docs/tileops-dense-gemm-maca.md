---
id: doc-tileops-dense-gemm-maca
title: TileOPs-Metax dense GEMM paths and MACA selection
source_category: repo-doc
chips: [c500, c550]
tags: [maca, metax, tilelang, gemm, kernel-selection, benchmark-suite, test, api-contract]
url: https://github.com/MetaX-MACA/TileOPs-Metax/blob/916221870e092fff9c2219ef7d15f2e52299e141/src/tileops/_kernels/gemm_maca.py
retrieved_at: '2026-12-01'
repo: MetaX-MACA/TileOPs-Metax
repo_sha: 916221870e092fff9c2219ef7d15f2e52299e141
local_path: /mnt2/kezengxiang/inference/kerenl/TileOPs-Metax/src/tileops/_kernels/gemm_maca.py
description: "Pinned code survey of TileOPs-Metax dense GEMM: the MACA-first gemm_maca kernel, the cp.async and SM90 TMA kernels, selector wiring, tests and benchmark harness."
---

# TileOPs-Metax dense GEMM paths and MACA selection

Pinned at TileOPs-Metax `916221870e092fff9c2219ef7d15f2e52299e141` (branch `dev`,
2026-11-18). Paths below are repo-relative.

## MACA-first dense GEMM

`src/tileops/_kernels/gemm_maca.py` is a 488-line TileLang file that computes
`C = op(A) @ op(B)` with `T.Pipelined` + `T.gemm`:

- `_gemm_kernel_maca` (`:33`) supports all four `(trans_a, trans_b)` layouts,
  allocates `block_m x block_k` and `block_n x block_k` shared tiles, predicates
  A/B loads with zero fill, accumulates in `float32`, and predicates the store.
  There is no TMA, WGMMA, mbarrier or `T.alloc_barrier`.
- `GEMMMACAKernel` (`:139`) declares `supported_archs = [80, 86, 89, 90]`
  (`:146`), `preferred_over = {"gemm_tma", "gemm_cp_async"}` (`:147`), and a
  refusal that requires `is_maca()` (`:174`).
- `_DEFAULT_CONFIG` (`:21`) is `64x128x64`, 1 stage, 256 threads. The default
  config narrows N for small M: `M<=32 -> block_n 32, stages 2`;
  `M<=64 -> block_n 64`; `65<=M<=128 -> block_n 32`, with a `32x128` NT
  special case when `k > n`; `M>128 -> block_m 128`.
- `autotune_configs` returns only the default config (`:223`), so there is no
  tile sweep on MACA.

`git show --stat 294267db -- src/tileops/_kernels/gemm_maca.py` reports 488
insertions: the file enters with the upstream-to-dev merge
`294267db590b1a459c769555707e29efa6a94d50`, not with a standalone kernel commit.
`repo-tileops-readme` independently lists `gemm_maca.py` as one of only three
wired MACA files in the snapshot.

## Selector wiring

`src/tileops/_ops/gemm/gemm.py:64-69` registers four in-tree dense GEMM
implementations:

```python
kernel_types = {
    "gemm_maca": GEMMMACAKernel,
    "gemm_tma": GEMMTMAKernel,
    "gemm_cp_async": GEMMCpAsyncKernel,
    "gemv": GemvKernel,
}
```

Selection rules are in `src/tileops/_kernels/kernel_base.py:386-443` and
`src/tileops/_ops/op_base.py:681-736`: availability filters on
`devices`/`supported_archs` first, then `refusal`, then `preferred_over`; the
`general` implementation sits below every other implementation. On a MACA
device, `is_maca()` is true when `torch.__version__` contains `metax` or
`torch.version` has `maca` (`src/tileops/_utils/utils.py:127-132`). C500 reports
architecture 80 (see `exp-c500-device-query`), so:

- `gemm_tma` is unavailable (`supported_archs = [90]`).
- `gemm_cp_async` is available (`supported_archs = [80, 86, 89, 90]`).
- `gemm_maca` is available, and is preferred over `gemm_cp_async`.
- `gemv` is unavailable (`supported_archs = [89, 90]`).

The resulting selection on C500 is `gemm_maca`, by code inspection. This wiki
did not run the selector on a device.

## Orphaned MACA GEMV and small-batch classes

The same file also defines:

- `GemvMACAKernel` (`:341`), a MACA specialization for one-row NT and one-column
  NN GEMMs. Its `applies()` reads `call.gemv_mode` (`:348`).
- `SmallBatchGEMMMACAKernel` (`:426`), a MACA specialization for two-row NT
  GEMMs.

Neither class is referenced anywhere outside `gemm_maca.py`; `GEMMFwdOp` registers
only `gemm_maca` from this module. In addition, `GEMMCall`
(`src/tileops/_kernels/gemm/call_spec.py:36-44`) has no `gemv_mode` field, so the
`GemvMACAKernel` path cannot run as written. M=1 and M=2 calls therefore use the
general `GEMMMACAKernel` body.

## Other dense kernels in the family

`src/tileops/_kernels/gemm/dense.py` holds two non-grouped dense kernels:

- `GEMMCpAsyncKernel` (`:4289`): `supported_archs = [80, 86, 89, 90]`,
  `general = True`; `T.Pipelined` + `T.gemm` with cp.async-style loads. Its
  refusal only checks that K spans at least one 4-byte load. The docstring says
  `block_k` must divide K; the default config prefers `block_k` in `{64, 32}`
  dividing K, else 16.
- `GEMMTMAKernel` (`:3645`): `supported_archs = [90]`,
  `preferred_over = {"gemm_cp_async"}`; TMA producer warpgroup + WGMMA consumer
  warpgroup with `mbarrier` rings. `refusal` checks TMA innermost-dimension
  alignment (8 elements for fp16/bf16). This is an NVIDIA SM90 path, not a MACA
  path.

`GEMMTMAKernel` is the implementation behind the dense tests that are
parameterized as SM90, and behind the `coop2_swap` / 192-wide test paths.

## Tests and benchmark harness

- `tests/ops/test_gemm.py:874-891` (`test_gemm`) builds
  `GEMMFwdOp(trans_a=..., trans_b=...)` with no target override, so on a MACA
  runner it should select `GEMMMACAKernel`.
- The fixture includes `smoke-fp16-square`, `smoke-bf16-square`,
  `full-bf16-tuned-wide`, `full-bf16-small-batch-m2`, and four-layout cases.
- `GEMMWorkload.verification` (`workloads/gemm.py:85-93`) uses
  `atol = rtol = 1e-3` for fp16 and `1.6e-2` for bf16, with
  `atol` scaled by `max(1, k/2048)`; the reference is
  `torch.matmul(a.float(), b.float()).to(dtype)`.
- `tests/workload_test_base.py:83-95` is the shared `check()` path; the tests
  were read, not run, for this wiki.
- `benchmarks/ops/bench_gemm.py:444-449` has an explicit MACA branch:
  `bench.Runner(op, case).compare_torch()`. No benchmark result is stored in the
  snapshot or the wiki.
- `tests/xfail_whitelist.py` is the MACA failure allowlist. Its
  `_MACA_LOG_XFAIL_PREFIXES` (`:230-257`) includes
  `tests/ops/test_gemm.py::test_gemm_coop2_swap_matches_reference`; its
  `_MACA_LATEST_RUN_FAILURES` (`:423+`) includes
  `test_gemm_192_wide_transposed_tiles_match_reference[...]` and
  `test_gemv_boundary_{lhs_row,rhs_col}[...]`. Those tests instantiate
  `GEMMTMAKernel` or assert `GemvKernel` entries (`tests/ops/test_gemm.py:1453-1515`,
  `:1364-1391`), so the entries do not describe a failure of the `gemm_maca`
  body. The `smoke-bf16-square` row is not in the allowlist, but the allowlist
  records failures only; absence is not a pass.

## Limits

- No execution on C500/C550 was performed for this source page.
- The selector conclusion is a reading of the pinned code; the MACA runner
  configuration and installed TileLang version can still change the build.
- The only MACA-specific dense code is the TileLang source above; no compiled
  artifact, benchmark result or test log is stored in the snapshot.
