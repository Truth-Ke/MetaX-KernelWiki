# mcTlass dense GEMM operator template (C500, FP16/BF16)

A self-contained dense GEMM on MetaX C500 built only against the installed
SDK mcTlass headers (`/opt/maca/include/mctlass`, MCTLASS 2.10.0 inside MACA
3.8.2.6). It computes

```text
C[M,N] = A[M,K] @ B[K,N]        alpha=1, beta=0, FP32 accumulate
```

with A row-major `(M,K)`, B stored `(N,K)` row-major (logical `(K,N)`
column-major), and C row-major `(M,N)`. The dense call is expressed through
`mctlass::gemm::device::MacaGemmGrouped` with `problem_count = 1`, the only
executing FP16/BF16 dense path found in this SDK. The bundle adds a benchmark
mode, tests and build script on top of the compile-verified example; the
correctness path is unchanged.

## Source provenance

| Item | Value |
|---|---|
| Upstream repo | `MetaX-MACA/mcTlass` (BSD-3-Clause), pin `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` |
| Compile-time truth | installed SDK headers `/opt/maca/include/mctlass` (MCTLASS 2.10.0 in MACA 3.8.2.6) |
| Derived from | `artifacts/examples/mctlass/dense_gemm_c500_authoring/dense_gemm_c500.cu` in this Wiki |
| Wiki page | `wiki/api/mctlass-example-dense-gemm.md` (`api-mctlass-example-dense-gemm`) |
| Toolchain | mxcc 1.0.0 (890c70f3aa), KMD 2.15.9, C500 |
| Retrieved | 2026-12-04 |

`PROVENANCE.yaml` records the mode, role and SHA256 of every shipped file.
The public pin is background only; the headers used to compile are the
installed SDK.

## Delta from the example

The source is the example plus one feature and one consequence:

1. **Benchmark mode.** A fifth CLI argument `bench_iters`; when it is greater
   than 0, the kernel is initialized once, five untimed warm-up calls run,
   then `bench_iters` calls are timed between one `mcEventCreate` /
   `mcEventRecord` / `mcEventSynchronize` / `mcEventElapsedTime` pair on the
   default stream. The line
   `bench_iters=<n> bench_total_ms=<f> bench_ms=<f> gflops=<f>` is printed,
   with `bench_ms = bench_total_ms / n` and
   `gflops = 2*M*N*K / (bench_ms * 1e-3) / 1e9`.
2. **Bench mode reports `result=SKIP`.** The CPU reference is O(M*N*K); at
   4096^3 it would spend a minute or more on the host per run. The
   correctness path (launch, synchronize, copy back, float reference,
   `result=PASS/FAIL`, exit 4 on mismatch) is untouched and runs whenever
   `bench_iters` is absent or 0. Correctness for the benchmark shapes is not
   claimed.

Everything else - template arguments, host launcher, reference, shape guard,
exit codes - is the example verbatim.

## File layout

```text
artifacts/templates/mctlass-dense-gemm/
  src/dense_gemm.cu          kernel + host launcher + CPU reference + bench mode
  build.sh                   mxcc build -> build/dense_gemm
  tests/test_dense_gemm.py   6 positive shapes (fp16/bf16), 2 rejected tails
  bench/bench_dense_gemm.py  4096^3, 100 iterations, JSON to stdout/--json
  README.md                  this file
  results.txt                exact build/test/bench output and environment
  compile.log                full build stderr (warning diagnostics only)
  PROVENANCE.yaml            origin, license, mode, SHA256 per shipped file
```

`build/dense_gemm` is a build product, not shipped in provenance; `build.sh`
recreates it.

## Build, test, benchmark

```bash
cd artifacts/templates/mctlass-dense-gemm
./build.sh

./build/dense_gemm fp16 256 256 256
./build/dense_gemm bf16 256 256 256

./tests/test_dense_gemm.py
./bench/bench_dense_gemm.py --json /tmp/dense_gemm_bench.json
```

The exact build command:

```bash
mxcc -x maca -std=c++17 -O2 -Wno-macro-redefined -I/opt/maca/include \
  src/dense_gemm.cu -o build/dense_gemm \
  --maca-path=/opt/maca -lmcruntime
```

Exit codes of the binary: `0` pass, `1` MACA call failure or bad CLI, `2`
initialize failure, `3` run failure, `4` numeric mismatch, `5` synchronize
failure, `6` rejected shape (`N%4!=0` or `K%8!=0`). The commands inherit
caller-selected visibility and use logical device 0. The test driver uses
plain Python. The bench writes progress to stderr and JSON to stdout.
Override `MACA_PATH` and `MXCC` when using another SDK installation.

## Landing map

The standalone file maps one-to-one onto the installed SDK and the Wiki:

| Standalone (`src/dense_gemm.cu`) | mcTlass / SDK path | Wiki |
|---|---|---|
| `DenseGemm<Element>` alias | `include/mctlass/gemm/device/maca_gemm_grouped.h` (`MacaGemmGrouped`) | `api-mctlass-example-dense-gemm` |
| `Gemm::Arguments`, `initialize`, `run` | `gemm/device/maca_gemm_grouped_base.h` (grid from `host_problem_sizes`, 0-byte workspace) | `api-mctlass-device-gemm` |
| kernel selection (`MacaDefaultGemmGrouped`) | `gemm/kernel/maca_default_gemm_grouped.h`, `gemm/kernel/maca_default_group_gemm.h` | `api-mctlass-gemm-kernel-catalog` |
| threadblock MMA (`MacaGroupMmaMultistage`) | `gemm/threadblock/maca_group_mma_multistage/maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h` | `api-mctlass-threadblock-mma` |
| epilogue (`MacaGroupGemmEpilogueDirectStore`) | `epilogue/threadblock/maca_group_epilogue_direct_store/maca_group_epilogue_direct_store_fp16_and_bf16_tn_128x128x128.h` | `api-mctlass-epilogue` |
| SDK frontend that makes the same choice | `frontend_op/mctlass_splitk_parallel_gemm.h` (TN FP16/BF16 -> `GEMM_*_TN_128X128X128`) | `doc-mcoplib-gemm-tn-configure` |
| public repo locator | `include/mctlass/gemm/device/maca_gemm_grouped.h` at `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` | `repo-mctlass-readme-mx` |

The Wiki example page `wiki/api/mctlass-example-dense-gemm.md` carries the
line-level map, the mechanism walkthrough and the evidence that
`device::Gemm` and dense `device::MacaGemmUniversal` are not usable in this
SDK. This template is the runnable packaging of that page, not new evidence
about the kernel.

## Adaptation seams

| Seam | Where | What changes |
|---|---|---|
| dtype | `run_dense_gemm<mctlass::half_t>` / `<mctlass::bfloat16_t>` | A/B/C are dtype-tied in this bundle. The device API has a separate `ElementC` parameter; a separate v20 campaign (external task record, not this bundle) used BF16 inputs with FP32 output. Recheck the output contract and epilogue specialization before changing C. |
| tile / warp / instruction | the `DenseGemm` alias | In MCTLASS 2.10.0 the only dense-capable FP16/BF16 specialization is 128x128x128 CTA, 64x64x128 warp, 16x16x16 MMA. Changing these selects the empty primary `MacaMmaMultistage`; `assert_specialization` fails the build. Treat the tile as fixed, not tunable. |
| epilogue | `LinearCombination<Element, 4, float, float>` and the `Params(alpha, beta)` | `kCount=4` gives 64-bit stores; alpha/beta are runtime. A bias/activation epilogue needs a new `Epilogue` type plus a matching kernel specialization; it is not a drop-in. |
| shape pre-check | the `N % 4` / `K % 8` guard in `run_dense_gemm` | Keep it unless tails are retested. The kernel's `can_implement()` returns `kSuccess` unconditionally; `N=134` was wrong by 0.0486 and `N=127` trapped in the authoring lab. `M` has no multiple-of-128 requirement. |
| benchmark | `bench_iters` in `main`, timing block after `initialize` | Warm-up count (5) and iteration count are the two constants. Timing uses the default stream, so it measures launch-to-launch back-to-back execution. |

Layouts are fixed by the specialization: A `RowMajor`, B `ColumnMajor`, C
`RowMajor`. The group metadata arrays (`problem_sizes`, `A/B/C/D` pointer
arrays, `lda..ldd`) are part of the API but this specialization derives
strides from the problem size; `threadblock_count` and the stride arrays are
stored, not read.

## Validation record

Run on 2026-12-04 on C500 physical GPU 5 (`CUDA_VISIBLE_DEVICES=5`, logical
0, mx-smi bus-id `0000:38:00.0`), MACA 3.8.2.6, MCTLASS 2.10.0, KMD 2.15.9,
mxcc 1.0.0 (890c70f3aa).

| Check | Result |
|---|---|
| `./build.sh` | exit 0; stderr has 6 warning diagnostics, no errors |
| `./tests/test_dense_gemm.py` | 8/8 pass, exit 0 |
| FP16 256x256x256 | `max_abs=1.52215e-05`, `rmse=4.73522e-06`, `result=PASS` |
| BF16 256x256x256 | `max_abs=0.000112534`, `rmse=3.74205e-05`, `result=PASS` |
| FP16 160x192x160 | `max_abs=1.42232e-05`, `result=PASS` |
| BF16 128x128x128 | `max_abs=8.01086e-05`, `result=PASS` |
| Reject FP16 N=134 | exit 6, `N%4==0 and K%8==0` message |
| Reject BF16 K=132 | exit 6, `N%4==0 and K%8==0` message |
| FP16 4096x4096x4096, 100 iters | `bench_ms=0.8428`, `gflops=163067.17` |
| BF16 4096x4096x4096, 100 iters | `bench_ms=1.6408`, `gflops=83765.27` |

The benchmark was repeated once: FP16 `0.8403 ms / 163568.45 GFLOPS`, BF16
`1.6417 ms / 83716.95 GFLOPS`. Exact console output and the environment block
are in `results.txt`; the full compiler stderr is `compile.log`.

## Limits

- One C500 host and one SDK (MACA 3.8.2.6 / MCTLASS 2.10.0). C550 and C600U
  are untested and not claimed.
- FP16 and BF16 only, alpha=1 / beta=0, single dense problem
  (`problem_count=1`). Multi-group scheduling, bias/activation epilogues,
  split-K and other layouts are not exercised.
- `arch::Sm80` is a template tag, not a MetaX chip identity.
- The benchmark covers one shape, 4096^3, with 100 iterations after 5 warm-up
  calls. It reports event time on the default stream; it is not a roofline
  analysis. The observed FP16-vs-BF16 gap (about 2x) is reported as measured
  and is not explained here.
- Bench mode skips the CPU reference (`result=SKIP`); it is a timing mode,
  not a correctness check. Do not cite benchmark runs as correctness
  evidence.
- The shape guard is the caller's responsibility; `can_implement()` validates
  nothing.
