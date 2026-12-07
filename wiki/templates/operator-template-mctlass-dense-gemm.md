---
id: template-mctlass-dense-gemm
title: "mcTlass dense GEMM operator template"
type: template
library: mctlass
language: mctlass-cpp
chips: [c500]
tags: [maca, metax, mctlass, mctlass-base, gemm, cuda-cpp, build]
dtypes: [fp16, bf16]
template_path: artifacts/templates/mctlass-dense-gemm
source_repo: mctlass
source_commit: 3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d
source_paths:
  - include/mctlass/gemm/device/gemm_grouped.h
validation:
  status: verified
  chip: c500
  device: "physical GPU 5 via CUDA_VISIBLE_DEVICES=5 (logical 0)"
  commands:
    - "cd artifacts/templates/mctlass-dense-gemm && ./build.sh"
    - "./tests/test_dense_gemm.py"
    - "./bench/bench_dense_gemm.py --json /tmp/dense_gemm_bench.json"
  results:
    - "build: exit 0, 6 warning diagnostics, no errors"
    - "tests: 8/8 pass, exit 0 (fp16/bf16 at 128x128x128, 160x192x160, 256x256x256; N=134 and K=132 rejected with exit 6)"
    - "fp16 256x256x256: max_abs=1.52215e-05, rmse=4.73522e-06, result=PASS"
    - "bf16 256x256x256: max_abs=0.000112534, rmse=3.74205e-05, result=PASS"
    - "fp16 4096x4096x4096, 100 iters: bench_ms=0.8428, gflops=163067.17"
    - "bf16 4096x4096x4096, 100 iters: bench_ms=1.6408, gflops=83765.27"
  date: "2026-12-04"
related:
  - template-kernel-archetypes
  - api-mctlass-example-dense-gemm
  - kernel-dense-gemm
  - kernel-grouped-gemm
sources:
  - repo-mctlass-readme-mx
  - sdk-maca-3-8-2-6
confidence: verified
evidence_basis: "Build exit 0 (6 warning diagnostics, no errors) with mxcc 1.0.0 (MACA 3.8.2.6, MCTLASS 2.10.0) and run on C500 physical GPU 5 (CUDA_VISIBLE_DEVICES=5, logical 0, mx-smi bus-id 0000:38:00.0) on 2026-12-04. Tests 8/8 pass: FP16/BF16 at 128x128x128, 160x192x160, 256x256x256 (FP16 256^3 max_abs 1.52215e-05, BF16 1.12534e-04); N=134 and K=132 rejected with exit 6. Benchmark 4096^3, 100 iterations: FP16 0.8428 ms / 163067.17 GFLOPS, BF16 1.6408 ms / 83765.27 GFLOPS. Transcript in artifacts/templates/mctlass-dense-gemm/results.txt."
---

# mcTlass dense GEMM operator template

> **Verdict.** A dense FP16/BF16 GEMM on MetaX C500 that executes and matches
> a CPU reference. It uses `mctlass::gemm::device::MacaGemmGrouped` with
> `problem_count = 1`, which selects
> `MacaGroupMmaMultistage<128x128x128, 64x64x128, RowMajor, ColumnMajor,
> half|bfloat16>`. Built with mxcc 1.0.0 (MACA 3.8.2.6, MCTLASS 2.10.0) and
> run on C500 physical GPU 5 on 2026-12-04: tests 8/8, FP16 `256x256x256`
> `max_abs 1.52215e-05`, BF16 `max_abs 1.12534e-04`. At 4096^3 with 100
> iterations: FP16 `0.8428 ms / 163067.17 GFLOPS`, BF16
> `1.6408 ms / 83765.27 GFLOPS`. The dense `device::Gemm` and
> `device::MacaGemmUniversal` paths are not usable in this SDK; this is the
> one-group grouped route.

Template path: `artifacts/templates/mctlass-dense-gemm/`. It is the runnable
packaging of the compile-verified example
[`api-mctlass-example-dense-gemm`](../api/mctlass-example-dense-gemm.md); the
example remains the canonical line-level evidence for the kernel internals.

## When to use

Use this template for a dense `C = A @ B` on C500 with the installed SDK,
FP16 or BF16, alpha=1 and beta=0, A row-major `(M,K)`, B stored `(N,K)`
row-major (logical column-major), C row-major. It also provides the host
launcher, device metadata setup, workspace query and event-timing skeleton to
adapt for a nearby problem.

Do not use it as a CUDA/CUTLASS skeleton: every class on this path is
SDK-only, and the kernel emits MACA builtins, not NVIDIA PTX. Do not use it
for multi-group scheduling, bias/activation epilogues, split-K, INT8 inputs,
FP32 inputs or other layouts. Those require checking the MCTLASS 2.10.0
specializations. For the card-level mapping of a GEMM (tile, launch, reference, failure
modes), read [`template-kernel-archetypes`](kernel-archetypes.md).

## File layout

| File | Role |
|---|---|
| `src/dense_gemm.cu` | Kernel instantiation, host launcher, shape guard, CPU reference, `bench_iters` timing mode. |
| `build.sh` | Exact `mxcc` command; output `build/dense_gemm`. |
| `tests/test_dense_gemm.py` | 6 positive dtype/shape cases requiring `result=PASS`, 2 rejected tails requiring the documented `N%4`/`K%8` error; plain Python. |
| `bench/bench_dense_gemm.py` | FP16 and BF16 4096^3, 100 iterations; parses `bench_ms`/`gflops`; JSON to stdout and optional `--json PATH`. |
| `README.md` | Provenance, delta from the example, landing map, seams, validation record, limits. |
| `results.txt` | Exact build, test and benchmark output with environment and device. |
| `compile.log` | Full build stderr (warning diagnostics only). |
| `PROVENANCE.yaml` | Origin, license, mode and SHA256 for every shipped file. |

## Build, test, benchmark

```bash
cd artifacts/templates/mctlass-dense-gemm
./build.sh
./tests/test_dense_gemm.py
./bench/bench_dense_gemm.py --json /tmp/dense_gemm_bench.json
```

`build.sh` uses the following command with the default SDK path:

```bash
mxcc -x maca -std=c++17 -O2 -Wno-macro-redefined -I/opt/maca/include \
  src/dense_gemm.cu -o build/dense_gemm \
  --maca-path=/opt/maca -lmcruntime
```

The drivers inherit the caller’s device visibility and use logical device 0.
Set visibility before launch on shared hosts. Select the compiler using
`MXCC`, `PATH`, or `$MACA_PATH/mxgpu_llvm/bin/mxcc`. `MACA_PATH` defaults
to `/opt/maca`. Exit codes of the binary: 0 pass, 1 MACA
call or bad CLI, 2 initialize, 3 run, 4 numeric mismatch, 5 synchronize,
6 rejected shape.

## Landing map

| Standalone (`src/dense_gemm.cu`) | mcTlass / SDK | Wiki |
|---|---|---|
| `DenseGemm<Element>` alias | `include/mctlass/gemm/device/maca_gemm_grouped.h` (`MacaGemmGrouped`) | [`api-mctlass-example-dense-gemm`](../api/mctlass-example-dense-gemm.md) |
| `Arguments`, `initialize`, `run` | `gemm/device/maca_gemm_grouped_base.h` (grid from `host_problem_sizes`, 0-byte workspace) | [`api-mctlass-device-gemm`](../api/mctlass-device-gemm.md) |
| kernel selection | `gemm/kernel/maca_default_gemm_grouped.h`, `gemm/kernel/maca_default_group_gemm.h` | [`api-mctlass-gemm-kernel-catalog`](../api/mctlass-gemm-kernel-catalog.md) |
| threadblock MMA | `gemm/threadblock/maca_group_mma_multistage/maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h` | [`api-mctlass-threadblock-mma`](../api/mctlass-threadblock-mma.md) |
| epilogue | `epilogue/threadblock/maca_group_epilogue_direct_store/maca_group_epilogue_direct_store_fp16_and_bf16_tn_128x128x128.h` | [`api-mctlass-epilogue`](../api/mctlass-epilogue.md) |
| SDK frontend choice | `frontend_op/mctlass_splitk_parallel_gemm.h` (TN FP16/BF16 -> `GEMM_*_TN_128X128X128`) | `doc-mcoplib-gemm-tn-configure` |
| public repo locator | `include/mctlass/gemm/device/gemm_grouped.h` at `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` | [`lang-mctlass`](../languages/mctlass.md) |

Paths without a leading directory are under the installed SDK
`/opt/maca/include/mctlass` (MCTLASS 2.10.0). The public repo pin is lineage
only; compile against the installed headers. The API page carries the
mechanism walkthrough and the evidence that the dense wrappers fail or
no-op.

## Adaptation seams

| Seam | Where | Constraint |
|---|---|---|
| dtype | `run_dense_gemm<mctlass::half_t>` / `<mctlass::bfloat16_t>` | A/B/C are dtype-tied in this bundle. The device API has a separate `ElementC` parameter; a separate v20 campaign (external task record, not this bundle) used BF16 inputs with FP32 output. Recheck the output contract and epilogue specialization before changing C. |
| tile / warp / instruction | `DenseGemm` alias | 128x128x128 CTA, 64x64x128 warp, 16x16x16 MMA is the only dense-capable FP16/BF16 specialization in MCTLASS 2.10.0. A different tile selects the empty primary template; `assert_specialization` fails the build. Not a tuning knob. |
| epilogue | `LinearCombination<Element, 4, float, float>` and `Params(alpha, beta)` | `kCount=4` gives 64-bit stores; alpha/beta are runtime. A bias or activation epilogue requires a new epilogue type and a matching kernel specialization. |
| shape pre-check | `N%4==0` / `K%8==0` guard before allocation | Keep unless tails are retested. `can_implement()` always returns `kSuccess`; the authoring lab measured wrong tail columns at N=134 and a memory violation at N=127, and the same for K. M has no tile-multiple requirement. |
| benchmark | `bench_iters` (`argv[5]`), timing block after `initialize` | 5 warm-up calls, then `bench_iters` calls between one event pair on the default stream. Bench mode skips the O(M*N*K) CPU reference and prints `result=SKIP`. |

Layouts are fixed by the specialization (A `RowMajor`, B `ColumnMajor`, C
`RowMajor`). The grouped metadata arrays and `threadblock_count` are required
by the API but this specialization derives strides from the problem size;
they are stored, not read.

The v20 [campaign result](../../docs/kernelwiki-improvement-plan-2026-12.md)
compares BF16-in/FP32-out with the BF16-output path under a separate output
contract. The FP16/BF16 event-pair timings below belong to this template and
lack a recorded clock class or A/A control.

## Validation record

Run on 2026-12-04 on C500 physical GPU 5 (`CUDA_VISIBLE_DEVICES=5`, logical
0, mx-smi bus-id `0000:38:00.0`), MACA 3.8.2.6, MCTLASS 2.10.0, KMD 2.15.9,
mxcc 1.0.0 (890c70f3aa), no torch.

| Command | Observed |
|---|---|
| `./build.sh` | exit 0; `6 warnings generated when compiling for host`, no errors |
| `./tests/test_dense_gemm.py` | 8/8 pass, exit 0 |
| `fp16 128 128 128` / `bf16 128 128 128` | pass (`bf16 max_abs=8.01086e-05`) |
| `fp16 160 192 160` / `bf16 160 192 160` | pass (`fp16 max_abs=1.42232e-05`) |
| `fp16 256 256 256` | `max_abs=1.52215e-05`, `rmse=4.73522e-06`, `result=PASS` |
| `bf16 256 256 256` | `max_abs=0.000112534`, `rmse=3.74205e-05`, `result=PASS` |
| `fp16 128 134 128` | exit 6, `N%4==0 and K%8==0` message |
| `bf16 128 128 132` | exit 6, `N%4==0 and K%8==0` message |
| `fp16 4096 4096 4096 100` | `bench_ms=0.8428`, `gflops=163067.17` |
| `bf16 4096 4096 4096 100` | `bench_ms=1.6408`, `gflops=83765.27` |

A repeat benchmark measured FP16 `0.8403 ms / 163568.45 GFLOPS` and BF16
`1.6417 ms / 83716.95 GFLOPS`. The full console transcript and environment
block are in the template's `results.txt`; the compiler stderr is
`compile.log`; per-file SHA256 is in `PROVENANCE.yaml`.

## Limits

- One C500 host, MACA 3.8.2.6, MCTLASS 2.10.0. C550 and C600U are untested
  and not claimed.
- FP16/BF16, alpha=1, beta=0, single problem (`problem_count=1`) only.
  Multi-group scheduling, bias/activation, split-K and other layouts are not
  exercised.
- The benchmark covers one shape (4096^3), 100 iterations, default-stream
  event time. It is not a roofline analysis, and the observed ~2x FP16-vs-BF16
  gap is reported as measured, not explained.
- Bench mode prints `result=SKIP`; benchmark runs are not correctness
  evidence. Correctness evidence is the small-shape test suite.
- `arch::Sm80` is a template tag, not a MetaX chip identity. The kernel body
  uses MACA builtins.
- The shape guard is the caller's responsibility; `kSuccess` from
  `can_implement()` is not a correctness signal.
