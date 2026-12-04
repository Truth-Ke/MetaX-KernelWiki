---
id: template-mcflashinfer-batch-decode
title: "McFlashInfer paged decode attention operator template"
type: template
library: mcflashinfer
language: cuda-cpp
chips: [c500]
tags: [maca, metax, attention, paged-attention, flash-attention, cuda-cpp, jit]
template_path: artifacts/templates/mcflashinfer-batch-decode
source_repo: mcflashinfer
source_commit: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
source_paths:
  - csrc/batch_decode.cu
  - include/flashinfer/attention/decode.cuh
  - flashinfer/jit/attention/pytorch.py
validation:
  status: verified
  chip: c500
  device: "physical GPU 6 via CUDA_VISIBLE_DEVICES=6 (logical 0)"
  commands:
    - "cd artifacts/templates/mcflashinfer-batch-decode && ./build.sh"
    - "cd artifacts/templates/mcflashinfer-batch-decode && CUDA_VISIBLE_DEVICES=6 /opt/conda/bin/python tests/test_batch_decode.py"
    - "cd artifacts/templates/mcflashinfer-batch-decode && CUDA_VISIBLE_DEVICES=6 /opt/conda/bin/python tests/test_batch_decode.py --gpu-fault"
    - "cd artifacts/templates/mcflashinfer-batch-decode && CUDA_VISIBLE_DEVICES=6 /opt/conda/bin/python bench/bench_batch_decode.py --json /tmp/final_bench.json"
  results:
    - "build: exit 0, build/mcflashinfer_batch_decode_template.so produced"
    - "correctness: PASS, max_abs=0.00390625, mean_abs=4.12947e-05, lse_max_abs=9.53674e-07, no NaN/Inf (B4 Hq8 Hkv2 D128 P16, seq [1,17,33,64], bf16)"
    - "negative host: RuntimeError `k/v strides must be identical` for a v_cache with non-matching strides"
    - "negative gpu (opt-in): kv_indices[0]=INT32_MAX -> mcErrorIllegalAddress / AcceleratorError, child exit 1"
    - "benchmark: A median 0.013656 ms, min 0.013624 ms, max 0.014408 ms; A/A median 0.013684 ms (+0.21%); warmup 10, burst 32, rep 20"
  date: "2026-12-04"
evidence_basis:
  - "Build: ./build.sh exited 0 on C500 and produced build/mcflashinfer_batch_decode_template.so from the four JIT-generated sources; compiler dependency files reference 51 headers under the pinned McFlashInfer checkout and 0 under the installed flashinfer package."
  - "Correctness: tests/test_batch_decode.py PASS versus the torch reference, bf16 max_abs=0.00390625 (tolerance 0.01), mean_abs=4.12947e-05, base-2-to-natural lse max_abs=9.53674e-07, no NaN/Inf."
  - "Negative inputs: default host case rejects mismatched K/V strides with RuntimeError; opt-in INT32_MAX page id faults with mcErrorIllegalAddress (child exit 1). Observed limits: last_page_len=0 returns zeros for that request and a moderately out-of-range page id returns NaN without an error."
  - "Benchmark: bench/bench_batch_decode.py (warmup 10, burst 32, rep 20, CUDA events, plan excluded) measured median 0.013656 ms, min 0.013624 ms, max 0.014408 ms, A/A median 0.013684 ms (+0.21%) for B4/Hq8/Hkv2/D128/P16 bf16 NHD."
  - "Full logs and environment: artifacts/templates/mcflashinfer-batch-decode/results.txt; per-file SHA256: artifacts/templates/mcflashinfer-batch-decode/PROVENANCE.yaml."
related:
  - template-kernel-archetypes
  - kernel-paged-attention
  - kernel-flash-attention
  - technique-wave-reduction
sources:
  - repo-mcflashinfer-readme
  - sdk-maca-3-8-2-6
confidence: verified
---

# McFlashInfer paged decode attention operator template

A runnable, C500-verified paged batch-decode attention operator built from the
pinned `MetaX-MACA/McFlashInfer` sources at
`4d23f89fab846c48f40dc096a90fcb2b3ea3e006`. It computes one decode step

```text
o[b, h] = softmax(q[b, h] @ K_b^T * sm_scale) @ V_b
```

for a batch of requests whose KV cache is paged. `K_b`/`V_b` are gathered from
the page table and truncated to the request length; GQA maps query head `h` to
KV head `h // (num_qo_heads / num_kv_heads)`. The bundle keeps the kernel math
and fixed configuration unchanged and adds build wiring, a host plan/run
driver, pybind loading, a torch reference, tests, a benchmark and provenance.
The [kernel archetype cards](kernel-archetypes.md) (`template-kernel-archetypes`)
define the attention card this implementation exercises.

## When to use

Use this template when all of the following hold:

- One decode step, not prefill or MLA.
- Paged KV cache with `[num_pages, page_size, num_kv_heads, head_dim]` NHD
  layout and int32 page metadata.
- BF16 Q/K/V/O, head dim 128, page size 16, GQA group size 4, no sliding
  window, no logits cap, no positional encoding.
- C500 and the MACA 3.8.2.6 toolchain.

Do not use it unchanged for other dtypes, head dims, page sizes or GQA group
sizes; those require regenerating the fixed config and, for head dim, the
explicit template instantiation. The other archetype cards and the paged/flash
attention pages are the map for adapting the shape.

## Why the JIT path

The AOT path (`csrc/batch_decode.cu` plus `csrc/batch_decode_config.inc`)
includes `csrc/generated/dispatch.inc` and
`csrc/aot_default_additional_params.h`. Both are gitignored and absent at the
pin, so the AOT translation units do not compile from the repository. This
template uses the complete fixed-config translation units that the JIT
generator materializes in
`/root/.cache/flashinfer/80/generated/<uri>/`:

- `batch_decode.cu` and `batch_decode_jit_pybind.cu` are byte-identical to the
  pinned `csrc/` files.
- `batch_decode_kernel.cu` and `batch_decode_config.inc` are the rendered
  `batch_decode_kernel_inst.jinja` and `batch_decode_customize_config.jinja`
  for this config.

The build includes only the pinned checkout's `include/` and `csrc/` plus
`/opt/maca/include`, torch and Python. Compiler dependency files contain 51
headers under the pinned checkout and zero under the installed `flashinfer`
package.

## File layout

```text
artifacts/templates/mcflashinfer-batch-decode/
  src/batch_decode.cu             host plan/run wrappers (JIT-generated)
  src/batch_decode_config.inc     fixed dtypes/Params (JIT-generated)
  src/batch_decode_jit_pybind.cu  plan/run registration (JIT-generated)
  src/batch_decode_kernel.cu      kernel instantiation (JIT-generated)
  build.sh                        cucc compile + c++ link -> build/<name>.so
  runtime.py                      load, workspaces, plan/run call convention
  reference.py                    torch reference and input builder
  tests/test_batch_decode.py      positive, host negative, opt-in GPU fault
  bench/bench_batch_decode.py     warmup 10, burst 32, rep 20, A/A, JSON
  README.md                       usage and adaptation notes
  results.txt                     exact build/test/bench logs
  PROVENANCE.yaml                 origin, license, SHA256 per file
```

## Build, test, benchmark

```bash
cd artifacts/templates/mcflashinfer-batch-decode
./build.sh

CUDA_VISIBLE_DEVICES=6 python3 tests/test_batch_decode.py
CUDA_VISIBLE_DEVICES=6 python3 tests/test_batch_decode.py --gpu-fault
CUDA_VISIBLE_DEVICES=6 python3 bench/bench_batch_decode.py --json /tmp/final_bench.json
```

`build.sh` uses the cached `build.ninja` compile flags (`cucc`, `-DUSE_MACA`,
`-gencode=arch=compute_80,code=sm_80`, `-std=c++17`, `-O3`, FP16/BF16 defines,
`__FAST_HALF_CVT__`, `-menable-no-nans`,
`-metaxgpu-disable-bsm-offset=0`, the extension name and pybind defines) with
include roots repointed to the pinned checkout. The cached link line names a
nonexistent `cu-bridge/lib64` and `libcudart`; the script links the MACA
runtime libraries actually required (`libmccompiler`, `libmcruntime`) instead.
The module is loaded with `torch.ops.load_library`; the two operators are
`torch.ops.mcflashinfer_batch_decode_template.plan` and `.run`.

The test tolerance is `max_abs <= 0.01` for BF16 output (one ulp near 1.0 is
0.0078125), plus an LSE check after converting the kernel's base-2 LSE to
natural log with tolerance 0.01.

## Landing map

| Template artifact | McFlashInfer source | Role |
|---|---|---|
| `src/batch_decode.cu` | `csrc/batch_decode.cu` | host plan/run and workspace offsets |
| `src/batch_decode_config.inc` | `csrc/batch_decode_config.inc` (AOT, unused: requires absent generated headers) and `csrc/batch_decode_customize_config.jinja` (JIT, rendered) | fixed dtypes, head dims, variant and `Params` |
| `src/batch_decode_jit_pybind.cu` | `csrc/batch_decode_jit_pybind.cu` | `TORCH_LIBRARY_FRAGMENT` plan/run registration |
| `src/batch_decode_kernel.cu` | `csrc/batch_decode_kernel_inst.jinja` | explicit `BatchDecodeWithPagedKVCacheDispatched<128, ...>` |
| `build.sh` | `flashinfer/jit/attention/pytorch.py` + cached `build.ninja` | config URI and compile/link flags |
| `runtime.py` | `flashinfer/decode.py` wrapper | workspace sizes and positional call convention |
| `reference.py` | `src/test_batch_decode.cu`, `src/cpu_reference.h` | torch reference |
| `tests/test_batch_decode.py` | `src/test_batch_decode.cu` | correctness and rejection checks |
| `bench/bench_batch_decode.py` | `src/bench_batch_decode.cu` | event-timed benchmark |
| kernel body | `include/flashinfer/attention/decode.cuh` | paged decode kernel and split-KV merge |

## Adaptation seams

- **dtype.** Change `DTypeQ/DTypeKV/DTypeO` in `batch_decode_config.inc`
  (regenerate from the JIT generator for f16) and keep the matching
  `FLASHINFER_ENABLE_*` define. The partial-output buffers stay FP32.
- **head dim.** `HEAD_DIM_QK`, `HEAD_DIM_VO`, the `128` template argument in
  `batch_decode_kernel.cu` and the config URI must change together. This
  CUDA-core template requires equal QK/VO dims.
- **page size.** Runtime parameter read from the cache shape; no recompile, but
  re-plan when the page table changes.
- **GQA.** `num_qo_heads / num_kv_heads` must be in `{1, 2, 3, 4, 8}`
  (`DISPATCH_GQA_GROUP_SIZE`).
- **workspace and plan.** Plan metadata is stored in the int workspace and
  consumed by run; re-plan on batch, page-table, page-size or dtype changes.
  `enable_cuda_graph` is fixed false here.
- **layout.** The kernel accepts NHD (0) and HND (1); this template's reference
  and tests cover NHD only.

## Validation record (2026-12-04, C500)

Environment: MACA 3.8.2.6, KMD 2.15.9, mxcc 1.0.0 (890c70f3aa), torch
2.10.0+metax3.8.2.2, Python 3.12.11; physical GPU 6 via
`CUDA_VISIBLE_DEVICES=6` (logical 0).

- `./build.sh`: exit 0; produced
  `build/mcflashinfer_batch_decode_template.so`.
- `tests/test_batch_decode.py`: PASS. BF16 `max_abs = 0.00390625`,
  `mean_abs = 4.12947e-05`, LSE `max_abs = 9.53674e-07`, no NaN/Inf at B=4,
  Hq=8, Hkv=2, D=128, P=16, seq `[1, 17, 33, 64]`.
- Negative (host): mismatched K/V strides are rejected with
  `RuntimeError: k/v strides must be identical`.
- Negative (opt-in `--gpu-fault`): `kv_indices[0] = INT32_MAX` faults with
  `mcErrorIllegalAddress` / `AcceleratorError: CUDA error: an illegal memory
  access was encountered`, child exit 1. Wall time is about 45 s.
- `bench/bench_batch_decode.py`: median `0.013656 ms` per run, min
  `0.013624 ms`, max `0.014408 ms`, mean `0.013713 ms`; A/A median
  `0.013684 ms` (`+0.21 %`). Protocol: warmup 10, burst 32, rep 20, CUDA
  events, one raw `run` launch per timed unit, plan excluded.

Exact commands, raw logs and the full benchmark JSON are in
`artifacts/templates/mcflashinfer-batch-decode/results.txt`; per-file hashes
are in `PROVENANCE.yaml`.

## Limits

- Plain Python tests and benchmark; no gtest or nvbench.
- One fixed config; no AOT dispatch across dtypes or head dims.
- CUDA-core template: QK and VO head dims must be equal.
- The kernel does not validate page ids or `last_page_len`. Observed:
  `last_page_len = 0` returns zeros for that request, a moderately
  out-of-range page id returns NaN, and a very large page id faults. Callers
  must validate metadata.
- NHD only in the reference and tests; no CUDA graph; no C550 run.
- Timings are launch-to-launch operator time, not hardware-counter profiles.
