# McFlashInfer paged batch-decode attention template (C500, BF16)

A self-contained, runnable paged decode-attention operator on MetaX C500. It
computes one decode step for a batch of requests whose KV cache is stored in
fixed-size pages:

```text
o[b, h] = softmax(q[b, h] @ K_b^T * sm_scale) @ V_b
```

`K_b`/`V_b` are gathered from the page table and truncated to the request
length. GQA is handled by mapping query head `h` to KV head
`h // (num_qo_heads / num_kv_heads)`. The bundle contains the kernel sources,
host plan/run driver, pybind registration, torch reference, correctness and
negative tests, event-timed benchmark, build script and provenance. The kernel
math and generated configuration are unchanged; only the build wiring, host
driving, tests and benchmark are new.

## Source provenance

| Item | Value |
|---|---|
| Upstream repo | `MetaX-MACA/McFlashInfer` (Apache-2.0), pin `4d23f89fab846c48f40dc096a90fcb2b3ea3e006` |
| Local checkout | `/mnt2/kezengxiang/inference/kerenl/McFlashInfer` |
| JIT generator | `flashinfer/jit/attention/pytorch.py` (`gen_batch_decode_module` -> `gen_customize_batch_decode_module`) |
| JIT cache | `/root/.cache/flashinfer/80/generated/batch_decode_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_head_dim_qk_128_head_dim_vo_128_posenc_0_use_swa_False_use_logits_cap_False/` |
| Build flags | `/root/.cache/flashinfer/80/cached_ops/<same-uri>/build.ninja` |
| Toolchain | MACA 3.8.2.6, KMD 2.15.9, mxcc 1.0.0 (890c70f3aa), torch 2.10.0+metax3.8.2.2, Python 3.12.11, g++ 11.4.0 |
| Wiki page | `wiki/templates/operator-template-mcflashinfer-batch-decode.md` (`template-mcflashinfer-batch-decode`) |

`PROVENANCE.yaml` records the role, mode and SHA256 of every shipped file.

### Why the JIT path instead of the AOT path

The AOT translation units (`csrc/batch_decode.cu` + `csrc/batch_decode_config.inc`)
include generated headers that are gitignored and absent at the pin:

- `csrc/generated/dispatch.inc`
- `csrc/aot_default_additional_params.h`

Those headers are produced by the package build, not checked in, so the AOT
path cannot be compiled from the repository. The JIT path instead materializes
a complete fixed-config TU set in the cache. This template copies that set:

| File | Relation to the pinned repository |
|---|---|
| `src/batch_decode.cu` | byte-identical to `csrc/batch_decode.cu` |
| `src/batch_decode_jit_pybind.cu` | byte-identical to `csrc/batch_decode_jit_pybind.cu` |
| `src/batch_decode_kernel.cu` | rendered `csrc/batch_decode_kernel_inst.jinja` for this config |
| `src/batch_decode_config.inc` | rendered `csrc/batch_decode_customize_config.jinja` for this config |

The build uses the pinned checkout's `include/` and `csrc/` only. Its compiler
dependency files reference 51 headers under the pinned repo and zero headers
under the installed `flashinfer` package, so the result does not silently fall
back to the installed copy.

## Fixed configuration

| Parameter | Value |
|---|---|
| Batch size | 4 |
| Query heads / KV heads | 8 / 2 (GQA group size 4) |
| Head dim (QK = VO) | 128 |
| Page size | 16 |
| Sequence lengths | `[1, 17, 33, 64]` (page counts `[1, 2, 3, 4]`, last page partial) |
| dtype | BF16 Q/K/V/O, int32 page metadata |
| KV layout | NHD, `[num_pages, page_size, num_kv_heads, head_dim]` |
| `sm_scale` | `1 / sqrt(128)` |
| Pos encoding / sliding window / logits cap / ALiBi | none |
| Workspaces | 32 MiB float, 8 MiB int, 8 MiB pinned int |
| Plan | executed once before the benchmark and reused |

The generated module registers two operators in the extension namespace
`mcflashinfer_batch_decode_template`: `plan` and `run`. `runtime.py` wraps their
positional calling convention.

## File layout

```text
artifacts/templates/mcflashinfer-batch-decode/
  src/batch_decode.cu             host plan/run wrappers (JIT-generated)
  src/batch_decode_config.inc     fixed Params and dtypes (JIT-generated)
  src/batch_decode_jit_pybind.cu  TORCH_LIBRARY_FRAGMENT plan/run (JIT-generated)
  src/batch_decode_kernel.cu      explicit kernel instantiation (JIT-generated)
  build.sh                        cucc compile + c++ link -> build/<name>.so
  runtime.py                      load, workspace, plan, run argument wrapper
  reference.py                    torch paged-decode reference + input builder
  tests/test_batch_decode.py      positive + host negative, optional GPU fault
  bench/bench_batch_decode.py     warmup 10, burst 32, rep 20, A/A, JSON
  README.md                       this file
  results.txt                     exact build/test/bench output and environment
  PROVENANCE.yaml                 origin, license, mode, SHA256 per shipped file
```

`build/` is a build product and is not listed in provenance; `build.sh`
recreates it.

## Build, test, benchmark

```bash
cd artifacts/templates/mcflashinfer-batch-decode
./build.sh

CUDA_VISIBLE_DEVICES=6 python3 tests/test_batch_decode.py
CUDA_VISIBLE_DEVICES=6 python3 tests/test_batch_decode.py --gpu-fault   # optional, ~45 s

CUDA_VISIBLE_DEVICES=6 python3 bench/bench_batch_decode.py --json /tmp/final_bench.json
```

`build.sh` copies the cached `build.ninja` compile flags: `cucc` from
`/opt/maca/tools/cu-bridge/bin`, `-DUSE_MACA`,
`-gencode=arch=compute_80,code=sm_80`, `-std=c++17`, `-O3`,
`-DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_BF16`, `-D__FAST_HALF_CVT__`,
`-Xclang -menable-no-nans`, `-mllvm -metaxgpu-disable-bsm-offset=0`,
`-DTORCH_EXTENSION_NAME=mcflashinfer_batch_decode_template`,
`-DTORCH_API_INCLUDE_EXTENSION_H`, `-DPy_LIMITED_API=0x03090000`. The include
roots are repointed from the installed `flashinfer/data/{include,csrc}` to the
pinned checkout's `include/` and `csrc/`; `/opt/maca/include`, torch and Python
includes are added.

One link flag cannot be copied verbatim: the cached ninja line links
`-L$cuda_home/lib64 -lcudart`, but MACA 3.8.2.6 has no
`/opt/maca/tools/cu-bridge/lib64` and no `libcudart`. `build.sh` links the
actual runtime libraries instead (`-lmccompiler -lmcruntime`, the same libs the
installed AOT decode `.so` lists as `NEEDED`). This is build wiring only; no
source or kernel flag changes.

The test uses `max_abs <= 0.01` for BF16 output: one ulp near 1.0 is
`2^-7 = 0.0078125`, so the bound covers output rounding plus FP32
accumulation-order differences. It also checks the returned LSE against the
natural-log reference after converting the kernel's base-2 LSE with
`ln(2)`, with tolerance 0.01.

## Landing map

| Template artifact | McFlashInfer source | Role |
|---|---|---|
| `src/batch_decode.cu` | `csrc/batch_decode.cu` | host `BatchDecodeWithPagedKVCachePlan/Run`, workspace offsets |
| `src/batch_decode_config.inc` | `csrc/batch_decode_config.inc` (AOT, not used: requires absent generated headers) and `csrc/batch_decode_customize_config.jinja` (JIT, rendered) | fixed dtypes, `HEAD_DIM_QK/VO`, pos-encoding/SWA/logits flags, `Params` |
| `src/batch_decode_jit_pybind.cu` | `csrc/batch_decode_jit_pybind.cu` | `TORCH_LIBRARY_FRAGMENT(...).def("plan"/"run")` |
| `src/batch_decode_kernel.cu` | `csrc/batch_decode_kernel_inst.jinja` | explicit `BatchDecodeWithPagedKVCacheDispatched<128, ...>` instantiation |
| `build.sh` | `flashinfer/jit/attention/pytorch.py` + cached `build.ninja` | config URI and compile/link flags |
| `runtime.py` | `flashinfer/decode.py` (`BatchDecodeWithPagedKVCacheWrapper.plan/run`) | workspace sizes and positional call convention |
| `reference.py` | `src/test_batch_decode.cu`, `src/cpu_reference.h` | torch equivalent of the CPU reference |
| `tests/test_batch_decode.py` | `src/test_batch_decode.cu` | correctness and rejection checks |
| `bench/bench_batch_decode.py` | `src/bench_batch_decode.cu` | event-timed benchmark |
| kernel body | `include/flashinfer/attention/decode.cuh` | paged decode kernel and split-KV merge |

## Adaptation seams

- **dtype.** `DTypeQ/DTypeKV/DTypeO` are `maca_bfloat16` in
  `batch_decode_config.inc`. To switch to FP16, regenerate the config for
  `f16` (JIT URI `..._dtype_q_f16_...`) or edit those aliases, and keep
  `-DFLASHINFER_ENABLE_F16`; the fp32 partial buffers stay FP32. `sm_scale`
  remains shape-based.
- **head dim.** `HEAD_DIM_QK`, `HEAD_DIM_VO`, the `128` template argument in
  `batch_decode_kernel.cu`, and the JIT URI name must change together. This
  CUDA-core template requires `head_dim_qk == head_dim_vo` (checked at plan and
  run). The generator's cached AOT set covers 64/128/256 with `vo` equal to
  `qk`.
- **page size.** Passed at plan/run and read from the cache's
  `[num_pages, page_size, kv_heads, dim]` shape; the tensor and metadata must
  agree. No recompile is needed, but the plan must be rerun when the page table
  changes.
- **GQA.** `num_qo_heads / num_kv_heads` must be one of the dispatched group
  sizes `{1, 2, 3, 4, 8}` (`DISPATCH_GQA_GROUP_SIZE` in
  `include/flashinfer/utils.cuh`). The reference repeats each KV head
  `group_size` times.
- **workspace and plan.** Plan metadata lives in the int workspace and is
  consumed by every run; re-plan when batch size, page table, page size or
  dtype changes. The pinned wrapper uses the same 8 MiB int / pinned-int
  sizing. `enable_cuda_graph` is fixed to `false` here.
- **layout.** The kernel accepts `kv_layout_code` 0 (NHD) or 1 (HND); this
  template and its reference exercise NHD only.

## Validation record (2026-12-04, C500)

Commands and observed output are reproduced verbatim in `results.txt`.

- Build: `./build.sh` exit 0; `build/mcflashinfer_batch_decode_template.so`.
- Positive test: PASS. BF16 `max_abs = 0.00390625`,
  `mean_abs = 4.12947e-05`, LSE `max_abs = 9.53674e-07` after base-2 to
  natural-log conversion, no NaN/Inf. Shape B4/Hq8/Hkv2/D128/P16, seq
  `[1, 17, 33, 64]`.
- Negative (host): a K/V pair with different strides is rejected with
  `RuntimeError: k/v strides must be identical`.
- Negative (GPU, opt-in): `kv_indices[0] = INT32_MAX` faults with
  `mcErrorIllegalAddress` / `AcceleratorError: CUDA error: an illegal memory
  access was encountered`, child exit 1. This takes about 45 s because the
  fault disables the runtime in that process, so it is not in the default run.
- Benchmark: median `0.013656 ms` per run, min `0.013624 ms`, max
  `0.014408 ms`, mean `0.013713 ms`; A/A median `0.013684 ms`
  (`+0.21 %`). The timed unit is one raw `run` launch; plan is excluded.

## Limits

- Plain Python tests/benchmark; no gtest, Google Benchmark or nvbench.
- One fixed config (BF16, D=128, P=16, NHD, no SWA/logits cap). There is no
  AOT dispatch across dtypes/head dims in this bundle.
- CUDA-core template only: QK and VO head dims must be equal.
- The kernel does not validate page ids or `last_page_len`. Observed:
  `last_page_len = 0` returns zeros for that request without an error; a
  moderately out-of-range page id returns NaN; a very large page id faults.
  Callers must validate metadata themselves.
- NHD is the only layout covered by the reference and tests.
- No CUDA-graph capture (`enable_cuda_graph=false`) and no C550 run.
- Timing is launch-to-launch event time of the raw operator; it does not
  include plan time and is not a hardware-counter profile.

## Related

- `template-kernel-archetypes` — attention card and the template/landing
  conventions.
- `kernel-paged-attention`, `kernel-flash-attention` — paged attention
  background and variants.
- `technique-wave-reduction` — reduction pattern behind the decode kernel.
