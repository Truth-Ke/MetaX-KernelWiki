---
id: doc-mcoplib-dsv3-dense-gemms
title: mcoplib dsv3 dense BF16 GEMMs (fused-A and router)
source_category: repo-doc
chips: [c500, c550]
tags: [maca, metax, gemm, bf16, moe, api-contract, benchmark-suite, test]
url: https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/op/vllm/dsv3_fused_a_gemm.cu
retrieved_at: '2026-12-01'
repo: MetaX-MACA/mcoplib
repo_sha: 39511c53f37e309128284b5fd0097cbe3ee721de
local_path: /mnt2/kezengxiang/inference/kerenl/mcoplib/op/vllm/dsv3_fused_a_gemm.cu
description: "Pinned survey of mcoplib's two dense BF16 GEMM entry points: the small-M dsv3_fused_a_gemm projection kernel and the dsv3_router_gemm gating kernel, with build, test and benchmark evidence."
---

# mcoplib dsv3 dense BF16 GEMMs (fused-A and router)

Pinned at mcoplib `39511c53f37e309128284b5fd0097cbe3ee721de` (2026-11-23).
The operator manual's entries are sections 26 and 27 of
`docs/mcoplib算子说明书.md`; the web manual pages are
`docs/mcoplib Operator Manual (Web Version)/operators/059-dsv3_fused_a_gemm.html`
and `.../060-dsv3_router_gemm.html`.

Both kernels are dense BF16 products, but neither is a general GEMM: one is a
small-token projection with a fixed shape whitelist, the other is a decode
router with a fixed hidden/experts whitelist.

## dsv3_fused_a_gemm

Source: `op/vllm/dsv3_fused_a_gemm.cu`. Manual section 26.

Contract (host checks at `:844-980`):

- `mat_a` is `[N_token, H_in]` row-major BF16, `1 <= N_token <= 16`.
- `mat_b` is `[H_in, H_out]` column-major BF16 (`stride(0) == 1`,
  `stride(1) == H_in`). The square `[H_in, H_out]` view is not accepted.
- `output` is `[N_token, H_out]` packed row-major BF16.
- For `N_token > 1`, `mat_a.stride(0)` must be a multiple of 8 (16-byte rows).
- All three tensors must be 2-D on the same device.

Production shape whitelist (`DISPATCH_DSV3_SHAPE`, `:905-924` plus the explicit
128/384-tile branches at `:945-970`):

```text
(7168,1536) (7168,2112) (1536,2304) (1536,4608) (7168,3584) (768,7168)
(1536,1152) (7168,768) (7168,3216) (7168,4224) (6144,2624) (2048,2048)
(128,1536) (128,3072) (128,768) (384,7168)
```

Any other `(H_in, H_out)` raises `unsupported DSV3 fused-A GEMM shape`.
`VLLM_K3_BENCH_SHAPES` adds twelve bench-only shapes (eleven
`DISPATCH_DSV3_SHAPE` calls plus the separately guarded `(4224,7168)` branch);
the comment says they are not routed in production.

The kernel is a Hopper-style split-warp pipeline: loader warps issue
`cp.async`/`ldgsts_128` into a dynamic multi-stage shared-memory ring; compute
warps wait on mbarriers and run `ldmatrix` + `hmma_16_8_16_f32acc_bf16ab`
(`op/vllm/dsv3_fused_a_gemm.cu:67-503`). Almost every device helper is guarded by
`#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900`. The build adds
`--offload-arch=xcore1000 --offload-arch=xcore1008 --offload-arch=xcore1500
--offload-arch=xcore1600` (`CMakeLists.txt:288-310`), and `dsv3_fused_a_gemm.cu`
is in the `_C` extension source list (`CMakeLists.txt:235`). The separate
`op/sglang/csrc/gemm/dsv3_fused_a_gemm.cu` copy is not in the `sgl_kernel`
source list (`CMakeLists.txt:528-580`), so the vLLM `_C` path is the built one.

The manual claims C500/C550/C588/C600/C600U/C600UL for this operator. The
`C500 optimization guide` discusses this file as its case study of a
Hopper-style mbarrier pipeline, but contains no GEMM throughput number in that
case study.

Correctness evidence: `unit_test/test_dsv3_fused_a_gemm.py` exists, but it is a
contract/smoke test, not a numeric test. It covers all production shapes, token
counts 1/2/4/8/15/16, `enable_pdl` on/off, input modes (zeros/ones/randn/randint),
and rejection of invalid token counts, output shapes, input shapes, weight
shapes, dtypes and layouts. It never compares the output with a reference. The
benchmark runner `benchmark/runners/mcoplib_mxbenchmark_dsv3_fused_a_gemm_runners.py`
also returns `True, 0.0` after checking output shape/dtype/stride and running the
kernel (`:86-140`), not after a numeric comparison. No numerical result was found
in the snapshot.

Benchmark configuration: `benchmark/config/dsv3_fused_a_gemm.json` lists
`device_name ["MetaX C500", "MetaX C600-UL", "Metax C600-U"]`,
`num_tokens [1,2,4,8,16]`, `hd_in 128`, `hd_out 1536`, `enable_pdl [true,false]`,
`100` samples. No result file is stored.

## dsv3_router_gemm

Source: `op/vllm/moe/dsv3_router_gemm_entry.cu` (dispatch) and
`op/vllm/moe/dsv3_router_gemm_bf16_out.cu` (BF16-output kernel). Manual section
27.

Contract (host checks at `:116-160`):

- `mat_a` is `[num_tokens, hidden_dim]` BF16; `mat_b` is
  `[num_experts, hidden_dim]` BF16; `output` is
  `[num_tokens, num_experts]` BF16 or FP32. It computes `A @ B^T` directly.
- `1 <= num_tokens <= 16`.
- `hidden_dim` is 7168 or 6144; `num_experts` is 256 or 384, with 384 allowed
  only for `hidden_dim == 7168`.
- The kernel is an FMA reduction over K, one block per expert column; it uses
  `fma.rn.f32x2` and warp reductions, not tensor-core MMA
  (`dsv3_router_gemm_bf16_out.cu:34-100`).

The `_moe_C` extension source list includes both files
(`CMakeLists.txt:314-322`), so the router GEMM is built for MACA. The manual
claims C500/C550/C588/C600/C600U/C600UL.

Correctness evidence: `unit_test/test_dsv3_router_gemm.py` compares
`output.float()` with `torch.matmul(mat_a, mat_b.T).float()` using
`torch.testing.assert_close(atol=2e-2, rtol=2e-2)` (`:60-69`) for the shape list
`(tokens, experts, hidden)` = `(1,256,7168)`, `(2,256,7168)`, `(4,256,7168)`,
`(8,256,7168)`, `(16,256,7168)`, `(1,384,7168)`, `(8,384,7168)`,
`(16,384,7168)`, `(1,256,6144)`, `(8,256,6144)`, `(16,256,6144)`. The test
runner's default is `out_dtype=torch.float32`, and `test_all()` constructs every
case with fp32, so the BF16-output instantiation is not numerically covered by
this test file. Tests were read, not run, for this wiki.

Benchmark configuration: `benchmark/config/dsv3_router_gemm.json`. No result
file is stored.

## Related dense-ish mcoplib kernels

- `op/vllm/fp32_router_gemm.cu` + `fp32_router_gemm_entry.cu` is a BF16
  activation x FP32 weight -> FP32 router GEMM for the same `M<=32` regime. It
  is not a BF16 x BF16 product, so it is adjacent evidence, not a dense BF16
  variant.
- `op/vllm/quantization/gptq/q_gemm.cu` contains `gemm_bf16_q_bf16_cuda`, a
  BF16-activation times quantized-weight path, not a dense BF16 x BF16 GEMM.
- The sglang copies `op/sglang/csrc/gemm/dsv3_fused_a_gemm.cu` and
  `op/sglang/csrc/gemm/dsv3_router_gemm_*.cu` are not in the `sgl_kernel`
  source list; their declarations in `op/sglang/include/sgl_kernel_ops.h:388-389`
  are commented out.

## Limits

- No execution on C500/C550 was performed for this source page.
- The dsv3_fused_a_gemm unit test is metadata-only; a launch that produces
  wrong values would pass it. This is a correctness gap, not a passing result.
- The manual's chip list is a source-reported claim, and the manual has known
  stale entries (see `doc-mcoplib-operator-manual`). Verify the arch guards and
  raw PTX on the target SDK before trusting it.
- No throughput, latency or speedup number is recorded for either kernel.
