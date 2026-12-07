---
id: kernel-dense-gemm
title: "Dense GEMM (BF16/FP8)"
type: kernel
chips: [c500, c550]
tags:
  - maca
  - metax
  - gemm
  - mctlass
  - mctlass-base
  - mctlass-ex
  - device-gemm
  - template-programming
  - kernel-selection
  - shared-memory-tiling
  - software-pipeline
  - tile-scheduling
  - wave-mapping
  - split-k
  - roofline
  - benchmark-suite
  - test
  - mma
  - matrix-core
  - layout
  - bf16
  - fp16
  - fp32
  - tilelang
  - triton
  - mctriton
  - cuda-cpp
  - mctlass-cpp
confidence: source-reported
reproducibility: snippet
kernel_types: [gemm]
languages: [mctlass-cpp, tilelang, triton, cuda-cpp, python]
dtypes: [bf16, fp16, fp32, fp8-e4m3]
related:
  - kernel-grouped-gemm
  - kernel-quantization
  - kernel-moe
  - kernel-sampling
  - api-mctlass-device-gemm
  - template-mctlass-dense-gemm
  - api-mctlass-ex-scaled-gemm
  - kernel-mctlass-integration
  - pattern-split-k-accumulation-drift
  - pattern-silent-wrong-answer
sources:
  - exp-c500-dense-bf16-tflops
  - repo-tileops-readme
  - commit-tileops-metax-294267db590b
  - doc-tileops-dense-gemm-maca
  - repo-mctlass-readme-mx
  - sdk-maca-3-8-2-6
  - exp-c500-device-query
  - doc-mcoplib-operator-manual
  - doc-mcoplib-code-structure
  - doc-mcoplib-c500-optimization-guide
  - doc-mcoplib-c600-optimization-guide
  - doc-mcoplib-dsv3-dense-gemms
  - exp-c500-mctlass-base-gemm-mismatch
  - exp-c500-tilelang-bf16-gemm
  - exp-c500-mctriton-vector-add-matmul
  - repo-mcflashinfer-readme
  - repo-flashattn-readme
  - repo-tilekernels-readme
  - repo-flashmla-readme
  - repo-vllm-metax-python-api-ops
  - repo-vllm-metax-hc-prenorm
  - repo-flashmla-kernel-traits
  - repo-flashattn-kernel-traits
contracts:
  - contract_id: gemm-standalone-row-bf16
    operator: gemm
    operator_aliases: [dense gemm, bf16 tiled gemm]
    routes: [cuda-cpp]
    semantics: Multiply row-major A[M,K] and B[K,N], accumulate in FP32, round C once to BF16.
    match: {dtype: bf16, layout: row-major, accumulation: fp32, bias: false}
    fields:
      reference: FP32 matrix multiply with a single BF16 RNE cast.
    pending: [shape, tile, vector_alignment]
    boundary: Standalone round-10 contract. Library variants have their own layouts and evidence.
variants:
  - variant_id: dense-tileops-maca
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/gemm_maca.py
    code_sha256: 68cec066f56f219be4fd2698d5f5866efd8cfce62ace18d782f3bf789997c13c
    backend: maca
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "C = op(A) @ op(B); all four (trans_a, trans_b) layouts; A/B 2-D contiguous, same dtype"
        - "No TMA/WGMMA/mbarrier: T.Pipelined + T.gemm; M/N tails predicated, K tail zero-filled"
        - "Default 64x128x64, 1 stage, 256 threads; M<=32 -> block_n 32/stages 2; M<=64 -> block_n 64; 65..128 -> block_n 32; M>128 -> block_m 128; NT with k>n -> block_m 32, block_k 128, threads 128"
        - "One config only: autotune_configs returns the default, no tile sweep"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_gemm.py
      tolerance: "GEMMWorkload: fp16 atol=rtol=1e-3, bf16 1.6e-2; atol scaled by max(1, k/2048); tests read, not run"
      notes: "The only MACA-first dense GEMM in the corpus. Registered in GEMMFwdOp as gemm_maca, preferred_over gemm_tma/gemm_cp_async, refusal requires is_maca(). Only GEMMMACAKernel is wired: GemvMACAKernel and SmallBatchGEMMMACAKernel have no caller, and GemvMACAKernel.applies reads call.gemv_mode, which GEMMCall does not define."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_gemm.py (MACA branch compare_torch); no recorded result"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Default MACA selection by code inspection, not a preferred wiki selection. No recorded C500/C550 pass plus benchmark."
  - variant_id: dense-tileops-cp-async
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/gemm/dense.py
    code_sha256: cf8355495400f53c82fbdf120452ca582729d2608a64d1182a80621382dc552a
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "GEMMCpAsyncKernel: all four layouts; A/B 2-D; K*itemsize >= 4 bytes"
        - "block_k from {64,32,16}, preferring one that divides K; M/N tails use the epilogue guard"
        - "split_k > 1 requires exact M/N/K tiles and reduces fp32 slices"
        - "supported_archs [80,86,89,90]; generic fallback below gemm_maca and gemm_tma"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_gemm.py
        - tests/ops/test_family_dispatch.py
      tolerance: "same GEMMWorkload table; NVIDIA-arch tests; the MACA k-too-narrow selection test is in the MACA xfail prefix list"
      notes: "Not MACA-specific. On C500 it is available but loses to gemm_maca in selection. No MACA pass recorded."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_gemm.py; no recorded result"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Fallback only; do not select over gemm_maca on MACA."
  - variant_id: dense-tileops-sm90-tma
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/gemm/dense.py
    code_sha256: cf8355495400f53c82fbdf120452ca582729d2608a64d1182a80621382dc552a
    backend: cuda
    language: tilelang
    applicability:
      chips: [unknown]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "GEMMTMAKernel: supported_archs [90]; TMA + WGMMA + mbarrier"
        - "TMA innermost dimension must be a multiple of 8 elements for fp16/bf16"
        - "TMA epilogue needs (n*2)%16==0; native 64xN helper only for NT, block_m 64, block_k 64, 256%block_n!=0"
        - "All four layouts; structure flags select coop2/coop2s/coop2_splitk/coop2_swap/pingpong/simple/swap_ab"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_gemm.py
      tolerance: "same GEMMWorkload table; tests target SM90 and were not run here"
      notes: "Unavailable on C500 (arch 80). The MACA xfail list contains SM90-only dense tests; do not read those entries as gemm_maca failures."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_gemm.py; no recorded result"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "NVIDIA SM90 path. Do not select it for C500/C550; Sm90 is a template tag, not a MetaX chip."
  - variant_id: dense-mcoplib-dsv3-fused-a
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/dsv3_fused_a_gemm.cu
    code_sha256: 8951daacdf4b276c164b50c4f5c513e0f83750bcbb6777973db9dba33a9b8372
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [bf16]
      shape_constraints:
        - "A [T,K] BF16 row-major, 1<=T<=16; B [K,N] BF16 column-major (stride (1,K)); C [T,N] BF16 row-major"
        - "A row stride multiple of 8 for T>1; all 2-D on one device"
        - "Fixed (K,N) whitelist: (7168,1536), (7168,2112), (1536,2304), (1536,4608), (7168,3584), (768,7168), (1536,1152), (7168,768), (7168,3216), (7168,4224), (6144,2624), (2048,2048), (128,1536), (128,3072), (128,768), (384,7168)"
        - "Built into the vllm _C extension with --offload-arch=xcore1000/1008/1500/1600; the sglang copy is not in sgl_kernel sources"
    correctness:
      status: unverified
      test_sources:
        - unit_test/test_dsv3_fused_a_gemm.py
      tolerance: "no numeric comparison; metadata/reject tests only"
      notes: "unit_test/test_dsv3_fused_a_gemm.py checks shapes, dtypes, layouts and rejects; the benchmark runner returns True after a metadata check. Raw PTX is guarded by __CUDA_ARCH__ >= 900. The manual claims C500/C550; no numeric result was found."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/dsv3_fused_a_gemm.json and benchmark/runners/mcoplib_mxbenchmark_dsv3_fused_a_gemm_runners.py; no result file"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Small-M production projection only. Verify numerically before use; the test suite does not."
  - variant_id: dense-mcoplib-dsv3-router
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/moe/dsv3_router_gemm_bf16_out.cu
    code_sha256: 49a44443fc245a3eae9f280d2bdb4c20257adb74748f76cc75612d19ed1f818c
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [bf16]
      shape_constraints:
        - "A [T,K] BF16; B [E,K] BF16 row-major; C [T,E] BF16 or FP32; 1<=T<=16"
        - "K in {7168,6144}; E in {256,384}; E=384 only with K=7168"
        - "FMA reduction over K, one block per expert column; no tensor-core MMA"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_dsv3_router_gemm.py
      tolerance: "assert_close(atol=2e-2, rtol=2e-2) against torch.matmul; the test harness uses FP32 output, so BF16 output is not numerically covered"
      notes: "Tests read, not run. Built into the _moe_C extension."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/dsv3_router_gemm.json; no result file"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Narrow decode router GEMM, not a general dense GEMM."
  - variant_id: dense-mctlass-base-device-gemm
    repository: mctlass
    source_commit: 3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d
    code_path: include/mctlass/gemm/device/gemm.h
    code_sha256: 548e7e5e5158ac33c9c973dc47c47f5395ae59548d5ee5354cc3d1955cc0c05f
    backend: maca
    language: mctlass-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "template Gemm<ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, ...>; M,N,K runtime GemmCoord"
        - "Layouts, tile shapes, epilogue and ArchTag are compile-time; SplitKSerial needs workspace"
        - "Public snapshot is header-only with no tests/examples/CMake; the SDK adds Maca* specializations"
    correctness:
      status: failed
      test_sources:
        - exp-c500-mctlass-base-gemm-mismatch
      tolerance: "n/a: C[0,0] matched, other elements did not; max_abs 0.0554, rmse 0.0173"
      notes: "Lab used the SDK header: device::Gemm<half, RowMajor, ..., OpClassTensorOp, Sm80, 128x128x32, 64x64x32, 16x8x16> with LinearCombination<half,8,float,float>; can_implement=0, launch=0, incomplete output; -O2/-O3 constructor segfaulted."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: deprecated
      preferred_for: []
      supersedes: []
      notes: "Do not use as a Base dense GEMM on MACA. The SDK's generic MacaMmaTensorOp::operator() is empty and the primary MacaMmaMultistage is a no-op; only specific specializations exist."
  - variant_id: dense-mcflashinfer-triton-gemm
    repository: mcflashinfer
    source_commit: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
    code_path: flashinfer/triton/kernels/sm_constraint_gemm.py
    code_sha256: fec317385b5b16f7b75466148f60dee479d5aa0145ea2fd3189906edea6a4e1f
    backend: cuda
    language: triton
    applicability:
      chips: [unknown]
      dtypes: [bf16, fp16, fp8-e4m3]
      shape_constraints:
        - "flashinfer.triton.sm_constraint_gemm.gemm/gemm_persistent: C = alpha*(A @ B^T) + beta*C"
        - "A [M,K], B [K,N], C [M,N]; 2-D; A/B same dtype; out_dtype defaults to input dtype (fp8 -> bf16)"
        - "Persistent grid is min(num_sms, tiles); autotune 128x128x64, 3 stages, 4 warps"
        - "gemm_descriptor_persistent requires TMA/descriptor support; not a MACA path"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "none in the McFlashInfer snapshot; not run"
      notes: "Upstream FlashInfer Triton code; no MACA-specific branch and no test. The module is imported by flashinfer.triton.__init__, but no caller in the snapshot."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Portable Triton candidate only; test on C500 before use. No MACA evidence."
  - variant_id: dense-flashattn-fused-dense
    repository: flashattn
    source_commit: 8f279843ce18cb5c1c9e695267e28060d0b6273c
    code_path: csrc/fused_dense_lib/fused_dense_cuda.cu
    code_sha256: e26d482eaa4a499f9fb7f060da10f64a5728f59808be7dbf90c5a40014e17057
    backend: cuda
    language: cuda-cpp
    applicability:
      chips: [unknown]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "linear_act_forward: input [batch, in_features], weight [out_features, in_features], optional bias [out_features]; output [batch, out_features]"
        - "fp16/bf16; contiguous operands; dims <= 2M"
        - "calls cublasGemmEx/cublasLtMatmul; not a MetaX-authored kernel"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test in the MACA snapshot"
      notes: "setup.py builds only flash_attn_2_cuda from csrc/flash_attn/*; csrc/fused_dense_lib is not in ext_modules, so the Python fused_dense API has no built extension here. It is a cuBLAS/cuBLASLt wrapper."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Not a MACA kernel candidate; included to close the flashattn search."
correctness_status: partial
benchmark_status: measured-unverified
hardware_validation: source-reported
performance_claims:
  - chip: c500
    dtype: bf16
    shape: "M=512,N=512,K=512"
    metric: latency
    unit: ms
    statistic: median
    value: 0.0387
    source_id: exp-c500-tilelang-bf16-gemm
    evidence_level: measured
    maca_version: "3.8.2.6"
    compiler_version: "mxcc 1.0.0 (890c70f3aa)"
    driver_version: "KMD 2.15.9"
    baseline: "torch.matmul 0.0223 ms / 12.053 TFLOPS"
    benchmark_source: "artifacts/examples/tilelang/bf16_gemm_512/gemm_bf16_512.py"
    source_locator: "artifacts/examples/tilelang/bf16_gemm_512/run_bf16.log, median latency line"
  - chip: c500
    dtype: bf16
    shape: "M=512,N=512,K=512"
    metric: throughput
    unit: TFLOPS
    statistic: mean
    value: 6.944
    source_id: exp-c500-tilelang-bf16-gemm
    evidence_level: measured
    maca_version: "3.8.2.6"
    compiler_version: "mxcc 1.0.0 (890c70f3aa)"
    driver_version: "KMD 2.15.9"
    baseline: "torch.matmul 12.053 TFLOPS at 0.0223 ms; TileLang is 0.576x"
    benchmark_source: "artifacts/examples/tilelang/bf16_gemm_512/gemm_bf16_512.py"
    source_locator: "artifacts/examples/tilelang/bf16_gemm_512/run_bf16.log, TFLOPS line"
  - chip: c500
    dtype: bf16
    shape: "M=8192,N=8192,K=8192"
    metric: throughput
    unit: TFLOPS
    statistic: median
    value: 225.45
    source_id: exp-c500-dense-bf16-tflops
    evidence_level: measured
    maca_version: "3.8.2.6"
    compiler_version: "mxcc 1.0.0 (890c70f3aa)"
    driver_version: "KMD 2.15.9"
    baseline: "torch.mm with preallocated output; A/A 0.09%"
    benchmark_source: "artifacts/experiments/c500-dense-gemm/measure.py"
    source_locator: "artifacts/experiments/c500-dense-gemm/results.json, BF16 8192 row"
  - chip: c500
    dtype: fp16
    shape: "M=8192,N=8192,K=8192"
    metric: throughput
    unit: TFLOPS
    statistic: median
    value: 225.84
    source_id: exp-c500-dense-bf16-tflops
    evidence_level: measured
    maca_version: "3.8.2.6"
    compiler_version: "mxcc 1.0.0 (890c70f3aa)"
    driver_version: "KMD 2.15.9"
    baseline: "torch.mm with preallocated output; A/A 0.03%"
    benchmark_source: "artifacts/experiments/c500-dense-gemm/measure.py"
    source_locator: "artifacts/experiments/c500-dense-gemm/results.json, FP16 8192 row"
  - chip: c500
    dtype: bf16
    shape: "M=4096,N=4096,K=4096"
    metric: throughput
    unit: TFLOPS
    statistic: median
    value: 37.53
    source_id: exp-c500-dense-bf16-tflops
    evidence_level: measured
    maca_version: "3.8.2.6"
    compiler_version: "mxcc 1.0.0 (890c70f3aa)"
    driver_version: "KMD 2.15.9"
    baseline: "64x64x64 TileLang, 128 threads, 2 stages; A/A 0.04%"
    benchmark_source: "artifacts/experiments/c500-dense-gemm/measure.py"
    source_locator: "artifacts/experiments/c500-dense-gemm/results.json, BF16 4096 row"
  - chip: c500
    dtype: fp16
    shape: "M=4096,N=4096,K=4096"
    metric: throughput
    unit: TFLOPS
    statistic: median
    value: 37.34
    source_id: exp-c500-dense-bf16-tflops
    evidence_level: measured
    maca_version: "3.8.2.6"
    compiler_version: "mxcc 1.0.0 (890c70f3aa)"
    driver_version: "KMD 2.15.9"
    baseline: "64x64x64 TileLang, 128 threads, 2 stages; A/A 0.09%"
    benchmark_source: "artifacts/experiments/c500-dense-gemm/measure.py"
    source_locator: "artifacts/experiments/c500-dense-gemm/results.json, FP16 4096 row"
---

# Dense GEMM (BF16/FP8)

No dense BF16 GEMM in this corpus is verified preferred. The strongest
general-purpose candidate is TileOPs-Metax `GEMMFwdOp` → `GEMMMACAKernel`
(`dense-tileops-maca`): it is MACA-first, it is wired into the selector, and it
is preferred over both TMA and cp.async on a MACA device. Its in-repo tests were
not run for this page and no benchmark result exists, so it is `supported`, not
`preferred`.

The earlier measured dense BF16 GEMM on C500 is a one-shape TileLang
lab (512³), not a library kernel. The generic mcTlass Base `device::Gemm` is a
failure on C500, and mctlassEx `ScaledGEMM` has no BF16×BF16 path at all.

Quantized dense GEMM is out of scope here: W8A8/W8A16/W4A16/FP8 blockwise use
`api-mctlass-ex-scaled-gemm`. Masked and contiguous grouped GEMM use
`kernel-grouped-gemm` / `api-mctlass-ex-masked-grouped-gemm`.


## mcTlass dense GEMM template

Use the [runnable FP16/BF16 template](../templates/operator-template-mctlass-dense-gemm.md)
for the one-group `MacaGemmGrouped` route on the installed C500 SDK. Its host
driver and shape guards are ready to adapt. Use the
[API example](../api/mctlass-example-dense-gemm.md) for the dispatch and
instantiation details, and the
[standalone CUDA-C++ template](../templates/operator-template-standalone-bf16-training.md)
when writing a BF16 implementation outside mcTlass.

## C500 dense GEMM throughput

On a single C500 at 1125 MHz, the largest observed torch results were
225.45 TFLOPS for BF16 and 225.84 TFLOPS for FP16 at 8192³. The tested
64×64×64 TileLang implementation reached 37.53 BF16 and 37.34 FP16 TFLOPS
at 4096³. These are path- and protocol-specific measurements. See the
[full sweep](../../sources/experiments/exp-c500-dense-bf16-tflops.md) for
sizes, sampled correctness, clock readings and timing drift.

## Operator Contract

Dense GEMM computes one matrix product:

```text
C = op(A) @ op(B)
```

The corpus uses the `(trans_a, trans_b)` pair to name four layouts: NT
(`A` row-major, `B` stored `[N,K]`), NN, TN and TT. A kernel may fix NT
(mcoplib fused-A, McFlashInfer Triton) or expose all four (TileOPs, mcTlass
Base). Unless stated otherwise, inputs and output are BF16 or FP16, the
contraction accumulates in FP32, and `C` is the input dtype.

| Entry | Layout | A | B | C | Shape contract |
|---|---|---|---|---|---|
| TileOPs `GEMMFwdOp` / `GEMMMACAKernel` | NT/NN/TN/TT | `[M,K]` or `[K,M]` | `[N,K]` or `[K,N]` | `[M,N]` | positive M,N,K; M/N tails predicated; K tail zero-filled |
| TileOPs `GEMMCpAsyncKernel` | NT/NN/TN/TT | same | same | `[M,N]` | K must span one 4-byte load; `block_k` prefers a divisor of K |
| TileOPs `GEMMTMAKernel` | NT/NN/TN/TT | same | same | `[M,N]` | SM90 only; TMA innermost extent multiple of 8 elements |
| mcoplib `dsv3_fused_a_gemm` | NN | `[T,K]` BF16 row-major | `[K,N]` BF16 column-major | `[T,N]` BF16 | `1<=T<=16`; fixed `(K,N)` whitelist |
| mcoplib `dsv3_router_gemm` | NT | `[T,K]` BF16 | `[E,K]` BF16 | `[T,E]` BF16/FP32 | `1<=T<=16`; K 7168/6144; E 256/384 |
| mcTlass Base `device::Gemm` | row/column major | template | template | template | M,N,K runtime; everything else compile-time |
| McFlashInfer Triton `gemm` | NT | `[M,K]` | `[K,N]` | `[M,N]` | C = alpha·A·Bᵀ + beta·C; 2-D, same dtype |
| flashattn `fused_dense` | row-major linear | `[batch,in]` | `[out,in]` | `[batch,out]` | FP16/BF16; cuBLAS/cuBLASLt wrapper |

A layout flag names storage, not a hardware capability. In particular, the
TileOPs `trans_a`/`trans_b` flags are compile-time branches in the TileLang
program; they are not a runtime dispatch.

## Verbatim anchor

`src/tileops/_kernels/gemm_maca.py:88-99` at
`916221870e092fff9c2219ef7d15f2e52299e141`:

```python
T.clear(c_local)

for kk in T.Pipelined(T.ceildiv(k, block_k), num_stages=num_stages):
    k_start = kk * block_k
    if trans_a:
        for i, j in T.Parallel(block_k, block_m):
            a_shared[i, j] = T.if_then_else(
                (k_start + i < k) & (m_start + j < m),
                a[k_start + i, m_start + j],
                T.cast(0, dtype),
            )
```

This is the pipelined MACA body: `T.Pipelined` + `T.gemm`, with predicated
loads zero-filling the K tail. It does not prove performance or the selector
choice; those are separate claims below.

The eight repository variants live in the frontmatter ledger; use
`get_code.py --kernel kernel-dense-gemm --list-variants` for the ranked list.
The body below covers contracts and selection, not a second copy of that ledger.

### Lab candidates (not repo variants)

These are real C500 artifacts, but they have no repository commit in the seven
pinned repos, so they cannot carry a `source_commit` variant record. They are
kept here as lab evidence, not as library options.

| Lab | Artifact | Shape/dtype | Result | Source |
|---|---|---|---|---|
| TileLang BF16 GEMM | `artifacts/examples/tilelang/bf16_gemm_512/gemm_bf16_512.py` | 512×512×512 BF16, 64/64/64 tiles, 128 threads, 2 stages | PASS at rtol=atol=2e-2; max abs 0.125; 0.0387 ms; 6.944 TFLOPS; torch 0.0223 ms / 12.053 TFLOPS (0.576×) | `exp-c500-tilelang-bf16-gemm` |
| mcTriton FP16 matmul | `artifacts/examples/mctriton/vector_add_matmul/triton_lab.py` | 256×256×256 FP16, 32×32×32 tiles, 4 warps, 2 stages | PASS at rtol=atol=2e-2; max abs 0.03125; 0.02022 ms; LLIR contains `llvm.mxc.mma.f32.16x16x16f16` | `exp-c500-mctriton-vector-add-matmul` |

Both labs are one shape, one package version and one host. The TileLang script
is a derived scratch script (`PROVENANCE.yaml` `asset_mode: derived`,
`source_commit: ""`), and the mcTriton script is a reconstruction; neither is a
library implementation.

## Implementations

### TileOPs-Metax: the only MACA-first general dense GEMM

`GEMMFwdOp` (`src/tileops/_ops/gemm/gemm.py:50-123`) infers `M,N,K` from the
inputs and selects an in-tree implementation by the `(trans_a, trans_b)` flags
and the device. Its `kernel_types` map contains `gemm_maca`, `gemm_tma`,
`gemm_cp_async` and `gemv`. The selector (`src/tileops/_ops/op_base.py:681-736`)
filters by `supported_archs`, then `refusal`, then `preferred_over`;
`GEMMMACAKernel` declares `supported_archs [80,86,89,90]`,
`preferred_over {"gemm_tma","gemm_cp_async"}`, and a refusal that requires
`is_maca()`. C500 reports arch 80 (`exp-c500-device-query`), so `gemm_tma` and
`gemv` are unavailable and `gemm_maca` wins over the general `gemm_cp_async`
fallback. This is a code-path conclusion, not a recorded run.

`gemm_maca.py` is a 488-line TileLang file merged into `dev` by
`294267db590b1a459c769555707e29efa6a94d50`; `repo-tileops-readme` lists it as
one of only three wired MACA files. The body uses `T.Pipelined` + `T.gemm`, with
swizzled shared-memory tiles and predicated loads/stores. It deliberately avoids
`T.alloc_barrier`, TMA and WGMMA because MACA codegen does not lower the Hopper
mbarrier init.

Two important gaps:

- Only `GEMMMACAKernel` is registered. `GemvMACAKernel` and
  `SmallBatchGEMMMACAKernel` in the same file have no caller, and
  `GemvMACAKernel.applies` reads `call.gemv_mode`, a field `GEMMCall` does not
  define. M=1 and M=2 therefore run the general body.
- `autotune_configs` returns only the default config; there is no tile sweep on
  MACA.

### mcoplib: two small-M production GEMMs, one numerical test between them

`op/vllm/dsv3_fused_a_gemm.cu` is the DeepSeek-V3/Kimi-K3 A-projection kernel:
BF16 `[T,K]` by BF16 column-major `[K,N]`, `T<=16`, and a 16-shape whitelist.
It is built into the vLLM `_C` extension with xcore1000/1008/1500/1600
offload targets. The implementation is a Hopper-style loader/compute split-warp
pipeline using `cp.async`, mbarriers, `ldmatrix` and `hmma`, with most device
helpers guarded by `__CUDA_ARCH__ >= 900`. The unit test is metadata-only: it
never compares values. The benchmark runner's verification also returns
`True, 0.0` after a metadata check. The manual claims C500/C550, but no numeric
result exists in the snapshot.

`op/vllm/moe/dsv3_router_gemm_bf16_out.cu` is the MoE router GEMM: BF16
`[T,K]` by BF16 `[E,K]`, output `[T,E]` BF16 or FP32, `T<=16`, K 7168/6144, E
256/384. It is an FMA reduction over K, one block per expert column, not a
tensor-core MMA. It is built into `_moe_C`. Its unit test does compare against
`torch.matmul` at atol=rtol=2e-2, but the harness runs the FP32-output
instantiation; BF16 output is not numerically covered.

The `op/sglang` copies of both kernels are not in the `sgl_kernel` source list;
their declarations are commented out in `sgl_kernel_ops.h`. The built paths are
the vLLM `_C` and `_moe_C` extensions.

`op/vllm/fp32_router_gemm.cu` is adjacent, not a dense BF16 variant: BF16
activation times FP32 weight, FP32 output. The GPTQ/AWQ/Marlin/qserve paths are
quantized GEMMs and are covered by `kernel-quantization`.

### mcTlass: Base template is a failed C500 path

The public mcTlass snapshot is a 396-header, header-only template library with
no tests, examples, benchmark or CMake (`repo-mctlass-readme-mx`). Its
`gemm/device/gemm.h` exposes the 23-parameter `Gemm` template, but the installed
SDK is the compile-time truth: the SDK's generic `MacaMmaTensorOp::operator()`
is empty and the primary `MacaMmaMultistage` is a no-op; only specific
i8/W8A16/W4A16 specializations exist (`api-mctlass-device-gemm`).

The C500 lab compiled and launched
`device::Gemm<half, RowMajor, ..., OpClassTensorOp, Sm80, 128x128x32,
64x64x32, 16x8x16>` with a `LinearCombination` epilogue. `can_implement`
returned 0 (the success status), the launch returned 0, C[0,0] matched the
reference, and the rest of the output did not (max_abs 0.0554, rmse 0.0173). At
`-O2/-O3` the constructor segfaulted; the lab ran at `-O0`. This is a failure,
not a slow path. Treat `Status::kSuccess` as proof of nothing until the selected
specialization is known to be implemented.

### mctlassEx: quantized only

The installed Python package has `ScaledGEMM`, `MaskedGroupedGEMM`,
`ContinuousGroupedGEMM`, `FusedMoeGEMM` and `HcPrenormGEMM`; it has no dense
BF16 GEMM class. `ScaledGEMM.__call__` dispatches W8A8 int8/fp8, W8A16, W4A16
and FP8 blockwise, and falls through with no `else` for any other dtype
combination, so BF16×BF16 returns `None` without launching
(`api-mctlass-ex-scaled-gemm`). The C header
`/opt/maca/include/mctlassEx/mctlassEx.h` does expose
`mctlassExUniversalGemmBasic` (`:284`) and a BF16 datatype enum, and the wheel
binary links that C entry point (undefined symbol resolved from
`libmctlassEx.so`); the quantized `ScaledGEMM` branches call into the same C
layer (`ScaledGEMM.py:217-234`). But the installed package has no Python
wrapper for a BF16 dense GEMM, and no in-repo caller or test exercises it. It
is not a usable dense BF16 candidate at this layer.

### McFlashInfer: a portable Triton GEMM, not a MACA kernel

`flashinfer/triton/sm_constraint_gemm.py` exports `gemm`, `gemm_persistent` and
`gemm_descriptor_persistent`; each computes `C = alpha*(A @ B^T) + beta*C` with
`tl.dot`. `gemm` and `gemm_persistent` are ordinary Triton dense GEMMs;
`gemm_descriptor_persistent` needs TMA descriptors. The module is imported by
`flashinfer/triton/__init__.py`, but the snapshot has no tests and no
MACA-specific branch. It is a candidate for the mcTriton backend, not evidence
that the kernel runs on C500.

The rest of `flashinfer/gemm.py` is FP8 BMM and grouped/segment GEMM, not dense
BF16.

### flashattn, FlashMLA, TileKernels: no viable dense entry

- `flashattn` ships `csrc/fused_dense_lib/fused_dense_cuda.cu`, a cuBLAS /
  cuBLASLt wrapper for linear + bias + GELU/ReLU (FP16/BF16). It is not a
  MetaX-authored kernel, and `setup.py` builds only `flash_attn_2_cuda` from
  `csrc/flash_attn/*`; `csrc/fused_dense_lib` is not in `ext_modules`. The
  Python `flash_attn.ops.fused_dense` therefore has no built extension in this
  snapshot, and the snapshot has no test for this path.
- `FlashMLA` has no dense GEMM entry point; its GEMM-like code is inside the MLA
  attention kernels and its bundled mcTlass.
- `TileKernels-Metax` has no dense GEMM entry point. `T.gemm` appears only
  inside fused mHC norm kernels (`tile_kernels/mhc/norm_fn_kernel.py`), not as a
  standalone dense op.

## mcTlass consumer instantiations (dense)

Audit of dense (non-grouped) consumers at the five pinned repository commits.
"Instantiation" means either a C++ template instantiation of an mcTlass API or a
call into the mctlassEx Python API that selects a prebuilt C++ template inside
the installed wheel. Grouped and masked consumers are on `kernel-grouped-gemm`;
the API records are `api-mctlass-ex-scaled-gemm`,
`api-mctlass-ex-hc-prenorm-gemm`, `api-mctlass-device-gemm` and
`api-mctlass-default-gemm`. Paths are repo-relative unless absolute.

| Consumer (HEAD) | Call site | mcTlass API instantiated | Tree | Template arguments / runtime configuration | Built and reached at HEAD | MACA vs NVIDIA |
|---|---|---|---|---|---|---|
| vLLM-MetaX INT8 linear (W8A8 per-token x per-channel) | `vllm_metax/registry/linear_kernels/int8.py:34-65` (calls `:54`, `:64`); `vllm_metax/model_executor/layers/quantization/_python_api_ops.py:342-374` (call `:363-373`); custom-op registration `:390-400` | `mctlassEx.ScaledGEMM` -> `ScaledGEMM.__call__` (`mctlassEx/ScaledGEMM.py:182-236`) -> `mctlass_w8a8_scaled_mm_azp` (`:222-225`) | wheel (`mctlassExIn`) | No template arguments are exposed. A int8 `[M,K]` row-major; B int8 passed as `b.T.contiguous().T` (`_python_api_ops.py:366`); C bf16/fp16 `[M,N]`; FP32 a_scales `[M,1]`, b_scales `[N,1]`; epilogue bias, `azp_adj`, optional per-token `azp` (`:353-372`) | Not built from the repo. Runtime wheel `mctlassEx==0.1.1+metax3.10.1.3torch2.13` (`requirements/maca_private.txt:25`); import is guarded by `contextlib.suppress(ImportError)` (`_python_api_ops.py:23-32`). Live: `MctlassScaledMMLinearKernel` registered for `PlatformEnum.OOT`, `is_supported()` returns True unconditionally (`int8.py:27-33`, `:67-73`) | MACA-only wheel; no NVIDIA branch |
| vLLM-MetaX block-FP8 linear | `vllm_metax/registry/linear_kernels/fp8.py:119-144` (call `:136`); `_python_api_ops.py:404-445` (call `:429-444`); registered op `:461-465`; kernel-list patch `vllm_metax/patch/enhancement/quant_kernels/fp8_block_kernel.py:14-23` | `mctlassEx.ScaledGEMM` blockwise branch -> `mctlass_fp8_blockwise_gemm` (`ScaledGEMM.py:205-220`) | wheel (`mctlassExIn`) | No template arguments. A/B fp8_e4m3, C bf16; `group_size` 32 or 128; `is_blockwise=True, use_fp8=True, is_scale_a_1d=True, is_scale_b_1d=False, scale_a_layout="m-major", scale_b_layout="n-major"` (`_python_api_ops.py:426-444`). The wrapper re-transposes scales to k-major only on arch 80/86 (`ScaledGEMM.py:209-216`) | Runtime wheel as above. Gated by `MctlassFp8BlockScaledMMKernel.is_supported()` -> `current_platform.supports_fp8()` (`fp8.py:59-65`), i.e. `has_device_capability(89)` (`vllm_metax/platform.py:599-600`): C500/C550 are refused, C600U-class devices pass. Normal `register_linear_kernel` is commented out (`fp8.py:146-151`); the patch list is the live registration | MACA-only wheel; capability gate uses MACA's capability 89 |
| vLLM-MetaX C++ `_C` W8A8 scaled MM | `csrc/libtorch_stable/quantization/w8a8/cutlass/scaled_mm_c2x.cu:14-160` (instantiations `:53`, `:80`, `:109`, `:136`) and `:162-324` (instantiations `:214`, `:240`, `:274`, `:300`); dispatch `scaled_mm_entry.cu:41-50`, `:153-169`; schema/registration `csrc/libtorch_stable/torch_bindings.cpp:127-139`, `:809-810` | `mctlassGemmScale<ElementA,LayoutA,ElementB,LayoutB,ElementC,LayoutC,ElementCompute,ArchTag,FuseScale>` (SDK `frontend_op/mctlass_gemm_scale.h:39`) | SDK | `ElementA=int8_t` `RowMajor`; `ElementB=int8_t` `ColumnMajor`; `ElementC=maca_bfloat16` or `mctlass::half_t`, `RowMajor`; `ElementCompute=float`; `ArchTag=mctlass::arch::Sm80`; `FuseScale` is `ScaleAvBvBias`, `ScaleAvBv`, `ScaleAvBvBiasAzpPerTorken` or `ScaleAsBvBiasAzp`. No tile shape is a template parameter; the frontend selector chooses the kernel. Runtime `Arguments`: mode `kGemm`, `GemmCoord(m,n,k)`, `batch_count`, epilogue `{scale_a, scale_b, bias[, azp_adj, azp]}`, leading dims `m*k, n*k, m*n, m*n`, then `k, n, n, n` | Compiled only when `SCALED_MM_2X_ARCHS` (intersection of `7.5;8.0;8.7;8.9+PTX` with `CUDA_ARCHS`) is non-empty (`CMakeLists.txt:347-374`); registered as `torch.ops._C.cutlass_scaled_mm{,_azp}`. No in-tree caller: `_cutlass_ops.py:55,85` has no importer at HEAD, so the live vLLM path is the Python ScaledGEMM above | Built with MATLASS (`VLLM_CUTLASS_SRC_DIR=$MACA_PATH/include`, `CMakeLists.txt:269-280`), but the source is CUTLASS 2.x-derived and the arch gate is spelled in NVIDIA capabilities; whether MACA `cmake_maca` yields a non-empty `SCALED_MM_2X_ARCHS` is unverified here (no compiler in this container) |
| vLLM-MetaX HC pre-norm dense GEMM | `vllm_metax/models/deepseek_v41/metax/ops/mhc.py:94-150` (`splits` at `:113`, call at `:150`); `vllm_metax/utils/deep_gemm.py:644-668` (backend choice `:661`); deep_gemm `hyperconnection.py:485-498`, `:528-545`; `mctlassEx/HcPrenormGEMM.py:18-36` | `mctlassEx.HcPrenormGEMM` -> `mctlass_hc_prenorm_gemm` (`HcPrenormGEMM.py:35`) | wheel (`mctlassExIn`) | No template arguments. Computes `D = A @ B^T` in TF32 plus `sqr_sum = sum(A^2, -1)`; `num_splits` restricted to 1/4/16 by `compute_mhc_pre_num_splits` (`vllm_metax/model_executor/kernels/mhc/tilelang_kernels.py:56-61`) | Runtime wheel. Reached only when `_platform_supports_fp8()` is False: the wrapper passes `backend="torch"` at capability >= 8.9 and otherwise leaves deep_gemm's default `backend="mctlassEx"` (`deep_gemm.py:661`; `hyperconnection.py:528`). No numeric run on this host | MACA-only wheel; on C600U-class devices the call routes to torch |

### Dense paths that instantiate no mcTlass GEMM

- **mcoplib `op/vllm/*`**: zero `mctlass` or `cutlass` hits at HEAD. Its dense
  kernels (`fp32_router_gemm.cu`, `dsv3_fused_a_gemm.cu`, router GEMM) are
  hand-written and are covered above, not by mcTlass.
- **McFlashInfer**: no dense mcTlass path. `bmm_fp8` is a cuBLASLt wrapper
  (`csrc/bmm_fp8.cu:24-58`); the mcTlass composition in this fork is grouped
  (see `kernel-grouped-gemm`).
- **TileLang-Metax is not an mcTlass consumer.** At `d0232872`, dense
  `T.gemm` lowers through `maca.mma` -> `GemmMMA` -> `T.maca_mma` to
  `__builtin_mxc_mma_<suffix>` (`src/maca/codegen/codegen_maca.cc:2744-2822`);
  sparse `T.gemm_sp` emits the same builtin. `EmitPreamble_` never includes
  `gemm.h`; `gemm_sp.h` is included only under `enable_sparse_gemm_`
  (`codegen_maca.cc:741-743`), which is initialized false and never assigned
  (`src/maca/codegen/codegen_maca.h:149`). The dead headers cannot bind the
  codegen types: `gemm.h:15-17` defines `DispatchInstruction` only for
  `cute::half_t` (= `mctlass::half_t`), while codegen's `half_t` is `__half`;
  `gemm_sp.h`'s `DispatchType` accepts `mctlass::half_t`/`bfloat16_t` at
  `:116-122` and adds `unsigned char` -> `uint8_t` / `signed char` -> `int8_t`
  at `:124-130`. None of these is `__half`, so the int8/uint8 specializations do
  not close the gap. A successful TileLang build therefore says nothing about
  mcTlass health.
- **FlashMLA and flashattn**: no `mctlass::gemm`, `mctlass::arch` or
  `mctlass::layout` reference outside their vendored `csrc/mctlass` trees.
  Their `kernel_traits.h` uses mcTlass as a type/cute layer only:
  `mctlass::half_t`/`bfloat16_t`, `mctlass::Array`,
  `mctlass::NumericArrayConverter`, `mctlass::fast_tanh`, and the bundled
  `cute::MMA_Atom<MACA_16x16x16_F32F16F16F32>` family
  (FlashMLA `b246af19`: `csrc/flash_kernel/kernel_traits.h:11-33`;
  flashattn `8f279843`:
  `csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h:9-47`).
  A line-by-line read of 53 flashattn attention files (26 bwd/shared +
  27 fwd/split) finds zero `GemmGrouped`, `device::Gemm`, `mctlassEx` or
  `mctlass::gemm` use. The direct names are `mctlass::half_t`/
  `bfloat16_t` (`bwd_kernel/xcore1000/flash_bwd_kernel_hdim128_32x128.h:66,85`;
  `feature/dropout.h:56`), dtype conversion uses `CONVERT_TENSOR_TYPE` ->
  `mctlass::NumericArrayConverter`/`Array`
  (`csrc/flash_attn/utils/utils.h:496-500`), and softcap uses
  `mctlass::fast_tanh` (`utils.h:1917`). These are custom attention loops,
  not dense GEMM consumers.
  Each vendored tree is a CuTe-era mcTlass bundle, not public 2.20.2 and not
  SDK 3.8.2.6: FlashMLA has 548 files and flashattn 546, with the same
  151-file addition set (71 `cute/` + 80 `mctlass/`) that the public tree
  lacks, while public's MACA Base specializations are absent
  (`repo-flashmla-kernel-traits`, `repo-flashattn-kernel-traits`).
- **mcTlass Base `device::Gemm`**: no consumer in these five repositories at
  HEAD. The only Base device instantiation is McFlashInfer's grouped
  `device::GemmGrouped`; see `kernel-grouped-gemm`.

### Dense mechanism and invariants

- The Python rows (ScaledGEMM and HcPrenormGEMM) never expose `ArchTag` or
  tile shapes; the wheel's `mctlassExIn` binary selects them. Do not transfer
  mcoplib's `mctlassMoeGemm<...>` template arguments to these calls.
- The C++ row is the only in-repo dense template instantiation: eight
  `mctlassGemmScale<...>` specializations, four in `cutlass_scaled_mm_sm75`
  (bf16/fp16 x bias/no-bias) and four in `cutlass_scaled_mm_azp_sm75`
  (bf16/fp16 x azp/`azp_adj`-only). `ScaleAvBvBiasAzpPerTorken` requires a
  non-null `azp`; `ScaleAsBvBiasAzp` is selected when `azp` is absent, and the
  entry point fabricates a zero bias tensor because the epilogue still reads it
  (`scaled_mm_entry.cu:155-165`). `azp` and `azp_adj` are int32; bias dtype must
  equal output dtype.
- The C++ entry asserts `a.stride(1)==1`, `c.stride(1)==1`, `b.stride(0)==1`,
  16-byte alignment of `c.stride(0)` and `b.stride(1)`, and contiguous scales
  (`scaled_mm_entry.cu:120-132`). A wrong layout is rejected, not silently
  transposed.
- The vLLM INT8 entry has two alignment behaviors: the AZP wrapper asserts
  `b.shape[0] % 16 == 0` and `b.shape[1] % 16 == 0` (`_python_api_ops.py:992`);
  the plain `cutlass_scaled_mm` entry has no alignment assert. FP16 output is
  accepted (`:961`), while the recorded MACA consumers pass BF16; the upstream
  port record marks FP16 output as failed (`tests/upstream_test_ports.toml:300`).
- ScaledGEMM's W8A8 branch requires int8 A/B and bf16 C; any other dtype
  combination falls through all `elif` branches and returns `None` without a
  launch. The FP8 blockwise branch is gated on `type_c == "bfloat16"` and FP32
  scales; group_size must be 32 or 128 (`_python_api_ops.py:416-424`).
- The HC pre-norm call is a fused dense GEMM plus square-sum reduction, not a
  general GEMM contract; a `num_splits` outside the validated 1/4/16 buckets is
  rejected by the consumer.

### Dense boundary and failure modes

- The vLLM Python imports are optional: when the wheel is missing,
  `mctlass_moe_gemm`/`mctlass_scaled_gemm` stay `None` and the first call hits
  an assert (`_python_api_ops.py:56`, `:356`, `:428`) instead of falling back.
- The C++ `_C` W8A8 path is compiled conditionally but unreachable from this
  tree at HEAD; treat it as a legacy/upstream-compatible hook, not a live
  vLLM-MetaX path. `cutlass_scaled_mm_supports_block_fp8` is hard-coded false
  (`scaled_mm_entry.cu:36`), and `cutlass_group_gemm_supported` is false
  (`:38`). Its `enable_sm90_or_later`/`enable_sm90_only`/`enable_sm100_only`
  wrappers test NVIDIA `__CUDA_ARCH__` values
  (`csrc/libtorch_stable/cutlass_extensions/common.hpp:37-65`), so on MACA
  every wrapper body compiles empty.
- **`cutlass_scaled_mm_supports_fp8` advertises more than is built**
  (vLLM-MetaX `02de88f4`). With
  `ENABLE_SCALED_MM_C2X`, `torch.ops._C.cutlass_scaled_mm_supports_fp8` returns
  true for MACA capability 75-89 (`scaled_mm_entry.cu:28-32`). `common.cpp:3-10`
  forms that number as `major*10 + minor`, and C500 reports 8.0, i.e. 80
  (`exp-c500-device-query`). Yet both `*_sm75` functions fix
  `ElementA/ElementB = int8_t` (`scaled_mm_c2x.cu:33-34,181-182`), and all eight
  launches discard the returned `mctlass::Status`
  (`:75,101,131,157,235,261,295,321`); the in-tree test probes only capability 0
  (`tests/kernels/quantization/test_cutlass_scaled_mm.py:76`). This query is a
  different contract from `MacaPlatform.supports_fp8()` (capability 89,
  `vllm_metax/platform.py:599-600`) used by the Python block-FP8 kernel above.
  Whether `ENABLE_SCALED_MM_C2X` is defined
  in a MACA build is inferred from a non-empty `SCALED_MM_2X_ARCHS`
  (`CMakeLists.txt:347-357`), not verified.
- `fp8.py` still imports `register_linear_kernel` with `noqa: F401`
  (`fp8.py:17`) but the registration is commented out; only the
  `_POSSIBLE_FP8_BLOCK_KERNELS` patch installs the kernel. Removing that patch
  leaves block-FP8 linear unserved.
- On this host the installed wheel is `mctlassEx 0.1.1+metax3.8.2.2torch2.10`
  (site-packages metadata), not the requirements pin; `import mctlassEx` also
  failed here because `libtorch.so` was not on the loader path. Both are
  environment facts, not source facts.

### Dense evidence locators

- vLLM wheel call sites: `_python_api_ops.py:23-32`, `:342-374`, `:404-445`,
  `:390-400`, `:461-465`; `registry/linear_kernels/int8.py:27-73`;
  `registry/linear_kernels/fp8.py:31-65`, `:119-151`;
  `patch/enhancement/quant_kernels/fp8_block_kernel.py:14-23`.
- mctlassEx wheel: `/opt/conda/lib/python3.12/site-packages/mctlassEx/ScaledGEMM.py:182-236`,
  `HcPrenormGEMM.py:18-36`; pin in `requirements/maca_private.txt:25`.
- C++ SDK surface: `/opt/maca/include/mctlass/frontend_op/mctlass_gemm_scale.h:39`;
  consumer `csrc/libtorch_stable/quantization/w8a8/cutlass/scaled_mm_c2x.cu:14-324`;
  capability query `scaled_mm_entry.cu:28-32` and its only in-tree probe
  `tests/kernels/quantization/test_cutlass_scaled_mm.py:70-77`; build gate
  `CMakeLists.txt:347-374`; MATLASS swap `CMakeLists.txt:269-280`.
- Attention negative evidence: `FlashMLA/csrc/flash_kernel/kernel_traits.h:11-33`;
  `flashattn/csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h:9-47`;
  `flashattn/csrc/flash_attn/utils/utils.h:496-500,1917`.
- Source records: `repo-vllm-metax-python-api-ops`,
  `repo-vllm-metax-hc-prenorm`, `sdk-maca-3-8-2-6`.

## Constraints

**Layouts.** TileOPs and mcTlass Base expose all four storage layouts; mcoplib
fused-A is NN with B column-major; mcoplib router and McFlashInfer Triton are
NT. flashattn fused_dense is a row-major linear (weight `[out,in]`).

**Dtypes and accumulation.** TileOPs and TileLang labs accumulate BF16/FP16
products in FP32. mcoplib fused-A uses BF16 HMMA with FP32 accumulation.
mcoplib router accumulates in FP32 with FMA. mctlass Base is template-typed;
the failed lab used FP16. mctlassEx ScaledGEMM is quantized-input only.

**Shapes.** TileOPs general kernels accept positive M,N,K and predicate M/N
tails; the K tail is zero-filled. `GEMMCpAsyncKernel` needs K to span at least
one 4-byte load and prefers a `block_k` that divides K.
`GEMMTMAKernel` needs the TMA innermost extent to be a multiple of 8 elements
for FP16/BF16. mcoplib fused-A is restricted to `T<=16` and a fixed 16-shape
whitelist; mcoplib router is restricted to `T<=16`, K 7168/6144 and E 256/384.
McFlashInfer Triton has no explicit alignment check in the wrapper, but its
autotuned tile is 128×128×64.

**Hardware.** C500 reports arch 80, so the SM90 TMA kernel is unavailable and
the MACA kernel is selected. C550 is in the same XCORE 1.0 family and inherits
the C500 code path; no C550 dense-GEMM test or benchmark exists. No dense
variant here has C600U-specific code. `Sm80` and `Sm90` are CUTLASS-style
template tags, not MetaX chip names.

## Failure Modes

1. **Generic mcTlass Base `device::Gemm` can launch a no-op specialization.**
   The C500 lab produced incomplete output with `can_implement=0` and a
   successful launch; `Status::kSuccess` is not proof. `dense-mctlass-base-device-gemm`
   is `failed` and `deprecated`.

2. **mctlassEx `ScaledGEMM` is quantized-only.** BF16×BF16 falls through the
   dispatch and returns `None`; no kernel launches. The C header's
   `mctlassExUniversalGemmBasic` (`mctlassEx.h:284`) is linked by the wheel for
   the quantized paths, but it has no Python BF16 dense-GEMM wrapper and no
   in-repo caller or test.

3. **The TileOPs SM90 TMA kernel is not a C500 kernel.**
   `GEMMTMAKernel.supported_archs = [90]`; on arch 80 it is unavailable. The
   MACA xfail entries for `coop2_swap`, 192-wide and GEMV-boundary tests refer
   to SM90-only structures or `GemvKernel`, not to `GEMMMACAKernel`.

4. **The TileOPs MACA GEMV and small-batch classes are dead code.**
   They are not registered in `GEMMFwdOp`, and `GemvMACAKernel.applies` reads a
   `call.gemv_mode` field that `GEMMCall` does not define. M=1/M=2 still use the
   general 64×128 body.

5. **The mcoplib fused-A test does not check values.** It checks metadata,
   rejects invalid shapes/dtypes/layouts, and confirms the launch completes.
   The benchmark runner's verification is also metadata-only. A wrong numeric
   result would pass both.

6. **The mcoplib fused-A kernel is shape-specialized and arch-guarded.** Only
   the 16 whitelisted `(K,N)` pairs are accepted; `T<=16`; B must be
   column-major; A rows must be 8-element aligned for `T>1`. Most device helpers
   are compiled out below `__CUDA_ARCH__ 900`; verify the target's arch macro and
   PTX lowering before trusting the manual's C500/C550 claim.

7. **The mcoplib router GEMM is a narrow FMA kernel.** It is not tensor-core
   and not a general dense GEMM. The numeric test covers FP32 output; the BF16
   output instantiation is not covered.

8. **The TileLang 512³ lab is one shape.** It passes only at 512×512×512 with a
   64/64/64 tile, one installed wheel and one host. It is 0.576× a single
   `torch.matmul` measurement, not a peak claim.

9. **The mcTriton lab is one FP16 shape and a reconstruction.** It proves the
   MACA backend lowers `tl.dot` to `llvm.mxc.mma`, not that a BF16 library GEMM
   is fast or correct.

10. **The flashattn fused_dense path is a vendor-BLAS wrapper, and it is not
    built.** It calls `cublasGemmEx`/`cublasLtMatmul` and
    `csrc/fused_dense_lib` is absent from `ext_modules`; it is not a MetaX
    kernel candidate.

11. **The McFlashInfer Triton GEMM has no MACA test.** It is upstream Triton
    code with no MACA branch; the mcTriton backend may or may not compile and
    pass it at the target shapes.

12. **No dense variant has a recorded correctness-plus-benchmark pair.**
    The in-repo tests were read, not run, and the benchmark harnesses have no
    stored results.

## Selection Guidance

1. **General dense BF16/FP16 on C500/C550: start with TileOPs
   `GEMMFwdOp`.** On a MACA device it should select `gemm_maca` by the pinned
   selector rules. Confirm the built entry is `GEMMMACAKernel` (not
   `GEMMTMAKernel`/`GEMMCpAsyncKernel`), then run `tests/ops/test_gemm.py` at
   the target shapes and `benchmarks/ops/bench_gemm.py` on the target. This is
   the only candidate with a MACA-first body and an in-repo test/benchmark
   harness.

2. **If `gemm_maca` refuses or fails, use the cp.async fallback only after
   testing it.** `dense-tileops-cp-async` is the general implementation below
   `gemm_maca`; it is not MACA-specific.

3. **Do not select the SM90 TMA kernel for C500/C550.**
   `dense-tileops-sm90-tma` is for NVIDIA SM90 shapes only.

4. **For `T<=16` DeepSeek-V3/Kimi-K3 projections, consider
   `dsv3_fused_a_gemm` only after a numeric check.** It is the only
   shape-specialized mcoplib dense BF16 kernel for those `(K,N)` pairs, but its
   unit test and benchmark verification are metadata-only. Compare it with
   `A @ B` at the exact shape, layout and target.

5. **For `T<=16` router/gating logits, `dsv3_router_gemm` is the narrow
   option.** It has a numerical FP32-output test at 2e-2; verify the BF16-output
   path if that is what the model consumes.

6. **For quantized GEMM, leave this page.** W8A8/W8A16/W4A16/FP8 paths are
   `mctlassEx.ScaledGEMM` and the mcoplib quantization kernels; see
   `kernel-quantization`. `ScaledGEMM` is not a dense BF16 GEMM.

7. **For a portable Triton experiment, McFlashInfer
   `flashinfer.triton.sm_constraint_gemm.gemm` is the only dense Triton entry
   found.** It has no MACA test; treat it as a lab candidate.

8. **Do not use mcTlass Base `device::Gemm` as a reference.** It is the known
   no-op path; use a consumer-vetted kernel or mctlassEx for the quantized
   APIs.

9. **Promotion rule.** A variant becomes `preferred` only after a recorded
   C500/C550 pass at the target shapes (numeric comparison, not metadata) and a
   recorded benchmark against a relevant baseline. No candidate has both.

## Correctness

| Variant | Evidence | Status |
|---|---|---|
| `dense-tileops-maca` | `tests/ops/test_gemm.py` builds `GEMMFwdOp` with no target override; on MACA it should select `gemm_maca`. Tests read, not run. | partial |
| `dense-tileops-cp-async` | Same test file plus `tests/ops/test_family_dispatch.py`; not MACA-specific; the MACA k-too-narrow test is xfailed. | partial |
| `dense-tileops-sm90-tma` | Same test file; SM90 tests only. Unavailable on arch 80. | partial |
| `dense-mcoplib-dsv3-fused-a` | Metadata/reject test only; no numeric comparison. | unverified |
| `dense-mcoplib-dsv3-router` | `assert_close` 2e-2 against `torch.matmul`; FP32 output only; tests read, not run. | partial |
| `dense-mctlass-base-device-gemm` | C500 lab: incomplete output, max_abs 0.0554, rmse 0.0173. | failed |
| `dense-mcflashinfer-triton-gemm` | No test in the snapshot. | unverified |
| `dense-flashattn-fused-dense` | No test in the snapshot; extension not built. | unverified |

The TileLang 512³ lab passed `torch.testing.assert_close(rtol=2e-2,
atol=2e-2)` with max_abs 0.125. The mcTriton 256³ FP16 lab passed the same
tolerance with max_abs 0.03125. Both are single-shape lab checks.

The `tests/xfail_whitelist.py` allowlist is the only in-repo record of a MACA
run (2026-11-12, device reports sm80). It lists failures for SM90-only dense
tests and `GemvKernel` boundary tests; it does not list the BF16 smoke row. The
allowlist records failures only, so absence is weak evidence, not a pass.

No repo variant test was executed on a device for this page; the two lab
results above are prior recorded runs.

## Performance

### C500 torch and TileLang sweep (2026-12-05)

On one C500 at 1125 MHz, `torch.mm` with a preallocated output reached
225.45 BF16 and 225.84 FP16 TFLOPS at 8192³. The 64×64×64 TileLang kernel
reached 37.53 BF16 and 37.34 FP16 TFLOPS at 4096³. The mcTlass dense template
measured 163.07 FP16 and 83.77 BF16 TFLOPS at 4096³ with its recorded
event-pair benchmark. These are path- and protocol-specific measurements; see
[the sweep](../../sources/experiments/exp-c500-dense-bf16-tflops.md) and the
[mcTlass template](../templates/operator-template-mctlass-dense-gemm.md) for
the exact commands, clock readings, A/A controls and timing drift.

### Earlier TileLang 512³ lab

The earlier TileLang 512³ lab measured:

- median 0.0387 ms = 6.944 TFLOPS (mean), one shape, tile 64/64/64, 128
  threads, 2 stages;
- `torch.matmul` on the same shape: 0.0223 ms = 12.053 TFLOPS, so the TileLang
  kernel is 0.576×;
- the generated kernel contains 0 `memcpy_async` and 2
  `__builtin_mxc_mma_16x16x16bf16`; the explicit single-barrier
  `maca_async_copy` variant passed and emitted one `memcpy_async`;
- `alloc_maca_barrier(2)` with two barriers crashed with SIGFPE.

The mcTriton 256³ FP16 lab measured 0.02022 ms (median, inferred 32×32×32,
4 warps, 2 stages) and 0.03125 max abs; a reconstruction measured 0.01997 ms at
`num_stages=2` and ~0.01894 ms at the build default 3. It is FP16, not BF16, and
does not measure a library kernel.

Apart from the mcTlass template above, no TileOPs, mcoplib, mcTlass,
McFlashInfer or flashattn **variant** has a recorded benchmark result in this
snapshot. The harnesses exist:

- TileOPs `benchmarks/ops/bench_gemm.py` has a MACA branch that runs
  `bench.Runner(op, case).compare_torch()`.
- mcoplib has `benchmark/config/dsv3_fused_a_gemm.json`,
  `benchmark/config/dsv3_router_gemm.json` and corresponding runners; the
  fused-A runner's verification is metadata-only.
- The flashattn and McFlashInfer snapshots have no dense-GEMM benchmark.

The C500 optimization guide's `dsv3_fused_a_gemm` case study describes the
pipeline but gives no throughput figure. The C600-U guide's case studies are
not dense-GEMM numbers. Do not borrow either for this page.

## Hardware Applicability

**C500.** The selected TileOPs MACA kernel and both mcoplib dsv3 kernels are
built for C500 (arch 80, xcore1000). The TileLang lab and the mctlass negative
lab ran on C500. The SM90 TMA kernel is unavailable.

**C550.** C550 is the same XCORE 1.0 family and inherits the C500 code paths and
constraints. No C550 host was available for this wiki; the mcoplib manual and
the family relationship are the only C550 evidence. Do not present C550 as
verified.

**C600U.** No dense variant here has C600U-specific code or a C600U benchmark.
The mcoplib manual's chip list is source-reported and has known stale entries;
the generic xcore1500/1600 offload targets are not a C600U dense-GEMM test.

**Arch tags.** `mctlass::arch::Sm80` and `Sm90` are CUTLASS-style template tags,
not MetaX chips. Do not map `Sm80` to C500 or `Sm90` to C600.

## Evidence

- `repo-tileops-readme` — `gemm_maca.py` is one of only three wired MACA files;
  the MACA strategy and the orphaned MACA files are inventoried there.
- `commit-tileops-metax-294267db590b` — the upstream-to-dev merge that brings
  `gemm_maca.py` into the tree (488-line first-parent addition).
- `doc-tileops-dense-gemm-maca` — pinned code survey of the TileOPs dense
  kernels, selector wiring, tests, benchmark harness and xfail allowlist.
- `repo-mctlass-readme-mx` — public mcTlass is a 396-header, one-commit,
  test-free snapshot; the SDK is the compile-time truth.
- `sdk-maca-3-8-2-6` — installed MCTLASS 2.10.0 / mctlassEx 0.1.1 headers and
  the package versions behind the mcTlass and mctlassEx claims.
- `exp-c500-device-query` — the runtime query that reports C500 architecture 80
  (and the compatibility properties behind the selector example).
- `doc-mcoplib-operator-manual` — operator contracts and declared chip lists;
  explicitly not proof of implementation behavior.
- `doc-mcoplib-code-structure` — mcoplib builds against `$MACA_PATH/include`,
  which is why the SDK mcTlass headers matter.
- `doc-mcoplib-c500-optimization-guide` — the `dsv3_fused_a_gemm` pipeline case
  study; no throughput number.
- `doc-mcoplib-dsv3-dense-gemms` — pinned survey of the two mcoplib dense BF16
  kernels, build targets, tests and benchmark configs.
- `exp-c500-mctlass-base-gemm-mismatch` — the negative C500 lab for the generic
  mcTlass `device::Gemm`.
- `exp-c500-tilelang-bf16-gemm` — the earlier single-shape C500 BF16 dense GEMM
  (512³), with the cold-cache latency and throughput.
- `exp-c500-mctriton-vector-add-matmul` — the FP16 256³ Triton lab and the
  `llvm.mxc.mma` lowering evidence.
- `repo-mcflashinfer-readme` — McFlashInfer snapshot limits (single commit,
  unwired tests, fallbacks); it does not claim a dense GEMM.
- `repo-flashattn-readme` — flashattn ships fused_dense but has no tests; the
  build and the cuBLAS wrapper are the limiting evidence.
- `repo-tilekernels-readme` — TileKernels is NVIDIA-oriented and has no
  validated MACA path.
- `repo-flashmla-readme` — FlashMLA is an MLA attention implementation with no
  dense GEMM entry.

## Open Questions

See `pattern-silent-no-launch` (empty/no-op Base specialization, arch-gated
paths) and `pattern-arch-gated-kernel` before treating any candidate as runnable.

- Does `gemm_maca` pass the BF16 smoke and full test rows on C500 and C550? The
  in-repo tests and the MACA allowlist suggest the suite runs, but no log is
  stored.
- Do the mcoplib dsv3 kernels produce numerically correct output on C500? The
  fused-A test is metadata-only; the router test covers FP32 output only.
- Is the `__CUDA_ARCH__ >= 900` guard active or bypassed in the MACA
  xcore1000/1500 builds? The manual claims support; the code guards raw Hopper
  PTX.
- Does the McFlashInfer Triton GEMM compile and pass on the installed mcTriton
  backend? No test exists in the snapshot.
- What tile/config wins on C500 for the general TileOPs kernel? The MACA path
  has a single default config and no tile sweep; a benchmark would decide it.
