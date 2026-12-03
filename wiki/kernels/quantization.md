---
id: kernel-quantization
title: Quantization and low-precision GEMM on MACA
type: kernel
chips: [c500, c550, c600u]
tags:
  - maca
  - metax
  - quantization
  - dequantization
  - w8a8
  - w4a16
  - w4a8
  - awq
  - gptq
  - marlin
  - per-token
  - per-group
  - block-scale
  - fine-grained-quantization
  - per-token-quantization
  - weight-only-quantization
  - pack-unpack
  - mctlass-ex
  - gemm
  - benchmark-suite
  - test
confidence: source-reported
reproducibility: snippet
kernel_types: [quantization, dequantization, gemm, scaled-gemm]
languages: [cuda-cpp, tilelang, mctlass-cpp]
dtypes: [int4, int8, fp8-e4m3, fp16, bf16, fp32]
related: [kernel-moe, kernel-grouped-gemm, kernel-rmsnorm, kernel-activation, kernel-mctlass-integration, pattern-split-k-accumulation-drift]
version_sensitive: vs-mcoplib-0.4.10-runtime
sources:
  - doc-mcoplib-operator-manual
  - doc-mcoplib-gemm-tn-configure
  - doc-mcoplib-c600-optimization-guide
  - repo-mcoplib-readme
  - repo-tileops-readme
  - sdk-maca-3-8-2-6
  - commit-mcoplib-3fbf94c69db8
  - commit-tileops-metax-5191c0945522
  - repo-vllm-metax-python-api-ops
variants:
  - variant_id: quant-mcoplib-gptq-marlin
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/gptq_marlin.cu
    code_sha256: b503571a3fc1d65b64f1c805cfa9a3027f115636570398031aaa8c85b59c941f
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [bf16, fp16, int4, int8]
      shape_constraints:
        - "a [size_m, size_k]; b_q_weight packed; output [size_m, size_n]; num_bits 4 or 8"
        - "size_k % tile_size == 0; size_m < FULL_M_BLOCK or size_m % FULL_M_BLOCK == 0"
        - "b_scales rank 2 with size_n columns; g_idx/perm either empty or size_k; workspace size checked"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_gptq_marlin_gemm.py
      tolerance: "error_ave < 0.05 against x_fp16 @ w_ref; the cosine assertion is commented out"
      notes: "Single shape m=64, k=2048, n=7168, 4-bit, group 64, bf16. Built only when ENABLE_BUILD_GPTQ_MARLIN_OP=1."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "no gptq_marlin_gemm config; benchmark/config/gptq_gemm.json is the different GPTQ kernel"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Opt-in build; confirm ENABLE_BUILD_GPTQ_MARLIN_OP before relying on it."
  - variant_id: quant-mcoplib-gptq-qgemm
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/quantization/gptq/q_gemm.cu
    code_sha256: c14352f92dfe82d26bf11587f450802ce3e4b8158da95be20e54a1b0cfcd3ca7
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, int4, int8]
      shape_constraints:
        - "GPTQ bits 2, 3, 4, 8; group_size a power of two; exllama and v2 formats"
        - "size_n divisible by 16; size_k divisible by 32; m validated by the launch"
        - "custom Hgemm templates plus MCBLAS helpers"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_op_vllm_gptq_gemm.py
        - unit_test/test_vllm_gptq_gemm.py
      tolerance: "cosine >= 0.99999, computed in CPU FP64 against dtype-rounded dequantized weights"
      notes: "Covers bits x dtype x exllama x v2 x group_size x (k,n,m); tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/gptq_gemm.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Strongest numerical test in the mcoplib quantization family."
  - variant_id: quant-mcoplib-awq
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/quantization/awq/gemm_kernels.cu
    code_sha256: f2450fe87eef965d09eb9cf5837c9837836e14ce2f52869b1be737b4d5c1136a
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, int4]
      shape_constraints:
        - "awq_gemm(in_feats, kernel, scaling_factors, zeros, split_k_iters, out)"
        - "size_n divisible by 16; size_k divisible by 32"
        - "awq_dequantize supports fp16 and bf16 scales; awq_to_gptq_4bit repacks"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no AWQ unit test in unit_test/"
      notes: "Only benchmark configs exist. Do not infer correctness from the GPTQ tests."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/awq_gemm.json, awq_dequantize.json, awq_to_gptq_4bit.json, mx_awq_dequantize.json"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Real code and benchmarks, but no correctness test."
  - variant_id: quant-mcoplib-fp8-pertoken
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/quantization/w8a8/fp8/per_token_group_quant.cu
    code_sha256: 41115b833cdc675abf3048bb7b69e49bdc607e940f5c3b96a8ab8d0a781e87b3
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550, c600u]
      dtypes: [bf16, fp16, fp8-e4m3]
      shape_constraints:
        - "input and output_q contiguous; input.numel() % group_size == 0"
        - "output_s rank 2; group_size 64 or 128; eps, min_8bit, max_8bit"
        - "scale_ue8m0 and column-major / TMA-aligned scale layouts"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_per_token_group_fp8_quant.py
        - unit_test/test_per_token_group_fp8.py
        - unit_test/test_per_token_group_quant.py
      tolerance: "quantized data allclose(atol=0.15, rtol=0.15); scales allclose(atol=0.01, rtol=0.01); baseline-parity test clamps at 1e-10"
      notes: "Tests read, not run. Commit 3fbf94c added per_token_group_fp8_quant."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/per_token_group_fp8_quant.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "The stable-ABI per-token-group FP8 quantizer; group 128 has a register fast path."
  - variant_id: quant-mcoplib-int8-pertoken
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/per_token_quant_int8.cu
    code_sha256: 56c9576c5b89644a70e2049ca582cdf0dd7e6b045adaf92a9239b4c748775042
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550, c600u]
      dtypes: [int8, bf16, fp16]
      shape_constraints:
        - "per_token_quant_int8_pack(input, out, out_stride); input element_size == 2 (bf16/fp16)"
        - "input and out contiguous; hidden_size drives the launch variant"
        - "output packs int8 data plus a per-token float scale, optionally with a mask"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_per_token_quant_pack.py
      tolerance: "scales allclose(rtol=1e-4, atol=1e-3); int8 data allclose(rtol=1, atol=1)"
      notes: "Tests read, not run. 26 int8 kernels live in op/int8_quant_kernels.cu; this file is the per-token pack path."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none dedicated"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Use when the consumer wants int8 plus a per-token scale in one buffer."
  - variant_id: quant-tileops-w4a16
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/gemm/w4a16.py
    code_sha256: d84e226ade69e74f4a66c76a73ab86a19abddc138d4615996feb35568fc44c15
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [int4, fp16, bf16]
      shape_constraints:
        - "repacked INT4 weight ABI: GROUP_SIZE 128, mma_step_k 128, 4 lanes, fp16 nibble bias"
        - "GEMMW4A16Kernel supported_archs [90] (WGMMA); GEMMW4A16MMAKernel [80,86,89]"
        - "a calibrated cost model ranks legal tiles; manifest workloads at gemm.yaml:136"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_gemm.py
      tolerance: "workloads/numerics.py defaults: fp16 rtol=atol=1e-3, bf16 1.6e-2"
      notes: "Tests read, not run. The WGMMA kernel is not selectable on C500; the MMA-named sibling is not a MetaX-specific kernel."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_gemm.py"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "MACA applicability unverified. Commit 5191c09 refit the tile cost model."
  - variant_id: quant-tileops-w4a8
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/gemm/w4a8_decode.py
    code_sha256: 5c482c607ab307077405ba5d34ee7325ce51abae1018c59e0a6a69d9591b0923
    backend: cuda
    language: tilelang
    applicability:
      chips: [unknown]
      dtypes: [int4, fp8-e4m3, bf16]
      shape_constraints:
        - "decode-oriented W4A8 GEMM over the unified INT4 weight order; group 128"
        - "unit = consumer warpgroups + one producer warp; tile = unit_warpgroups*64 rows; item = block_k chunk"
        - "supported_archs [90]; n must be a multiple of WGMMA_ROWS (and 2x for unit_warpgroups=2)"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_gemm.py
      tolerance: "shared dtype table; tests target the TileLang gemm op, not a MACA backend"
      notes: "WGMMA/TMA/mbarrier path; not selectable on C500 arch 80."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_gemm.py"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "SM90-only in this snapshot; listed for the W4A8 contract, not as a C500 implementation."
correctness_status: partial
benchmark_status: unmeasured
hardware_validation: source-reported
performance_claims: []
---

# Quantization and low-precision GEMM on MACA

## Operator Contract

The quantization family covers three different products:

```text
weight-only:      W_int4/W_int8 packed + scales/zeros -> dequantize inside GEMM
activation quant: X_bf16/fp16 -> X_int8/fp8 + per-token / per-group scale
scaled GEMM:      C = (scale_a * A_q) @ (scale_b * B_q) + bias
```

| Entry | Contract | Dtypes |
|---|---|---|
| `gptq_marlin_gemm` | `a [m,k]`, `b_q_weight` packed, `b_scales`, `g_idx`, `perm`, `workspace`, `num_bits` 4/8, `size_m/n/k`, `sms`, `is_k_full` | bf16/fp16 activation; int4/int8 weight |
| `gptq_gemm` (vLLM) | GPTQ bits 2/3/4/8, group_size power of two, exllama/v2 formats | fp16/bf16 activation; int4/int8 weight |
| `awq_gemm` / `awq_dequantize` | int4 qweight, scales, zeros, `split_k_iters`, group_size | fp16/bf16 activation; int4 weight |
| `per_token_group_quant_8bit` | `input [M,K]`, `output_q`, `output_s [M,K/group]`, `group_size`, `eps`, `min_8bit`, `max_8bit`, `scale_ue8m0` | bf16/fp16 -> fp8-e4m3 or int8 |
| `per_token_quant_int8_pack` | input `[T,H]` bf16/fp16 + per-token scale + packed int8 | int8 output |
| TileOPs `GEMMW4A16FwdOp` | repacked INT4 weight, group 128, `mma_step_k` 128 | int4 weight; fp16/bf16 activation |
| TileOPs `GEMMW4A8FwdOp` | INT4 weight, FP8 activation, decode/prefill schedules | int4/fp8 |
| mctlassEx `ScaledGEMM` | GEMM with `MacaLinearCombinationScale`; `ScaleAvBv` and variants | int8 weight/activation, bf16 output in the mcoplib config |

GPTQ supports 2/3/4/8 bits; the wiki dtype vocabulary only has `int4` and
`int8`, so 2/3-bit cases are described in text rather than tagged. The
per-token-group FP8 quantizer supports group sizes 64 and 128 and both float
and UE8M0 scale encodings. The vLLM GPTQ kernel requires `size_n % 16 == 0`
and `size_k % 32 == 0`; Marlin requires `size_k % tile_size == 0` and
`size_m < FULL_M_BLOCK || size_m % FULL_M_BLOCK == 0`.

## Implementations (cross-repo)

- **mcoplib Marlin** (`op/gptq_marlin.cu` + `kernel/gptq_marlin.cuh`):
  adapted from IST-DASLab/marlin and vLLM; atomic-cache epilogue; 4/8-bit;
  bf16/fp16. Built only when `ENABLE_BUILD_GPTQ_MARLIN_OP=1`.
- **mcoplib GPTQ** (`op/vllm/quantization/gptq/q_gemm.cu` plus
  `hgemm_gptq_format_{plain,exllama,awq}*.cu`): custom Hgemm templates,
  MCBLAS helpers, bits 2/3/4/8, exllama/v1/v2 formats, group-size-dependent
  MMA vs grouped fallback.
- **mcoplib AWQ** (`op/vllm/quantization/awq/gemm_kernels.cu`):
  `awq_gemm`, `awq_dequantize`, `awq_to_gptq_4bit`, custom Hgemm templates,
  split-K, MCBLAS.
- **mcoplib FP8/INT8 activation quant** (`op/vllm/quantization/w8a8/fp8/per_token_group_quant.cu`,
  `op/per_token_quant_int8.cu`, `op/int8_quant_kernels.cu`,
  `op/scale_dynamic_quant.cu`, `op/vllm/quantization/activation_kernels.cu`):
  stable-ABI per-token-group FP8, per-token INT8 pack, dynamic scale quant, and
  fused SiLU/SwiGLU quant.
- **TileOPs-Metax** (`src/tileops/_kernels/gemm/w4a16.py`,
  `w4a8_decode.py`, `w4a8_prefill.py`, `w4a8_repack.py`, `w4a16_repack.py`):
  TileLang W4A16/W4A8 with repack kernels and a calibrated tile selector.
  The WGMMA paths are `supported_archs = [90]`; the W4A16 MMA sibling is
  `[80,86,89]` and is NVIDIA-named.
- **mctlassEx ScaledGEMM**: the installed `mctlassEx 0.1.1` package
  (`sdk-maca-3-8-2-6`) exposes `ScaledGEMM([M,N,K], A, B, C, scale_a, scale_b,
  bias, **kw)` for blockwise FP8, W8A8, W8A16, and W4A16. On arch 80/86
  (C500/C600) it forces scale tensors to k-major by transposing; other arches
  keep the caller's layout. The same package also has `FusedMoeGEMM`,
  `MaskedGroupedGEMM`, `ContinuousGroupedGEMM`, and `HcPrenormGEMM` wrappers.
  None of these Python APIs has a pinned path in the public
  `MetaX-MACA/mcTlass` repository; use the SDK manifest, not the public
  branch, as compile-time truth.

## Consumer dispatch: vLLM-MetaX mcTlassEx (pinned 02de88f4)

| Path | Consumer entry | mcTlass call | Gate | Fallback or caveat |
|---|---|---|---|---|
| INT8 linear W8A8 | `registry/linear_kernels/int8.py:27-73` | `ScaledGEMM` via `mctlassEx_w8a8_scaled_mm_azp` (`_python_api_ops.py:342-400,953-1006`) | OOT registry only; `is_supported` unconditional | bf16 verified; fp16 accepted but failed in the port record |
| INT8 MoE W8A8 | `fused_moe.py:986-1002` | `cutlass_moe_mm_w8a8` -> `FusedMoeGEMM` | `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE` | bias not supported (`_python_api_ops.py:1070`); Triton fallback `fused_moe.py:1105` |
| W4A8 MoE | `fused_moe.py:922-1044` | per-channel or group-32 `FusedMoeGEMM` | env mandatory; no Triton W4A8 | packed int32 viewed as `quint4x2` (`_python_api_ops.py:1149`); header reachability unverified |
| FP8 block linear | `linear_kernels/fp8.py:31-143` + `patch/enhancement/quant_kernels/fp8_block_kernel.py:21-23` | `mctlass_fp8_block_scaled_mm` -> `ScaledGEMM` | `supports_fp8()` = ISA>=16 / capability 8.9 (`platform.py:599-600`) | fp32 scales (`fp8.py:132-135`); normal registration commented (`:146-150`); block-32 e8m0 upcast at load |
| FP8 MoE | `fused_moe.py:1045-1061` | `cutlass_moe_w8a8_fp8` | env; FP8 oracle may pick DEEPGEMM first (`oracle/fp8.py:43-49`) | block scales transposed (`_python_api_ops.py:848-857`) |
| MXFP4 MoE | `fused_moe.py:1062-1076` | `cutlass_moe_mm_mxfp4_w4a16` | **no env gate** | N-major scales pre-transposed at load (`oracle/mxfp4.py:115-141`); wrapper asserts shape (`_python_api_ops.py:1329-1343`) |
| W4A16 MoE | `fused_moe.py:1268-1292`; `triton_moe.py:907-1018` | `cutlass_moe_mm_w4a16` | env + bf16 + block_shape | Triton wna16 fallback (`fused_moe.py:1294`; `triton_moe.py:957,1020`) |

Version and failure contract: `mctlassEx==0.1.1+metax3.10.1.3torch2.13` and
`torch==2.13.0+metax3.10.1.3` (`requirements/maca_private.txt:25,9`). The
import in `_python_api_ops.py:21-32` suppresses ImportError, so a
wrong/missing wheel fails only at the first kernel call; `environment.py`
has no mctlassEx import probe (`:619-629,:646-656`). Contradictions to resolve
on the pinned wheel: the fused-MoE page says BF16 MoE requires
`mul_weight=true` and that int8×quint4x2 has no header branch, while the
consumer passes `mul_routed_weight=False` for stage 1 (`fused_moe.py:2324`)
and uses int8×quint4x2 for W4A8 (`:1024-1044`).

## Variants

| Variant | Repository | Commit | Path | Correctness | Selection |
|---|---|---|---|---|---|
| `quant-mcoplib-gptq-marlin` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/gptq_marlin.cu` | partial | supported |
| `quant-mcoplib-gptq-qgemm` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/vllm/quantization/gptq/q_gemm.cu` | partial | supported |
| `quant-mcoplib-awq` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/vllm/quantization/awq/gemm_kernels.cu` | unverified | experimental |
| `quant-mcoplib-fp8-pertoken` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/vllm/quantization/w8a8/fp8/per_token_group_quant.cu` | partial | supported |
| `quant-mcoplib-int8-pertoken` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/per_token_quant_int8.cu` | partial | supported |
| `quant-tileops-w4a16` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/gemm/w4a16.py` | partial | experimental |
| `quant-tileops-w4a8` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/gemm/w4a8_decode.py` | partial | experimental |

Commit URLs:
`https://github.com/MetaX-MACA/mcoplib/commit/39511c53f37e309128284b5fd0097cbe3ee721de`,
`https://github.com/MetaX-MACA/TileOPs-Metax/commit/916221870e092fff9c2219ef7d15f2e52299e141`.

## MACA Implementation

Marlin's host performs the packing and shape checks, then launches the Marlin
template kernel:

```cpp
// op/gptq_marlin.cu @ 39511c53
TORCH_CHECK(num_bits == 4 || num_bits == 8,
            "num_bits must be 4 or 8. Got = ", num_bits);
int pack_factor = 32 / num_bits;
// ...
constexpr int FULL_M_BLOCK =
    hgemm_marlin_gptq::MAX_BLOCKS_M * hgemm_marlin_gptq::SLICE_M;
TORCH_CHECK(size_m < FULL_M_BLOCK || size_m % FULL_M_BLOCK == 0,
            "size_m = ", size_m, " should less than ", FULL_M_BLOCK,
            " or divisible by ", FULL_M_BLOCK);
TORCH_CHECK(size_k % gptq_marlin::tile_size == 0, ...);
```

The kernel uses `pack_atomic_cache` / `pack_atomic_cache_const` and a
`c_temp` workspace (`[size_m, size_atomic_cache, size_n]`) before the final
store. There is no MetaX header in the file; MACA comes from the cucc build.

The vLLM GPTQ path uses generated Hgemm headers
(`Hgemm_nn_128x32x128_8m1n8k_gptq-4bits.hpp`, `...-8bits.hpp`) and dispatches
by bit width and group size: `use_gptq_mma(bit, group_size)` selects the MMA
kernel for 4/8-bit power-of-two groups, while 2/3-bit and non-MMA cases fall
back to `gemm_q_grouped_kernel` or an exllama/Hgemm path. MCBLAS supplies
memset/memcpy/reduce helpers.

The per-token-group FP8 quantizer has a generic shared-memory kernel and a
register-resident fast path for `group_size == 128`; it computes
`local_absmax`, `scale = max(local_absmax, eps) / max_8bit`, optionally rounds
the scale to a power of two for UE8M0, and writes column-major or TMA-aligned
scale layouts. The INT8 per-token path uses SREG + SIMD-16 kernels,
`__builtin_mxc_rcpf`, and `127.0f * rcp(absmax)` scaling, with 1024/512/256/128
thread launches selected by hidden size.

TileOPs W4A16 fixes the packed-weight ABI at `GROUP_SIZE = 128`,
`mma_step_k = 128`, 4 lanes, and an fp16 nibble bias; its calibration
coefficients were fitted on one board and are used only to rank legal
configurations. W4A8 decode uses a unit of consumer warpgroups plus one
producer warp, a ring of stages, and in-CTA partial-sum slots. Both depend on
WGMMA or NVIDIA-named MMA; neither is a MACA-specific kernel.

mctlassEx `ScaledGEMM` is the SDK-side scaled epilogue. Three scale-bearing
mcoplib artifacts use three different surfaces, and none calls
`mctlassGemmScale` or `mctlassEx.ScaledGEMM`: `gemm_tn_configure.h` uses Base
`MacaDefaultMaskedGroupedGemm` + `MacaMaskedGroupedGemmAdapter` with
`MacaLinearCombinationScale<int32_t, 4, float, bf16, ScaleAvBv>`;
`grouped_gemm_mctlass_int8_cuda.cu:33-43` uses Ex
`mctlassContiguousGroupedGemm<..., ScaleAvBv>`; and
`moe_fused_w4a16_cuda.cu:26-35` uses Ex `mctlassMoeGemm` with
`scale_b`/`zp_b` in `moeParams` (the W4A16 MoE path is documented on
`kernel-moe`). The commented `Scale*Bias` alternatives in
`gemm_tn_configure.h:50-66` are not instantiations and are not ScaledGEMM
evidence.

## Optimization Techniques

- **Packed weight ABI**: Marlin/GPTQ/AWQ pack 32/bits values per word and
  dequantize in registers; the layout is part of the contract.
- **Atomic-cache epilogue (Marlin)**: avoids a full temporary output for
  small M while keeping large-M cases on a workspace path.
- **Group-size specialization**: 4/8-bit power-of-two groups use the MMA
  kernel; other combinations fall back to grouped or exllama code.
- **Split-K (AWQ)**: `split_k_iters` partitions the K loop and reduces.
- **Per-token-group scaling**: FP8/INT8 scale granularity limits outlier
  damage; group 64/128 is the supported range.
- **Register fast path**: the FP8 group-128 kernel keeps the absmax/reduce/
  quantize pipeline in registers and drops the shared-memory staging buffer.
- **UE8M0 / TMA-aligned scales**: power-of-two scale encoding and
  column-major scale layouts match the tensor-core block-scale consumers.
- **Tile calibration (TileOPs)**: a refitted cost model ranks W4A16 tiles;
  the coefficients are a board-specific prior, not a universal optimum.
- **Fused activation quant**: mcoplib has SiLU/SwiGLU + per-group quant
  kernels that avoid a separate activation pass.

## Hardware Applicability

**C500.** GPTQ/AWQ/Marlin and the FP8/INT8 quantizers are compiled for
xcore1000. The C500 device query reports 104 APs, a 64-thread wave, 2048
threads/AP, 64 KiB shared memory, and 8 MiB L2. The C500 guide's INT8 case
study uses SREG + SIMD-16 and calls `op/int8_quant_kernels.cu` the vendor
exemplar.

**C550.** Manual pages claim C500/C550 for GPTQ/AWQ/INT8 and C500/C550/C588/
C600/C600U/C600UL for newer per-token group ops. No C550 host was available
and no file has a C550 branch; source-reported only.

**C600-U.** The C600-U guide has case K (`scale_dynamic_quant`, fp8
974 -> 1092 GB/s) and case J (`reshape_and_cache` quantized). Those are
different ops from the variants on this page; do not transfer the numbers.

**ArchTag warning.** `mctlass::arch::Sm80` in the scaled grouped config is a
template tag, not C500. TileOPs `[90]` means SM90 and is not selectable on a
C500 arch-80 device.

## Correctness

| Test | Method | Tolerance |
|---|---|---|
| `test_gptq_marlin_gemm.py` | single shape m=64,k=2048,n=7168, 4-bit, group 64, bf16 | `error_ave < 0.05` vs `x_fp16 @ w_ref`; cosine assertion commented out |
| `test_op_vllm_gptq_gemm.py` | bits x dtype x exllama x v2 x group x (k,n,m) | cosine >= 0.99999, CPU FP64 reference |
| `test_per_token_group_fp8_quant.py` | quantized data + scales | data 0.15/0.15; scales 0.01/0.01 |
| `test_per_token_group_fp8.py` | baseline parity, UE8M0 | clamps at 1e-10 |
| `test_per_token_quant_pack.py` | scales + int8 data | scales 1e-4/1e-3; int8 rtol=1, atol=1 |
| TileOPs `test_gemm.py` | W4A16/W4A8 vs reference | fp16 1e-3, bf16 1.6e-2 |

AWQ has **no unit test**. Marlin has one shape and a loose average-error
threshold; the stricter cosine check is commented out. The GPTQ vLLM test is
the strongest numerical test in this family. FP8/INT8 tolerances are much
looser than the GEMM tests and should be interpreted per output dtype.

No test was executed on this wiki host.

## Performance

No benchmark was run. Existing inputs:

- `benchmark/config/gptq_gemm.json`, `gptq_shuffle.json`, `awq_gemm.json`,
  `awq_dequantize.json`, `awq_to_gptq_4bit.json`, `mx_awq_dequantize.json`,
  `per_token_group_fp8_quant.json`, `per_token_cast_to_fp8.json`,
  `dynamic_scaled_int8_quant.json`, `static_scaled_int8_quant.json`,
  `dynamic_per_token_scaled_fp8_quant.json`, and static FP8 configs.
- `gptq_marlin_gemm` has **no benchmark config**; `gptq_gemm.json` is the
  different GPTQ kernel.
- TileOPs `benchmarks/ops/bench_gemm.py` covers W4A16/W4A8 through manifest
  workloads.
- The mcoplib harness verifies a golden with a cosine gate before timing.

No stored latency or bandwidth result exists for these variants. The C600-U
case K/J numbers belong to other ops.

## Variant Selection

1. **GPTQ 4/8-bit with the strongest numerical test**: 
   `quant-mcoplib-gptq-qgemm`.
2. **Marlin packed weights / atomic-cache epilogue**:
   `quant-mcoplib-gptq-marlin`, after confirming the opt-in build.
3. **AWQ weights**: `quant-mcoplib-awq`, experimental because there is no
   correctness test.
4. **Per-token-group FP8 activation quantization**:
   `quant-mcoplib-fp8-pertoken`.
5. **Per-token INT8 pack**: `quant-mcoplib-int8-pertoken`.
6. **TileLang W4A16/W4A8**: the TileOPs variants, experimental; W4A8 is
   SM90-only and W4A16's selected path depends on the arch number.
7. **Scaled grouped GEMM on mctlassEx**: use the SDK package/API directly; no
   pinned public code path or variant exists here.

No variant is preferred: none has both a passing correctness run and a
benchmark run.

## Known Issues

- **Marlin is opt-in**: `ENABLE_BUILD_GPTQ_MARLIN_OP` must be set; otherwise
  the module is absent even though the source is present.
- **Marlin's test is weak**: one shape, `error_ave < 0.05`, cosine assertion
  commented out.
- **AWQ has no test** despite three benchmark configs.
- **`gptq_marlin_gemm` has no benchmark config**; do not cite
  `gptq_gemm.json` for it.
- **TileOPs `MMA`/`WGMMA` names are NVIDIA paths**, not MetaX MACA. The W4A8
  variants are `supported_archs = [90]` and are not selectable on C500.
- **mctlassEx is not in the public mcTlass repo**: the SDK has 653
  mctlass+mctlassEx headers plus 71 `cute/` headers; the public branch has 396
  mctlass headers and no `cute/`. The Python `ScaledGEMM`/`FusedMoeGEMM`
  wrappers are SDK-only.
- **mctlassEx wrappers can fail silently**: the SDK audit found that
  `ScaledGEMM` returns `None` for unsupported dtype combinations, and
  `FusedMoeGEMM` executes `raise "..."` when blockwise mode lacks `group_size`,
  which surfaces as a `TypeError` (a string is not a valid exception).
  Validate dtype, group size, and scale layout before calling.
  On arch 80/86 the wrappers transpose scales to k-major, which is a layout
  change the caller must plan for.
- **mcoplib does not consume `ScaledGEMM`/`mctlassGemmScale`.** Its three
  scale-bearing files use `mctlassContiguousGroupedGemm`, `mctlassMoeGemm` or
  `MacaDefaultMaskedGroupedGemm`; sharing the `ScaleType` enum is not sharing
  an API. `mctlass_fp8_block_scaled_mm` is the vLLM wheel path, not a
  `mctlassGemmScale` caller.
- **GPTQ bits 2 and 3 have no dtype tag** in the wiki vocabulary; they are
  valid kernel bits but are described in text.
- **Tolerances are inconsistent across the family**: cosine 0.99999 for GPTQ,
  average error 0.05 for Marlin, 0.15/0.01 for FP8, rtol=1 for INT8. A single
  "quantization tolerance" would be wrong.
- **No benchmark result** is stored for any variant on this page.

## Sources

- `doc-mcoplib-operator-manual` — pages 030/031 (`gptq_marlin_gemm` family),
  033/034 (`gptq_gemm`/`gptq_shuffle`), 021/022/023 (AWQ), 035-039
  (FP8/INT8 quant), 148 (`per_token_cast_to_fp8`), 173/174/175
  (per-token-group 8-bit).
- `doc-mcoplib-gemm-tn-configure` — `MacaLinearCombinationScale`,
  `MacaDefaultMaskedGroupedGemm`, and the 128x128x256/64x64x256/16x16x16
  reference configuration.
- `doc-mcoplib-c600-optimization-guide` — case K/J source-reported numbers for
  `scale_dynamic_quant` and quantized `reshape_and_cache`.
- `repo-mcoplib-readme` — pinned repository and mctlassEx context.
- `repo-tileops-readme` — W4A16/W4A8 manifest entries and the MACA/orphan
  status.
- `sdk-maca-3-8-2-6` — mctlassEx 0.1.1, 653-header SDK manifest, compiler and
  torch versions.
- `commit-mcoplib-3fbf94c69db8` — "Add per_token_group_fp8_quant".
- `commit-tileops-metax-5191c0945522` — W4A16 tile cost model refit and
  per-split metadata staging.
