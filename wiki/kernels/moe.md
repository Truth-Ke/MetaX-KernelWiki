---
id: kernel-moe
title: MoE gating, routing, activation and expert GEMM on MACA
type: kernel
chips: [c500, c550, c600u]
tags:
  - maca
  - metax
  - moe
  - gating
  - routing
  - topk
  - swiglu
  - silu
  - quantization
  - w4a16
  - per-token-quantization
  - kernel-fusion
  - elementwise-fusion
  - persistent-kernels
  - benchmark-suite
  - test
confidence: source-reported
reproducibility: snippet
kernel_types: [moe, gating, routing, grouped-gemm, quantization]
languages: [cuda-cpp, tilelang]
dtypes: [bf16, fp16, fp32, int4, fp8-e4m3]
related: [kernel-grouped-gemm, kernel-quantization, kernel-rmsnorm, kernel-activation, kernel-mctlass-integration, pattern-moe-routing-corruption, technique-moe-align-barrier-sentinel]
sources:
  - doc-mcoplib-operator-manual
  - doc-mcoplib-moe-w4a16
  - doc-mcoplib-c600-optimization-guide
  - repo-mcoplib-readme
  - repo-tileops-readme
  - repo-tilekernels-readme
  - commit-mcoplib-39511c53f37e
  - commit-mcoplib-f325795aac1e
  - commit-tileops-metax-f7e03a759435
  - commit-tilekernels-metax-6de5ba78ca3c
  - sdk-maca-3-8-2-6
  - exp-c500-device-query
  - repo-vllm-metax-python-api-ops
version_sensitive: vs-mcoplib-0.4.10-runtime
variants:
  - variant_id: moe-mcoplib-gate-deepseek
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/fused_moe_gate_deepseek.cu
    code_sha256: 108380f0a8b2f22b571b7626794f1bd2a1fa591a686c816c23a7acac36f397bd
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [bf16, fp16, fp32]
      shape_constraints:
        - "gating_output [B,E] and correction_bias [E]; out_routing_weights [B,topk] float32; out_selected_experts int32 [B,topk]"
        - "E in {256,320,384,448}; topk == 8 with zero fused shared experts, topk == 9 with 1-4 fused shared experts (all four counts are instantiated)"
        - "num_expert_group 8 or 1; moe_type 0 (DeepSeek) or 1 (SGLang); routed scaling factor optional"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_fused_moe_gate_deepseek.py
      tolerance: "sorted routing weights allclose(rtol=1e-3, atol=1e-3); sorted expert ids torch.equal"
      notes: "q_len 16, E 256/320/384/448, bf16/fp16/fp32; upstream tests read. See template-mcoplib-moe-gate for scoped standalone validation."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/fused_moe_gate_deepseek.json and fused_moe_gate_opt.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "The main DeepSeek/SGLang gate; topk is a hard 8/9 switch."
  - variant_id: moe-mcoplib-softmax-topk
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/moe_softmax_topk.cu
    code_sha256: 672024d5de38d4eda41dcbd54b62fd5929c932d3e76a7ca34a8cf0b3f9e4af18
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550, c600u]
      dtypes: [fp32]
      shape_constraints:
        - "gating_output [T,E] must be float32; topk_weights/topk_indices [T,topk]"
        - "bitonic top-8 path inside a 16-lane subgroup; non-power-of-two E or E>256 allocates a workspace"
        - "test matrix E=128, topk=8, T=16..65536, pre_softmax on/off"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_op_moe_softmax_topk.py
        - unit_test/test_moe_softmax_topk.py
      tolerance: "cosine similarity >= 0.9999 on weights; index-set match >= 0.999"
      notes: "The dedicated test is the C600-U bandwidth case; tests were read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "no moe_softmax_topk benchmark config; the nearest configs are vllm_topk_softmax and sgl_topk_softmax, which are different ops"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Use when the caller can keep gating_output in float32; the host rejects other dtypes."
  - variant_id: moe-mcoplib-init-routing
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/moe_init_routing_v4.cu
    code_sha256: 3db3af6ee7500dc6cb7616beaf8460fc8ec9965e4d8ce37e57efab0985f6b26b
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [bf16, fp16, fp32, fp8-e4m3]
      shape_constraints:
        - "x [T,H], ids [T,k] int32; quant_mode -1 or a quantized mode; capacity and topk_weight optional"
        - "outputs expanded rows/scales, expert counts, and gathered weights"
        - "the test covers 48 BF16 target shapes when MCOP_ROUTING_FULL=1"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_op_moe_init_routing_v4.py
      tolerance: "rows/counts/weights compared with rtol=atol=0 (exact); scales compared bytewise"
      notes: "Tests read, not run. 27 __global__ kernels in one file."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Routing/scatter front-end for quantized MoE; exact-match semantics."
  - variant_id: moe-mcoplib-swiglu
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/moe_swiglu_dq.cu
    code_sha256: b35f6e89228f3358358244b17931a8756a322879075549bcdaf265421636da08
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550, c600u]
      dtypes: [bf16, fp16, fp8-e4m3, int8]
      shape_constraints:
        - "moe_swiglu_dynamic_quantize uses gate/up token rows, scatter_tokens, smooth_scale, experts_tokens_start/count"
        - "per-token absmax quantization; output fp8 or int8 depending on the entry"
        - "float32 quant path"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_op_moe_swiglu_dynamic_quantize.py
        - unit_test/test_moe_swiglu_dq.py
        - unit_test/test_moe_swiglu_dynamic_quant_fp8.py
      tolerance: "cosine-based checks in the quantized-output tests"
      notes: "No dedicated benchmark config; the nearest fused_silu_mul_per_group_quant config is a different SGLang op."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none for this entry"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "C600-U case D source-reported 101 -> 593 GB/s after a token-centric rewrite."
  - variant_id: moe-mcoplib-w4a16-unbuilt
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu
    code_sha256: 69a24e34845b97019bbdab42f0f60a07d30b0cb072942197d91bbd02dcc24cd3
    backend: maca
    language: mctlass-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [int4, bf16]
      shape_constraints:
        - "A bf16 [tokens,K]; B int4 packed; b_scales/zp_b; moe_weight"
        - "group_size 64, pack_factor 2; token_ids, expert_ids, num_tokens_post_padded, topk, mul_routed_weight"
        - "mctlassMoeGemm with GemmUniversalMode::kGemm and BatchedGemmCoord"
        - "selector: K%32==0, N%2==0, pack_factor==2, group_size>=32 and power of two; tiles 16x128x128 or 128x128x128"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test"
      notes: "The file and its pybind module are declared but NOT built: commit f325795 removed the sgl_moe_fused_w4a16 target from CMakeLists.txt/setup.py."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Unbuilt W4A16 fused MoE; use the mctlassEx FusedMoeGEMM Python API instead until this path is proven."
  - variant_id: moe-tileops-experts
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/moe/moe_grouped_gemm.py
    code_sha256: f585b4d4e0405d08732940e43be7ba807f03c9226ef8e14f94ad0104f967f49f
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "M-grouped layouts (masked, aligned, prefix-sum, tight) and activations (silu/gelu/swigluoai)"
        - "MoEGroupedGEMMKernel supported_archs [90]; MoEGroupedGEMMMMAKernel supported_archs [80,86,89]"
        - "alignment and max_m are part of the call; group ends are rebuilt inside the kernel"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_fused_moe.py
        - tests/ops/test_fused_moe_experts.py
      tolerance: "workloads/numerics.py defaults: fp16 rtol=atol=1e-3, bf16 1.6e-2"
      notes: "Tests read, not run. On a C500 (arch 80) the MMA-tagged sibling is selectable; it is not a MetaX-specific kernel."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_fused_moe_experts.py"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "The primary kernel is SM90 WGMMA; the arch-80 sibling uses NVIDIA-named MMA. MACA execution is unverified."
  - variant_id: moe-tileops-shared-expert-maca
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/moe/shared_expert_mlp_maca.py
    code_sha256: 63e0e5fadbf449675a43e0653252fb0acb6a5cf6ff1f0406e27229ae62cc1dad
    backend: maca
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "SharedExpertMLP on Pipelined + T.gemm, smem-safe for MACA"
        - "no Hopper TMA / WGMMA / mbarrier"
        - "same call contract as the generic SharedExpertMLPKernel"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no wired test"
      notes: "Not imported by src/tileops/_kernels/moe/__init__.py; the Op registers only SharedExpertMLPKernel."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Real MetaX code but orphaned; direct import only."
  - variant_id: moe-tilekernels-top2-gate
    repository: tilekernels-metax
    source_commit: 0266ab740980de7dc03a828b8259cd73d100c2eb
    code_path: tile_kernels/moe/top2_sum_gate_kernel.py
    code_sha256: 43e8aae39ddb7388a4004282780858022f739eec9abb1e47a4d62ce8cde6b6f6
    backend: unknown
    language: tilelang
    applicability:
      chips: [unknown]
      dtypes: [fp32]
      shape_constraints:
        - "logits [T,E] float32, bias [E] float32; topk <= 32; groups <= 32; experts/group <= 32"
        - "supports sigmoid/softplus/softmax scoring, masks, EP/TP masks, physical-expert maps"
        - "32-thread warp for gating; a separate mapping kernel uses warp_size=64 for MACA"
    correctness:
      status: partial
      test_sources:
        - tests/moe/test_top2_sum_gate.py
      tolerance: "per-test calc_diff in tile_kernels/testing/numeric.py; no shared dtype table"
      notes: "Tests exist but there is no MACA build/CI in the fork; README still requires NVIDIA SM90/SM100."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "same test with --run-benchmark via tests/pytest_benchmark_plugin.py"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Algorithm/TileLang reference plus MetaX-modified fragments, not a validated MACA deployment path."
correctness_status: partial
benchmark_status: unmeasured
hardware_validation: source-reported
performance_claims:
  - chip: c600u
    dtype: bf16
    shape: "guide case D, shape not stated in the pinned source summary"
    metric: effective global-memory bandwidth
    unit: GB/s
    statistic: throughput
    value: 593
    source_id: doc-mcoplib-c600-optimization-guide
    evidence_level: source-reported
    variant_id: moe-mcoplib-swiglu
    source_locator: "case D, moe_swiglu_dynamic_quantize, L363-412"
    baseline: "101 GB/s before the token-centric rewrite"
  - chip: c600u
    dtype: fp32
    shape: "guide case L, shape not stated in the pinned source summary"
    metric: effective global-memory bandwidth
    unit: GB/s
    statistic: throughput
    value: 277
    source_id: doc-mcoplib-c600-optimization-guide
    evidence_level: source-reported
    variant_id: moe-mcoplib-softmax-topk
    source_locator: "case L, moe_softmax_topk, L1165-1264"
    baseline: "192 GB/s before the bitonic-network rewrite"
---

# MoE gating, routing, activation and expert GEMM on MACA

## Operator Contract

A sparse MoE layer has four kernel stages:

```text
gate:      gating_output [T,E] -> topk weights [T,k] + expert ids [T,k]
route:     ids -> expanded token rows, expert offsets, scales
activate:  silu(gate)*up, often fused with per-token quantization
expert:    grouped GEMM per expert; combine weighted outputs
```

| Entry | Inputs | Outputs | Dtypes |
|---|---|---|---|
| `fused_moe_gate_deepseek` | `gating_outputs [B,E]`, `correction_bias [E]`, `topk`, `renormalize`, `num_expert_group`, `topk_group`, `num_fused_shared_experts`, `routed_scaling_factor`, `moegate_type` | `out_routing_weights [B,topk]` float32, `out_selected_experts` int32 `[B,topk]` | bf16/fp16/fp32 gating and bias; routing weights fp32 |
| `moe_softmax_topk` | `gating_output [T,E]` **float32**, `pre_softmax` | `topk_weights [T,k]`, `topk_indices [T,k]` int32 | fp32 only (host enforced) |
| `moe_init_routing_v4` | `x [T,H]`, `ids [T,k]` int32, `quant_mode`, `capacity`, `topk_weight` | expanded rows/scales, expert counts, gathered weights | bf16/fp16/fp32/fp8 |
| `moe_swiglu_dynamic_quantize` | gate/up rows, `scatter_tokens`, `smooth_scale`, `experts_tokens_start/count` | quantized activation, per-token scale | bf16/fp16 -> fp8/int8 |
| `mctlass_fused_moe_kernel_w4a16` | A bf16, B int4 packed, scales/zp, token/expert ids, padded counts, topk | C bf16 | int4 weight, bf16 activation |
| TileOPs `MoEGroupedGEMM` | M-grouped A/B, `batch_sizes`/group metadata, activation | expert outputs | fp16/bf16 |
| TileKernels `top2_sum_gate` | logits `[T,E]` fp32, bias, masks, physical maps | `topk_idx`, `topk_weights` | fp32 |

The gate has a hard structural constraint: `topk` is 8 with zero fused shared
experts and 9 with one or more. The host only checks `topk == 8` when
`num_shared_experts == 0` and `topk >= 9` when it is greater than zero, while
the dispatch table instantiates shared-expert counts **1, 2, 3 and 4** (each
with `topk == 9`), `E in {256,320,384,448}`, `num_expert_group` 8 or 1, and
`moe_type` 0/1. Any other combination reaches `TORCH_CHECK(false)`. Routing
weights are written as `float*` even when the manual says fp16/bf16, and the
test allocates float32.

## Implementations (cross-repo)

- **mcoplib gate** (`op/fused_moe_gate_deepseek.cu` +
  `kernel/fused_moe_gate_deepseek.cuh`): one block per token,
  `block = NUM_EXPERTS`, template parameters
  `NUM_SHARED_EXPERTS/NUM_EXPERTS/NUM_EXPERT_GROUP/TOPK/MOE_TYPE`.
  The [standalone MoE gate template](../templates/operator-template-mcoplib-moe-gate.md)
  has its own C500 correctness and timing record. The upstream variant
  status describes the upstream test and benchmark suite.
  `fused_moe_gate_opt` (`op/moe_fused_gate_opt.cu`) exposes
  `fused_deepseek_topk` / `fused_topk`. Check its scale convention before
  comparing it with the DeepSeek gate. The symbol name gives no timing result.
- **mcoplib top-k** (`op/moe_softmax_topk.cu` + `kernel/moe_softmax_topk.cuh`):
  a 2,667-line header with `fusedSoftmaxTopk`, `fusedSoftmaxTopk8Bitonic`,
  `fusedSoftmaxTopk16`, `topkGatingSoftmax`, and `moeTopK`. The vLLM peer
  (`op/vllm/moe/topk_softmax_kernels.cu`) and SGLang peer
  (`op/sglang/csrc/moe/moe_topk_softmax_kernels.cu`) have their own bindings and
  are not interchangeable with this op.
- **mcoplib routing/activation** (`op/moe_init_routing_v4.cu`,
  `op/moe_scatter_dynamic_quant.cu`, `op/moe_gather.cu`,
  `op/moe_swiglu_dq.cu`, `op/moe_finalize_routing.cu`): the scatter/gather and
  quantized SwiGLU stage. The vLLM `_moe_C` and SGLang `sgl_kernel` namespaces
  expose additional align/permute variants.
- **mcoplib W4A16 fused MoE** (`op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu`):
  `mctlassMoeGemm<maca_bfloat16,RowMajor,uint8_t,ColumnMajor,maca_bfloat16,
  RowMajor,float,Sm80>` with `pack_factor=2`, `group_size=64`; runtime mode
  `kGemm` and `BatchedGemmCoord(valid_tokens,N,K,num_experts)` (`:90`), the
  one-argument epilogue `{moe_weight}`, and `moeParams` carrying
  `token_ids`, `expert_ids`, `num_tokens_post_padded`, `EM`, `topk`,
  `mul_routed_weight`, `scale_b_quant` (bf16) and `zp_b` (uint8)
  (`:96-112`). The launch discards a `Status` behind `assert(kSuccess)`
  (`:114-115`), which NDEBUG removes; the separate kernel-M query checks it
  with `TORCH_CHECK` (`:41-46`). **Not built.** Commit `f325795` removed the
  `sgl_moe_fused_w4a16` target from `CMakeLists.txt`/`setup.py`. The installed
  mctlassEx 0.1.1 package exposes a Python `FusedMoeGEMM` wrapper;
  `doc-mcoplib-moe-w4a16` calls that wrapper the runtime-verified API surface,
  while this pinned `.cu` is source-only.
- **TileOPs-Metax** (`src/tileops/_kernels/moe/`): `moe_grouped_gemm.py`
  (persistent grouped GEMM and NVIDIA-named MMA sibling),
  `moe_grouped_gemm_fp8.py`, `indexed_expert_gemm.py`, `permute_align.py`,
  `shared_expert_mlp.py`, and the orphaned `shared_expert_mlp_maca.py` /
  `moe_grouped_gemm_persistent_fused_act_maca.py`.
- **TileKernels-Metax** (`tile_kernels/moe/`): `top2_sum_gate_kernel.py`,
  `topk_gate_kernel.py`, `get_fused_mapping_kernel.py`,
  `expand_to_fused_kernel.py`, `reduce_fused_kernel.py`, `group_count_kernel.py`,
  and related routing helpers. The gating kernels use 32 threads; the fusion
  mapping kernel uses `warp_size=64` for MACA.

## Variants

| Variant | Repository | Commit | Path | Correctness | Selection |
|---|---|---|---|---|---|
| `moe-mcoplib-gate-deepseek` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/fused_moe_gate_deepseek.cu` | partial | supported |
| `moe-mcoplib-softmax-topk` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/moe_softmax_topk.cu` | partial | supported |
| `moe-mcoplib-init-routing` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/moe_init_routing_v4.cu` | partial | supported |
| `moe-mcoplib-swiglu` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/moe_swiglu_dq.cu` | partial | supported |
| `moe-mcoplib-w4a16-unbuilt` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu` | unverified | experimental |
| `moe-tileops-experts` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/moe/moe_grouped_gemm.py` | partial | experimental |
| `moe-tileops-shared-expert-maca` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/moe/shared_expert_mlp_maca.py` | unverified | experimental |
| `moe-tilekernels-top2-gate` | tilekernels-metax | `0266ab740980de7dc03a828b8259cd73d100c2eb` | `tile_kernels/moe/top2_sum_gate_kernel.py` | partial | experimental |

Commit URLs:
`https://github.com/MetaX-MACA/mcoplib/commit/39511c53f37e309128284b5fd0097cbe3ee721de`,
`https://github.com/MetaX-MACA/TileOPs-Metax/commit/916221870e092fff9c2219ef7d15f2e52299e141`,
`https://github.com/MetaX-MACA/TileKernels-Metax/commit/0266ab740980de7dc03a828b8259cd73d100c2eb`.

## Consumer dispatch: vLLM-MetaX mcTlassEx (pinned 02de88f4)

MACA has no mctlass-named modular backend. The oracle selects
`TritonExperts`/`BatchedTritonExperts`, and the mcTlass GEMM is reached inside
their invoke path (`fused_moe.py:986-1104` for the functional path;
`triton_moe.py:940-1018` for WNA16). The per-scheme selector table is on
`kernel-quantization`.

- **Assignment.** Enabling `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE` disables the
  naive block-assignment path (`fused_moe.py:2025-2035`); routing tensors are
  built by `moe_align_block_size` (`triton_moe.py:933-938`) or
  `_prepare_expert_assignment` (`fused_moe.py:2287-2303`). The modular path
  sets `filter_expert = expert_map is not None` (`triton_moe.py:932`); the
  functional path passes `ignore_invalid_experts=True` and sets
  `filter_expert=False` (`fused_moe.py:2301-2306`). `-1` may remain only in
  tail blocks beyond `num_tokens_post_padded` (`_python_api_ops.py:4-11`).
- **Kernel-M.** `utils.py:104-216` queries `FusedMoeGEMM.get_kernel_m` per
  scheme and writes one `BLOCK_SIZE_M` into both stages; this is advisory
  because execution re-runs selection inside the wheel.
- **Permute/unpermute.** The C++ MoE permute kernel only aliases
  `namespace cutlass = mctlass` for `Array`/bit-size helpers
  (`moe_permute_unpermute_kernel.h:11-21`); it does not call `FusedMoeGEMM`.
  Sorting remains CUB-based.
- **Backend-name trap.** DeepEP-LL W4A8 calls
  `m_grouped_gemm_int8_int4_bf16_nt_masked(..., backend="mctlassEx")`
  (`batched_w4a8_deep_gemm_moe.py:119-126,146-153`). That string is a
  deep_gemm dispatch key, not `mctlassEx.FusedMoeGEMM`; it requires int8
  activation, packed int4 weights, per-channel scales and bf16 output
  (`:92-100`).
- **Do not present opt-out as safe.** W4A8 raises with env=0
  (`fused_moe.py:922-926`), MXFP4 bypasses the switch (`:1062-1076`), and
  W8A8/FP8/bf16 fall back to Triton only inside the supported dtype envelope.
  FP16 MoE can reach the wheel although the Python gate accepts C bf16 only
  (`:2180` vs `api-mctlass-ex-fused-moe`).
- **Pin.** `mctlassEx==0.1.1+metax3.10.1.3torch2.13`
  (`requirements/maca_private.txt:25`); the import is suppressed
  (`_python_api_ops.py:21-32`), so a missing wheel fails at first call.

## MACA Implementation

The gate's host entry enforces the top-k contract and then dispatches a
fully-templated kernel:

```cpp
// op/fused_moe_gate_deepseek.cu @ 39511c53
TORCH_CHECK(((topk == 8) || (topk == 9)),
            "Expected topk = 8, but get topk = ", topk);
int num_experts = gating_outputs.size(1);
// ...
if (num_shared_experts > 0)
  TORCH_CHECK(((topk >= 9)), "Expected topk >= 9 when fused_num_shared_experts > 0");
if (num_shared_experts == 0)
  TORCH_CHECK(((topk == 8)), "Expected topk == 8 when fused_num_shared_experts = 0");
#define LAUNCH_MOE_GATE(NUM_SHARED_EXPERTS, NUM_EXPERTS, NUM_EXPERT_GROUP, TOPK, MOE_TYPE) ...
LAUNCH_MOE_GATE(0, 256, 8, 8, 0)
LAUNCH_MOE_GATE(0, 320, 1, 8, 0)
LAUNCH_MOE_GATE(0, 384, 1, 8, 0)
LAUNCH_MOE_GATE(0, 448, 1, 8, 0)
LAUNCH_MOE_GATE(1, 256, 8, 9, 1)
// ...
```

The kernel launches `grid = gating_outputs.size(0)` and
`block = NUM_EXPERTS`; each block handles one token. `out_routing_weights` is
cast to `float*` in the launch, while `out_selected_experts` is dispatched over
integral types. The correction bias is applied before group-top-k selection;
`moe_type` changes the routed scaling factor direction.

`moe_softmax_topk` is the other main MACA-specific top-k kernel. It checks
`gating_output` is `at::ScalarType::Float` before dispatch, allocates a
workspace when `E` is not a power of two or `E > 256`, and uses a bitonic top-8
network inside a 16-lane subgroup. The C600-U guide's case L describes a
serial 8x argmax -> bitonic rewrite that reduced the critical-path shuffles
from 32 to 3 and raised reported bandwidth from 192 to 277 GB/s.

The routing front-end (`op/moe_init_routing_v4.cu`) contains 27 `__global__`
kernels guarded by `USE_MACA` and `maca_fp8.h`: `quantize_groups`,
`gather_data_rows2`, and `gather_data_scales_rows2`. `moe_swiglu_dq.cu` uses
`__builtin_mxc_rcpf` and `__builtin_mxc_cvt_pk4_f32tof8` for the fp8 path.

TileOPs' MoE adapter builds on the shared persistent grouped-GEMM template.
`MoEGroupedGEMMKernel` is `supported_archs = [90]`; the
`MoEGroupedGEMMMMAKernel` sibling is `[80, 86, 89]` and is selectable on a
C500's arch-80 compatibility number, but it is an NVIDIA-named MMA path, not a
MetaX-specific file. The orphaned `shared_expert_mlp_maca.py` is a smem-safe
Pipelined + `T.gemm` clone that avoids Hopper TMA/WGMMA/mbarrier.

TileKernels' gating kernels are TileLang. `top2_sum_gate_kernel.py` uses a
32-thread warp (`warp_size = 32`, `num_threads = 32`), a stable top-k, and
supports sigmoid/softplus/softmax scoring, bias, EP/TP masks, and
physical-expert maps. The separate `get_fused_mapping_kernel.py` uses
`warp_size = 64`, matching the MACA wavefront. The fork has no MACA build or
CI; the README still requires NVIDIA SM90/SM100 and CUDA 13.1.

## Optimization Techniques

- **Bitonic top-k**: replaces serial argmax over the expert axis; the C600-U
  guide reports 192 -> 277 GB/s for `moe_softmax_topk`.
- **Group skip**: when `num_groups == num_topk_groups`, TileKernels sets
  `skip_group_sort` and avoids the group ranking pass.
- **Token-centric SwiGLU+quant**: the C600-U guide reports 101 -> 593 GB/s by
  reorganizing around tokens, then using a per-row-panel smooth-scale reuse.
- **Fused quantization**: `moe_swiglu_dq.cu` emits fp8/int8 directly from the
  activation, avoiding a separate quant pass.
- **16-lane reductions**: subgroup shuffles instead of shared-memory trees,
  consistent with the 16-thread shuffle subgroup.
- **Persistent grouped GEMM**: TileOPs and mcoplib keep expert GEMMs in one
  persistent kernel where possible, reducing launch overhead for many experts.
- **Routing fusion**: `moe_init_routing_v4` combines gather, quantize, and
  expert-offset construction; `moe_gather` has bijective and reverse modes.
- **Shared-expert fusion**: TileOPs and TileKernels provide fused shared-expert
  MLP variants; mcoplib has `num_fused_shared_experts` in the gate.

## Hardware Applicability

**C500.** Gate, softmax-topk, routing, and SwiGLU are compiled for xcore1000
and have no file-local C500 branch except `moe_init_routing_v4`'s `USE_MACA`.
The C500 device query reports 104 APs, a 64-thread wave, and 64 KiB shared
memory.

**C550.** Manual pages 011/032 and the SGLang group pages claim C500/C550 (or
C500/C550/C588/C600 for some). No C550 host was available and no C550-specific
branch exists; source-reported only.

**C600-U.** The C600-U guide has measured cases D and L for SwiGLU and
softmax-topk. `test_op_moe_softmax_topk.py` is explicitly a C600-U test.
The manual's chip strings are heterogeneous and do not track code reality.

## Correctness

| Test | Reference | Tolerance |
|---|---|---|
| `test_fused_moe_gate_deepseek.py` | torch biased grouped top-k | sorted weights allclose 1e-3; sorted ids exact |
| `test_op_moe_softmax_topk.py` | torch softmax + topk | cos >= 0.9999, index-set match >= 0.999 |
| `test_op_moe_init_routing_v4.py` | torch gather/scatter | rtol=atol=0 (exact), scales bytewise |
| `test_op_moe_swiglu_dynamic_quantize.py` | torch silu/mul + quant | cosine-based |
| TileOPs `test_fused_moe*.py` | torch / ref API | fp16 1e-3, bf16 1.6e-2 |
| TileKernels `tests/moe/test_top2_sum_gate.py` | torch stable top-k | per-test `calc_diff` |

mcoplib W4A16 has no test. `test_fuse_experts_0110.py` benchmarks vLLM
`fused_experts_impl` (`:227`), reports only times/TFLOPS (`:293-325`), has no
numeric assertion, and disables `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE` for
int8_w8a8 (`:510-512`). The C500 CSV row `mctlass_moe_w4a16_gemm_kernel_mnk`
(`benchmark/statistics/mcoplib_ops_performance_C500.csv:56`, shape
4096/16384/16384/128, Acc_Pass=Yes) covers the kernel-M query, not the fused
launch.

Boundary cases: `topk` 8 vs 9, shared-expert count 0 vs 1, `E` at the dispatch
table edges, `num_expert_group == num_topk_group`, non-power-of-two `E`,
zero-token routing, expert counts at capacity, and all-greedy/small batches.
No test was executed on this wiki host.

## Performance

No benchmark was run. Existing inputs:

- `benchmark/config/fused_moe_gate_deepseek.json`,
  `fused_moe_gate_opt.json`, `moe_fused_gate.json`, `grouped_topk.json`,
  `vllm_topk_softmax.json`, `sgl_topk_softmax.json`, and the MoE
  align/permute/sum configs.
- There is **no `moe_softmax_topk` benchmark config**; the nearest
  `vllm_topk_softmax`/`sgl_topk_softmax` configs are different ops.
- There is **no `moe_swiglu_dynamic_quantize` benchmark config**; the nearest
  `fused_silu_mul_per_group_quant_*` config is the SGLang op.
- TileKernels reuses its pytest functions with `--run-benchmark`; no separate
  benchmark file exists.

Source-reported C600-U numbers are in `performance_claims`. They were not
reproduced and do not apply to C500/C550.

## Variant Selection

1. **DeepSeek/SGLang group-top-k with correction bias**: 
   `moe-mcoplib-gate-deepseek`. The topk 8/9 constraint must match the model.
2. **Plain softmax top-k with float32 gating**: `moe-mcoplib-softmax-topk`.
   Do not pass bf16/fp16 gating; the host rejects it.
3. **Routing/scatter front-end for quantized experts**:
   `moe-mcoplib-init-routing`; exact-match output.
4. **Fused SwiGLU + per-token quant**: `moe-mcoplib-swiglu`.
5. **W4A16 fused MoE**: `moe-mcoplib-w4a16-unbuilt` only after proving the
   build; the mctlassEx `FusedMoeGEMM` Python API is the documented runtime
   surface.
6. **TileLang MoE on C500**: `moe-tileops-experts`, experimental because the
   selected kernel may be the NVIDIA-named MMA path.
7. **TileKernels algorithm reference**: `moe-tilekernels-top2-gate`,
   experimental; no MACA build/CI.

No variant is preferred: none has both a passing correctness run and a
benchmark run.

## Known Issues

- **GLM MoE gate uses a full 64-lane sort**; when `NUM_EXPERTS % 64 != 0`,
  padded lanes with a 0.0 sentinel produce wrong experts/NaN (fix
  `8aada6c7`). See `pattern-wave64-partial-mask`.
- **`moe_align_block_size` counted `-1` top-k ids as expert 0** before
  `f325795a` added `ignore_invalid_expert`; padding routes are not real
  experts. See `pattern-op-schema-drift`.
- **`moe_align` padding writes can cross the allocation** when
  `max_num_tokens_padded % 4 != 0`, and a missing prefix barrier corrupts
  adjacent buffers (`e80a8a19`). See `pattern-silent-wrong-answer`.
- **Router op namespace drift**: `fp32_router_gemm` lives in `_C` (stable
  fragment, `torch_bindings.cpp:996`), while the MoE ops live in `_moe_C`;
  calling `_moe_C.fp32_router_gemm` fails. `router_gemm_bf16_fp32` was
  removed. See `pattern-op-schema-drift`.

- **Manual 032 says the gate supports NVIDIA A100/H100.** This is a manual
  generation bug; the repo is MACA-only.
- **Manual 011's formula section is copied from `moe_swiglu_dynamic_quantize`**,
  not from `moe_softmax_topk`. The signature and parameters on that page are
  correct; the formula is not.
- **Routing weights are float32 in code**, while manual 032 says fp16/bf16.
- **`moe_softmax_topk` enforces float32 only** (`CHECK_DTYPE(...Float)`), while
  manual 011 lists fp16/bfloat16/float32.
- **Gate `torch.check` message says "Expected topk = 8"** even when it allows
  9. The real rule is: 8 without shared experts, 9 with one.
- **Only E in {256,320,384,448} is instantiated**; other expert counts fall
  through to no kernel.
- **`moe_fused_w4a16_cuda.cu` is NOT built.** Commit `f325795` removed the
  `sgl_moe_fused_w4a16` target from CMake/setup. Selection is experimental and
  correctness is unverified. The same applies to the
  `sgl_moe_fused_w4a16` pybind module.
- **mcoplib W4A16 status handling and manual claim** (mcoplib `39511c53`). The
  fused launch only `assert`s the `Status` (`moe_fused_w4a16_cuda.cu:114-115`),
  which NDEBUG
  removes, so a selector failure is silent at the fused call; the kernel-M
  query does throw via `TORCH_CHECK` (`:41-46`). The manual's statement that
  failure returns a default `kernel_size.m()`
  (`docs/mcoplib算子说明书.md:12971`) contradicts the source: there is no
  arch gate in the C++ path and failure throws. The same page also contradicts
  itself on `group`: the parameter table calls it the batch/expert count
  (`:12967`), the formula says it divides `K` (`:12957`), and the call example
  labels `group = 64` as “组大小” (`:12990`). The code settles the meaning as
  the `BatchedGemmCoord` batch (`moe_fused_w4a16_cuda.cu:37`) and keeps the
  quantization `group_size = 64` as a separate hardcode (`:40`); treat the
  formula and example text as wrong.
- **The mctlassEx `FusedMoeGEMM` wrapper is not a safe fallback without input
  validation.** When blockwise mode is selected without `group_size`, the wheel
  executes `raise "group_size must be configured in blockwise mode."`
  (`FusedMoeGEMM.py:73-78`); at runtime that is a `TypeError` ("exceptions must
  derive from BaseException"), not a deliberate error type. It also silently
  returns `None` for unsupported dtype combinations. Check the dtype/scale
  contract before calling.
- **TileOPs `MMA` is not MACA**: `MoEGroupedGEMMMMAKernel` is an NVIDIA
  sm80/86/89 matrix-multiply path; arch 80 selection on C500 does not make it
  a MetaX kernel.
- **TileOPs shared-expert MACA file is orphaned**: not imported, tested, or
  benchmarked.
- **TileKernels-Metax has no MACA build/CI**; its README still requires NVIDIA
  SM90/SM100 + CUDA 13.1. It is an algorithm reference plus ported fragments.
- **No benchmark result** is stored for gate, softmax-topk, routing, or SwiGLU.

## Sources

- `doc-mcoplib-operator-manual` — pages 010 (`moe_swiglu_dynamic_quantize`),
  011 (`moe_softmax_topk`), 032 (`fused_moe_gate_deepseek`), 088/149/188
  (topk_softmax / topk_sigmoid / topk_softplus_sqrt family), 090/092/093
  (align block size), 100 (`mctlass_moe_w4a16_gemm_kernel_mnk`).
- `doc-mcoplib-moe-w4a16` — W4A16 mctlassEx arguments, group_size 64,
  pack_factor 2, unbuilt caveat.
- `doc-mcoplib-c600-optimization-guide` — cases D and L source-reported
  numbers.
- `repo-mcoplib-readme` — pinned repository and mctlassEx context.
- `repo-tileops-readme` — 13 MACA files, 3 wired, `is_maca()` strategy.
- `repo-tilekernels-readme` — partial MetaX port, NVIDIA README, 32/64-thread
  kernel choices.
- `commit-mcoplib-39511c53f37e` — snapshot head for all mcoplib code paths.
- `commit-mcoplib-f325795aac1e` — removed the `sgl_moe_fused_w4a16` extension
  target; direct evidence for the unbuilt W4A16 caveat.
- `commit-tileops-metax-f7e03a759435` — MoE tuning shape construction fix in
  `moe_grouped_gemm.py`.
- `commit-tilekernels-metax-6de5ba78ca3c` — SwiGLU + per-token cast precision
  fix.
- `sdk-maca-3-8-2-6` — compile-time environment and C550 absence.
- `exp-c500-device-query` — C500 runtime properties.
