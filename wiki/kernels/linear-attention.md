---
id: kernel-linear-attention
title: Linear attention (DeltaNet, GDN, KDA, GLA) on MACA
type: kernel
chips: [c500, c550]
tags:
  - maca
  - metax
  - linear-attention
  - deltanet
  - gated-delta-net
  - kda
  - attention
  - scan
  - kernel-fusion
  - shared-memory-tiling
  - wave-reduction
  - xcore-1000
  - benchmark-suite
  - test
confidence: source-reported
reproducibility: snippet
kernel_types: [linear-attention, deltanet, gated-delta-net, kda, scan]
languages: [cuda-cpp, tilelang]
dtypes: [bf16, fp32]
related: [kernel-flash-attention, kernel-paged-attention, kernel-moe]
sources:
  - doc-mcoplib-operator-manual
  - repo-mcoplib-readme
  - repo-tileops-readme
  - exp-c500-device-query
  - sdk-maca-3-8-2-6
  - commit-mcoplib-39511c53f37e
  - commit-tileops-metax-1539e91bfa0a
  - commit-tileops-metax-38344c5b8f25
variants:
  - variant_id: la-mcoplib-delta-chunk
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/chunk_gated_delta_rule_fwd_h_native.cu
    code_sha256: e402f0205ea2c2c9ccc9e56fc7187877c412284304c8f493f859c24245ea56c1
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [bf16]
      shape_constraints:
        - "chunked gated delta-rule forward hidden-state scan; chunk size divides seq_len"
        - "state [B,H,Dk,Dv]; Dk/Dv per the head config; sequence can be long"
        - "__MACA_ARCH__ 1000/1008 enables kC500DeviceImage and a compact W panel"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_chunk_delta_rule_cuda_vs_triton.py
        - unit_test/test_triton_sglang_chunk_delta_h.py
      tolerance: "numeric cross-check against the Triton peer; tolerance is set in the test"
      notes: "Tests read, not run. The benchmark config triton_sglang_chunk_delta_h.json targets the Triton peer, not this CUDA entry."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/triton_sglang_chunk_delta_h.json is the Triton peer, not this native entry"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "CUDA-native chunk scan with a dedicated C500 device image."
  - variant_id: la-mcoplib-sigmoid-gating
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/fused_sigmoid_gating_delta_rule_update_native.cu
    code_sha256: b76d5e95b50630585eaba6287b9cc4e6105692e893ae041c424f816385c74420
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [bf16]
      shape_constraints:
        - "decode update with sigmoid gating; precompute + recurrent kernels"
        - "value_block (BV) 4, 8, 16, or 32; group widths 64/32/16/8 follow BV"
        - "q/k/v/decay/beta precomputed into a flat workspace consumed by the recurrent launch"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_fused_sigmoid_gating_delta_rule_update.py
        - unit_test/test_fused_sigmoid_gating_delta_rule_update_target_shapes.py
        - unit_test/test_fused_sigmoid_gating_delta_rule_update_xcore1000.py
      tolerance: "numeric comparison against the reference in each test; dedicated xcore1000 variant"
      notes: "Tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/fused_sigmoid_gating_delta_rule_update.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Decode-time gated delta-rule update; has a dedicated C500/xcore1000 test."
  - variant_id: la-mcoplib-kda
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/kimi_k3/fused_kda_decode_kernel.cu
    code_sha256: bc04264acc6f2b600539fe07aeb5a941767842f5be4303026fe18f89f01bd99b
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550, c600u]
      dtypes: [bf16, fp32]
      shape_constraints:
        - "x [B, 3*H*128]; weight fp32; conv_state [.., 3*dim]; raw_g/raw_beta; a_log; dt_bias; state fp32; out bf16"
        - "one decode step per sequence; head counts templated in 8/16/... sets"
        - "state stride >= num_heads*dim*dim; x stride(1) == 1"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_fused_kda_decode.py
      tolerance: "numeric comparison in the test"
      notes: "Manual page 084 lists C500/C550/C588/C600/C600U/C600UL; tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/fused_kda_decode.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Kimi-K3 KDA decode; fp32 state, bf16 I/O."
  - variant_id: la-mcoplib-gdn
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/gdn/fused_gdn_decode_kernel.cu
    code_sha256: 238192dd17e6a25f213b91a633ebc635195b8e2df146fd4064c8268e3d5c81a9
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [bf16, fp32]
      shape_constraints:
        - "gdn decode post-conv + MTP: mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens, output_gate, norm_weight, out"
        - "key_width % (2*kDimK) == 0; state_indices [..]; num_tokens > 0"
        - "value head count and kDimK/kDimV fixed by the kernel template"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_fused_gdn_decode_post_conv_mtp.py
      tolerance: "numeric comparison in the test"
      notes: "Tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/fused_gdn_decode_post_conv_mtp.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Gated DeltaNet decode after convolution, including MTP accepted-token bookkeeping."
  - variant_id: la-tileops-deltanet-bwd-maca
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/linear_attention/deltanet/deltanet_bwd_maca.py
    code_sha256: ead06975886d0199cf1de6e1f2ae34b71219fb47ed3ec5b2b015f23952c05bd5
    backend: maca
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp32, bf16]
      shape_constraints:
        - "DeltaNet backward: bwd_parallel + dh_recurrence + wu_bwd, all MACA smem-safe"
        - "V-tile BV=32 and 64 KiB/block dynamic shared memory"
        - "dim_v % BV == 0"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no wired test"
      notes: "Not exported by deltanet/__init__.py; the generic DeltaNet tests exercise the non-MACA path."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Real MetaX code but orphaned in this snapshot."
  - variant_id: la-tileops-gdn-dense-maca
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/linear_attention/gdn/dense_maca.py
    code_sha256: f4aaf0dc89795d46a000123d0819abadb697a572749ce593c14e3e52830d45d3
    backend: maca
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [bf16]
      shape_constraints:
        - "equal-length GDN prefill; skips Hopper fused_gdr_h/fused_gdr_fwd mbarrier kernels"
        - "chunk_size candidates 64/32/16; output tiles 128/64/32/16"
        - "64 KiB shared-memory cap with 2 KiB slack"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no wired test"
      notes: "Orphaned: gdn/__init__.py exports only the non-MACA GDN kernels. supported_archs still lists [80,89,90], which is a leftover NVIDIA-style gate."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "MACA prefill path, not integrated; direct import only."
  - variant_id: la-tileops-kda-cuda
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/linear_attention/kda/decode.py
    code_sha256: 178c26efdbf32c7ebf18d616e24a66980d51ce24bde4064e4b99d844b89cf41d
    backend: cuda
    language: tilelang
    applicability:
      chips: [unknown]
      dtypes: [bf16]
      shape_constraints:
        - "single-token KDA decode over a caller-owned state; seq_len == 1"
        - "supported_archs [80,89,90]; NVIDIA-targeted TileLang program"
        - "dim_k/dim_v, l2norm, gate_in_kernel, scale, value_heads"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_kda.py
      tolerance: "shared dtype table; tests target the TileLang op, not a MACA backend"
      notes: "This is the CUDA/TileLang KDA path; it is not the mcoplib MACA KDA kernel."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_kda.py"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Listed to distinguish the CUDA path from the MACA KDA kernel; do not select for C500."
  - variant_id: la-tileops-gla-fwd-maca
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/linear_attention/deltanet/gla/gla_fwd_maca.py
    code_sha256: 396d6a7ab398c558b3be240f986d3e038f790c39468042467541ab7760235daf
    backend: maca
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [bf16, fp32]
      shape_constraints:
        - "GLA forward o-kernel with sub-chunk / V-tile streaming"
        - "only Pass-2 o shrinks shared buffers when the full-chunk layout exceeds 64 KiB/block"
        - "block_v resolved from dim_v and GEMM_MIN_N"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no wired test"
      notes: "Orphaned: not imported by the GLA Op; the generic GLA path is what runs."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "MACA-specific GLA fragment; use only by direct import with an external harness."
correctness_status: partial
benchmark_status: unmeasured
hardware_validation: source-reported
performance_claims: []
---

# Linear attention (DeltaNet, GDN, KDA, GLA) on MACA

## Operator Contract

Linear attention replaces the quadratic attention matrix with a recurrent
state. The gated delta rule updates a `[Dk, Dv]` state per head:

```text
S_t = exp(g_t) * S_{t-1} + beta_t * k_t (v_t - k_t^T S_{t-1})^T
o_t = q_t^T S_t
```

Variants differ in the gate (`g_t`), the normalization of q/k, the chunking
strategy, and whether the decode step is fused with convolution or MTP
bookkeeping. Chunked forms compute intra-chunk and inter-chunk contributions
separately; the state is kept in fp32 even when inputs/outputs are bf16.

| Entry | Contract | State / dtypes |
|---|---|---|
| `chunk_gated_delta_rule_fwd_h` | chunked hidden-state scan; `chunk_gated_delta_rule_fwd_h_native_out` writes the result | bf16 I/O; chunk-local state |
| `fused_sigmoid_gating_delta_rule_update_native_out` | precompute (gate/beta/qk norms) + recurrent decode update | bf16 I/O; fp32 gate/state intermediates |
| `fused_kda_decode` | one Kimi-K3 KDA decode step: qkv conv, gated delta rule, output gate/norm | x bf16, weight/state fp32, out bf16 |
| `fused_gdn_decode_post_conv_mtp` | Gated DeltaNet decode after convolution; `num_accepted_tokens` and `cu_seqlens` for MTP | a/b bf16, a_log fp32, out bf16 |
| TileOPs `DeltaNetChunkBwd` | MACA backward: bwd_parallel + dh_recurrence + wu_bwd | fp32 state; BV=32 |
| TileOPs `GatedDeltaNetDensePrefill` | equal-length GDN prefill, chunked | bf16; chunk 64/32/16 |
| TileOPs `KDAFwd` | single-token decode over caller-owned state | bf16; NVIDIA-targeted |
| TileOPs `GLAFwd` | GLA forward with sub-chunk/V-tile streaming | bf16/fp32; MACA fragment |

## Implementations (cross-repo)

- **mcoplib native linear attention**:
  - `op/chunk_gated_delta_rule_fwd_h_native.cu` (chunk scan; CUDA peer of the
    Triton chunk-delta kernel),
  - `op/fused_sigmoid_gating_delta_rule_update_native.cu` (precompute +
    recurrent decode update),
  - `op/vllm/kimi_k3/fused_kda_decode_kernel.cu` (KDA decode),
  - `op/vllm/gdn/fused_gdn_decode_kernel.cu` (GDN decode post-conv + MTP),
  - `op/sglang/csrc/attention/chunk_kda_fwd_intra_token_parallel.cu`,
  - `op/vllm/mamba/mamba_ssm/selective_scan_fwd.cu` and
    `op/sglang/csrc/mamba/causal_conv1d.cu` for the SSM/convolution side.
- **mcoplib Triton peers** (`test_chunk_delta_rule_cuda_vs_triton.py`,
  `test_triton_sglang_chunk_delta_h.py`, `benchmark/config/triton_sglang_chunk_delta_h.json`):
  the benchmark config for chunk-delta is the **Triton peer**, not the native
  `.cu` entry. This is the clearest CUDA-vs-Triton distinction in the corpus.
- **TileOPs-Metax** (`src/tileops/_kernels/linear_attention/`): generic
  DeltaNet/GDN/GLA/KDA TileLang programs plus 7 `*_maca.py` fragments. The
  generic path (not the MACA fragment) is what the Ops and tests use.
- **TileKernels-Metax**: has **no linear-attention kernel** in this snapshot.
  Its directories are `moe/`, `quant/`, `transpose/`, `engram/`, `mhc/`,
  `modeling/`, `torch/`, `testing/`. Do not list it as a linear-attention
  implementation.

### The orphaned MACA files

TileOPs has 13 `*_maca.py` files plus `csrc/streaming_load_maca.h`; only
`gemm_maca.py`, `argreduce_maca.py`, and `streaming_load_maca.h` are wired.
Eleven MACA files are orphaned repo-wide. Seven are linear-attention:

1. `deltanet/deltanet_bwd_maca.py`
2. `deltanet/compute_w_u_bwd_maca.py`
3. `deltanet/gated_deltanet/gated_deltanet_fwd_maca.py`
4. `deltanet/gated_deltanet/gated_deltanet_bwd_maca.py`
5. `deltanet/gla/gla_fwd_maca.py`
6. `deltanet/gla/gla_bwd_maca.py`
7. `gdn/dense_maca.py`

The other four orphans are `attention/gqa/gqa_bwd_maca.py`,
`gemm/grouped/grouped_gemm_persistent_maca.py`,
`moe/shared_expert_mlp_maca.py`, and
`moe/moe_grouped_gemm_persistent_fused_act_maca.py`. Orphaned means no Op
class, test, benchmark, or workload imports them; direct import is possible but
unverified.

## Variants

| Variant | Repository | Commit | Path | Correctness | Selection |
|---|---|---|---|---|---|
| `la-mcoplib-delta-chunk` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/chunk_gated_delta_rule_fwd_h_native.cu` | partial | supported |
| `la-mcoplib-sigmoid-gating` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/fused_sigmoid_gating_delta_rule_update_native.cu` | partial | supported |
| `la-mcoplib-kda` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/vllm/kimi_k3/fused_kda_decode_kernel.cu` | partial | supported |
| `la-mcoplib-gdn` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/vllm/gdn/fused_gdn_decode_kernel.cu` | partial | supported |
| `la-tileops-deltanet-bwd-maca` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `.../deltanet/deltanet_bwd_maca.py` | unverified | experimental |
| `la-tileops-gdn-dense-maca` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `.../gdn/dense_maca.py` | unverified | experimental |
| `la-tileops-kda-cuda` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `.../kda/decode.py` | partial | experimental |
| `la-tileops-gla-fwd-maca` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `.../gla/gla_fwd_maca.py` | unverified | experimental |

Commit URLs:
`https://github.com/MetaX-MACA/mcoplib/commit/39511c53f37e309128284b5fd0097cbe3ee721de`,
`https://github.com/MetaX-MACA/TileOPs-Metax/commit/916221870e092fff9c2219ef7d15f2e52299e141`.

## MACA Implementation

The chunk scan has the most explicit C500 specialization:

```cuda
// op/chunk_gated_delta_rule_fwd_h_native.cu @ 39511c53
// Both xcore1000 and xcore1008 belong to the C500 device branch.
#if defined(__MACA_ARCH__) && \
    ((__MACA_ARCH__ == 1000) || (__MACA_ARCH__ == 1008))
constexpr bool kC500DeviceImage = true;
#else
constexpr bool kC500DeviceImage = false;
#endif
```

`kC500DeviceImage` selects a compact W panel at compile time; other device
images keep the original full panel. The file uses `__builtin_mxc_*` and
`maca_bfloat16.h`.

`fused_sigmoid_gating_delta_rule_update_native.cu` has a precompute kernel
(gate decay, beta, Q/K inverse norms into one workspace) and multiple recurrent
kernels: register-resident, shared-multirow, vector, pipelined (double-buffered
next-step Q/K/decay panel), and multirow. The launch picks BV/GroupWidth pairs
(4/64, 8/32, 16/16, 32/8) and uses `__builtin_mxc_stg_b32_predicator`. A
dedicated `..._xcore1000.py` test covers the C500 image.

`fused_kda_decode` templates the head count and has raw/selected launch
variants (`launch_kda_decode_many_heads_raw`,
`launch_kda_decode_many_heads_selected`); `x` is bf16, weight/state are fp32,
and the output is bf16. `fused_gdn_decode_post_conv_mtp` launches a
`__launch_bounds__(kThreads, 2)` post-conv kernel with state indices,
`cu_seqlens`, and accepted-token counts for MTP.

TileOPs MACA fragments use a 64 KiB/block shared-memory cap. DeltaNet backward
tiles V by `BV=32`; GDN prefill chooses chunk sizes 64/32/16 and output tiles
128/64/32/16; GLA forward shrinks only the Pass-2 `o` buffers when the
full-chunk layout would exceed 64 KiB. These are real MACA adaptations, but
they are orphaned. Note that the GDN MACA class still declares
`supported_archs = [80, 89, 90]`, a leftover NVIDIA-style gate that does not
match its MACA-only purpose.

## Optimization Techniques

- **Chunked scan**: splits the sequence into chunks, computes intra-chunk
  output and inter-chunk state separately, and reduces the sequential
  dependency to one state update per chunk.
- **Compile-time C500 image**: `kC500DeviceImage` compacts the W panel for
  xcore1000/xcore1008, saving registers/shared memory on C500.
- **Fused precompute**: gate decay, beta, and Q/K inverse norms are
  materialized once into a flat workspace, so the recurrent kernel does not
  recompute them.
- **V-tiling for shared memory**: BV=32 (TileOPs DeltaNet) and BV/GroupWidth
  pairs (mcoplib recurrent) keep the state tile under the MACA 64 KiB budget.
- **Double-buffered recurrence**: the pipelined recurrent kernel prefetches the
  next step's Q/K/decay panel.
- **Register-resident and multirow variants**: avoid shared-memory round trips
  when a lane can own `VL` contiguous values.
- **FP32 state**: state and gates stay fp32 even with bf16 I/O, avoiding
  recurrence drift.
- **MTP bookkeeping fusion**: GDN decode consumes `num_accepted_tokens` and
  `cu_seqlens` in the same kernel.

## Hardware Applicability

**C500.** The chunk scan, sigmoid-gating update, and GDN decode have
xcore1000/xcore1008 paths. The C500 device query reports 104 APs, a 64-thread
wave, 2048 threads/AP, and 64 KiB shared memory. The dedicated
`test_fused_sigmoid_gating_delta_rule_update_xcore1000.py` is direct C500
evidence.

**C550.** Manual page 084 (`fused_kda_decode`) lists C500/C550/C588/C600/
C600U/C600UL. No C550 host was available, and there is no C550-specific
branch. Treat C550 as source-reported.

**C600-U.** Only the KDA manual page lists C600U. No KDA/GDN/DeltaNet C600U
test or benchmark was found. Do not transfer C600-U numbers from MoE or KV
cache cases.

## Correctness

- **mcoplib chunk delta**: `test_chunk_delta_rule_cuda_vs_triton.py` and
  `test_triton_sglang_chunk_delta_h.py` compare the native/Triton paths.
- **mcoplib sigmoid gating**: three tests, including a dedicated xcore1000
  image and target-shape coverage.
- **mcoplib KDA**: `test_fused_kda_decode.py`.
- **mcoplib GDN**: `test_fused_gdn_decode_post_conv_mtp.py`.
- **TileOPs generic DeltaNet/GDN/GLA/KDA**: `tests/ops/test_deltanet.py`,
  `test_gdn.py`, `test_gla.py`, `test_kda.py`; these cover the generic TileLang
  paths, not the orphaned `*_maca.py` files.
- **TileOPs MACA fragments**: no wired tests.
- **TileKernels**: no linear-attention tests because there is no
  linear-attention kernel.

No test was executed on this wiki host. Boundary cases: chunk size divisibility,
short sequences (less than one chunk), zero-length sequences, head counts,
value_block/BV choices, fp32 state strides, MTP accepted-token counts, and
l2norm/gate-in-kernel switches.

## Performance

No benchmark was run. Available inputs:

- `benchmark/config/fused_sigmoid_gating_delta_rule_update.json`,
  `fused_kda_decode.json`, `fused_gdn_decode_post_conv_mtp.json`,
  `causal_conv1d_fwd.json`, and `selective_scan_fwd.json`.
- `benchmark/config/triton_sglang_chunk_delta_h.json` is the **Triton peer**
  benchmark, not the native CUDA chunk scan. Do not cite it as a measurement
  of `chunk_gated_delta_rule_fwd_h`.
- TileOPs `bench_deltanet.py`, `bench_gdn.py`, `bench_gla.py`, `bench_kda.py`.

The C600-U Triton guide reports a KDA pure-read gather wall of about 838 GB/s
(57% of streaming), but that is a hardware characterization, not a kernel
benchmark on this page.

## Variant Selection

1. **Chunked DeltaNet forward hidden-state scan on C500**:
   `la-mcoplib-delta-chunk`.
2. **Decode-time sigmoid-gated delta-rule update**:
   `la-mcoplib-sigmoid-gating` (the only linear-attention variant with a
   dedicated xcore1000 test).
3. **Kimi-K3 KDA decode**: `la-mcoplib-kda`.
4. **Gated DeltaNet decode after convolution, including MTP**:
   `la-mcoplib-gdn`.
5. **TileLang MACA DeltaNet/GDN/GLA fragments**: the TileOPs `*_maca`
   variants, experimental and orphaned; use only with a direct-import harness.
6. **CUDA/TileLang KDA reference**: `la-tileops-kda-cuda`, experimental and
   not for C500.

No variant is preferred: none has both a passing correctness run and a
benchmark run.

## Known Issues

- **Seven of the eleven orphaned TileOPs MACA files are linear attention.**
  The GQA-bwd, group-GEMM, and MoE orphans are outside this page. None of the
  seven has an Op, test, benchmark, or workload reference.
- **`supported_archs` in a MACA file can be misleading**: six of the seven
  linear-attention `*_maca.py` files (DeltaNet bwd, GDN fwd/bwd, GLA fwd/bwd and
  GDN dense) carry the stale class gate `[80,89,90]` even though they exist for
  MACA; only the helper `compute_w_u_bwd_maca.py` has no class/gate. Treat the
  gate as a stale NVIDIA-style leftover, not evidence of NVIDIA support, and
  not as evidence that the MACA files run on C500.
- **The chunk-delta benchmark config is the Triton peer**, not the native
  `.cu` entry.
- **TileKernels has no linear-attention kernel**; do not cite its Engram/mHC
  code as one.
- **The CUDA/Triton/MACA split is real**: mcoplib has native `.cu` and Triton
  peers; TileOPs has generic TileLang, MACA fragments, and NVIDIA-targeted
  KDA; these paths share the math, not the lowering.
- **Manual chip strings are heterogeneous**: KDA lists six chips; DeltaNet and
  GDN have no dedicated manual page. C600U support is unverified.
- **State is fp32** while I/O is bf16; a caller that allocates bf16 state will
  fail the host checks.
- **No benchmark result** is stored for any variant on this page.

## Sources

- `doc-mcoplib-operator-manual` — page 084 (`fused_kda_decode`); the manual
  has no standalone DeltaNet/GDN pages, so the code is the contract.
- `repo-mcoplib-readme` — pinned repository and build context.
- `repo-tileops-readme` — 13 MACA files, only 3 wired, the 11 orphan list, and
  the `is_maca()` strategy.
- `exp-c500-device-query` — C500 runtime properties.
- `sdk-maca-3-8-2-6` — compile-time environment and C550 absence.
- `commit-mcoplib-39511c53f37e` — snapshot head for all mcoplib code paths.
- `commit-tileops-metax-1539e91bfa0a` — GLA decode key-tile constraint fix
  (generic path).
- `commit-tileops-metax-38344c5b8f25` — GDN narrow prefill chunk staging
  (generic path).
