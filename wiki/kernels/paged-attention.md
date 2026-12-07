---
id: kernel-paged-attention
title: Paged attention (decode and prefill) on MACA
type: kernel
chips: [c500, c550]
tags:
  - maca
  - metax
  - attention
  - paged-attention
  - decode
  - prefill
  - paged
  - kv-cache
  - gqa
  - causal
  - split-k
  - benchmark-suite
  - test
confidence: source-reported
reproducibility: snippet
kernel_types: [paged-attention, attention, decode]
languages: [cuda-cpp, tilelang]
dtypes: [fp16, bf16, fp32, fp8-e4m3, fp8-e5m2]
related: [kernel-flash-attention, kernel-flashmla, kernel-kv-cache, kernel-rope, pattern-int-overflow, template-mcflashinfer-batch-decode]
sources:
  - doc-mcoplib-operator-manual
  - repo-mcoplib-readme
  - repo-mcflashinfer-readme
  - repo-tileops-readme
  - commit-tileops-metax-60437414d718
  - repo-flashattn-kvcache-contract
  - exp-c500-device-query
  - sdk-maca-3-8-2-6
variants:
  - variant_id: paged-mcoplib-v1
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/attention/paged_attention_v1.cu
    code_sha256: 9cec350c2c5d2ee0ccaca0718f5b4c858fd2d4c8c828330c52f49bf9c89e9cb2
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "out/query [num_seqs, num_heads, head_size]; head_size in {32,64,80,96,112,120,128,192,256}"
        - "key_cache [num_blocks, num_kv_heads, head_size/x, block_size, x]; value_cache [num_blocks, num_kv_heads, head_size, block_size]"
        - "block_size in {8,16,32}; alibi optional; block-sparse parameters supported when blocksparse_vert_stride > 1"
        - "kv_cache_dtype auto/fp8/fp8_e4m3/fp8_e5m2 with k_scale/v_scale"
        - "C550: fp16/bf16 KV only; fp8/fp8_e4m3/fp8_e5m2 KV is C550-excluded until a C550 correctness run"
    correctness:
      status: unverified
      test_sources:
        - unit_test/test_paged_attention_v1.py
      tolerance: "no numeric comparison; the test only times calls and calls mcoplib.lmdeploy.paged_attention_v1, not torch.ops._C.paged_attention_v1"
      notes: "The only test does not exercise this binding. Correctness of the _C entry is therefore unverified."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/paged_attention_v1.json"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "vLLM-compatible baseline paged decode; the only test times mcoplib.lmdeploy, not this binding. Use with an external numeric check."
  - variant_id: paged-mcoplib-v2
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/attention/paged_attention_v2.cu
    code_sha256: ae33df83150813e689bf2b2ae74f8c7a3ca80815a69f40cc7e877ea123b77bee
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "v1 contract plus exp_sums [num_seqs,num_heads,max_num_partitions], max_logits [same], tmp_out [num_seqs,num_heads,max_num_partitions,head_size]"
        - "same head_size and block_size sets as v1"
        - "C550: fp16/bf16 KV only; FP8 KV is C550-excluded until a C550 correctness run"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no unit test"
      notes: "Split-KV partition variant; the repository has no paged_attention_v2 test."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/paged_attention_v2.json"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Use only with an external numeric harness; no in-repo test."
  - variant_id: paged-mcflashinfer-decode
    repository: mcflashinfer
    source_commit: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
    code_path: csrc/batch_decode.cu
    code_sha256: d18e8beabe085db5a3cbc596ee0c18a59cdbf181c6867baf20c3f7f0b10cea19
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp8-e4m3, fp8-e5m2]
      shape_constraints:
        - "BatchDecodeWithPagedKVCacheKernel: q [batch, num_qo_heads, head_dim]"
        - "page_size {1,3,7,16}; batch {1,2,4,8}; qo heads 32; kv heads {32,8,4}; head_dim {64,128,256}"
        - "kv_layout NHD or HND; pos_encoding_mode {0,1}; FP16/BF16/FP8 E4M3/E5M2 KV"
        - "C550: fp16/bf16 KV only; FP8 E4M3/E5M2 KV is C550-excluded until a C550 correctness run"
    correctness:
      status: partial
      test_sources:
        - src/test_batch_decode.cu
      tolerance: "atol=rtol=1e-3 in the GoogleTest reference comparison"
      notes: "GoogleTest source is not wired into a CMake target; no Python tests in the fork."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "src/bench_batch_decode.cu (nvbench, source-only)"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "FlashInfer-compatible paged decode; only for a McFlashInfer stack."
  - variant_id: paged-mcflashinfer-prefill
    repository: mcflashinfer
    source_commit: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
    code_path: csrc/batch_prefill.cu
    code_sha256: c023d1e4a9b185cb965b14a13d4aa90ab0a3cae98012d85af40efb04f994e73f
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp8-e4m3]
      shape_constraints:
        - "BatchPrefillWithPagedKVCacheKernel and ragged sibling; q [qo_len, num_qo_heads, head_dim]"
        - "page_size 1 or 16 in tests; head_dim {64,128,256}; kv heads {4,8,32} short or {1,2,8} long"
        - "causal/non-causal, short/long/one-hot/zero-context, FP16/BF16/FP8 E4M3"
        - "C550: fp16/bf16 KV only; FP8 E4M3 KV is C550-excluded until a C550 correctness run"
    correctness:
      status: partial
      test_sources:
        - src/test_batch_prefill.cu
      tolerance: "atol=rtol=1e-3"
      notes: "Source-only GoogleTest; no CMake target."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "src/bench_batch_prefill.cu (nvbench, source-only)"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Paged prefill, not decode; overlaps the FlashAttention page's McFlashInfer prefill variant."
  - variant_id: paged-tileops-gqa
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/attention/gqa/paged.py
    code_sha256: 4136f7b4113329c3bb5c5a46cdbd14ffc869dbbc008a297200242b6491a8a4d5
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp8-e4m3]
      shape_constraints:
        - "q [T_q, H, D]; k_cache/v_cache [NP, PS, H_kv, D]; block_table [B, W]; cache_seqlens [B]; cu_seqlens_q [B+1]"
        - "H % H_kv == 0; PS > 0; optional q_scale/k_scale/v_scale for FP8"
        - "C550: fp16/bf16 KV only; FP8 KV is C550-excluded until a C550 correctness run"
        - "page_size must be at least block_N for a page to hold a tile; one-page-holds-tile requires page_size % block_N == 0"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_gqa_paged.py
        - tests/ops/test_gqa_paged_autotune.py
      tolerance: "workloads/numerics.py defaults: fp16 rtol=atol=1e-3, bf16 1.6e-2"
      notes: "GQAPagedFwdOp at src/tileops/manifest/spec/attention.yaml:214; tests not run here."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_gqa.py (manifest workloads)"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Spec-driven TileLang paged GQA; the broadest paged contract here (GQA, FP8 KV, sinks, rope)."
correctness_status: unverified
benchmark_status: unmeasured
hardware_validation: source-reported
performance_claims: []
---

# Paged attention (decode and prefill) on MACA

For a runnable library starting point, see the
[McFlashInfer batch decode template](../templates/operator-template-mcflashinfer-batch-decode.md).
For block tables, see
[block sparse attention index offsets](../patterns/int-overflow.md#block-sparse-attention-index-offsets)
for stride units, pointer bounds and index width.

## Operator Contract

Paged attention reads K/V from a block-addressed cache:

```text
for each request b:
  gather pages block_table[b, 0:ceil(seq_len[b]/block_size)]
  S = Q[b] K_cache^T * scale + alibi/mask
  O[b] = softmax(S) V_cache
```

The vLLM-style layout separates K and V caches:

| Tensor | Layout |
|---|---|
| `out`, `query` | `[num_seqs, num_heads, head_size]` |
| `key_cache` | `[num_blocks, num_kv_heads, head_size/x, block_size, x]` |
| `value_cache` | `[num_blocks, num_kv_heads, head_size, block_size]` |
| `block_tables` | `[num_seqs, max_num_blocks_per_seq]` int32 |
| `seq_lens` | `[num_seqs]` int32 |

`x` is the vector width used by the K-cache packing. `head_size` is one of
{32, 64, 80, 96, 112, 120, 128, 192, 256}; `block_size` is one of {8, 16, 32}
in this build. `paged_attention_v2` adds split-KV partition buffers:
`exp_sums`, `max_logits`, and `tmp_out`, each partitioned by
`max_num_partitions`. `kv_cache_dtype` accepts auto/fp8/fp8_e4m3/fp8_e5m2 with
`k_scale`/`v_scale`. Block-sparse attention is selected when
`blocksparse_vert_stride > 1`.

McFlashInfer uses its own paged contract: `q [batch, num_qo_heads, head_dim]`,
paged `k/v` with `page_size` and `kv_layout` (NHD/HND), `kv_indptr`,
`kv_last_page_len`, and optional positional encoding. TileOPs uses a
block-table contract with explicit `cache_seqlens` and `cu_seqlens_q`, plus
optional FP8 scales, sinks, and RoPE tables.

## Implementations (cross-repo)

- **mcoplib vLLM `_C` v1/v2** (`op/vllm/attention/paged_attention_v1.cu`,
  `..._v2.cu`, `attention_kernels.cuh`): upstream FasterTransformer/vLLM code,
  compiled for MACA by cucc but with no file-local MetaX marker. v1 is the
  single-pass decode; v2 is the split-KV partition + reduce form.
- **mcoplib LMDeploy** (`op/lmdeploy/ops/attention/attention_kernels.cu`):
  a separate paged-attention binding (`mcoplib.lmdeploy`). The file named
  `unit_test/test_paged_attention_v1.py` actually calls this binding.
- **McFlashInfer** (`csrc/batch_decode.cu`, `csrc/batch_prefill.cu`):
  FlashInfer's `BatchDecodeWithPagedKVCacheKernel` and paged/ragged prefill
  kernels, with xcore1000/1500 specialization inside `prefill.cuh`; the decode
  file is a generic CUDA body compiled for MACA.
- **TileOPs-Metax** (`src/tileops/_kernels/attention/gqa/paged.py`):
  `GQAPagedFwdKernel`, a TileLang paged GQA kernel with runtime request
  lengths, FP8 KV conversion at shared-memory load, optional rope/sinks, and
  split-key programs. The Op is `GQAPagedFwdOp` (`attention.yaml:214`).
- **TileOPs MHA** (`src/tileops/_kernels/attention/mha/decode_paged_ws.py`):
  a paged MHA decode kernel, distinct from the GQA Op.

## Variants

| Variant | Repository | Commit | Path | Correctness | Selection |
|---|---|---|---|---|---|
| `paged-mcoplib-v1` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/vllm/attention/paged_attention_v1.cu` | unverified | experimental |
| `paged-mcoplib-v2` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/vllm/attention/paged_attention_v2.cu` | unverified | experimental |
| `paged-mcflashinfer-decode` | mcflashinfer | `4d23f89fab846c48f40dc096a90fcb2b3ea3e006` | `csrc/batch_decode.cu` | partial | experimental |
| `paged-mcflashinfer-prefill` | mcflashinfer | `4d23f89fab846c48f40dc096a90fcb2b3ea3e006` | `csrc/batch_prefill.cu` | partial | experimental |
| `paged-tileops-gqa` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/attention/gqa/paged.py` | partial | supported |

Commit URLs:
`https://github.com/MetaX-MACA/mcoplib/commit/39511c53f37e309128284b5fd0097cbe3ee721de`,
`https://github.com/MetaX-MACA/McFlashInfer/commit/4d23f89fab846c48f40dc096a90fcb2b3ea3e006`,
`https://github.com/MetaX-MACA/TileOPs-Metax/commit/916221870e092fff9c2219ef7d15f2e52299e141`.

## MACA Implementation

The v1 host (`op/vllm/attention/paged_attention_v1.cu:163`) switches on
`head_size` (nine cases) and `block_size` (8/16/32), then dispatches on the KV
cache dtype. It uses `VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize` to
opt into the per-block dynamic shared memory, and the upstream
FasterTransformer/vLLM kernel signature
`vllm::paged_attention_v1_kernel<T, CACHE_T, HEAD_SIZE, BLOCK_SIZE,
NUM_THREADS, KV_DTYPE, IS_BLOCK_SPARSE>`. There is **no** `__MACA_ARCH__` or
`__builtin_mxc_*` in these files; the MACA port is at the build layer.

```cpp
// op/vllm/attention/paged_attention_v1.cu @ 39511c53
void paged_attention_v1(
    torch::Tensor& out,     // [num_seqs, num_heads, head_size]
    torch::Tensor& query,   // [num_seqs, num_heads, head_size]
    torch::Tensor& key_cache,   // [num_blocks, num_heads, head_size/x, block_size, x]
    torch::Tensor& value_cache, // [num_blocks, num_heads, head_size, block_size]
    int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens,
    int64_t block_size, int64_t max_seq_len,
    const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const int64_t tp_rank,
    const int64_t blocksparse_local_blocks,
    const int64_t blocksparse_vert_stride,
    const int64_t blocksparse_block_size,
    const int64_t blocksparse_head_sliding_step);
```

v2 launches the same per-partition kernel and a second reduce kernel; the host
calls `paged_attention_v2_launcher` with `exp_sums`, `max_logits`, and
`tmp_out` plus the same 19-argument contract.

McFlashInfer's decode kernel is a generic `BatchDecodeWithPagedKVCacheKernel`
in `include/flashinfer/attention/decode.cuh`, parameterized by head dim, page
size, and KV layout; the MACA flags come from `flashinfer/jit/core.py`
(`-DUSE_MACA`, both xcore offload targets). Its prefill path is the one with
`__MACA_ARCH__ == 1000/1500` dispatch.

TileOPs `GQAPagedFwdKernel` is TileLang. It folds the KV group into the row
axis so one CTA owns a KV head and `block_M` query rows; request lengths are
runtime values, and the grid is an upper bound with per-tile exits. It loads a
page only when the tile's `block_N` fits the page; FP8 q/cache is converted to
16-bit in shared memory, and scales act on scores/output.

## Optimization Techniques

- **Partitioned decode (v2)**: splits the key range across partitions and
  reduces `exp_sums`/`max_logits`/`tmp_out`; this is the main long-context
  parallelism lever in the mcoplib path.
- **Block-size and head-size specialization**: compile-time `HEAD_SIZE`,
  `BLOCK_SIZE`, `NUM_THREADS`, and `KV_DTYPE` allow fully unrolled inner loops
  and static shared-memory layouts.
- **Packed K cache**: the `[head_size/x, block_size, x]` layout makes K loads
  coalesced across the `x` vector and block dimension.
- **Dynamic shared memory**: the host opts into the maximum dynamic smem so
  logits/output staging fits for large head sizes.
- **Block sparse**: `IS_BLOCK_SPARSE` plus vertical-stride parameters skip
  whole blocks; no separate sparse kernel is needed.
- **FP8 KV**: `k_scale`/`v_scale` dequantize on load; the McFlashInfer decode
  test covers E4M3/E5M2.
- **TileOPs paging**: one CTA per KV head and block of query rows, page-size
  awareness, FP8 conversion in shared memory, optional rope/sinks, and split
  key programs.

## Hardware Applicability

**C500.** The paged v1/v2 files are generic CUDA compiled for xcore1000; they
contain no C500-specific code. The C500 device query reports 104 APs, a
64-thread wave, 2048 threads/AP, and 64 KiB shared memory. The dynamic shared
memory request must fit that budget.

**C550.** Manual pages 034/035 claim C500/C550. No C550 hardware was
available, and no file has a C550 branch. Treat C550 as source-reported.

**C600/C600U.** The manual says C500/C550 only, but
`benchmark/config/paged_attention_v1.json` and `..._v2.json` list
`MetaX C500`, `MetaX C600-UL`, and `Metax C600-U` as device names. This is a
direct manual-vs-benchmark contradiction. The kernels themselves are generic;
C600U support is plausible but unverified.

## Correctness

- **v1**: `unit_test/test_paged_attention_v1.py` is a standalone benchmark
  script. It imports `mcoplib.lmdeploy`, builds a paged decode input, calls
  `mcoplib_ops.paged_attention_v1`, and measures time. `compare_ops()` only
  prints `mcoplib_time`; there is **no accuracy comparison**. It does not call
  `torch.ops._C.paged_attention_v1`. Therefore the `_C` v1 binding has no
  effective test.
- **v2**: no unit test at all. Only
  `benchmark/config/paged_attention_v2.json` exists.
- **McFlashInfer decode**: `src/test_batch_decode.cu` (GoogleTest) covers page
  sizes 1/3/7/16, batch 1/2/4/8, qo heads 32, kv heads 32/8/4, head dim
  64/128/256, FP16/BF16/FP8 E4M3/E5M2, atol=rtol=1e-3. It is not wired into a
  build target.
- **McFlashInfer prefill**: `src/test_batch_prefill.cu`, page 1/16, hdim
  64/128/256, short/long/one-hot/zero-context, 1e-3. Also unwired.
- **TileOPs**: `tests/ops/test_gqa_paged.py` and
  `test_gqa_paged_autotune.py`, using the shared dtype tolerance table.

Boundary cases: last-page length, page size smaller than `block_N`, zero-length
requests, `H/H_kv` ratios, causal boundary, block-sparse vertical stride,
FP8 scales, and `max_seq_len` padding to `block_size`.

## Performance

No benchmark was run. Available inputs:

- `benchmark/config/paged_attention_v1.json` and `..._v2.json`; the harness
  verifies a golden with a cosine gate before timing (default 0.999999), then
  uses 10 warmup iterations and 100 samples.
- McFlashInfer `src/bench_batch_decode.cu` and `bench_batch_prefill.cu`
  (nvbench; reports runtime plus global-memory read/write throughput).
- TileOPs `benchmarks/ops/bench_gqa.py` (manifest workloads).

No stored latency or bandwidth result exists in the repository for these
paged kernels. Do not infer C500 performance from the C600-U store/reshape
case studies; those are different ops.

## Variant Selection

1. **vLLM-compatible paged decode on C500, with an external numeric check**:
   `paged-mcoplib-v1`.
2. **Long-context decode where split-KV partitions are needed**:
   `paged-mcoplib-v2`, experimental because it has no test.
3. **FlashInfer AOT stack**: the McFlashInfer decode/prefill variants,
   experimental; their tests are source-only.
4. **TileLang, GQA, FP8 KV, sinks, or rope fused into paged attention**:
   `paged-tileops-gqa`, the broadest contract in this page.

There is no verified preferred variant: none has both a passing correctness
run and a benchmark run.

## Known Issues

- **The v1 "unit test" does not test v1.** It times the LMDeploy binding and
  performs no accuracy comparison. This is the most misleading filename in the
  paged-attention corpus.
- **v2 has no unit test.**
- **Manual 034/035 contradicts the benchmark device list**: C500/C550 only vs
  C500/C600-UL/C600-U.
- **Only block sizes 8/16/32 are compiled**; sizes 1/2/4/64/128/256 are
  deliberately omitted to reduce compile time.
- **Only nine head sizes are compiled**; other multiples of 16 require a code
  change, despite the upstream comment saying extension is easy.
- **The K-cache `x` packing is implicit** in the layout; a caller that passes a
  plain `[blocks, kv_heads, block, head_dim]` cache will read wrong data.
- **McFlashInfer tests/benchmarks are unwired** (no CMake), and the README
  discourages JIT.
- **McFlashInfer paged decode is generic CUDA**, not one of the xcore1000/
  xcore1500 specializations; only prefill/MLA have file-local arch dispatch.
- **TileOPs paged selection has no file-local `is_maca` branch**; MACA behavior
  comes from the generic TileLang target and the neighbouring GQA decode
  config, so re-verify the chosen config on C500.
- **TileOPs `GQADecodeLongContextKernel` dropped C500 at `60437414`**: the
  commit adds `supported_archs=[90]` (previously inherited `[80,89,90]`,
  `decode.py:908`), silently removing the C500 long-context split; the commit
  body only frames it as SM90 measurement scope. Do not read the old C500
  applicability from the inherited gate.

### flashattn paged/dequant path (`8f279843`)

Pin `8f279843ce18cb5c1c9e695267e28060d0b6273c` (`flashattn`; API evidence
`repo-flashattn-kvcache-contract`). Generator and dispatch context is on
[kernel-flash-attention](flash-attention.md#maca-implementation); the
write-side contract is on [kernel-kv-cache](kv-cache.md). All items below are
source-read at this pin, not runtime-verified.

- **Page-size validation contradicts its own README.** The TORCH path requires
  a positive power of two (`flash_api_fwd.cpp:346`;
  `flash_api_fwd_kvcache.cpp:74,378`), while `README_MX.md:305,384` says
  "multiple of 256". The rules are wrong in both directions: 768 is a multiple
  of 256 but rejected, and 2/4/8 are below the documented minimum but accepted.
  `page_size == 1` is further limited to `head_size_rounded == 128`
  (`flash_api_fwd.cpp:435`; `flash_api_fwd_kvcache.cpp:133`). Page addressing
  shifts by `__builtin_ctz(page_block_size)` (e.g.
  `flash_attn/utils/utils.h:2059,2373,2501,2521`), so power-of-two is the real
  contract. This is a doc/code mismatch, not a proven kernel bug for small
  power-of-two pages.
- **INT8-dequant scale copy ignores its own masks at every page size.**
  `copy_b32_scale_page_one` (used for all dequant page sizes) computes
  `row_mask` and `col_mask` but issues an unpredicated
  `__builtin_mxc_ldg_b32` (`flash_attn/utils/utils.h:2467-2477`), and the
  resolver indexes `block_table` with the unvalidated row
  (`flash_attn/utils/utils.h:2058-2064`).
  Callers in `fwd_kernel/xcore1000/flash_fwd_split_kernel_k64_dequant.h:235,264,272,296,332,350`
  forward `Is_even_K` (235 and 272 also forward `Is_even_MN`), so tail blocks
  can read scales or page ids out of range. Reachability: the dequant API
  requires head dim 128 and paged KV (`flash_api_fwd_kvcache.cpp:353,567`).
  Runtime severity depends on the `block_table` allocation.
- **Append/paged forces the split kernel while `num_splits` defaults to 0.**
  `mha_fwd_kvcache` copies the caller's `num_splits` and forces the split
  kernel for appended K, `cache_batch_idx`, or paged KV
  (`flash_api_fwd_kvcache.cpp:281-282`); the dequant host never stores its own
  `num_splits` argument, so the memset default 0 reaches its forced-split
  launch (`:324,588`; `flash_api/flash_parameter_utils.cpp:40`). The Python
  default is 0 (`flash_attn_interface.py:1539,1710`) and the docstrings claim 0
  selects a heuristic (`:1617-1619,1737`), but no wired TORCH-path code
  normalizes 0: the heuristic in `compute_params_numsplits`
  (`flash_api/flash_splitkv.cpp:121-165`, heuristic call at :160) and
  `update_params_numsplits` (`:167-183`) is definition-only, and the C API
  handles `num_splits < 1` separately
  (`capi/src/flash_parameter_utils.cpp:317-320`;
  `capi/src/flash_set_fwd_kvcache_parameter.cpp:186`). The launcher passes it
  to the grid helper (`flash_fwd_split_launch_template.h:32`), whose non-1
  branch computes a zero x/y/z extent (`flash_performance_mode.cpp:169-214`);
  the split dispatch sets `block_type=2` (`flash_fwd_dispatch_template.h:84`),
  i.e. a zero y extent. MACA behavior for a zero grid extent is unverified
  (launch error, no-op, or one block).

## Sources

- `doc-mcoplib-operator-manual` — pages 034 (`paged_attention_v1`), 035
  (`paged_attention_v2`), and 036 (`merge_attn_states`).
- `repo-mcoplib-readme` — pinned repository and build context.
- `repo-mcflashinfer-readme` — FlashInfer port, AOT/JIT guidance, unwired
  tests.
- `repo-tileops-readme` — spec-driven TileLang model and MACA status.
- `README_MX.md:305,384` — raw file at the pin; page-size wording.
- `repo-flashattn-kvcache-contract` — paged/append/dequant gates at the pin.
- `exp-c500-device-query` — C500 runtime properties.
- `sdk-maca-3-8-2-6` — compile-time environment and C550 absence.

## Worked template

The [BF16 grouped split-KV decode template](../../artifacts/templates/standalone-decode-attention/README.md)
uses a contiguous KV cache. It was rebuilt on C500, passed the independent
reference and KDA benchmark evidence check, and measured 28.42× on its main
workload against its task baseline. See the
[replay record](../../artifacts/templates/standalone-decode-attention/replay-c500/benchmark.json).
The paged variants in this page have different cache-addressing and mask
contracts.
