---
id: kernel-rope
title: Rotary Position Embedding (RoPE) on MACA
type: kernel
chips: [c500, c550]
tags:
  - maca
  - metax
  - rope
  - positional-encoding
  - attention
  - in-place-update
  - vectorized-loads
  - operator-manual
  - benchmark-suite
  - test
confidence: source-reported
reproducibility: snippet
kernel_types: [rope, positional-encoding]
languages: [cuda-cpp, tilelang]
dtypes: [fp16, bf16, fp32]
related: [kernel-rmsnorm, kernel-flash-attention, kernel-flashmla, kernel-kv-cache]
sources:
  - doc-mcoplib-operator-manual
  - repo-mcoplib-readme
  - commit-mcoplib-39511c53f37e
  - repo-tileops-readme
  - repo-mcflashinfer-readme
  - exp-c500-device-query
  - exp-c500-mcoplib-rmsnorm-rope-20261218
version_sensitive: vs-mcoplib-0.4.10-runtime
variants:
  - variant_id: rope-mcoplib-fused
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/fused_rope.cu
    code_sha256: aacf00413dcf8aef86f53d299338b36899b234a8d9098fdd5b1e21d615e7ef57
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "qkv is [seq, qkv_num, num_head, head_dim], contiguous and updated in place"
        - "cos/sin are [seq, head_dim/2]; manual 002 states head_dim = 2*cos.size(1)"
        - "indexes is an optional int64 [seq] position map; without it, seq_id is the position"
        - "thread_num = num_head*head_dim/16; head_dim must make that a useful block size"
    correctness:
      status: unverified
      test_sources:
        - unit_test/test_rope.py
        - unit_test/test_fused_split_gemma_rmsnorm_rope.py
      tolerance: "test_rope.py is timing-only (warmup 10, rep 100) and contains no numeric assertion; no tolerance is enforced"
      notes: "The dedicated test is timing-only. test_fused_split_gemma_rmsnorm_rope.py targets a different fused op, so it does not establish this entry's numerics."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/fused_rope_fwd.json"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Use when the caller has a packed in-place QKV buffer and a precomputed half-width cos/sin table."
  - variant_id: rope-mcoplib-vllm
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/pos_encoding_kernels.cu
    code_sha256: 91dd824f625bb880ef54bd9e3807062d51136f783fd3379e2dc67e1b83c44d68
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "rotary_embedding(q, k, cos_sin_cache, positions, rotary_dim, is_neox, ...)"
        - "q/k have a head dimension as the last axis; cos_sin_cache is [max_position, rotary_dim]"
        - "positions is an integer tensor; rotary_dim is even and <= head_dim"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_op_rotary_embedding.py
        - unit_test/test_lmdeploy_rotary_embedding.py
      tolerance: "cosine similarity >= 0.9999 (test_op_rotary_embedding.py)"
      notes: "Tests were read, not run. This is the vLLM-compatible entry, not the fused in-place QKV entry."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/vllm_rotary_embedding.json and benchmark/config/batched_rotary_embedding.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Choose when the caller already uses separate q/k tensors and vLLM's cos_sin_cache convention."
  - variant_id: rope-tileops-tilelang
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/rope.py
    code_sha256: 58e2ef719b5d5f8bae5daa185ca3c94968a8f5b43dad5193448fc8039aa592b0
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "1D layout [S, D] or 2D layout [B, S, H, D]"
        - "D > 0 and D % 2 == 0; base > 0"
        - "neox (split-half) or interleaved (adjacent-pair) rotation"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_rope.py
      tolerance: "workloads/numerics.py defaults: fp16 rtol=atol=1e-3, bf16 1.6e-2, fp32 1e-5"
      notes: "Five manifest variants: RoPE, RoPELlama31, YaRN, LongRoPE, RoPENeoxPositionIds; tests not run here."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_rope.py (manifest workloads)"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Only entry here that covers the frequency-table schemes (YaRN, LongRoPE, Llama-3.1) as first-class manifest ops."
  - variant_id: rope-mcflashinfer
    repository: mcflashinfer
    source_commit: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
    code_path: csrc/rope.cu
    code_sha256: 60a3ffc0404b5b27ba775fd618515c087a3a66c056adee72d74a73c2e2f16c56
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "apply_rope(q, k, q_rope, k_rope, indptr, ...), apply_rope_pos_ids(...), apply_rope_pos_ids_cos_sin_cache(...)"
        - "cos_sin_cache is [max_seq_len, rotary_dim]; q/k last dimension must be contiguous"
        - "llama-style or interleaved rotation selected at the host API"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no rope test in the McFlashInfer fork"
      notes: "The source file exists and is compiled by the AOT/JIT build, but no correctness test or benchmark covers it."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Only relevant inside a McFlashInfer-based stack; unverified on MACA."
correctness_status: partial
benchmark_status: unmeasured
hardware_validation: source-reported
performance_claims: []
---

# Rotary Position Embedding (RoPE) on MACA

## Operator Contract

RoPE rotates each query/key vector by a position-dependent angle. For a pair
`(x_even, x_odd)` and a frequency `theta`:

```text
interleaved: y_even = x_even*cos(theta) - x_odd*sin(theta)
             y_odd  = x_odd *cos(theta) + x_even*sin(theta)

neox:        split x into halves x1, x2
             y1 = x1*cos(theta) - x2*sin(theta)
             y2 = x2*cos(theta) + x1*sin(theta)
```

The `neox` convention rotates the two halves of a head against each other;
`interleaved` rotates adjacent pairs. The frequency table (`cos`, `sin`) is
computed by the caller or by the Op layer, not by the kernel.

| Entry | Signature | Shapes | Dtypes |
|---|---|---|---|
| `mcoplib.op.fused_rope_fwd` | `(qkv, cos, sin, indexes=None, force_bf16_attn=False) -> qkv` | `qkv [seq, qkv_num, num_head, head_dim]`; `cos/sin [seq, head_dim/2]`; `indexes` int64 `[seq]` | fp16, bf16 |
| `mcoplib.op.fused_rope_bwd` | same arguments | same in-place layout | fp16, bf16 |
| vLLM `_C.rotary_embedding` | `(q, k, cos_sin_cache, positions, rotary_dim, is_neox, ...)` | separate q/k `[..., head_dim]`; cache `[max_pos, rotary_dim]` | fp16, bf16, fp32 |
| TileOPs `RoPEFwdOp` | `x [S,D]` or `[B,S,H,D]` | `D % 2 == 0`, `base > 0` | fp16, bf16, fp32 |
| McFlashInfer `apply_rope*` | q/k tensors + indptr or positions + cache | q/k `[tokens, heads, head_dim]` | fp16, bf16 |

The fused mcoplib entry is **in-place**: the input `qkv` buffer is both source
and destination, and the function returns the same tensor. The manual's
`fused_rope_fwd` page (002) and `fused_rope_bwd` page (003) document
`qkv [seq, qkv_num, num_head, head_dim]`, `cos/sin [seq, head_dim/2]`, and
`head_dim = 2*cos.size(1)`. The Q, K, and V regions are packed along
`qkv_num`; the kernel rotates the Q and K regions and leaves V untouched. For
`force_bf16_attn=True` with fp16 input, the file reinterprets the storage as
bf16 and returns a bf16 view rather than performing a numeric cast.

## Implementations (cross-repo)

- **mcoplib fused RoPE** (`op/fused_rope.cu` + `kernel/fused_rope_kernel.h`):
  the default-op forward and backward, one CTA per token, 16-byte vector loads,
  in-place QKV. `USE_MACA` selects the `mcStream_t` handle. The same file
  returns bf16-through-fp16-storage when `force_bf16_attn` is set.
- **mcoplib default `rotary_embedding`** (`op/rotary_embedding.cu`): decode,
  NeoX fallback, and prefill kernels; a separate prefill/decode API from the
  fused entry. `op/rope_train.cu` provides `rotary_pos_emb_forward/backward`
  for training.
- **mcoplib vLLM `_C`** (`op/vllm/pos_encoding_kernels.cu`):
  `rotary_embedding` and `batched_rotary_embedding`, generic vLLM ports; the
  vLLM `test_op_rotary_embedding.py` exercises this entry.
- **mcoplib SGLang** (`op/sglang/csrc/elementwise/rope.cu`,
  `pos_enc.cu`, `fused_rotary_emb.cu`): `apply_rope_pos_ids_cos_sin_cache` and
  fused variants; manual page 109. There are also DeepSeek-V4 fused
  norm+RoPE+KV-insert kernels (`op/fused_deepseekv4_qkv_rms_norm_rope.cu`,
  `op/vllm/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu`) and an indexer
  norm+RoPE kernel (`op/indexer_norm_rope.cu`).
- **TileOPs-Metax** (`src/tileops/_kernels/rope.py`): one kernel core with
  neox/interleaved rotation, 1D/2D layouts, and five frequency schemes wired in
  the Op layer (`rope.yaml`).
- **McFlashInfer** (`csrc/rope.cu` + `include/flashinfer/pos_enc.cuh`): five
  `BatchQKApplyRotary*` kernel variants and host `apply_rope`,
  `apply_rope_pos_ids`, `apply_rope_pos_ids_cos_sin_cache`.

## Variants

| Variant | Repository | Commit | Path | Correctness | Selection |
|---|---|---|---|---|---|
| `rope-mcoplib-fused` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/fused_rope.cu` | partial | supported |
| `rope-mcoplib-vllm` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/vllm/pos_encoding_kernels.cu` | partial | supported |
| `rope-tileops-tilelang` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/rope.py` | partial | supported |
| `rope-mcflashinfer` | mcflashinfer | `4d23f89fab846c48f40dc096a90fcb2b3ea3e006` | `csrc/rope.cu` | unverified | experimental |

Commit URLs:
`https://github.com/MetaX-MACA/mcoplib/commit/39511c53f37e309128284b5fd0097cbe3ee721de`,
`https://github.com/MetaX-MACA/TileOPs-Metax/commit/916221870e092fff9c2219ef7d15f2e52299e141`,
`https://github.com/MetaX-MACA/McFlashInfer/commit/4d23f89fab846c48f40dc096a90fcb2b3ea3e006`.

## MACA Implementation

The fused host function (`op/fused_rope.cu:12`) derives
`head_dim_half = cos.size(1)` and launches `dim3(seq)` blocks with
`num_head*head_dim/16` threads. Each thread owns 8 elements of one head, loads
`cos`, `sin`, Q, and K with `float4` accesses, rotates in fp32 registers, and
writes back to the same buffer. The device kernel is in
`kernel/fused_rope_kernel.h`:

```cuda
// kernel/fused_rope_kernel.h @ 39511c53
int seq_id = blockIdx.x;
int thread_per_head = blockDim.x / num_head;      // head_dim / 16
int num_head_id = threadIdx.x / thread_per_head;
int head_dim_id = threadIdx.x % thread_per_head * 8;
int q_index = seq_id * qkv_num * num_head * head_dim
            + num_head_id * head_dim + head_dim_id;
int k_index = q_index + num_head * head_dim;
int seq_index = indexes == nullptr ? seq_id : indexes[seq_id];
int sin_cos_index = seq_index * head_dim_half + head_dim_id;
*(float4*)(&cos_value[0]) = *(float4*)(&cos[sin_cos_index]);
*(float4*)(&sin_value[0]) = *(float4*)(&sin[sin_cos_index]);
```

The launch has no `__MACA_ARCH__` branch; the same xcore1000/xcore1008/xcore1500/
xcore1600 images compile it. The vLLM entry is a generic vLLM port compiled by
cucc. The TileOPs entry is TileLang: the kernel body receives precomputed
cos/sin, and the Op layer selects the frequency scheme and neox/interleaved
pairing.

```python
from mcoplib.op import fused_rope_fwd, fused_rope_bwd

# qkv is updated in place; cos/sin are half-width per manual 002
qkv = torch.randn(4096, 3, 64, 128, dtype=torch.bfloat16, device="cuda")
cos = torch.randn(4096, 64, dtype=torch.bfloat16, device="cuda")
sin = torch.randn(4096, 64, dtype=torch.bfloat16, device="cuda")
fused_rope_fwd(qkv, cos, sin, None, False)
# backward applies the inverse rotation to the same buffer
fused_rope_bwd(qkv, cos, sin, None, False)
```

## Optimization Techniques

- **One CTA per token**: the fused kernel maps `blockIdx.x` to the sequence
  position, so each token's Q/K/V heads are handled without inter-block
  synchronization.
- **16-byte vector access**: cos, sin, Q, and K are read with `float4` loads;
  each thread holds 8 values per head and rotates in fp32.
- **In-place update**: no separate output allocation; the QKV buffer is read
  and written once.
- **Position indirection**: `indexes` is an optional int64 map, allowing
  paged/varlen position ids without recomputing the table.
- **Fusion with normalization and KV cache**: production DeepSeek paths use
  `fused_rms_norm_rope`, `fused_rmsnorm_rope_quant_reshape_and_cache`, and the
  DeepSeek-V4 qnorm+RoPE+insert kernels to avoid separate passes.
- **TileLang scheme specialization**: TileOPs keeps the rotation core shared
  and specializes the frequency table in the Op layer.

## Hardware Applicability

**C500.** Manual pages 002/003 list C500/C550/C588/C600. The fused file has no
C500-specific branch, but it is compiled for xcore1000/xcore1008 in the mcoplib
CMake. The C500 device query reports a 64-thread wave and 64 KiB shared
memory; the fused kernel does not use shared memory.

**C550.** Source-reported only: the manual lists C550, and no C550 host was
available. There is no file-local C550 branch.

**C600/C600U.** Manual 002/003 list C588/C600 but not C600U. The build also
compiles xcore1600. No fused-RoPE-specific C600U kernel was found; treat C600U
as unverified for this entry. The separate DeepSeek-V4 and qknorm+RoPE kernels
have their own C600-U/MACA handling.

## Installed-wheel observation (2026-12-18)

A one-card C500 GPU 0 run (seed `20261218`) of installed
`mcoplib 0.4.13+g7419a0a` (op binary SHA256 `e645d538...1e23`, runtime MACA
3.10.1.11) called `mcoplib.op.rotary_embedding` with BF16 packed QKV. Three
packed NeoX configs passed 3/3 against the FP32 rotate-half reference:
(q=4, kv=2, head_dim=128, rope_dim=128, batch=2, cache_len=16, q_len=4;
q=8, kv=4, head_dim=128, rope_dim=128, cache_len=32, q_len=1;
q=4, kv=2, head_dim=128, rope_dim=64, cache_len=16, q_len=3) at
`atol=rtol=1e-2`, `cos>=0.999998`, `max|out - bf16(ref)| <= 3.15e-9`.

This binds only to the installed binary and recorded inputs (short build
commit `7419a0a`, full SHA unknown); it is not a run of `fused_rope.cu` or the
vLLM `_C` variant and does not cover interleaved RoPE, other dtypes/shapes,
C550/C600U, or performance. Evidence:
`exp-c500-mcoplib-rmsnorm-rope-20261218`.

## Correctness

- `unit_test/test_rope.py` is a timing script: it builds random `qkv`, `cos`,
  and `sin`, calls forward and backward, and prints mean times. It has **no
  numeric assertion**, so it cannot establish correctness.
- `unit_test/test_op_rotary_embedding.py` checks the default
  `rotary_embedding` entry with cosine similarity `>= 0.9999`, including
  prefill and decode cases.
- `unit_test/test_rope_train.py`, `test_deepseek_qk_rope.py`,
  `test_dsv4_norm_rope.py`, `test_fused_split_gemma_rmsnorm_rope.py`, and
  `test_fused_mla_absorb_rope.py` cover the specialized RoPE/fusion variants.
- TileOPs `tests/ops/test_rope.py` uses the manifest workload rows and the
  shared dtype tolerance table.
- McFlashInfer has no RoPE test in this snapshot.

Boundary conditions worth testing explicitly: `head_dim` even; `cos/sin` width
exactly `head_dim/2`; `indexes` int64 and in range; `seq == 0`; fp16 with
`force_bf16_attn`; and `qkv_num` values other than 3.

## Performance

No benchmark was run. Available inputs:

- `benchmark/config/fused_rope_fwd.json` for the fused entry.
- `benchmark/config/rotary_embedding.json`, `vllm_rotary_embedding.json`,
  `batched_rotary_embedding.json`, `apply_rope_pos_ids_cos_sin_cache.json`,
  and several DeepSeek-V4 fused norm+RoPE configs.
- The benchmark harness verifies a golden with a cosine gate before timing;
  the fused RoPE entry has no dedicated numeric unit test, so the harness
  verification is the stronger check when it is run.

The repository contains no stored latency or bandwidth results for RoPE. Do
not infer performance from the CV or GEMM numbers in the optimization guides.

## Variant Selection

1. **Packed in-place QKV, prefill/decode with a half-width cos/sin table**:
   `rope-mcoplib-fused`. This is the manual 002/003 contract.
2. **Separate q/k tensors and vLLM `cos_sin_cache`**: `rope-mcoplib-vllm`.
3. **Frequency schemes (YaRN, LongRoPE, Llama-3.1) or 1D/2D layout selection**:
   `rope-tileops-tilelang`.
4. **A McFlashInfer AOT stack that already calls its rope API**:
   `rope-mcflashinfer`, but treat it as unverified.

No global winner is claimed: the entries have different signatures, layouts,
and test coverage.

## Known Issues

- **The fused RoPE test does not assert numerics.** `test_rope.py` only times
  the calls; a passing run is not a correctness signal.
- **Test tensor widths differ from the manual.** `test_rope.py` allocates
  `cos/sin` with width `head_dim` rather than `head_dim/2`; the kernel only
  reads the first `head_dim/2` values, so the test passes but does not exercise
  the documented width boundary.
- **The host does not validate `head_dim == 2*cos.size(1)`.** A mismatched
  table can produce out-of-range reads; callers must enforce the contract.
- **`force_bf16_attn` reinterprets storage.** It views fp16 data as bf16 rather
  than converting values. Confirm that this matches the producer's encoding.
- **Many RoPE surfaces**: `fused_rope`, `rotary_embedding`, `rope_train`,
  SGLang `apply_rope_pos_ids_cos_sin_cache`, DeepSeek-V4 fused norm+RoPE, and
  MLA absorption RoPE. They are not interchangeable APIs.
- **C600U is not in the fused-RoPE manual page**, even though the build
  compiles xcore1600. C600U support is unverified for this entry.
- **No benchmark result** is stored in the repository for RoPE.

## Sources

- `doc-mcoplib-operator-manual` — pages 002 (`fused_rope_fwd`), 003
  (`fused_rope_bwd`), 022/023 (`rotary_pos_emb_forward/backward`), 053
  (`batched_rotary_embedding`), 109
  (`apply_rope_pos_ids_cos_sin_cache`).
- `repo-mcoplib-readme` — pinned repository context.
- `commit-mcoplib-39511c53f37e` — snapshot head for all code paths and SHA256.
- `repo-tileops-readme` — TileOPs manifest/worker model and MACA status.
- `repo-mcflashinfer-readme` — AOT/JIT build guidance and test-wiring caveat.
- `exp-c500-device-query` — C500 runtime properties.
