---
id: repo-mcoplib-kv-cache-contract
repo: MetaX-MACA/mcoplib
repo_sha: 39511c53f37e309128284b5fd0097cbe3ee721de
title: mcoplib KV-cache write, reshape, quant and dequant contracts
source_category: upstream-code
chips: [c500, c550]
tags: [maca, kv-cache, cache, paged, quantization, dequantization, mla, layout, vectorized-loads, test]
url: https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/op/vllm/cache_kernels.cu
retrieved_at: '2026-12-01'
local_path: /mnt2/kezengxiang/inference/kerenl/mcoplib/op/vllm/cache_kernels.cu
description: "Line-anchored raw evidence for the KV-cache kernel family; no guidance."
---

# mcoplib KV-cache contracts (raw evidence)

Pinned at `39511c53f37e309128284b5fd0097cbe3ee721de`. Line numbers refer to
`op/vllm/cache_kernels.cu` unless stated. These are raw source facts; the
actionable contract lives in `kernel-kv-cache`.

## vLLM `reshape_and_cache`

- Host `reshape_and_cache` at lines 1223-1295. Shapes:
  `key/value [num_tokens, num_heads, head_size]`,
  `key_cache [num_blocks, num_heads, head_size/x, block_size, x]`,
  `value_cache [num_blocks, num_heads, head_size, block_size]` (standard) or
  `[num_blocks, num_heads, block_size/x, head_size, x]` (interleaved V).
  `interleaved_v` is an explicit host argument; the operator-manual prototype
  omits it.
- Host derives `block_size = key_cache.size(3)`, `x = key_cache.size(4)`,
  `h_block_count = head_size / x`. There is no check that `key_cache` is 5-D,
  that `x` divides `head_size`, that value-cache strides match the chosen
  layout, or that `key.dtype() == value.dtype()`.
- `CopyWithScaleOp` at lines 268-296. `kAuto` copies; `kInt8` rounds/saturates
  to [-127,127]; the remaining branch is hardcoded
  `c10::Float8_e4m3fn(f).x` (line 292) and saturates at +/-448, independent of
  `kv_dt`. The dispatch macro instantiates `kFp8E5M2` for both reshape kernels
  (`op/vllm/quantization/w8a8/fp8/metax/quant_utils.cuh:336-375`), so an
  `fp8_e5m2` cache request is encoded as E4M3.
- Scale is a static per-tensor reciprocal: `__builtin_mxc_rcpf(*k_scale)` in
  the kernel prologue (lines 351-361), computed once per launch.
- Fast SMEM-transpose path requires `sizeof(scalar_t)==2 && x==8 &&
  head_size%8==0` (condition at lines 397-398); otherwise scalar fallback. Key fast path
  uses `__builtin_mxc_cvt_pk4_f32tof8` only under `kFp8E4M3` (lines 557-575).
- Negative slots are skipped in every path (skips begin at 506; line 445 is the
  `slot0 >= 0` contiguity predicate), leaving the destination cache entry untouched.
- The `int8` dtype is intercepted before the shared dispatch macro and requires
  bf16 key/value (lines 1268-1277).

## vLLM `reshape_and_cache_flash`

- Kernel lines 583-660; host lines 1299-1388. Cache shape is
  `[num_blocks, block_size, num_heads, head_size]`; the layout is inferred by
  `is_contiguous_heads = (head_stride == head_size)` from `key_cache.stride(2)`
  (lines 613-659). An HND cache must be passed as a transposed view with
  logical shape `[blocks, block_size, heads, head_size]` and HND strides.
- Host reads `block_stride/page_stride/head_stride` only from `key_cache`;
  it checks `key_cache.stride(0) == value_cache.stride(0)` (line 1353) and
  nothing else about V strides.
- Token count is `slot_mapping.size(0)`, not `key.size(0)` (line 1320), to
  tolerate CUDA-graph padding.
- Specialized BF16->E4M3 prefill kernel lines 662-693, launched only when
  `num_tokens >= 512 && num_heads == 1 && head_size == 192 && block_size == 16
  && bf16 && (fp8|fp8_e4m3) && contiguous && alignment` (lines 1355-1372).
- NVFP4 is rejected unless the build targets SM100 (lines 1330-1342).

## MLA latent-cache insert

- `concat_and_cache_mla` host lines 1430-1559; kernel lines 695-740.
  Cache `[num_blocks, block_size, kv_lora_rank + pe_dim]`; entry is
  `[kv_c | k_pe]`; token count is `slot_mapping.size(0)`.
- `fp8_ds_mla` checks at lines 1455-1465: `kv_lora_rank == 512`,
  `pe_dim in {64,0}`, `kv_cache.size(2) == 656/itemsize`, `kv_c.itemsize()==2`,
  `k_pe.element_size()==2`.
- `concat_and_cache_ds_mla_kernel` lines 838-944 writes the 656-byte entry:
  `[0,512)` NoPE E4M3, `[512,528)` four fp32 per-128-tile scales,
  `[528,656)` 64 bf16 RoPE values. Tile scale is
  `2**ceil(log2(max(absmax/448, 1e-4)))`; 96 threads per token. With
  `pe_dim==0` the RoPE tail is zeroed.
- `skip_scale=true` converts with scale 1.0 and ignores the passed `scale`
  (lines 724-731); the test documents this contract.
- Fast 16-byte path for `auto` + 2-byte + contiguous + `kv_lora_rank==512` +
  `pe_dim==64` + power-of-two `block_size` + 16-byte alignment (lines
  1535-1555).
- `concat_and_cache_mla_grouped` kernel lines 784-836, host 1561-1667:
  one launch per layer group, per-layer `kv_cache_ptrs` and optional per-layer
  fp32 scales. Host rejects `fp8_e5m2` (line 1575, under `#ifdef USE_ROCM`) and requires bf16 inputs
  (lines 1585-1589).
- `concat_and_cache_mla_rope_fused` in `op/vllm/cache_kernels_fused.cu`:
  RoPE on `q_pe`/`k_pe` in place, then the same `[kv_c | k_pe]` insert;
  `kv_cache.size(2) == kv_lora_rank + rot_dim`, single fp32 scale.

## Dequant and gather

- `convert_fp8` lines 1690-1750 (marked "Only for testing"): fp8 -> half/bf16/
  fp32 via `fp8::scaled_convert`.
- `gather_and_maybe_dequant_cache` host lines 1898-1968: `block_table` and
  `cu_seq_lens` must be int32; `head_dim` must be 320/512/576 (line 1925);
  `token_to_seq` is accepted and explicitly unused (`(void)token_to_seq;`,
  line 1911).
- `cp_gather_and_upconvert_fp8_kv_cache` host lines 2260-2390: source dtype
  must be uint8/E4M3/E5M2, destination bf16, `head_dim == 576`; the row layout
  is read as 512 fp8 + 16 scale bytes + 128 RoPE bytes (lines 1971-1990).
- The FP8 decoder in `quant_utils.cuh:52-110` is software (`fp8_to_float`);
  the header states the MACA `__maca_cvt_fp8_to_halfraw` /
  `__maca_cvt_fp8x2_to_halfraw2` `__MACA_ARCH__ >= 890` fallback decodes every
  normal code to inf. The same warning appears in
  `unit_test/test_concat_and_cache_mla.py:39-49` and
  `op/vllm/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu:363-370`.

## LMDeploy `reshape_and_cache_new`

- `op/lmdeploy/ops/cache_kernels.cu`: host lines 339-386, layout kernels
  lines 201-302. `auto`-only dispatch; `kv_scale`/`v_scale` are accepted but
  never applied; `v_scale` is not passed to the layout kernels.
- Value index is `block*H*D*B + h*D*B + block_offset*D + d`, i.e. value cache
  `[blocks, heads, block_size, head_size]`, while the host comment and the
  operator manual say `[blocks, heads, head_size, block_size]`.

## Fused inserters (same cache formats)

- `op/vllm/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu` documents the same
  `fp8_ds_mla` 656-byte layout and calls itself bit-compatible with
  `concat_and_cache_ds_mla_kernel` (lines 32-38).
- `op/vllm/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu` writes an
  MXFP8 variant with 16 block scales (lines 72-74, 324-380).
- `op/sglang/csrc/memory/store.cu:19-140` is a flat (non-paged) SGLang
  `store_kv_cache`; `op/store_kv.cu` is a separate C600-U int8 quant store.
  Neither is part of the paged vLLM contract.

## Tests (read, not run for this page)

- `unit_test/test_op_vllm_reshape_and_cache.py`: bf16, int8, E4M3; both V
  layouts; cosine 0.9999 (bf16) / 0.999 (quant); header says C600-U.
- `unit_test/test_reshape_and_cache_flash.py`: auto plus `fp8`/`fp8_e4m3`
  byte-exact prefill test (head_size 192); no E5M2.
- `unit_test/test_concat_and_cache_mla.py`: auto and fp8; `skip_scale` both
  values; block_size 16/64; dtype bf16/fp16/fp32; E4M3 decode table.
- `unit_test/test_concat_and_cache_mla_grouped.py`: bf16, cosine >= 0.9999.
- `unit_test/test_gather_and_maybe_dequant_cache.py`: auto, head_dim 576.
- `unit_test/test_cp_gather_and_upconvert_fp8_kv_cache.py`: constructs the
  656-byte row as 512 fp8 + 16 scale + 128 RoPE bytes.
- `tests/kernels/attention/test_cache.py` in `MetaX-MACA/vLLM-metax` (head
  `02de88f4cbfa8904c411b3835b37b363afebe405`) covers negative slots, both V
  layouts, NHD/HND transposed views, and padded rows for the two vLLM ops.
