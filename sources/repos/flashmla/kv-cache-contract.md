---
id: repo-flashmla-kv-cache-contract
repo: MetaX-MACA/FlashMLA
repo_sha: b246af19465084b1a97d4de480c3ea0c1b356e4c
title: FlashMLA KV-cache contract and FP8 rejection
source_category: upstream-code
chips: [c500, c550, c600u]
tags: [maca, kv-cache, cache, paged, mla, attention, layout, quantization, test]
url: https://github.com/MetaX-MACA/FlashMLA/blob/b246af19465084b1a97d4de480c3ea0c1b356e4c/csrc/flash_api/flash_api.cpp
retrieved_at: '2026-12-01'
local_path: /mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/flash_api/flash_api.cpp
description: "Read-only paged MLA cache contract and exact FP8 rejection sites."
---

# FlashMLA KV-cache contract

Pinned `b246af19465084b1a97d4de480c3ea0c1b356e4c`.

## FP8 KV rejection (loud)

| Site | Exact check |
|---|---|
| `csrc/flash_api/flash_api.cpp:70` | `TORCH_CHECK(false, "Sparse fp8 MLA is not supported.");` |
| `csrc/flash_api/flash_api.cpp:85` | `TORCH_CHECK(!is_fp8_kvcache, "FP8 KV Cache is not supported.");` |
| `csrc/flash_api/flash_api.cpp:122` | `TORCH_CHECK(!is_fp8_kvcache, "flash mla with kvcache api not support fp8 now");` |
| `csrc/flash_api/flash_api.cpp:120-121` | q must be bf16/fp16; `TORCH_CHECK(kcache.dtype() == q_dtype, "query and key must have the same dtype");` |
| `flash_mla/flash_mla_interface.py:177` | docstring: `Do not support fp8 kvcahce right now.` |
| `flash_mla/flash_mla_interface.py:59-63` | legacy API raises `TypeError` when `is_fp8_kvcache` is passed |

The dtype-equality gate means fp8 cannot be smuggled in with
`is_fp8_kvcache=False`.

## Paged KV layout

- `flash_mla/flash_mla_interface.py:169-171`: `k_cache (num_blocks, page_block_size, num_heads_k, head_dim)`, `block_table (batch_size, max_num_blocks_per_seq)` int32, `cache_seqlens (batch_size)` int32.
- `csrc/flash_api/flash_api.cpp:272`: `TORCH_CHECK(head_size == 576);`
- `head_size_v` is 512; the Python API passes no separate V cache, so V is the
  first 512 lanes of the same 576-wide rows (`flash_api.cpp:116,170`).
- Inner-dim contiguity only (`q.stride(-1)==1` at `flash_api.cpp:126-132`);
  outer strides come from the tensors (`k_batch_stride = kcache.stride(0)` at
  line 220).
- `block_table` and `seqlens_k` are int32; `seqlens_k` must be fully
  contiguous (`flash_api.cpp:174-177`).
- Page size is a power of two only implicitly: `copy_page` uses
  `__builtin_ctz(page_block_size)` (`csrc/utils/utils.h:764`); no host check
  exists. Tests use block sizes 1/4/16/64 (`tests/test_flash_mla.py:106`).
- Block-table values and `cache_seqlens` vs table width are not host-checked.
- Tests NaN-poison rows past `cache_seqlens` (`tests/test_flash_mla.py:61`).

## Write path

None. The repo exposes forward inference only (`flash_mla_with_kvcache`,
`flash_mla_sparse_fwd`); cache allocation/append is the caller's job.
