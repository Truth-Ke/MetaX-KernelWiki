---
id: repo-flashattn-kvcache-contract
repo: MetaX-MACA/flashattn
repo_sha: 8f279843ce18cb5c1c9e695267e28060d0b6273c
title: flashattn kvcache append/write contract, page-size and dtype gates
source_category: upstream-code
chips: [c500, c550]
tags: [maca, kv-cache, cache, paged, attention, flash-attention, layout, quantization, dequantization]
url: https://github.com/MetaX-MACA/flashattn/blob/8f279843ce18cb5c1c9e695267e28060d0b6273c/csrc/flash_attn/flash_api/flash_api_fwd_kvcache.cpp
retrieved_at: '2026-12-01'
local_path: /mnt2/kezengxiang/inference/kerenl/flashattn/csrc/flash_attn/flash_api/flash_api_fwd_kvcache.cpp
description: "Write-on-append NHD kvcache contract; no FP8 path; INT8-dequant only."
---

# flashattn kvcache append/write contract

Pinned `8f279843ce18cb5c1c9e695267e28060d0b6273c`.

## The cache is written on append

- `flash_attn/flash_attn_interface.py:1544-1545`: "If k and v are not None,
  k_cache and v_cache will be updated *inplace* with the new values".
- Append is a compile-time kernel variant: `if constexpr (Append_KV)` in
  `csrc/flash_attn/flash_kernel/fwd_kernel/xcore1000/flash_fwd_split_kernel_hdim128_kBlockM128.h:208`.
- `copy_w_min_idx` stores new K/V into the cache rows
  (`..._kBlockM128.h:270-279`; `csrc/flash_attn/utils/utils.h:786,820`).
- Only the split kernel appends; paged/cache-batch indexing also routes there
  (`csrc/flash_attn/flash_api/flash_api_fwd_kvcache.cpp:279-282`).
- The MHA module has a separate pure-Python write:
  `flash_attn/modules/mha.py:347-373`, `kv_cache[...] = kv`, with only upper
  bound asserts.

## Layout and page size

- NHD only: docs `flash_attn/flash_attn_interface.py:1587-1591` say
  `(batch, seqlen, nheads, headdim)` or `(num_blocks, page_block_size, nheads, headdim)`.
  The clone has no `NHD`/`HND` layout parameter and no HND code path.
- `flash_api_fwd_kvcache.cpp:74`:
  `TORCH_CHECK(!paged_KV || (page_block_size > 0 && (page_block_size & (page_block_size - 1)) == 0), "Paged KV cache block size must be a power of 2!");`
- The docstring says "page_block_size must be a multiple of 256"
  (`flash_attn_interface.py:1589`) — a different rule from the code.
- The CAPI equivalent of the page-size check is commented out:
  `csrc/capi/src/flash_set_fwd_kvcache_parameter.cpp:68`; its shape checks
  (lines 96-105) are also commented out.
- `page_size == 1` is allowed only for head dim 128
  (`flash_api_fwd_kvcache.cpp:133`).
- NHD shape check: `CHECK_SHAPE(kcache, num_blocks, page_block_size,
  num_heads_k, head_size_og)` (`flash_api_fwd_kvcache.cpp:96-100`). An HND
  cache would fail unless `page_block_size == num_heads_k`.
- Inner-dim contiguity only (`stride(-1)==1`, lines 45-47); outer strides are
  read from the tensors.

## No FP8 KV; INT8 dequant only

- Repo-wide grep for `fp8|e4m3|e5m2` (excluding `mctlass/`) returns zero hits.
- Dtype gate: q fp16/bf16; `kcache.dtype() == q_dtype`; `vcache.dtype() ==
  q_dtype` (`flash_api_fwd_kvcache.cpp:37-40`). An fp8 cache cannot pass.
- `flash_attn_with_kvcache_dequant` is INT8-only: int8 cache, fp16/bf16 scales,
  `dequant_group == 8`, paged-only, head dim 128
  (`flash_attn_interface.py:1691-1735`; `flash_api_fwd_kvcache.cpp:336-342,
  353,471,567`).

## Silent-failure sites

- Append capacity is not checked: only `seqlen_q <= seqlen_k`
  (`flash_api_fwd_kvcache.cpp:172`), not
  `seqlen_k_cache + seqlen_knew <= allocated length`.
- Duplicate `cache_batch_idx` during append is documented as unspecified
  (`flash_attn_interface.py:1601-1603`), not rejected.
- If `head_size_og % 8 != 0`, the whole cache is padded, appended, then copied
  back (`flash_api_fwd_kvcache.cpp:284-291`), a hidden full-pool write.
- The clone tracks no `tests/` files; test-based claims are unverified here.
