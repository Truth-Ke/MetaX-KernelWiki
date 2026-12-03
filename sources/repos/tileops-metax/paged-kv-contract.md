---
id: repo-tileops-paged-kv-contract
repo: MetaX-MACA/TileOPs-Metax
repo_sha: 916221870e092fff9c2219ef7d15f2e52299e141
title: TileOPs paged KV read and write contracts (E4M3 only)
source_category: upstream-code
chips: [c500, c550]
tags: [maca, kv-cache, cache, paged, attention, layout, quantization, dequantization, tilelang, test]
url: https://github.com/MetaX-MACA/TileOPs-Metax/blob/916221870e092fff9c2219ef7d15f2e52299e141/src/tileops/_kernels/attention/paged_cache_write.py
retrieved_at: '2026-12-01'
local_path: /mnt2/kezengxiang/inference/kerenl/TileOPs-Metax/src/tileops/_kernels/attention/paged_cache_write.py
description: "Paged GQA read layout and PagedKVCacheWriteFwdOp write contract."
---

# TileOPs paged KV contracts

Pinned `916221870e092fff9c2219ef7d15f2e52299e141`.

## Read path (`GQAPagedFwdOp`)

- `src/tileops/_ops/attention/gqa/paged.py:29-31`: read-only; allocation,
  append and mutation are runtime responsibilities.
- `src/tileops/_ops/attention/gqa/paged.py:202-205`: `k_cache
  [num_pages, page_size, heads_kv, dim]`; `block_table [batch, pages]`.
- `src/tileops/_kernels/attention/gqa/paged.py:156,167,171,174,184`:
  `row = page_table[request, key // page_size] * page_size + key % page_size`.
- `src/tileops/_kernels/attention/gqa/paged.py:915-924`: cache dtype must be
  the output dtype or `float8_e4m3fn`; E5M2 is refused. Page size only needs
  to be positive. `call_spec.py:186`: head dim must be a multiple of 16.
- FP8 K/V is dequantized on load to the 16-bit compute dtype
  (`src/tileops/_kernels/attention/gqa/paged.py:70-81`), with float32 scales
  shaped `[1]` or `[B, H_kv]` (`src/tileops/manifest/spec/attention.yaml:252-263`).
  Missing kernel-level scales become 1.0 (`gqa/paged.py:1029-1035,1296-1309`);
  the op layer is supposed to reject FP8 without a scale via the manifest.
- Padding rows: scores are masked by `key >= kv_len` and V is clamped at the
  cut tile so NaN/inf tails cannot enter the weighted sum
  (`gqa/paged.py:140-148,176-180,188-195`). Tests poison stale rows with
  NaN/inf (`tests/ops/test_gqa_paged.py:188-192,759-762`).
- The kernel does not bounds-check `block_table` values; the manifest declares
  `in_range(0, NP)` (`attention.yaml:234`) but value-level enforcement on the
  read path was not exercised.

## Write path (`PagedKVCacheWriteFwdOp`)

- `src/tileops/_ops/attention/paged_cache_write.py:25-35`: `slot_mapping`
  int64 `[tokens]`, each entry a flattened row `page*page_size + offset`;
  `-1` skips. With an FP8 cache, rows are divided by the scale and cast to
  E4M3FN.
- `src/tileops/_kernels/attention/paged_cache_write.py:64-67,90-91`:
  `if slot >= 0: KPages[slot, col] = cast(float32, K)/KScale[0]` for FP8;
  plain copy for 16-bit.
- `src/tileops/_kernels/attention/call_spec.py:994-1013`: distinct
  non-negative in-pool slots are the caller's obligation; out-of-pool slots
  and non-positive scales are not checked.
- Manifest cache dtypes are fp16/bf16/E4M3 only; FP8 requires `k_scale`
  (`attention.yaml:772-782`).
- Tests assert exact equality (`Exact(rtol=0, atol=0)`) for written rows and
  that `-1` slots leave sentinel-filled pools untouched
  (`tests/ops/test_paged_kv_cache_write.py:118,167-175`;
  `workloads/attention/paged_cache_write.py:115-119`). Op-level rejection of
  FP8-without-scale and unsupported dtypes is tested at
  `tests/ops/test_paged_kv_cache_write.py:203-224`.
