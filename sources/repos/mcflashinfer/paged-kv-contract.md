---
id: repo-mcflashinfer-paged-kv-contract
repo: MetaX-MACA/McFlashInfer
repo_sha: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
title: McFlashInfer paged KV append contract and FP8 E4M3/E5M2 support
source_category: upstream-code
chips: [c500, c550]
tags: [maca, kv-cache, cache, paged, attention, layout, quantization, dequantization, test]
url: https://github.com/MetaX-MACA/McFlashInfer/blob/4d23f89fab846c48f40dc096a90fcb2b3ea3e006/csrc/page.cu
retrieved_at: '2026-12-01'
local_path: /mnt2/kezengxiang/inference/kerenl/McFlashInfer/csrc/page.cu
description: "append_paged_kv_cache layout, dtype-cast behavior, and FP8 KV tests."
---

# McFlashInfer paged KV append contract

Pinned `4d23f89fab846c48f40dc096a90fcb2b3ea3e006`.

## Layout

- `flashinfer/page.py:311`: `append_paged_kv_cache` is the write entry point
  (custom op registered at `flashinfer/page.py:133-134`).
- `flashinfer/page.py:340-357`: NHD `[max_num_pages, page_size, num_kv_heads,
  head_dim]`; HND `[max_num_pages, num_kv_heads, page_size, head_dim]`; 5-D
  `[max_num_pages, 2, ...]` also accepted.
- Page table is CSR-style: `kv_indices [kv_indptr[-1]]`,
  `kv_indptr [batch_size+1]`, `kv_last_page_len [batch_size]` (int32 after the
  Python `.int()` coercion at `flashinfer/page.py:147-151`).
- Page size is any positive integer: tests use `{1,3,7,16}` for decode and
  `{1,3,7,17}` for append (`src/test_batch_decode.cu:145-149`,
  `src/test_page.cu:170-181`). No power-of-two rule.
- Layout is a string enum check only (`flashinfer/utils.py:91-93`); there is no
  shape/stride inference.

## Append dtype and bounds behavior

- `csrc/page.cu:90-103`: the template dtype is taken from
  `paged_k_cache.scalar_type()`; `append_key` and `append_value` are
  `static_cast<c_type*>` with **no dtype equality check**. Appending fp16 K/V
  into an FP8 cache silently reinterprets bytes. Unsupported cache dtypes fail
  at line 112: `"AppendPagedKVCache failed to dispatch with dtype "`.
- Python performs no dtype/shape validation either; it only coerces index
  tensors with `.int()` (`flashinfer/page.py:134-151`).
- `include/flashinfer/page.cuh:275-282`: `page_iter = indptr[b] +
  positions[i]/page_size`, then `page_indices[page_iter]`; positions are not
  checked against request `b`'s page range, page indices against the pool, or
  `last_page_len` (the append kernel does not read it).
- Only `k_strides == v_strides` is checked (`csrc/page.cu:75`).

## FP8 KV

- FP8 KV-only quantization is supported independently of FP8 Q:
  `flashinfer/jit/attention/pytorch.py:428-431` names both E4M3 and E5M2.
- C++ tests exercise both: `src/test_batch_decode.cu:172-181`
  (`half` with `__nv_fp8_e4m3` and `__nv_fp8_e5m2`) and
  `src/test_page.cu:198-208` (append with both).
- Missing scales become 1.0 with no warning: `k_scale`/`v_scale` are optional
  (`flashinfer/decode.py:1079-1083`), and multiplication happens only when the
  scale is not None (`flashinfer/decode.py:1117-1120,1206-1207`).
- Run checks q and k_cache dtypes only; `v_cache` is never checked
  (`flashinfer/decode.py:1101-1103`; `csrc/batch_decode.cu:121-122,143-144`).
- Tolerances: decode `isclose(..., 1e-3, 1e-3)` with `>90%` of elements
  required (`src/test_batch_decode.cu:123-140`); append same tolerance with
  `>99%` (`src/test_page.cu:150-164`). FP8 tests pass no scales, so they
  exercise only scale=1.0.
