---
id: pattern-cache-layout-mismatch
title: "KV-cache layout and dtype mismatches"
type: pattern
chips: [c500, c550]
tags: [maca, metax, attention, kv-cache, quantization, numerical-mismatch, precision-loss, debugging, test]
symptoms:
  - numerical-mismatch
  - precision-loss
  - nan-inf
candidate_techniques:
  - technique-fine-grained-quantization
  - technique-vectorized-loads
related:
  - kernel-kv-cache
  - kernel-paged-attention
  - kernel-flashmla
  - kernel-flash-attention
  - pattern-silent-wrong-answer
sources:
  - commit-flashmla-48b347b79493
  - commit-flashmla-d4d889febbf6
  - repo-mcoplib-readme
confidence: source-reported
---

# KV-cache layout and dtype mismatches

The cache write path and the attention read path must agree on physical layout
(NHD vs HND), logical shape, dtype and scale layout. Several wrappers infer the
layout from strides or cast silently, so a mismatch produces plausible values
from the wrong offsets rather than an error.

## Symptom

- Correct with NHD, wrong with an HND view (or vice versa).
- FP8 E5M2 cache values decode as E4M3, giving a scale/range error.
- Only the first head/page is right; later pages read stale data.
- Passing a separately allocated V cache changes nothing (it is ignored).

## Confirmed cases

Evidence cells name the pinned commit where the mechanism is visible. Rows
marked "static inference" were read from source but not run.

| Case | Mechanism | Evidence |
|---|---|---|
| HND classified as NHD | `reshape_and_cache_flash` selects layout from `stride(2)==head_size`; a physically HND tensor fails the test | `commit-mcoplib-39511c53f37e`; `wiki/kernels/kv-cache.md` |
| E5M2 encoded as E4M3 | `op/vllm/cache_kernels.cu:292` hardcodes `Float8_e4m3fn` for all non-auto/non-int8 `kv_dt` while dispatch instantiates E5M2 | `commit-mcoplib-39511c53f37e`; `wiki/kernels/kv-cache.md` (static inference; no runtime test) |
| V cache ignored | MLA kernels take `sV` as an alias of `sK`; a distinct vcache is accepted and never read | `commit-flashmla-48b347b79493`; `wiki/kernels/flashmla.md` |
| FP8 dtype unchecked | McFlashInfer casts append tensors to the cache dtype without checking; v_cache dtype and FP8 scales are unchecked | `commit-mcflashinfer-4d23f89fab84`; `wiki/kernels/kv-cache.md` |
| Page/position unchecked | McFlashInfer position, page index and `last_page_len` are not validated; TileOPs does not check out-of-pool slots | `commit-mcflashinfer-4d23f89fab84`; `wiki/kernels/kv-cache.md` |
| FP8 attention rejected | FlashMLA rejects FP8 KV at three API sites; flashattn has no FP8 KV | `commit-flashmla-48b347b79493`, `commit-flashattn-b04811c0e4c5` |

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-fine-grained-quantization` | Explicit FP8 encoding and scale contract |
| `technique-vectorized-loads` | Layout-correct vector access for NHD/HND |

## Detection

1. Assert the physical layout (strides) on every cache tensor; do not infer it
   from a single stride comparison.
2. Pass a distinct V cache and distinct scales; an ignored argument changes
   nothing.
3. Round-trip a known pattern through write → read for each dtype, including
   E5M2 and per-group/block scales.
4. Validate page index, position and `last_page_len` at the wrapper boundary.
5. For FP8, separate "FP8 GEMM supported" from "FP8 attention/KV supported".

## Stop condition

A cache kernel is not verified until write→read round-trips on the exact layout
and dtype, including the last partial page.
