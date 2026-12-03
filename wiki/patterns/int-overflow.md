---
id: pattern-int-overflow
title: "Integer overflow in offsets, page strides and top-k bounds"
type: pattern
chips: [c500, c550]
tags: [maca, metax, attention, kv-cache, numerical-mismatch, runtime-error, debugging, test]
symptoms:
  - numerical-mismatch
  - runtime-error
  - nan-inf
candidate_techniques:
  - technique-vectorized-loads
  - technique-shared-memory-tiling
related:
  - kernel-flashmla
  - kernel-kv-cache
  - kernel-paged-attention
  - pattern-silent-wrong-answer
sources:
  - commit-flashmla-2e747f0a42c7
  - commit-flashmla-d4d889febbf6
  - commit-mcoplib-39511c53f37e
confidence: source-reported
---

# Integer overflow in offsets, page strides and top-k bounds

Long-context and paged kernels multiply page indices by strides and accumulate
row offsets. When the product is evaluated in 32-bit `int`, it wraps at ~2^31
elements and silently reads/writes the wrong page. The kernel still returns;
the corruption appears only at large sequence lengths.

## Symptom

- Correct for short/medium sequences, wrong or crashing past a threshold
  (e.g. total cached tokens ≈ 3.7M for 576-wide MLA KV).
- One test shape with `mean_sk=32768` fails while 4096/8192 pass.
- Out-of-bounds writes in the last pages, or `nan` in a few rows.
- A sparse/top-k kernel faults when `topk` crosses a 2048 window boundary.

## Confirmed cases

| Case | Mechanism | Evidence |
|---|---|---|
| FlashMLA paged-KV offset | `block_table[page] * page_stride` evaluated in `int`; overflow when total cached tokens × 576 > 2^31 | `commit-flashmla-2e747f0a42c7`; `wiki/kernels/flashmla.md` |
| FlashMLA sparse decode | Reloads top-k index windows without a top-k bound; OOB when `2048 < topk` and `topk % 2048 != 0` | `commit-flashmla-d4d889febbf6`; `wiki/kernels/flashmla.md` |
| Split-KV / split counts | Split counts and partition offsets derived from 32-bit products on large batch × heads × partitions | `wiki/kernels/paged-attention.md`; `technique-split-k` |
| INT8 scale offsets | Per-token/per-channel scale index arithmetic in 32-bit on very large token counts | `wiki/kernels/quantization.md` |
| Reducer grid.y cap | Rows beyond `warps_per_block * 65535` were not reduced; a 16-bit grid dimension cap silently drops the tail | `commit-mcoplib-f325795aac1e` |

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-vectorized-loads` | 64-bit address arithmetic at the vector boundary |
| `technique-shared-memory-tiling` | Bounded tile-local indices instead of global products |

## Detection

1. Compute the largest product on paper: pages × page_stride, tokens × hidden,
   batch × heads × max_partitions. If it can exceed 2^31, require 64-bit.
2. Add a test at the boundary (e.g. `mean_sk=32768`, large page table) and one
   just past the largest previously tested size.
3. Use `int64_t`/`size_t` for byte offsets and page-stride products; cast
   before the multiply, not after.
4. For sparse/top-k, assert `topk <= window` or handle the remainder window.
5. Run with an OOB sanitizer or a canary buffer when available.

## Stop condition

A short-sequence pass does not clear an offset kernel. Test at the largest
contract shape and state the 64-bit width in the contract.
