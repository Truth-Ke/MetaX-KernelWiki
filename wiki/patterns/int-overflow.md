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
  - exp-c500-mcoplib-mla-offset
confidence: source-reported
---

# Integer overflow in offsets, page strides and top-k bounds

Long-context and paged kernels multiply page indices by strides and accumulate
row offsets. A product above `INT32_MAX` is outside the signed 32-bit range.
Unsigned 32-bit arithmetic wraps modulo 2^32. Either can feed a bad offset
to the next kernel even after a successful launch.

## Block sparse attention index offsets

For a block table, compute `q, r = divmod(pos, block_size)` and look up
`block_id = indices[indptr[b] + q]`. The address offset is
`block_id * stride_block + r * stride_n`. Check the stride units and compute
the maximum in a wide type. Check prefix-pointer indexing and the multiplication
and addition separately. If a consumer takes signed int32 offsets, narrow
only after checking the range. If larger offsets are valid inputs, the output
buffer and consumer must also support a wider index.

McFlashInfer at `4d23f89fab846c48f40dc096a90fcb2b3ea3e006` implements the
conversion in `include/flashinfer/page.cuh` as
`BlockSparseIndicesToVectorSparseOffsetsKernel`. The `csrc/page.cu` wrapper
provides the caller-side dtype and stride context. The v20 C500 replay uses
int32 output offsets on bounded inputs. Use the source as a locator for the
conversion, and test the input range of the consumer separately.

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
| mcoplib fused MLA absorb | `token * heads * 576 + head * 576 + lane_offset` wraps in 32-bit q_input addressing. Widen before multiplying. | [Round-9 C500 evidence](../../sources/experiments/exp-c500-mcoplib-mla-offset.md) |
| Split-KV / split counts | Split counts and partition offsets derived from 32-bit products on large batch × heads × partitions | `wiki/kernels/paged-attention.md`; `technique-split-k` |
| INT8 scale offsets | Per-token/per-channel scale index arithmetic in 32-bit on very large token counts | `wiki/kernels/quantization.md` |
| Reducer grid.y cap | Rows beyond `warps_per_block * 65535` were not reduced; a 16-bit grid dimension cap silently drops the tail | `commit-mcoplib-f325795aac1e` |

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-vectorized-loads` | 64-bit address arithmetic at the vector boundary |
| `technique-shared-memory-tiling` | Bounded tile-local indices instead of global products |

## Detection

1. Bound the intermediates for the input contract. Common products include
   pages × page_stride, tokens × hidden and batch × heads × max_partitions.
   Widen any operation that can exceed the signed or unsigned range in use.
2. Add a test at the boundary (e.g. `mean_sk=32768`, large page table) and one
   just past the largest previously tested size.
3. Use `int64_t`/`size_t` for byte offsets and page-stride products; cast
   before the multiply, not after.
4. For sparse/top-k, assert `topk <= window` or handle the remainder window.
5. Run with an OOB sanitizer or a canary buffer when available.

## Stop condition

Test a boundary case when an accepted input approaches the index limit.
Record the supported range and the index type at the consumer interface.
