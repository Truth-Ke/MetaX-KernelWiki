---
id: technique-moe-align-barrier-sentinel
title: "MoE align block sizing"
type: technique
chips: [c500, c550]
tags: [maca, metax, moe, routing, topk, barrier, shared-memory, atomic, vectorized-loads, debugging]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "One block computes a per-expert prefix in shared memory; other blocks/threads binary-search it"
  - "sorted_token_ids is allocated for exactly max_num_tokens_padded int32"
related:
  - pattern-moe-routing-corruption
  - pattern-vector-access-boundary-fault
  - technique-vectorized-loads
  - technique-grouped-gemm-persistent
sources:
  - commit-mcoplib-e80a8a19ca1d
  - commit-mcoplib-f325795aac1e
  - commit-mcoplib-39511c53f37e
evidence_basis: >-
  Fixed in mcoplib moe_align/moe_permute commits e80a8a19ca1d, f325795aac1e
  and 39511c53f37e. Code-level; no new runtime measurement.
---

# MoE align block sizing

`moe_align_block_size` turns per-token top-k routes into the sorted-token and
expert-id arrays a grouped GEMM consumes. It has three independent hazards:
a prefix published before it is visible, a vector fill that overshoots the
allocation, and invalid routes counted as expert 0.

## Verbatim anchor

`op/sglang/csrc/moe/moe_align_kernel.cu:73-85` and `:213-218` at
`e80a8a19ca1d`:

```cpp
// Vector fill, then an explicit scalar tail.
int32_t total_vecs = max_num_tokens_padded / VEC_SIZE;
for (int32_t i = threadIdx.x; i < total_vecs; i += blockDim.x) {
  out_ptr[i] = fill_vec;
}
for (int32_t i = total_vecs * VEC_SIZE + threadIdx.x; i < max_num_tokens_padded; i += blockDim.x) {
  sorted_token_ids[i] = numel;
}

// Publish the final prefix directly before cross-warp expert lookup.
if (tid < num_experts) prefix[tid] = pre + offset;
__syncthreads();
```

The fix is the barrier and the tail; it does not by itself prove a result on
C500. The verification section is the gate.

## Contract

- `topk_ids` may contain `-1` for dropped routes.
- `sorted_token_ids` has exactly `max_num_tokens_padded` int32 elements;
  the region after the valid tokens is sentinel-filled.
- `expert_ids` has `max_num_moe_blocks` entries; blocks past an expert's range
  are the `-1` sentinel.
- `num_tokens_post_pad` is the number of valid sorted entries.

## Rules

1. **Fill by vector count, never by ceil.** Use
   `full = max_padded / 4` int4 stores and a scalar tail from
   `4 * full` to `max_padded`. `ceil(max_padded / 4)` writes up to 3 ints past
   the allocation (`e80a8a19`).
2. **Publish the prefix with a barrier.** Write `prefix[tid]` for
   `tid < num_experts`, then `__syncthreads()`, then binary-search it. Do not
   copy the prefix into another buffer and search the copy without a second
   barrier; the copy may still be in flight (`e80a8a19`).
3. **Skip invalid ids consistently.** `if (ignore_invalid_expert &&
   topk_ids[i] < 0) continue;` must appear in every count, histogram and sort
   loop. Counting `-1` as expert 0 routes dropped tokens into a real expert
   (`f325795aac1e` added the flag; default false preserves the old contract —
   pass true when the gate emits `-1`).
4. **Guard the atomic ticket.** The binary-search result used as a sorted
   index must be checked against `max_num_tokens_padded`; a saturated counter
   is not an index.
5. **Keep the sentinel out of the GEMM.** Sentinel entries must not carry a
   token index that a later permute/scatter resolves to a real row. When
   `expert_map` is null, remap `-1` routes to a sentinel anyway
   (`39511c53f37e`).

## Verification

- Place a canary word after the `sorted_token_ids` allocation and check it
  after the kernel; run for `max_num_tokens_padded % 4` in {0,1,2,3}.
- Compare the gate histogram to the aligned histogram:
  `sum(hist) == numel - invalid_count`; every `-1` in the input must be absent
  from the histogram when `ignore_invalid_expert` is set.
- Check `expert_ids` is non-decreasing except for `-1` sentinels and that
  `num_tokens_post_pad` equals the valid token count.
- Run under a race checker across two blocks: a missing barrier is
  intermittent.
- Include `num_experts` in {160, 288, 320, 448, 512} and all-negative
  `sigmoid + bias` scores, where every route is invalid.

## Minimal check

```cpp
int full = max_padded / 4;
for (int v = tid; v < full; v += blockDim.x) vec4_store(&sorted[4 * v], SENTINEL);
for (int i = 4 * full + tid; i < max_padded; i += blockDim.x) sorted[i] = SENTINEL;
__syncthreads();   // prefix visible before any binary search
```

## Evidence

- mcoplib `e80a8a19ca1d`: ceil-int4 fill crossed the allocation; prefix
  published without a barrier.
- mcoplib `f325795aac1e`: `ignore_invalid_expert` added; default-false schema.
- mcoplib `39511c53f37e`: `-1` routes remapped even without `expert_map`.

## Boundary

The barrier and sentinel rules prevent routing corruption; they do not prove a
GEMM result. Run the histogram, canary and race checks before promotion.
