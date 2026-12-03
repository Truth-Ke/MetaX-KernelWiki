---
id: pattern-moe-routing-corruption
title: "MoE routing corruption: wrong expert ids, offsets and sorted rows"
type: pattern
chips: [c500, c550]
tags: [maca, metax, moe, gating, routing, topk, barrier, atomic, layout, debugging, test]
symptoms:
  - numerical-mismatch
  - nan-inf
  - runtime-error
candidate_techniques:
  - technique-moe-align-barrier-sentinel
  - technique-topk-aligned-vectorization
  - technique-grouped-gemm-persistent
related:
  - pattern-wave64-partial-mask
  - pattern-silent-wrong-answer
  - pattern-silent-no-launch
  - kernel-moe
  - kernel-grouped-gemm
sources:
  - commit-mcoplib-e80a8a19ca1d
  - commit-mcoplib-8aada6c7bfcc
  - commit-mcoplib-f325795aac1e
  - commit-mcoplib-39511c53f37e
confidence: source-reported
---

# MoE routing corruption: wrong expert ids, offsets and sorted rows

The expert GEMM is correct; the data that reaches it is not. Align, gate,
permute, scatter and prefix publishing each corrupt routing in ways that look
like GEMM numerical error.

## Symptom

- Accuracy drift or NaN persists after the expert GEMM is verified against a
  reference.
- The `expert_ids` histogram differs from the gate histogram.
- A few blocks receive an impossible expert, or a token appears twice.
- Occasional illegal access in a buffer adjacent to `sorted_token_ids`.
- A small set of tokens is missing from the output; the rest is exact.

## Capture first

Dump, for the failing shape:

1. `topk_ids` including every `-1`;
2. the gate's per-expert histogram;
3. the align prefix / `cumsum`;
4. `sorted_token_ids[0:num_tokens_post_pad]` and its sentinel tail;
5. `expert_ids[0:num_m_blocks]`;
6. `num_tokens_post_pad`;
7. the permute `expert_first_token_offset`.

If the gate histogram differs from the aligned histogram, stop looking at the
GEMM. If the histograms match but offsets differ, inspect permute/scatter. If
offsets match but rows are stale, inspect launch and synchronization.

## Root-cause table

| Mechanism | Effect | Evidence |
|---|---|---|
| `-1` invalid routes counted as expert 0 | dropped tokens routed to a real expert; histogram shifted | `f325795aac1e` (adds `ignore_invalid_expert`) |
| ceil-sized int4 sentinel fill | writes up to 3 ints past `sorted_token_ids`; canary/adjacent buffer corruption | `e80a8a19ca1d` |
| prefix published without a barrier | binary search reads a partially written prefix; wrong offsets, nondeterministic | `e80a8a19ca1d` |
| partial 64-lane sort with a full mask and a 0.0 sentinel | padded lanes read real w/bias and write global score OOB; wrong experts, NaN | `8aada6c7bfcc` (see `pattern-wave64-partial-mask`) |
| `-1` routes not remapped when `expert_map` is null | permute resolves sentinel to row 0 or garbage | `39511c53f37e` |
| sort on the default stream while copies run on the caller stream | permute reads stale ids; intermittent wrong rows | `f325795aac1e` |

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-moe-align-barrier-sentinel` | Barrier-published prefix, vector-safe sentinel fill, invalid-id skip |
| `technique-topk-aligned-vectorization` | Guarded tickets and aligned loads in the gate/top-k stage |
| `technique-grouped-gemm-persistent` | Consume the aligned rows without re-deriving offsets |

## Invariants to assert

- `sum(gate_hist) == numel - invalid_count`; no `-1` appears in the aligned
  histogram when invalid ids are skipped.
- `expert_ids` is non-decreasing over real blocks and `-1` for padding.
- Every `sorted_token_ids` entry is `< numel` or the sentinel, never an
  uninitialized int.
- `expert_first_token_offset` is non-decreasing and ends at the valid row
  count.
- The sentinel value cannot be confused with a real token index.

## Minimal reproductions

- `num_experts` in {160, 288, 320, 448}; a value not divisible by 64 is the
  wave64 case.
- `max_num_tokens_padded % 4 != 0` (sentinel fill tail).
- All-negative `sigmoid + bias` scores (every route invalid).
- `topk_ids` containing `-1`, with and without `expert_map`.
- A non-default CUDA stream supplied by the caller.
- Two blocks racing the prefix publish (missing barrier is intermittent).

## Stop condition

A correct `expert_ids` histogram does not prove `sorted_token_ids` is
initialized; check the tail and canary. A high cosine on the GEMM does not
prove routing is correct; compare ids and per-expert row counts, not only
values.
