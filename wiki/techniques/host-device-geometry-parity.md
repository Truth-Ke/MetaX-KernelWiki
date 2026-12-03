---
id: technique-host-device-geometry-parity
title: "One geometry function shared by host launch and device branch predicates"
type: technique
chips: [c500, c550]
tags: [maca, metax, moe, rope, attention, launch-bound, thread-coarsening, debugging]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The kernel classifies blockIdx.x into phases with different work"
  - "The block size must be a multiple of 64 lanes for any full-mask sort"
related:
  - pattern-wave64-partial-mask
  - pattern-silent-wrong-answer
  - technique-thread-coarsening
  - technique-occupancy-tuning
  - kernel-moe
sources:
  - commit-mcoplib-d63f1b4d27c5
  - commit-mcoplib-d664aeb3731e
  - commit-mcoplib-8aada6c7bfcc
  - commit-mcoplib-39511c53f37e
evidence_basis: >-
  Host/device geometry mismatches mined from mcoplib fix commits (MLA
  absorb+RoPE, GLM MoE gate, bulk head offsets). Code-level; no new runtime
  measurement.
---

# One geometry function shared by host launch and device branch predicates

When the host grid and the device branch boundaries are written independently,
they drift. The host launches `N` blocks; the device expects `a + b + c` and
computes a different phase for the same `blockIdx`, so some rows are skipped and
others are written twice.

## Verbatim anchor

`op/sglang/include/fused_mla_impl.cuh:88-95` at `d664aeb3731e`:

```cpp
// BMM branch: (Q_LEN+15)/16 M-blocks * (KV_LORA_RANK/256) N-blocks per head.
// Each do_bmm block covers 256 N values, so N-blocks per head = KV_LORA_RANK/256.
if (bidx < (Q_LEN + 15)/16*(KV_LORA_RANK/256)*NUM_LOCAL_HEADS) {
    do_bmm<...>(Q_LEN, q, w_kc, q_input, tid, bidx);
} else if (bidx < ((Q_LEN+3)/4 + (Q_LEN + 15)/16*(KV_LORA_RANK/256)) * NUM_LOCAL_HEADS) {
    //do t1/t2
    bidx -= (Q_LEN + 15)/16*(KV_LORA_RANK/256)*NUM_LOCAL_HEADS;
```

The host grid and both device predicates now use the same
`KV_LORA_RANK/256` factor. A mismatch here underflows an unsigned `bidx`.

## Problem

- Host computes `grid.x = ceil(kv_lora_rank / 256)`; device branch expects a
  different N-block count (`d63f1b4d27c5`).
- Host block size is `max(E, 128)`; device full-mask sort needs a 64-lane
  multiple, so partial waves get wrong experts (`8aada6c7bfcc`).
- Bulk commit writes K rows at offsets valid only for 128 heads (`39511c53`).

## Rule

1. Put the per-phase block counts in a header shared by host and device:
   `constexpr int kPhaseA = ...; static_assert(kGrid == kPhaseA + kPhaseB + ...)`.
2. Device compares `bidx` against the same constants; subtract only after the
   range check. Never recompute the boundary from a different formula. If
   `bidx` is unsigned, subtracting the wrong segment start wraps to a huge
   index; the wrap reads as an out-of-range block, not a negative one
   (`d63f1b4d27c5`/`d664aeb3731e`).
3. Launch `block = ceil(needed_lanes / 64) * 64`; guard `tid >= valid_lanes`
   with a sentinel below all real values (`-inf`, type max), never 0.0 for a
   max/sort.
4. If a grid dimension is capped (e.g. `grid.y <= 65535`), add a stride loop or
   force a block size that covers every logical unit.
5. Test the smallest/non-multiple shapes and every output region; print the
   host segment counts in a debug build and assert
   `segmentA + segmentB + segmentC == grid.x`. Instantiate one non-default
   template configuration: hardcoded constants hide in the defaults.

## Evidence

- mcoplib MLA absorb+RoPE: `d63f1b4d27c5` device branch used 4 N-blocks while
  the host grid used `kv_lora_rank/256`; `d664aeb3731e` corrected it. See
  `pattern-silent-wrong-answer`.
- mcoplib GLM MoE gate: full 64-lane sort over a non-multiple expert count with
  a 0.0 sentinel; wrong experts/NaN/hang. See `pattern-wave64-partial-mask`.
- mcoplib bulk `39511c53`: head offsets assumed 128 heads; other head counts
  read wrong K rows.

## Minimal check

```cpp
// shared header
constexpr int kBlocksA = ...;
constexpr int kBlocksB = ...;
static_assert(kLaunchBlocks == kBlocksA + kBlocksB, "host/device geometry drift");
```

## Boundary

Parity prevents skipped or duplicated regions. It does not prove the per-phase
math or the memory bounds; pair it with a whole-output reference check.
