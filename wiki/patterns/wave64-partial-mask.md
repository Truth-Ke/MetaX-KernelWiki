---
id: pattern-wave64-partial-mask
title: "Wave-64 partial masks, padded lanes and sentinel values"
type: pattern
chips: [c500, c550]
tags: [maca, metax, moe, normalization, reduction, attention, numerical-mismatch, nan-inf, debugging, test]
symptoms:
  - numerical-mismatch
  - nan-inf
  - runtime-error
candidate_techniques:
  - technique-wave-reduction
  - technique-occupancy-tuning
  - technique-vectorized-loads
related:
  - kernel-moe
  - kernel-rmsnorm
  - pattern-silent-wrong-answer
sources:
  - commit-mcoplib-8aada6c7bfcc
  - commit-mcoplib-e80a8a19ca1d
  - commit-tileops-metax-955cdbc1adf5
  - commit-tilekernels-metax-6de5ba78ca3c
confidence: source-reported
---

# Wave-64 partial masks, padded lanes and sentinel values

MACA schedules 64-lane waves. A kernel written for a 32-lane wave, a full 64-lane
sort, or an all-lanes-present reduction produces wrong results when the valid
lane count is not 64 or when padded lanes carry a sentinel.

## Symptom

- Wrong experts/indices when `num_experts` or `topk` is not a multiple of 64.
- NaN/garbage in the last partial wave, or a hang when a barrier waits for
  lanes that are not active.
- A result changes when the batch/shape crosses a multiple of 64.
- A 0.0 (or other dummy) sentinel participates in a max/sum instead of being
  excluded.

## Confirmed cases

| Case | Mechanism | Evidence |
|---|---|---|
| GLM MoE gate | Full 64-lane sort mask over `NUM_EXPERTS % 64 != 0`; padded lanes used 0.0 instead of `-inf`, producing wrong experts, NaN/VGPR garbage or a hang | `commit-mcoplib-8aada6c7bfcc`; `wiki/kernels/moe.md` |
| TileKernels 32-lane assumptions | 32-lane masks and `uint32` `__match_any_sync` on a 64-lane wavefront | `commit-tilekernels-metax-6de5ba78ca3c` |
| Top-k named barrier | `sync_threads(3, RADIX)` partial named barrier is a no-op on MACA | `commit-tileops-metax-955cdbc1adf5` |
| MoE align padding | `max_num_tokens_padded % 4 != 0` and a missing prefix barrier corrupt adjacent buffers | `commit-mcoplib-e80a8a19ca1d` |

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-wave-reduction` | Fold with the 64-lane wave and a correct partial mask |
| `technique-occupancy-tuning` | Choose block sizes that are multiples of 64 |
| `technique-vectorized-loads` | Sentinel-safe vector tails for padded lanes |

## Detection

1. Assert the wave/lane count from a device query (64 on xcore1000); do not
   inherit 32 from a CUDA header.
2. Mask partial waves explicitly; use `-inf`/type max for padded lanes in
   max/sort, never 0.0.
3. Test `E`, `topk`, `tokens` around multiples of 64 (63/64/65) and a
   non-multiple expert count.
4. Check every barrier: named/partial barriers may be no-ops; use the MACA
   arrive/barrier builtins and an explicit expected count.
5. Run with ASan/canary for padding writes.

## Stop condition

A result that is correct only for multiples of 64 is not correct. Test the
partial wave and the padded-lane sentinel explicitly.
