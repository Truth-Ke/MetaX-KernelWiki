---
id: technique-wave-filling-tiles
title: "Wave-filling tile selection for GEMM and attention"
type: technique
chips: [c500, c550]
tags: [maca, metax, gemm, attention, kernel-selection, roofline, tile-scheduling, occupancy-tuning]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The kernel's tile shapes are a compile-time or dispatch parameter"
  - "You know the target grid shape and the wave size (64 on xcore1000)"
related:
  - technique-occupancy-tuning
  - technique-tail-effect
  - technique-persistent-kernels
  - technique-dispatch-cost-model
  - kernel-dense-gemm
  - kernel-flash-attention
sources:
  - commit-tileops-metax-60437414d718
  - commit-tileops-metax-f4b5d3e1e566
  - commit-flashmla-30f7561775f7
  - exp-c500-device-query
evidence_basis: >-
  Tile-shape and grid rules read from pinned TileOPs and FlashMLA commits.
  H200 gain figures are source-reported and not transferable to MACA; the
  one-wave/M>=8 and m-tier block_n rules are code-level and shape-only.
---

# Wave-filling tile selection for GEMM and attention

Choose the tile that fills a whole number of waves; a larger tile is only
better while its grid still fits one wave. This rule is independent of
TMA/WGMMA and applies to C500/C550 (xcore1000, wave 64).

## Verbatim anchor

`src/tileops/_kernels/gemm/heuristics.py:256-262` at `91622187`:

```python
# 64x192 is offered only unsplit, where its grid fits one wave and m holds at
# least 8 rows; split, past one wave or below 8 rows other tiles are faster.
one_wave_192 = bn == 192
if one_wave_192 and (
    bm != 64 or m < 8 or math.ceil(m / bm) * math.ceil(n / bn) > sm_count
):
    continue
if one_wave_192:
    rings = [(128, 3)] if nt else [(64, 5)]
```

This is the actual one-wave guard, not a benchmark result. The H200 gains in
the commit body are source-reported and do not transfer to C500/C550.

## Problem

A 64x192 tile can be faster than 64x128 while its grid occupies one wave, then
slower once it spills past one wave or when M is small (`M < 8`). Small-batch
decode has the same issue: a tile tuned for large M wastes most of the wave.

## Rule

1. Compute the grid: `ceil(M/block_m) * ceil(N/block_n)` (and batch/heads for
   attention). Compare it with `waves_per_ap * APs`.
2. Pick the largest tile whose grid is **≤ one wave**; if the problem needs
   more than one wave, prefer the smaller/more numerous tile.
3. For small M, shrink `block_m` first (FlashMLA: `s_q >= 64 -> 64`,
   `s_q >= 32 -> 32`, otherwise 16).
4. For narrow N, shrink `block_n` before `block_m`; an m-tiered `block_n`
   (e.g. 64/128/256 by M) keeps the wave filled without changing M tiling.
5. Do not use a tile that requires `M < 8` or a split-K reduction unless the
   reduction traffic is included in the cost (see
   `technique-dispatch-cost-model`).

## Evidence

- TileOPs GQADense: one measured decode/prefill rule moved rows from 435 us to
  133.5 us and 434 us to 82.6 us on H200 (source-reported, not MACA).
- TileOPs varlen packing: requests packed by KV group, 3.0x/3.6x reported with a
  9% overhead cost model (H200).
- FlashMLA `30f75617`: adds the 16x16/4-wave tile for `seq_len_q < 32`; the
  dispatch selects blockM 64/32/16 by `s_q` tier.
- C500/C550: wave 64, 104 APs; use these as family defaults and verify on the
  target host.

## Pitfalls

- The heuristic and the dispatch can disagree. FlashMLA `30f75617` computed
  `block_m=32` for `s_q` in 17..31 while dispatch selected 16; the num-splits
  estimate was wrong (heuristic only, not numerics).
- A tile that fills one wave for one shape can overflow shared memory for
  another (64x576 Q at 72 KiB against a 64 KiB cap).
- H200 tile gains are not C500/C550 gains; re-measure.

## Minimal check

```text
grid = ceil(M / block_m) * ceil(N / block_n)
waves = grid / (waves_per_ap * APs)
rule: block_m/block_n must satisfy waves <= 1 for the large-tile choice.
```

## Boundary

The one-wave guard is shape-only and was read from TileOPs, not measured on
C500/C550. Measure the target before enabling a larger tile.
