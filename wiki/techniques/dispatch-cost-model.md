---
id: technique-dispatch-cost-model
title: "Measured dispatch and split-K cost models"
type: technique
chips: [c500, c550]
tags: [maca, metax, gemm, attention, kernel-selection, split-k, roofline, tile-scheduling]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The kernel has more than one program/tile/split configuration"
  - "A representative shape set exists for calibration"
related:
  - technique-wave-filling-tiles
  - technique-split-k
  - technique-persistent-kernels
  - kernel-dense-gemm
  - kernel-flash-attention
sources:
  - commit-tileops-metax-60437414d718
  - commit-tileops-metax-f4b5d3e1e566
  - commit-flashmla-30f7561775f7
evidence_basis: >-
  Dispatch rules and reported regret/gain read from pinned TileOPs and
  FlashMLA commits. The measured numbers are H200 source-reported; the cost
  model structure (wave count, reduce traffic, program choice) is code-level.
---

# Measured dispatch and split-K cost models

Decode and split-K are dispatch problems: the right program depends on shape,
not on a single "small M -> split" rule. Use a measured cost model that includes
wave count and reduction traffic.

## Verbatim anchor

`src/tileops/_kernels/attention/gqa/decode.py:737-745` at `60437414`:

```python
def _launched_program(self, config: dict, num_split: int) -> tuple[str, dict]:
    """The program forward launches for *config* at *num_split* splits, and the
    parameters it takes."""
    if num_split == 1:
        return "no_split", {key: value for key, value in config.items() if key != "num_split"}
    if self.use_ws_rope:
        # The warp-specialized program runs one warpgroup of 64 head rows and a
        # producer warp; it takes only the tile length and the split count.
        params = {"block_M": 64, "block_N": config["block_N"], "ctx_splits": num_split}
        return "ws_rope", {**params, "threads": 160}
    return "split", {**config, "num_split": num_split}
```

This is the program-selection surface; the tuned constants behind `config`
come from the measured rule and are H200-specific.

## Problem

- A single tile/program for all decode shapes leaves 2-5x on the table.
- Split-K applied reflexively adds reduce traffic and can be slower than one
  wave of a larger tile.
- Heuristics and dispatch can disagree (FlashMLA block_m 32 vs 16).

## Rule

1. **Feature vector:** q length, kv length, batch, GQA group size, head dim,
   dtype, RoPE/position mode, SM/AP count, mask type.
2. **Candidate programs:** dense decode, paged decode, split-KV with split
   count `s`, prefill, and the tile variants from
   `technique-wave-filling-tiles`.
3. **Cost model:** estimate `waves = grid/(waves_per_ap*APs)` and add
   `reduce_bytes = splits * partitions * head_dim * dtype`; choose the candidate
   minimizing estimated cycles, not the largest tile.
4. **Calibrate** on a shape grid; report selector regret
   (`(chosen_time - best_time)/best_time`) on held-out shapes.
5. **Re-measure on the target chip.** H200 gains and regrets do not transfer to
   C500/C550; they only validate the model structure.

## Evidence

- TileOPs GQADense: a single measured rule over q/kv length, batch, GQA group,
  head dim, RoPE and SM count reduced decode rows from 435 us to 133.5 us and
  434 us to 82.6 us (H200, source-reported).
- TileOPs split-K cost refit: selector regret 5.79% -> 0.48% on the manifest and
  14.18% -> 1.79% on held-out `m<=8`.
- TileOPs varlen packing: 9% overhead cost model, 3.0x/3.6x reported.
- FlashMLA `30f75617`: num-splits heuristic must use the same block_m as the
  dispatch; it used 32 for `s_q` 17..31 while dispatch selected 16.

## Pitfalls

- Split-K with a large `s` can lose to a single wave once reduce traffic is
  counted.
- Empty rows need a scale-aware sink (e.g. `-1e38/max(1,scale)`), not zero, or
  softmax rows become wrong.
- A newer program is not automatically better: one TileOPs update reported a
  bf16 Softmax (32768,4096) regression, so scope the rule per operand/shape.

## Minimal record

```text
shape: {M,N,K,batch,heads,q_len,kv_len,dtype}
candidates: [{program, block_m, block_n, splits}]
estimated: {waves, reduce_bytes, cycles}
measured: {median_ms, p95_ms}
regret: (chosen - best)/best
```

## Boundary

The regret/gain figures are H200 source-reported and do not transfer. The cost
model structure is reusable; the constants must be recalibrated on C500/C550.
