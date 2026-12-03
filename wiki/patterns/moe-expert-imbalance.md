---
id: pattern-moe-expert-imbalance
title: MoE expert imbalance, padding and kernel-M
type: pattern
chips: [c500, c550]
tags: [maca, moe, routing, gating, grouped-gemm, masked-grouped-gemm, load-balancing, grouped-gemm-persistent, tail-effect, quantization, profiling, optimization-guide]
symptoms: [wave-tail, low-throughput, slow-small-shape, launch-bound]
confidence: source-reported
candidate_techniques:
  - technique-grouped-gemm-persistent
  - technique-load-balancing
  - technique-persistent-kernels
  - technique-split-k
  - technique-tail-effect
  - technique-fine-grained-quantization
  - technique-epilogue-fusion
related:
  - pattern-wave-tail
  - pattern-launch-bound
  - pattern-atomic-contention
  - pattern-compute-bound
  - hw-c500
  - hw-c550
  - kernel-moe
  - kernel-grouped-gemm
sources:
  - doc-metax-gemm-optimization
  - doc-metax-kernel-optimization
  - doc-metax-trace-report
  - doc-mcoplib-c500-optimization-guide
  - doc-mcoplib-c600-optimization-guide
  - repo-mcoplib-readme
  - repo-tileops-readme
evidence_basis: >-
  MoE/grouped-GEMM contracts and measured C600-U MoE cases, the trace contract's tail
  metrics, and the mcoplib mctlass MoE path. No C500 profiler trace of an imbalanced
  MoE layer exists in the corpus; the mctlass W4A16 MoE file is unbuilt at the pin.
---

# MoE expert imbalance, padding and kernel-M

## Symptom

A MoE layer is far slower than its total token count suggests, and the slowdown
does not track bytes or FLOPs. The grouped expert GEMM may show low AP utilization,
a long tail, or a handful of experts whose tiles run while the rest of the GPU is
idle. Alternatively, a "balanced" batch still wastes most of the padded expert rows
because each expert's M is rounded up to a kernel tile.

Three distinct effects hide under "expert imbalance":

1. **Routing skew** — the token distribution over experts is uneven (hot experts).
2. **Padding/quantization waste** — each expert's M is rounded up to `kernel_m`
   and `num_tokens_post_padded` may include padding, so work is issued for empty rows.
3. **Scheduling/launch shape** — one tile (or one launch) per expert, a static
   partition, or a front-end (align/permute/scatter) that dominates.

They have different fixes. Do not call a layer "imbalanced" until the token
histogram, the padded counts and the timeline agree.

## Diagnostic evidence

### Token distribution

Collect, for one layer and one batch, the histogram of selected expert ids before
alignment:

- tokens per expert: min / median / mean / max, and `max / mean`;
- number of empty experts (0 tokens) and experts with fewer than `kernel_m` tokens;
- duplicate selections (the same token routed to the same expert twice);
- the top-k weights and whether renormalization changes the effective count;
- for EP, the physical-expert map and any `-1` ids after remapping.

A layer with `max / mean > 2-4x` has a routing skew that no kernel schedule can
fully hide; a layer with a flat histogram can still be slow because of padding or
launch shape.

### Padded counts and kernel-M

The mctlass/mcoplib MoE contract uses these terms (`repo-mcoplib-readme`,
`doc-mcoplib-c500-optimization-guide`):

| Term | Meaning | Diagnostic use |
|---|---|---|
| `num_tokens_post_padded` | Actual number of tokens **after padding**, an int32[1] device buffer | Do **not** treat it as the true token count; compare with the raw selected-token count |
| `EM` | The possible maximum `GEMM_M` after padding | Upper bound for the padded work; compare with `num_tokens_post_padded` |
| `kernel_m` | The GEMM M tile selected by the library's `get_kernel_m` for the dtype/quant/shape | Padding quantum; the per-expert waste is `ceil(M_e / kernel_m) * kernel_m - M_e` |
| `expert_ids`, `token_ids` | Per-block/per-token routing ids, int32 | Sorted/compacted order determines tile locality |
| `filter_expert` | Whether `-1` expert ids are allowed in processed blocks | Correctness knob, not just a performance knob |

Useful derived ratios:

```
padding_inflation = (sum_e ceil(M_e / kernel_m) * kernel_m) / (sum_e M_e)
active_tile_ratio = (#groups with M_e > 0) / (#groups issued)
```

`active_tile_ratio` near 1 with `padding_inflation` near 1 means the issue is not
padding; look at the schedule or the front-end.

Caveats recorded in the source contract:

- The visible code does **not** validate that `num_tokens_post_padded` is a
  multiple of `kernel_m`; padding and tile assumptions must be checked by the
  caller/test.
- `filter_expert = true` supports experts `-1` for EP and **compacts the output**
  (`out_size` changes); `filter_expert = false` supports only experts `>= 0`, and
  a `-1` in a processed block **traps the kernel**. Tail blocks beyond
  `num_tokens_post_padded` with `-1` are exempt.
- `kernel_m` selection is dtype/quant dependent (`bf16`, `int8 W8A8`, `fp8`,
  `W4A8`, `W4A16`, `MXFP4` variants exist); the only caller-side validation in the
  corpus is `kernel_m > 0`.

### Timeline and tail metrics

| Signal | Rule | Reading |
|---|---|---|
| `wif_p75 / wif_p25 > 2` | `doc-metax-trace-report` | The expert/tile schedule has a long tail |
| `dpc_compute_imbalance > 20%` | `doc-metax-trace-report` | DPC-level work differs; expert-major tiles land unevenly |
| `achieved waves` vs `dispatched waves` | Trace contract | Small per-expert launches do not fill 104 APs |
| `0 < effective_occupancy_pct < 25` | Trace contract | Residency is low, often because each expert tile is small |
| mcTracer kernel list | Timeline | Separate the align/permute/scatter front-end from the expert GEMM; a front-end of tiny kernels can be launch-bound |

### SBO

The MCTlassEx release history records "MXC500 series mctlassEx Masked Group GEMM
SBO" at SDK 3.8.0.23. The collected material does **not** define the acronym, its
semantics, or its interaction with `kernel_m`/`num_tokens_post_padded`. Treat SBO
as an opaque scheduling option to A/B on the same shape and dtype, not as a
documented tuning rule. Do not cite it as a fix until a controlled comparison
shows a change.

## Confirmed root causes in source

No C500 profiler trace in the collected material confirms an MoE imbalance as a
named layer's limiter, so no cause is profiler-confirmed. The source establishes:

- **The mctlass MoE routing contract**: `token_ids`, `expert_ids`,
  `num_tokens_post_padded`, `EM`, `topk`, `kernel_m`, `filter_expert`
  (`repo-mcoplib-readme`, `doc-mcoplib-c500-optimization-guide`). The W4A16
  `mctlassMoeGemm` file exists at the pin but has **no build reference**, so treat
  it as source-reported/unbuilt until a build+test proves otherwise.
- **Filtering semantics are correctness-critical**: `filter_expert=true` handles
  `-1` ids and compacts output; `false` with `-1` in a processed block traps. The
  `-1` tail beyond `num_tokens_post_padded` does not require filtering. These are
  contract facts from the mctlassEx/mcoplib material, not measured performance.
- **Masked grouped GEMM exists to avoid a variable-M launch per expert**: a fixed
  M tile carries a mask and masked rows are not accumulated
  (`repo-mcoplib-readme`, masked-grouped INT8 config).
- **Measured MoE cases are C600-U only**: `moe_swiglu_dynamic_quantize`
  101 -> 593 GB/s and `moe_softmax_topk` 192 -> 277 GB/s
  (`doc-mcoplib-c600-optimization-guide`). They show what a bandwidth/bitonic
  rewrite can do, not a C500 imbalance threshold.
- **The dispatch set is finite**: `fused_moe_gate_deepseek` instantiates
  `E in {256, 320, 384, 448}` with `topk` 8 (no shared expert) or 9 (one shared
  expert); other counts fall back (`kernel-moe`). Routing shapes outside the
  dispatch table are a separate problem from imbalance.

## Possible root causes (hypothesis)

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **Routing skew**: a few experts get most tokens | Histogram `max/mean`; the tail persists even with perfect padding |
| 2 | **Padding to `kernel_m`**: each expert rounds `M_e` up to the tile; many small experts waste most rows | `padding_inflation`; compare `sum M_e` with `sum ceil(M_e/kernel_m)*kernel_m` |
| 3 | **`num_tokens_post_padded` includes padding**: the kernel issues work for padded rows | Compare padded count with raw selected-token count; check `EM` and the align step |
| 4 | **One tile/launch per expert with variable M**: static schedule leaves a tail | Per-expert M distribution; WIF quartiles; grouped/persistent variant A/B; tile quantization on 104 APs (`doc-metax-gemm-optimization`, `doc-metax-kernel-optimization`) |
| 5 | **Kernel-M too large**: fewer tiles but more padding per expert | A/B `kernel_m` values (where the API allows); padding_inflation vs tile count (`doc-metax-gemm-optimization`) |
| 6 | **Kernel-M too small**: more tiles, more launch/scheduling overhead | Tile count vs time; the crossover depends on dtype and E |
| 7 | **`filter_expert` wrong for the EP map**: `-1` ids trap or force conservative paths | Check the flag against the expert map; `true` with `-1`, `false` without; verify output size/compaction |
| 8 | **SBO/scheduling option not tuned**: undocumented tile order changes locality/tail | Controlled A/B on the same shape; no conclusion without a measured difference |
| 9 | **Front-end dominates**: align/permute/scatter/gather tiny kernels cost more than the GEMM | Timeline: sum front-end durations vs expert GEMM |
| 10 | **Activation/quant bandwidth**: SwiGLU + per-token quant is a memory-bound elementwise pass | Achieved GB/s; the GEMM may be fine and the activation slow (`pattern-memory-bound`) |
| 11 | **Expert count outside the dispatch table** | Gate logs / shape check; `E` not in {256,320,384,448} forces a fallback |
| 12 | **EP/TP communication**, not the local kernel | Timeline across ranks; not fixable in the local grouped GEMM |

## Candidate techniques

- `technique-grouped-gemm-persistent` — one persistent kernel across expert
  groups, so a small expert does not pay a launch and the schedule can pull the
  next group's tiles.
- `technique-load-balancing` — assign tiles/groups by estimated M rather than a
  fixed per-expert split; mask or compact empty groups.
- `technique-persistent-kernels` — amortize per-group launches and the tail.
- `technique-split-k` — when an expert's M is tiny but K is deep, split K to make
  the tile worth launching (adds a combine).
- `technique-tail-effect` — tile/grid quantization for the grouped launch.
- `technique-fine-grained-quantization` — move the expert GEMM to the smallest
  dtype the accuracy allows; this changes both bytes and MMA shape.
- `technique-epilogue-fusion` — fuse the routed weight multiply and activation
  into the expert GEMM epilogue instead of a separate pass.

## Verified / attempted cases

- **Masked grouped GEMM (mcoplib)**: `MacaDefaultMaskedGroupedGemm` with
  `MacaMaskedGroupedGemmAdapter` and `MacaLinearCombinationScale`
  (`repo-mcoplib-readme`); the recorded reference config is CTA 128x128x256 /
  warp 64x64x256 / instruction 16x16x16 for INT8 (`kernel-grouped-gemm`).
  Masked-M computes a fixed tile and predicates masked rows, avoiding a
  variable-M launch per expert. The matching `.cu` files are **not built** at the
  pin.
- **W4A16 fused MoE (mcoplib)**: the mctlassEx `FusedMoeGEMM` contract recorded in
  the workbench passes `pack_factor=2`, `group_size=64`, `token_ids`,
  `expert_ids`, `num_tokens_post_padded`, `b_scales`, `zp_b`, `moe_weight`; the
  repo file using `mctlassMoeGemm` is named in `repo-mcoplib-readme` but is
  **unbuilt**, with no performance evidence.
- **TileOPs MoE persistent fused-activation MACA kernel**
  (`repo-tileops-readme`): computes per-expert `silu/gelu(gate) * up` in one
  persistent kernel; the file is orphaned (no Op class/test/benchmark imports it),
  so it is an attempted design, not a measured win.
- **C600-U `moe_swiglu_dynamic_quantize`** (`doc-mcoplib-c600-optimization-guide`):
  101 -> 593 GB/s (5.9x); token-centric rewrite 101 -> 533, RPW=4 reuse 533 -> 593,
  removal-of-exp probe 940 GB/s. Adjacent chip; use it to argue that the
  activation/quant pass can dominate an MoE layer, not as a C500 number.
- **C600-U `moe_softmax_topk`** (`doc-mcoplib-c600-optimization-guide`):
  192 -> 277 GB/s by replacing a serial 8x argmax with a bitonic network,
  critical-path shuffles 32 -> 3. Adjacent chip.
- **No C500 MoE trace** exists in the corpus; the histogram/padding/WIF checks
  above are the evidence to collect before editing.

## What NOT to conclude

- **"Expert imbalance" from an average expert count.** A flat histogram can still
  waste rows through `kernel_m` padding, and a skewed histogram can be hidden by
  a good schedule. Require the distribution and the padded counts.
- **"`num_tokens_post_padded` is the true token count."** It is the count **after
  padding**; comparing it with the raw token count is how padding waste is measured.
- **"Set `filter_expert=false` for speed."** With `-1` expert ids in a processed
  block it traps the kernel; `true` also changes the output size by compaction.
  It is a correctness/EP contract, not a free performance switch.
- **"SBO is a known win."** The acronym and semantics are undocumented in the
  corpus; only a controlled A/B can justify it.
- **"`kernel_m` is a universal optimum."** It is dtype/quant/shape dependent and
  the only caller validation is `kernel_m > 0`; measure padding inflation and
  tile count for the actual E and token count.
- **"The expert GEMM is the bottleneck."** The align/permute/scatter front-end and
  the SwiGLU/quant pass can dominate, and they are different patterns.
- **"E can be any value."** The gate dispatch instantiates {256,320,384,448};
  outside that set a fallback path applies, which is a dispatch problem, not
  imbalance.
- **"C500 wave/AP thresholds are measured C550 facts."** The manual's support
  string is not a timing model. Use 104 AP, 8 waves/PEU and 64 KiB as
  family-inherited starting assumptions; confirm on C550.

## Minimal instrumentation

```python
import math

# Per-expert token counts from the gate/scatter step, before alignment.
counts = expert_counts
kernel_m = 128                                   # value returned by get_kernel_m
padded = sum(math.ceil(m / kernel_m) * kernel_m for m in counts)
raw = sum(counts)
print("experts", len(counts), "empty", sum(1 for m in counts if m == 0))
print("max/mean", max(counts) / (raw / len(counts)))
print("raw", raw, "padded", padded, "inflation", padded / raw)
print("active tiles", sum(1 for m in counts if m > 0),
      "issued tiles", sum(math.ceil(m / kernel_m) for m in counts))
```

```bash
# Timeline: separate the front-end (align/permute/scatter) from the expert GEMM.
/opt/maca/bin/mcTracer --odname trace_moe ./bench_moe_layer --tokens 8192 --experts 256
# Then read wif_p75/wif_p25, dpc_compute_imbalance, achieved/dispatched waves.
```

Decision order: (1) if the front-end dominates the timeline, fix launch/fusion
(`pattern-launch-bound`); (2) if `padding_inflation` is high, fix `kernel_m` or the
mask/compact path; (3) if the histogram is skewed and the tail is real, fix the
schedule (`technique-grouped-gemm-persistent`, `technique-load-balancing`);
(4) if the activation pass is at the memory roof, fix that pass, not the GEMM.

## Related pages

`pattern-wave-tail` (grouped tile quantization), `pattern-launch-bound` (per-expert
and front-end launches), `pattern-atomic-contention` (scatter/combine atomics),
`pattern-compute-bound` (expert GEMM roofline), `hw-c500` / `hw-c550` (chip scope),
`kernel-moe` (gating/routing/activation contracts), and `kernel-grouped-gemm`
(masked vs contiguous grouped GEMM).
