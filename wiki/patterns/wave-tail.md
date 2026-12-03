---
id: pattern-wave-tail
title: Wave tail and grid quantization
type: pattern
chips: [c500, c550]
tags: [maca, wave-tail, tail-effect, load-balancing, persistent-kernels, split-k, tile-scheduling, wave-mapping, profiling, optimization-guide]
symptoms: [wave-tail, low-throughput, slow-small-shape]
confidence: source-reported
candidate_techniques:
  - technique-tail-effect
  - technique-split-k
  - technique-persistent-kernels
  - technique-load-balancing
  - technique-thread-coarsening
  - technique-grouped-gemm-persistent
related:
  - pattern-low-occupancy
  - pattern-launch-bound
  - pattern-moe-expert-imbalance
  - pattern-compute-bound
  - hw-maca-execution-model
  - hw-c500
  - kernel-grouped-gemm
  - kernel-flashmla
sources:
  - exp-c500-device-query
  - doc-metax-c500-architecture
  - doc-metax-kernel-optimization
  - doc-metax-trace-report
  - doc-metax-gemm-optimization
  - doc-mcoplib-c500-optimization-guide
evidence_basis: >-
  Runtime 104 AP/4 PEU/8 waves-per-PEU, the source's grid-multiple advice, the trace
  contract's tail metrics, and scheduler code in FlashMLA/grouped-GEMM. No C500 trace in
  the corpus isolates a tail as the sole limiter of a named kernel.
---

# Wave tail and grid quantization

## Symptom

The kernel's average throughput is well below what its per-block work implies, and
the last "wave" of work runs with most APs idle. Examples: a grid of 105 equal
blocks on 104 APs, a decode GEMM with 3 M-tiles and 64 N-tiles, a grouped GEMM
where one expert has 4x the tokens of the rest, or an attention decode with one
block per sequence.

The tail is a **time-domain imbalance**, not a residency problem. A kernel can
have perfect occupancy inside each block and still lose half its time to a final
partial wave. Conversely, a grid that is a multiple of 104 can still have a tail
if per-block cost varies or the scheduler assigns work unevenly.

## Diagnostic evidence

### Wave arithmetic

C500 (`exp-c500-device-query`, `doc-metax-c500-architecture`): 104 AP per GPU,
4 PEU/AP, 8 resident waves per PEU, wave = 64 threads, 2048 threads/AP. A block
maps to one AP and is split into waves across its PEUs.

```
block_waves  = ceil(grid_blocks / (104 * blocks_per_ap))
```

With one block per AP, a 105-block grid takes two block-waves: the second has one
block and 103 idle APs. If two blocks fit per AP, the useful multiple becomes 208,
not 104; shared memory and registers decide the actual residency. The source
guidance "use multiples of 104" (`doc-metax-kernel-optimization`) is
necessary, not sufficient; one later sentence
in the same guide says 108, which is an A100 leftover.

### What to read

| Signal | Rule | Reading |
|---|---|---|
| `wif_p75 / wif_p25 > 2` | Wave-in-flight quartile spread | The trace contract's tail trigger; the last waves carry much less work |
| `dpc_compute_imbalance > 20%` | DPC-level compute cycles differ | 8 DPCs with 13-14 APs each; a tail shows up as DPC imbalance |
| `achieved waves` vs `dispatched waves` | How much of the launched work actually ran concurrently | A large gap with a small grid is a scheduling/tail signature |
| `Average Wave life cycles` | Per-wave duration | Short final waves with long earlier waves |
| `AP busy Duty` | Context only | The source says its unit is ambiguous; do not use it as the headline bound |
| kernel timeline (mcTracer) | Start/end of each block's work | Shows the last block finishing alone |

Do not use `effective_occupancy_pct` to diagnose a tail: it measures residency,
not how long the residency lasts. A tail can coexist with 100% occupancy.

## Confirmed root causes in source

No C500 profiler trace in the collected material confirms a tail as the sole
cause of a named kernel's time, so no cause is profiler-confirmed. The source
establishes:

- **The 104 AP / 4 PEU / 8 waves-per-PEU geometry** from the runtime query and
  architecture page.
- **The tail metrics** `wif_p75/wif_p25 > 2` and `dpc_compute_imbalance > 20%`
  (`doc-metax-trace-report`); these are the profiler contract's triggers.
- **The scheduler shapes**: static per-CTA ranges, a global atomic tile counter,
  and metadata-driven parts are documented in `technique-persistent-kernels`;
  FlashMLA's decode schedule is the third form. These are scheduler designs, not
  measured C500 tails.
- **A measured ReLU counterexample**: a persistent 104-block grid (0.472) was
  slightly worse than a full 8192-block grid (0.455) on a 16.7M-element tensor
  (`doc-mcoplib-c500-optimization-guide`). A "multiple of 104" grid is not a
  performance guarantee when the work is a pure stream.
- **The GEMM shape spread** (0.66x to 1.98x vs cuBLAS) shows that narrow/deep and
  extreme-aspect shapes are where tile quantization and scheduling dominate
  (`doc-metax-gemm-optimization`).

## Possible root causes (hypothesis)

| # | Hypothesis | Discriminating check |
|---|---|---|
| 1 | **Grid not a multiple of 104** (or 208 with two blocks/AP) | `grid_blocks % 104`; compare with the nearest multiple on the same shape |
| 2 | **Too few tiles to fill the plane**: small M/N, decode | Tile count vs 104; `achieved` waves; consider split-K (`technique-split-k`) |
| 3 | **Variable tile cost**: grouped GEMM/MoE experts with different M | Per-group M histogram; WIF quartiles; `dpc_compute_imbalance` |
| 4 | **Static partition with unequal work**: each CTA gets a fixed range | Replace with an atomic tile counter or metadata schedule and A/B |
| 5 | **Edge-tile waste**: a large tile (e.g. 256x192) leaves a partial M/N edge | Compare a smaller tile or a specialized edge kernel; source notes edge tiles lose efficiency |
| 6 | **Tile-shape quantization**: `ceil(M/BM) * ceil(N/BN)` is much larger than the useful area | Count tiles and padding fraction; choose tile by shape class |
| 7 | **Block dispatch order and L2 reuse**: z/y/x order serves far-apart tiles | Reorder grid so the `m >> n` case swaps `gridx/gridy`; measure L2 hit as well as time |
| 8 | **Ragged batches/sequences**: split buckets are uneven | Bucket by estimated block count, not by a fixed split per sequence |
| 9 | **Launch-bound tail**: the last kernel is tiny and the gap after it dominates | mcTracer gap; see `pattern-launch-bound` |
| 10 | **Tail is not the limiter**: the kernel is at its memory or compute roof | Check the roofline before rescheduling; a tail fix cannot beat the roof |

## Candidate techniques

- `technique-tail-effect` — the direct lever: choose tile and grid shapes that
  quantize the work onto 104 APs with a small final wave.
- `technique-split-k` — add K-parallel blocks when MxN parallelism is insufficient;
  trade a combine/reduction pass for a fuller machine.
- `technique-persistent-kernels` — fixed resident grid plus dynamic tile claiming;
  best when tile costs vary or the grid is small.
- `technique-load-balancing` — assignment policy (static range, atomic counter,
  metadata parts) to keep per-AP work even.
- `technique-thread-coarsening` — fewer, larger blocks change the wave count and
  can remove a small final wave, at a register cost.
- `technique-grouped-gemm-persistent` — one persistent kernel across experts so
  per-expert tiles fill the machine instead of launching per expert.

## Verified / attempted cases

- **ReLU `[1024, 16384]` fp32, C500** (`doc-mcoplib-c500-optimization-guide`):
  persistent 104 blocks 0.472; grid 1664 (16 x 104) 0.463; full grid 8192 0.455.
  Both 1664 and 104 are multiples of 104, yet the non-multiple 8192 won. The work
  was bandwidth-bound, so scheduling could not improve it.
- **BF16 GEMM shape table** (`doc-metax-gemm-optimization`): `1024_16_4096` 1.85x
  and `300_5000_256` 1.98x are the extreme narrow-N and wide-N shapes; `64_64_64`
  is 0.69x. Small tile counts and extreme aspect ratios are the shape classes where
  a custom schedule can lose or win by 2x, independent of arithmetic.
- **Decode GEMM `gate_up_proj`** (M=10, K=1536, N=17920, mcoplib case metadata):
  M=10 gives at most a handful of M-tiles; the kernel is a candidate for split-K
  or a persistent schedule, and it is also memory-bound because every weight is
  read. Classification comes first.
- **FlashMLA MLA decode**: uses a metadata-driven parts schedule for the decode
  shape (documented in `technique-persistent-kernels`), the corpus's clearest
  example of a scheduler built for a small-M/large-KV plane.
- **No C500 tail trace**: the WIF/DPC rules above are the measurement contract;
  the corpus contains reports, not raw traces.

## What NOT to conclude

- **"A multiple of 104 means no tail."** 1664 blocks (16 x 104) measured worse
  than 8192 blocks. Residency, tile cost and the roof decide.
- **"The AP count is 108."** 108 appears in one guide and in a "round up to 108"
  comment; it is an A100 leftover. Use 104 from the runtime query.
- **"Just add blocks."** More blocks with the same total work can add partial
  waves, reduce per-block reuse, or make the tail relatively larger.
- **"Split-K is free parallelism."** It adds a workspace, partial-output traffic
  and a combine step; with too many splits the combine becomes the tail.
- **"WIF quartiles are stall reasons."** They are wave-in-flight statistics; MACA
  has no NVIDIA per-warp stall counters.
- **"Small shapes are always tail-bound."** They can be launch-bound; a 10 us
  kernel with a 5 us launch gap is a launch problem, not a wave problem
  (`pattern-launch-bound`).
- **"104 AP / 8 waves/PEU are measured C550 facts."** They are family-inherited
  starting values; do not present them as C550 measurements.

## Minimal instrumentation

```python
import math

def block_waves(blocks, blocks_per_ap=1, aps=104):
    return math.ceil(blocks / (aps * blocks_per_ap))

for n in (104, 105, 208, 1664, 8192):
    print(n, "blocks ->", block_waves(n), "block-waves")

# 104 -> 1, 105 -> 2 (second wave nearly empty), 208 -> 2, 1664 -> 16, 8192 -> 79
```

```bash
# Timeline view: look at the last blocks' start/end, not just total time.
/opt/maca/bin/mcTracer --odname trace_tail ./bench_gemm --shape 10x17920x1536
```

Compare the same shape at the nearest multiple of 104 and with a persistent
scheduler. If the time does not move, the tail is not the limiter; go back to the
roofline, the memory envelope or the compute-pipe duty.

## Related pages

`pattern-low-occupancy` (residency vs duration), `pattern-launch-bound` (gaps
between kernels), `pattern-moe-expert-imbalance` (variable per-expert M),
`hw-maca-execution-model` (AP/PEU/wave mapping), `kernel-grouped-gemm` (per-expert
tile scheduling), and `kernel-flashmla` (metadata-driven decode schedule).
