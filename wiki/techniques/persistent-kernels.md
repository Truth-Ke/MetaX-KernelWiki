---
id: technique-persistent-kernels
title: Persistent kernels and tile scheduling
type: technique
chips: [c500, c550, c600u]
tags: [maca, persistent-kernels, tile-scheduling, grouped-gemm-persistent, load-balancing, occupancy-tuning, gemm, moe, reduction]
confidence: inferred
reproducibility: snippet
prerequisites:
  - "The grid's work can be expressed as a bounded set of tiles or rows"
  - "The kernel can loop without violating its synchronization or workspace contracts"
related:
  - technique-split-k
  - technique-wave-reduction
  - technique-double-buffering
  - technique-epilogue-fusion
sources:
  - repo-tileops-readme
  - repo-mcoplib-readme
  - doc-metax-kernel-optimization
  - doc-metax-c500-architecture
  - exp-c500-device-query
  - repo-flashmla-readme
symptoms:
  - wave-tail
  - launch-bound
  - low-occupancy
  - atomic-contention
evidence_basis: "Verbatim TileOPs and FlashMLA scheduler code plus runtime AP query. TileOPs' MACA persistent file is orphaned in the pinned snapshot; no persistent-kernel benchmark was run for this page."
---

# Persistent kernels and tile scheduling

## Problem

C500 has 104 APs, each with 4 PEUs and up to 8 resident waves per PEU. A
launch of, say, 105 equal threadblocks runs one full wave plus one straggler
block: the second wave has one block's worth of work and 103 idle APs. The same
tail appears whenever the tile count is not a multiple of 104, whenever tile
costs vary (grouped GEMM with variable expert M), or whenever per-tile kernel
launches dominate a small workload. A persistent kernel launches a fixed grid
that stays resident and pulls work from a scheduler, so the hardware sees a
steady stream of tiles instead of a wave-shaped burst.

## Mechanism

### Wave arithmetic

- 104 AP/GPU, 4 PEU/AP, 8 resident waves/PEU, wave = 64 threads, 2048
  threads/AP (`exp-c500-device-query`, `doc-metax-c500-architecture`).
- A grid of `n` equal blocks takes `ceil(n / 104)` waves when one block fits per
  AP. Grid sizes that are multiples of 104 avoid a partial final wave.
- A "wave multiple" is necessary but not sufficient: if each AP can host two
  blocks, the useful multiple becomes 208, and shared-memory or register limits
  decide the actual residency.

The metax optimization guide says to use multiples of 104; one later sentence
in the same guide says 108, which is an A100 leftover. The runtime query and
the architecture page both say 104, so 104 is the value to use.

### Scheduler shapes

1. **Static tile partition.** Precompute a contiguous range per CTA. This is
   cheapest but suffers when tile costs vary.
2. **Global atomic counter.** Each CTA claims the next tile with
   `atomicAdd(counter, 1)`. This load-balances variable-cost tiles but adds one
   atomic per tile and requires a workspace counter that is reset per launch.
3. **Metadata-driven parts.** A tiny setup kernel computes a balanced schedule
   and writes it to global memory; the main kernel indexes the schedule by part
   id. FlashMLA uses this for MLA decode.

FlashMLA's `get_mla_metadata_kernel` (one 32-thread block) reads sequence
lengths, computes the number of KV blocks per sequence, and packs
`tile_scheduler_metadata` plus `num_splits` for `num_sm_parts` parts. The
per-part payload is
`ceil_div(total_num_blocks, num_sm_parts) + fixed_overhead_num_blocks`, so each
part receives a contiguous `[batch, block]` interval. The same metadata drives
the split-KV combine. This is a persistent-style scheduler even though the main
kernel is a normal grid launch: work is pre-partitioned to the AP count rather
than left to the block scheduler.

TileOPs-Metax's `GroupedGEMMPersistentMACAKernel` is the explicit persistent
form: `sm_count` CTAs, each looping up to `max_iters`, claiming a flat tile id
from a global counter, then mapping that id to `(expert, m_tile, n_tile)` with a
shared-memory prefix sum and binary search. Its defaults are
`block_m=64, block_n=128, block_k=64, num_stages=1, threads=256` — the 64 KiB
MACA shared budget forces a shallow pipeline.

### Occupancy and deadlock

A persistent grid must not exceed the number of blocks the device can keep
resident. mcoplib's `persistent_topk` queries occupancy for the exact kernel
instantiation and uses `num_sms * occupancy`, reserving one CTA per SM when
occupancy is 1 to avoid a deadlock-prone straggler. An atomic-counter persistent
kernel can deadlock if a CTA waits on work that only a non-resident CTA could
produce; keep all inter-CTA dependencies out of the claim loop or cap the grid
at resident capacity.

## MACA implementation

- Launch `sm_count` CTAs (or `sm_count * occupancy`) and loop. `sm_count` is
  `multiProcessorCount` at runtime; on MetaX this is the AP count.
- Use a workspace `int32` counter initialized to 0 per launch; one
  `atomicAdd(..., return_prev=True)` per CTA iteration is enough, but keep the
  claim out of inner loops.
- Precompute per-group tile offsets once into shared memory; do not recompute a
  prefix sum per tile.
- Bound the loop with `max_iters = ceil(total_tiles / grid) + slack`; an
  unbounded `while (tile < total)` is correct only if every CTA can observe the
  final counter value.
- For grouped GEMM, keep the tile->expert mapping deterministic and independent
  of claim order; the output must not depend on which CTA wins a tile.
- For decode attention, a metadata kernel can compute balanced parts and split
  counts once per batch, avoiding a per-token scheduler.

## Applicable chips and shapes

| Chip | AP count | Evidence |
|---|---|---|
| C500 | 104 | runtime query; architecture page |
| C600U | 28 or 32 reported by different sources; physical AP count unresolved | C600 guide/inventory; do not hard-code 104 |
| C550 | 104 APs family-inherited; no C550 run | Use for initial grid sizing; confirm on a C550 query |

Good fits: grouped GEMM/MoE with variable expert M, long decode batches with
unequal sequence lengths, top-k/sampling over many rows, and any kernel whose
tile count is large but not a multiple of the AP count. Poor fits: a single
large tile per AP with no loop, tiny elementwise workloads where the launch is
already shorter than the claim loop, and kernels whose tiles have strict
cross-tile dependencies.

## Code example

Verbatim excerpt from TileOPs-Metax
`src/tileops/_kernels/gemm/grouped/grouped_gemm_persistent_maca.py:98-130` at
commit `916221870e092fff9c2219ef7d15f2e52299e141`. This file is present but not
exported by `gemm/grouped/__init__.py` in the pinned snapshot; it is source-only
evidence, not a verified runtime path.

```python
            with T.Kernel(sm_count, threads=threads) as (pid,):
                A_shared = T.alloc_shared((block_m, block_k), dtype)
                B_shared = T.alloc_shared((block_n, block_k), dtype)
                C_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                s_cum = T.alloc_shared((num_experts + 1,), "int32")
                s_total = T.alloc_shared((1,), "int32")
                s_tile = T.alloc_shared((1,), "int32")
                s_expert = T.alloc_shared((1,), "int32")
                lo = T.alloc_local((1,), "int32")
                hi = T.alloc_local((1,), "int32")

                T.annotate_layout(
                    {
                        A_shared: tilelang.layout.make_swizzled_layout(A_shared),
                        B_shared: tilelang.layout.make_swizzled_layout(B_shared),
                    }
                )

                tx = T.get_thread_binding()

                if tx == 0:
                    s_cum[0] = T.int32(0)
                    for e in T.serial(num_experts):
                        s_cum[e + 1] = s_cum[e] + (true_sizes[e] + (block_m - 1)) // block_m
                    s_total[0] = s_cum[num_experts] * T.int32(num_pid_n)
                T.sync_threads()

                for _iter in T.serial(max_iters):
                    if tx == 0:
                        s_tile[0] = T.atomic_add(tile_counter[0], 1, return_prev=True)
                    T.sync_threads()

                    flat_id = s_tile[0]
                    total = s_total[0]
```

## Kernels that use it

- TileOPs-Metax `GroupedGEMMPersistentMACAKernel` and
  `MoEGroupedGEMMPersistentFusedActMACAKernel` (both orphaned in this snapshot;
  only `gemm_maca.py`, `argreduce_maca.py` and `streaming_load_maca.h` are
  wired).
- FlashMLA `get_mla_metadata_kernel` plus `num_sm_parts` grid scheduling for
  dense/sparse MLA decode.
- mcoplib `persistent_topk_kernel`, `op/vllm/persistent_topk.cuh`, with
  occupancy-derived grid sizing in `op/vllm/topk.cu`.
- mcoplib many-elementwise launches use `sm_count*4` grids, and `mhc_post`
  selects a C500 policy when `ap_count == 104`.
- C500 gpuBenchmark and the metax guides treat 104-multiple grids as the
  default launch heuristic.

## Success and failure cases

Successes (source-reported or code-level):

- FlashMLA ships a metadata scheduler that balances KV blocks across
  `num_sm_parts` and computes split counts in the same pass; it is exercised by
  the dense MLA test and benchmark.
- mcoplib's persistent top-k queries occupancy and sizes the grid from the
  resident capacity, which is the safe pattern for a blocking persistent kernel.
- Grouped GEMM with variable expert M is the canonical persistent win: a fixed
  grid avoids a tail per expert and amortizes the launch.

Failures:

- The mcoplib ReLU case tried a persistent 104-block grid and measured a 0.472
  ratio versus 0.455 for the full-coverage 8192-block grid. For a trivial
  elementwise kernel, the per-iteration claim and reduced parallelism cost more
  than the launch they save.
- A grid that is not resident (more CTAs than fit) plus a blocking claim loop
  can deadlock or serialize.
- One atomic per tile on a single global counter becomes a hotspot when tiles
  are tiny; claim a batch of tiles or use a per-AP queue.
- A persistent kernel that assumes every CTA sees the final counter value can
  exit early; bound the loop explicitly.
- Hard-coding 104 on C600U is wrong: the reported AP count differs across
  sources (28 vs 32 vs a physical count), and the value must come from the
  runtime or a per-chip table.

## Version dependencies

The AP count is a runtime/driver property (`multiProcessorCount`), not a
compile-time constant. The TileOPs persistent file is pinned at
`91622187` and is not wired into the op graph; a later snapshot may export it.
FlashMLA metadata layout (`TileSchedulerMetaDataSize`, `num_splits_ptr`) is an
internal ABI shared by the metadata, main and combine kernels, so all three must
come from the same commit. C550 has no persistent-kernel evidence in this
corpus.

## Evidence

- `repo-tileops-readme` (commit `916221870e092fff9c2219ef7d15f2e52299e141`):
  11 orphaned MACA files, including the persistent grouped GEMM.
- `repo-mcoplib-readme` (commit `39511c53f37e309128284b5fd0097cbe3ee721de`):
  pinned mcoplib for `persistent_topk` and `mhc_post`.
- `doc-metax-kernel-optimization`: 104-multiple grid guidance and the stale 108
  sentence.
- `doc-metax-c500-architecture`: 104 AP, 4 PEU/AP, 8 waves/PEU.
- `exp-c500-device-query`: runtime 104 AP, 2048 threads/AP, 64-lane wave.
- `repo-flashmla-readme`: pinned FlashMLA commit and MLA scope.
