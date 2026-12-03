---
id: technique-load-balancing
title: Load balancing for irregular work
type: technique
chips: [c500, c550]
tags: [maca, load-balancing, tile-scheduling, persistent-kernels, moe, tail-effect]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Work per block/tile is data-dependent (MoE experts, ragged sequences, sparse tiles)."
  - "A schedule or work queue exists."
related: [technique-persistent-kernels, technique-tail-effect, technique-grouped-gemm-persistent, pattern-moe-expert-imbalance]
sources: [doc-metax-gemm-optimization, repo-tileops-readme, repo-mcoplib-readme, doc-mcoplib-gemm-tn-configure]
---

# Load balancing for irregular work

Irregular kernels (MoE, ragged attention, grouped GEMM) can have blocks with very
different work. The GPU finishes when the slowest block finishes, so average work is
not the right metric.

## Verbatim anchor

`src/tileops/_kernels/gemm/grouped/grouped_gemm_persistent_maca.py:125-133` at `916221870e092fff9c2219ef7d15f2e52299e141`:

```python
                for _iter in T.serial(max_iters):
                    if tx == 0:
                        s_tile[0] = T.atomic_add(tile_counter[0], 1, return_prev=True)
                    T.sync_threads()

                    flat_id = s_tile[0]
                    total = s_total[0]

                    if flat_id < total:
```

This is the orphaned TileOPs MACA kernel's per-tile claim loop: one global
`tile_counter` is incremented once per iteration and the block stops when the
claimed id reaches the precomputed total. It does not show that the resulting
schedule balances the tail, that the file is wired into the live registry, or
that the atomic cost was measured on C500.

## Scheduling patterns

- **Static tile-per-block**: simple, but a heavy tile stalls the last wave.
- **Persistent work queue**: fixed `104*k` blocks pull tile indices from a counter;
  heavy tiles are overlapped with light ones.
- **Sorted/segmented schedule**: sort experts by token count, assign contiguous
  segments; requires an indptr/metadata pass.
- **Split heavy tiles**: split an expert with many tokens across blocks, then reduce.

Derived sketch (conceptual, not verbatim):

```text
// persistent work queue (conceptual)
for (int tile = atomicAdd(counter, 1); tile < num_tiles; tile = atomicAdd(counter, 1)) {
    process(tile);
}
```

Atomics on the counter are per-tile, not per-element; the cost is usually small
compared with an unbalanced tail. Verify on C500 (atomics are partly emulated).

## MoE specifics

- Token distribution across experts is data-dependent; worst-case expert can dominate.
- `num_tokens_post_padded` includes padding; padding work is real work for the kernel.
- Kernel-M selection changes the number of M tiles; a small kernel-M creates more,
  smaller tiles and a finer tail.
- `filter_expert` / `-1` IDs are correctness constraints, not load-balancing knobs.

## What to measure

- Per-block duration distribution, not just total time.
- Last-wave occupancy and the heaviest block's share.
- Tail time as a fraction of total; if <5%, load balancing is not the priority.

## Evidence

- `doc-metax-gemm-optimization` — GEMM/grouped case studies.
- `repo-tileops-readme` — persistent grouped GEMM (MACA file orphaned in snapshot).
- `repo-mcoplib-readme`, `doc-mcoplib-gemm-tn-configure` — grouped/masked GEMM
  metadata.

## Related

`technique-persistent-kernels`, `technique-tail-effect`,
`technique-grouped-gemm-persistent`, `pattern-moe-expert-imbalance`.
