---
id: technique-tail-effect
title: Tail-effect reduction
type: technique
chips: [c500, c550]
tags: [maca, tail-effect, wave-tail, tile-scheduling, split-k, load-balancing]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Grid size or tile count is not a multiple of the 104 AP / wave capacity."
  - "Profiler shows the last wave underutilized."
related: [technique-persistent-kernels, technique-split-k, technique-load-balancing, pattern-wave-tail]
sources: [doc-metax-c500-architecture, doc-metax-gemm-optimization, repo-flashmla-kernel-traits, repo-tileops-readme]
---

# Tail-effect reduction

C500 has 104 AP. If a grid launches `104*k + r` blocks, the last partial wave leaves
`104-r` AP idle. The same effect appears inside a tile-scheduled GEMM when the M/N
tiles do not divide the tile grid evenly.

## Verbatim anchor

`csrc/instantiations/flash_fwd_mla_metadata.cu:47-75` at `b246af19465084b1a97d4de480c3ea0c1b356e4c`:

```cpp
        int payload = mctlass::ceil_div(total_num_blocks, num_sm_parts) + fixed_overhead_num_blocks;

        int now_idx = 0, now_block = 0, now_n_split_idx = 0, cum_num_splits = 0;
        num_splits_shared[0] = 0;
        for (int i = 0; i < num_sm_parts; ++i) {
            int tile_scheduler_metadata0[4], tile_scheduler_metadata1;
            tile_scheduler_metadata0[0] = now_idx;
            tile_scheduler_metadata0[1] = now_block + first_block_idx_shared[now_idx];
            tile_scheduler_metadata1 = now_n_split_idx;
            int remain_payload = payload;
            while (now_idx < batch_size) {
                int num_blocks = num_blocks_shared[now_idx];
                int now_remain_blocks = num_blocks - now_block;
                if (remain_payload >= now_remain_blocks + fixed_overhead_num_blocks) {
                    cum_num_splits += now_n_split_idx + 1;
                    num_splits_shared[now_idx + 1] = cum_num_splits;
                    remain_payload -= now_remain_blocks + fixed_overhead_num_blocks;
                    ++now_idx;
                    now_block = 0;
                    now_n_split_idx = 0;
                } else {
                    if (remain_payload - fixed_overhead_num_blocks > 0) {
                        now_block += remain_payload - fixed_overhead_num_blocks;
                        ++now_n_split_idx;
                        remain_payload = 0;
                    }
                    break;
                }
            }
```

This is FlashMLA's decode split-KV metadata pass: it sizes each scheduler
partition from `ceil_div(total_num_blocks, num_sm_parts)` plus a fixed overhead
and advances through batch blocks until the payload is filled. It does not prove
that a C500 grid is padded to a multiple of 104, that the last wave becomes
balanced, or that this decode scheduler generalizes to a dense or grouped GEMM.

## Symptoms

- Last wave has much lower occupancy than earlier waves.
- Small M or N shapes have much lower utilization than large shapes.
- Increasing tile size improves the tail but hurts occupancy/register pressure.

## Techniques

1. **Grid-size multiple**: pad the grid to a multiple of 104 only when the padded
   work is cheap and safe (e.g. predicated).
2. **Persistent kernel**: launch `104*k` blocks and loop over tiles; the tail is
   absorbed by the work queue.
3. **Split-K**: split the K dimension to create more tiles for small M/N, then reduce.
   Split-K adds workspace and reduction traffic; only use when the tail dominates.
4. **Tile scheduler**: group tiles so the last wave is balanced (stream-K / snake
   order); verify on the target shape.

Derived sketch (not verbatim):

```text
grid = min(tiles, 104 * k)   // persistent
for (tile = blockIdx.x; tile < tiles; tile += gridDim.x) { ... }
```

## Do not conclude

- "Small shape is slow because of the kernel math" — check the wave count first.
- "Split-K always helps" — it can add more reduction than it saves.
- "104 is the only multiple" — occupancy per AP (8 waves/PEU) can change the effective
  wave count.

## Evidence

- `doc-metax-c500-architecture` — 104 AP, 4 PEU/AP, 8 waves/PEU.
- `doc-metax-gemm-optimization` — GEMM tile/split-K cases.
- `repo-flashmla-kernel-traits` — tile scheduler / split-KV combine.
- `repo-tileops-readme` — persistent grouped GEMM path (MACA file orphaned).

## Related

`technique-persistent-kernels`, `technique-split-k`, `technique-load-balancing`,
`pattern-wave-tail`.
