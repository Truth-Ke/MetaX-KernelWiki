---
id: technique-grouped-gemm-persistent
title: Persistent grouped GEMM
type: technique
chips: [c500, c550]
tags: [maca, grouped-gemm, persistent-kernels, tile-scheduling, load-balancing, moe]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Multiple GEMM segments (experts, batches) with a metadata/indptr array."
  - "A persistent grid or a tile scheduler is available."
related: [technique-persistent-kernels, technique-load-balancing, technique-tail-effect, kernel-grouped-gemm, kernel-moe]
sources: [repo-tileops-readme, doc-metax-gemm-optimization, repo-mcoplib-readme, doc-mcoplib-gemm-tn-configure, repo-flashmla-kernel-traits]
---

# Persistent grouped GEMM

Grouped GEMM runs many small GEMMs (one per expert/segment). A persistent kernel
launches a fixed number of blocks and walks a tile schedule, instead of launching a
grid per segment.

## Verbatim anchor

`op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu:61-76` at `39511c53f37e309128284b5fd0097cbe3ee721de`:

```cpp
    auto seg_indptr_ptr = seg_indptr.data_ptr<int32_t>();
    auto weight_indices_ptr = weight_indices.data_ptr<int32_t>();
    auto m_num_tiles_indptr_ptr = m_num_tiles_indptr.data_ptr<int32_t>();
    auto scale_a_ptr = static_cast<ElementCompute const*>(scale_a.data_ptr());
    auto scale_b_ptr = static_cast<ElementCompute const*>(scale_b.data_ptr());

    int lda = k;
    int ldb = k;
    int ldc = n;
    mctlassContiguousGroupedGemmOp mctlass_op;
    typename mctlassContiguousGroupedGemmOp::Arguments arguments{
        mctlass::gemm::GemmUniversalMode::kGroupedContiguous,
        {scale_a_ptr, scale_b_ptr},
        {a_ptr, b_ptr, c_ptr, c_ptr, seg_indptr_ptr, weight_indices_ptr, m_num_tiles_indptr_ptr,
         batch_size, m, n, k, lda, ldb, ldc, ldc}
    };
```

The excerpt binds the three metadata arrays into a `kGroupedContiguous` argument
set; it does not show a persistent tile scheduler, and this file has no build
reference at the pin, so it does not prove a live or tested grouped GEMM.

## Why

- Avoids launch overhead for many small segments.
- Fills 104 AP even when individual segments are small.
- Can sort/queue tiles to balance expert workloads.

## Shape

Derived sketch (not verbatim):

```text
seg_indptr[E+1]      // segment boundaries in the packed M dimension
weight_indices[E]    // which B weight each segment uses
m_num_tiles_indptr   // prefix sum of M tiles per segment
for each persistent block:
    claim a global tile id
    map tile -> (segment, m_tile, n_tile)
    run the segment GEMM tile
```

The metadata pass itself must be correct; a wrong `m_num_tiles_indptr` silently
skips or duplicates tiles.

## MACA evidence

- TileOPs has `grouped_gemm_persistent_maca.py` and a persistent grouped GEMM path,
  but the inventory marks it **orphaned** (not wired into the live registry).
- mcoplib's `grouped_gemm_mctlass_int8_cuda.cu` uses
  `mctlassContiguousGroupedGemm` with `seg_indptr` / `weight_indices` /
  `m_num_tiles_indptr`, but the file is **not built at HEAD**.
- FlashMLA's tile scheduler is a decode-specific scheduler, not a generic grouped
  GEMM.

No live, tested persistent grouped GEMM variant is verified in this snapshot. Treat
the examples as structure, not as a working implementation.

## Pitfalls

- Padding and empty experts: a zero-length segment must still be handled.
- Tile ordering affects L2 reuse; a naive persistent loop can lose locality.
- The metadata pass costs a kernel launch and global memory traffic; include it in
  the operator-level timing.
- `get_blocksize_m` can return `-1` for an unsupported segment shape; check it.

## Evidence

- `repo-tileops-readme` — persistent grouped GEMM file, orphaned status.
- `doc-metax-gemm-optimization` — grouped GEMM case studies.
- `doc-mcoplib-gemm-tn-configure` — contiguous/masked grouped configuration.
- `repo-flashmla-kernel-traits` — decode tile scheduler (different scope).

## Related

`technique-persistent-kernels`, `technique-load-balancing`, `technique-tail-effect`,
`kernel-grouped-gemm`, `kernel-moe`.
