---
id: doc-metax-kernelopt-wiki-torch-pages
title: metax_kernelopt_wiki Torch operator notes (normalization, softmax, index)
source_category: guide
chips: [c500]
tags: [maca, optimization-guide, normalization, softmax, reduction, elementwise]
url: local:metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/torch/
retrieved_at: '2026-12-22'
---

# metax_kernelopt_wiki Torch operator notes (normalization, softmax, index)

Aggregate source page for the Torch-adapted operator notes in the local
read-only workspace:

- `torch-normalization-softmax.md` — LayerNorm host dispatch, persistent
  softmax dimension specializations (`dim=32/49/64/128`), and the 64-lane
  `dim=49` load split.
- `torch-index-scatter.md` — index-kernel thread coarsening example.

These are Markdown summaries/excerpts, not full kernel sources; no compile or
device run is included.
