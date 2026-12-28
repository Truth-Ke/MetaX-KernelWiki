---
id: doc-metax-kernelopt-wiki-operator-notes
title: metax_kernelopt_wiki operator notes (local source directory)
source_category: guide
chips: [c500]
tags: [maca, optimization-guide, copy, layout, transpose, activation, quantization, normalization, reduction, softmax, elementwise]
url: local:metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/operators/
retrieved_at: '2026-12-22'
---

# metax_kernelopt_wiki operator notes (local source directory)

Aggregate source page for the operator chapters under the local read-only
`metax_agent4kernel_all-master` workspace. The cited files are Markdown
descriptions with inline code excerpts, not compiled kernels; no source file
was copied into this wiki. Re-check line ranges against the local workspace
when updating a claim.

Files in this directory used by the synced operator techniques:

- `operator-pooling.md` — max/avg pooling and boundary access
- `operator-concat.md`, `operator-slice.md`, `operator-gather.md`,
  `operator-resize.md`, `operator-reformat.md`, `operator-transpose.md`,
  `operator-split-expand.md` — indexing, layout and data-movement patterns
- `operator-activations.md`, `operator-arithmetic.md` — packed int8
  elementwise/quantization patterns
- `operator-softmax.md`, `operator-normalization.md`,
  `operator-reduce.md` — row-wise norm/softmax, VPT dispatch and reduction
  coarsening

The companion `metax_kernelopt_wiki/wiki/torch/` files are indexed separately
as `doc-metax-kernelopt-wiki-torch-pages`.
