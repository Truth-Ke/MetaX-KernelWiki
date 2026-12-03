---
id: repo-vllm-metax-python-api-ops
title: vLLM-MetaX mctlassEx Python API integration
repo: MetaX-MACA/vLLM-metax
repo_sha: 02de88f4cbfa8904c411b3835b37b363afebe405
url: https://github.com/MetaX-MACA/vLLM-metax/blob/02de88f4cbfa8904c411b3835b37b363afebe405/vllm_metax/model_executor/layers/quantization/_python_api_ops.py
source_category: repo-doc
chips: [c500]
tags: [maca, mctlass-ex, api-contract, w8a8, w4a16, fp8, moe, kernel-selection]
retrieved_at: '2026-11-30'
---

Consumer evidence for the mctlassEx Python API. Pinned at `02de88f4`.

The v2 plan records these usage points:

- `from mctlassEx import FusedMoeGEMM, ScaledGEMM` and object construction.
- `get_kernel_m` selection, `filter_expert`, fake implementation, custom-op registration.
- Weight/scale formats and dtype support ranges.
- `filter_expert=True` handles `-1` expert IDs in valid blocks; with filtering off, expert
  IDs participating in computation must be non-negative or the kernel may crash. Unused
  tail `-1` after `num_tokens_post_padded` does not need the same handling.
- W4A16 requires BF16 activation, blockwise scale layout and `block_shape`; `group_size`
  participates in kernel-M selection.
- HC prenorm split-K is restricted to verified buckets 1, 4, 16; values such as 28 can
  trap.

The installed mctlassEx 0.1.1 package on this host has no fake implementation or custom-op
registration; downstream calls the classes directly. Treat vLLM-MetaX as usage evidence,
not as the package ABI. The `filter_expert`/`-1`/W4A16 blockwise and split-K 1/4/16
statements are behaviors of this consumer wrapper; only the split-K bucket restriction is
localized to `vllm_metax/model_executor/kernels/mhc/tilelang_kernels.py`, not to the
`HcPrenormGEMM` signature.
