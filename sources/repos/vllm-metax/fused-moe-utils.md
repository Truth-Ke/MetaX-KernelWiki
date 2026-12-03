---
id: repo-vllm-metax-fused-moe-utils
title: vLLM-MetaX fused MoE and mctlassEx dispatch
repo: MetaX-MACA/vLLM-metax
repo_sha: 02de88f4cbfa8904c411b3835b37b363afebe405
url: https://github.com/MetaX-MACA/vLLM-metax/blob/02de88f4cbfa8904c411b3835b37b363afebe405/vllm_metax/model_executor/layers/fused_moe/utils.py
source_category: repo-doc
chips: [c500]
tags: [maca, mctlass-ex, moe, w4a16, w4a8, w8a8, fp8, kernel-selection, limitations]
retrieved_at: '2026-11-30'
---

Pinned consumer code for fused MoE dispatch. Use it to answer:

- When MCTlassEx is selected versus mcBLAS/mcoplib/Triton.
- Tensor layouts for activations, weights, scales, expert routing and padding.
- `get_kernel_m` effects on upper-layer block size.
- W4A8/W4A16/W8A8/FP8 support boundaries and failure cases.

All claims remain consumer/version-specific; bind them to the vLLM-MetaX SHA and the
mctlassEx package pin from its requirements.
