---
id: doc-mcoplib-gemm-tn-configure
title: mcoplib INT8 masked grouped GEMM configuration
source_category: repo-doc
chips: [c500, c550]
tags: [maca, mctlass-ex, grouped-gemm, masked-grouped-gemm, int8, w8a8, kernel-selection, api-contract]
url: https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/op/sglang/include/gemm_tn_configure.h
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/mcoplib/op/sglang/include/gemm_tn_configure.h
---

# mcoplib INT8 masked grouped GEMM configuration

Pinned at mcoplib `39511c53`, `op/sglang/include/gemm_tn_configure.h`.

## Evidence

- Uses `MacaDefaultMaskedGroupedGemm`, `MacaMaskedGroupedGemmAdapter` and
  `MacaLinearCombinationScale`.
- Reference configuration recorded in the v2 plan and inventory:
  CTA `128x128x256`, warp `64x64x256`, instruction `16x16x16`.
- These values are one real configuration, not a universal optimum.

## Caveat

The matching `.cu` files (`grouped_gemm_mctlass_int8_cuda.cu`, `moe_fused_w4a16_cuda.cu`)
are present but the inventory found no CMake/setup reference building them. Mark them
`source-reported`/unbuilt until a build log or test proves otherwise.

See `api-mctlass-ex-masked-grouped-gemm`.
