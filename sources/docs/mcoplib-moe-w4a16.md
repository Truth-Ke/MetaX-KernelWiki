---
id: doc-mcoplib-moe-w4a16
title: mcoplib W4A16 fused MoE MCTlassEx path
source_category: repo-doc
chips: [c500, c550]
tags: [maca, mctlass-ex, moe, w4a16, kernel-selection, api-contract, quantization]
url: https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/mcoplib/op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu
---

# mcoplib W4A16 fused MoE MCTlassEx path

Pinned at mcoplib `39511c53`, `op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu`.

## Evidence

- Calls `mctlassMoeGemm` with `GemmUniversalMode::kGemm`, `BatchedGemmCoord`,
  `Arguments`, `pack_factor = 2`, `group_size = 64`, `token_ids`, `expert_ids`,
  `num_tokens_post_padded`, `b_scales`, `zp_b`, `moe_weight`, and a stream.
- `mctlass_moe_w4a16_gemm_kernel_mnk()` calls `gemm_kernel_mnk(...)` to select the
  kernel M; execution is a separate call path that builds `Arguments` and submits.

## Caveat

The inventory found no CMake/setup reference building this file. Treat the path as
source-reported/unbuilt until a build log and test exist. The Python `FusedMoeGEMM`
wrapper in mctlassEx 0.1.1 is the runtime-verified API surface.
