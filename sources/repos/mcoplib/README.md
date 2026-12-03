---
id: repo-mcoplib-readme
repo: MetaX-MACA/mcoplib
repo_sha: 39511c53f37e309128284b5fd0097cbe3ee721de
title: mcoplib README
source_category: repo-doc
chips: [c500, c550]
tags: [maca, operator-manual, mctlass-ex, gemm, moe, normalization, quantization, attention]
url: https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/README.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/mcoplib/README.md
---

# mcoplib README

Flagship MetaX operator library. 2037 files, 197 operator manual pages, C++/CUDA,
Triton, TileLang, tests and benchmarks.

MCTlass/MCTlassEx relevance:

- Builds against `$MACA_PATH/include`, includes `mctlass/mctlass_ex.h`.
- `op/sglang/include/gemm_tn_configure.h` configures INT8 masked grouped GEMM.
- `op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu` uses `mctlassMoeGemm`.
- Inventory found no build reference for those two `.cu` files; mark unbuilt until proven.

The installed mcoplib wheel is 0.4.10 (built for MACA 3.8.0.25), while the repo snapshot
contains tags up to 0.4.16. API availability must be checked per op.
