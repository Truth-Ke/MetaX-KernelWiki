---
id: repo-tileops-readme
repo: MetaX-MACA/TileOPs-Metax
repo_sha: 916221870e092fff9c2219ef7d15f2e52299e141
title: TileOPs-Metax README
source_category: repo-doc
chips: [c500]
tags: [tilelang, maca, gemm, attention, moe, normalization, quantization, benchmark-suite]
url: https://github.com/MetaX-MACA/TileOPs-Metax/blob/916221870e092fff9c2219ef7d15f2e52299e141/README.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/TileOPs-Metax/README.md
---

# TileOPs-Metax README

Spec-driven TileLang operator library. 206 manifest entries across 24 spec YAML files
(plus `types.yaml`); all entries are status=implemented. The roofline-function count is
not a simple grep count (60 defs contain "roofline"); treat 45 as the inventory estimate.

MACA state (from the inventory):

- 13 `*_maca.py` files plus `streaming_load_maca.h`, but only 3 wired:
  `gemm_maca.py`, `argreduce_maca.py`, `streaming_load_maca.h`.
- 11 MACA files are orphaned (gqa_bwd, grouped_gemm_persistent, deltanet, gdn, gla,
  moe shared-expert/persistent).
- Live MACA strategy is mostly `is_maca()` branches in generic kernels: Target("maca"),
  64-lane warp, 64 KiB smem, no cp.async/TMA/mbarrier.
- "MMA" kernels (GEMMW4A16MMA, MLADecodeMMA, ...) are NVIDIA sm80/86/89, not MetaX.
- Dockerfile.metax exists but is not referenced by any workflow; pyproject pins torch
  2.13/tilelang 0.1.12 while the MACA image uses torch 2.10 and tilelang 0.1.11+maca.
