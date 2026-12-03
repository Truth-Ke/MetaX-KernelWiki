---
id: repo-tilelang-metax-maca-backend
title: TileLang-Metax MACA backend
repo: tile-ai/tilelang-metax
repo_sha: d0232872e3c748f99ef81cd64200a5bcdb55955a
url: https://github.com/tile-ai/tilelang-metax/tree/d0232872e3c748f99ef81cd64200a5bcdb55955a/src/maca
source_category: repo-doc
chips: [c500]
tags: [tilelang, maca, codegen, lowering, async-copy, mma, pipeline, autotune]
retrieved_at: '2026-11-30'
---

Pinned TileLang-Metax source. The v2 plan requires these areas:

- `src/maca/codegen/`, `src/maca/op/`, `src/maca/transform/`
- `src/tl_templates/maca/gemm.h`
- `tilelang/maca/backend.py`, `pipeline.py`, `intrinsics/`, `language/`
- `lower_maca_memcpy_async`, `T.async_copy`, `T.maca_memcpy_async`,
  `T.maca_barrier_arrive_and_wait`, `T.alloc_maca_barrier`
- MACA MMA layout, CUTE-style TiledMMA, swizzled layout, shared->fragment conversion.

TileOPs pins a different TileLang commit (`eeb2c9d0`) and the installed wheel is
`0.1.9+maca`; do not treat these three as identical.
