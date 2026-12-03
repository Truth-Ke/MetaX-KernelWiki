---
id: repo-op-optimization-tilelang-build
title: op_optimization TileLang build notes (historical)
repo: MetaX-MACA/op_optimization
repo_sha: 67875de0d2f159f7380ad6471a34bf8c6551a8f1
url: https://github.com/MetaX-MACA/op_optimization/tree/67875de0d2f159f7380ad6471a34bf8c6551a8f1
source_category: repo-doc
chips: [c500]
tags: [tilelang, maca, build, debugging, limitations]
retrieved_at: '2026-11-30'
---

Only four Chinese Markdown files and a JPG; no code, no LICENSE. Claims are historical:
MACA 3.5.3.20, KMD 3.0.11, torch 2.8.0+metax3.5.3.9, TileLang `f1ca0fb9`.

Documented failures:

- Stale build directory causes ninja errors; clean before rebuild.
- Missing `USE_MACA` yields `ValueError: Target kind "maca" is not defined`.
- INT8 `test_gemm_i8i8i32_nt/tn` accuracy failures.
- 692-target build.

On the current 3.8.2.6 wheel, `Target('maca')` works. Use this page as a historical
pattern source, not a current install guide.
