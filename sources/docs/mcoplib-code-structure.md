---
id: doc-mcoplib-code-structure
title: mcoplib code structure and build relationship
source_category: repo-doc
chips: [c500]
tags: [maca, build, mctlass, mctlass-ex, compile-artifact, api]
url: https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/docs/code_structure.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/mcoplib/docs/code_structure.md
---

# mcoplib code structure

Pinned at mcoplib `39511c53`, `docs/code_structure.md`.

Key claim for the v2 wiki: in the MACA build, mcoplib replaces the CUTLASS source path
with `$MACA_PATH/include`, and its sources include `mctlass/mctlass_ex.h`. This is direct
evidence that the **installed SDK mctlass headers**, not the public `MetaX-MACA/mcTlass`
branch, are the compile-time dependency.

See also `doc-mcoplib-build-summary`, `api-mctlass-ex-fused-moe` and
`sdk-maca-3-8-2-6`.
