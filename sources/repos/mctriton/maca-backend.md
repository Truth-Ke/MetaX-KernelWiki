---
id: repo-mctriton-maca-backend
title: mcTriton 3.6 MACA backend
repo: MetaX-MACA/mcTriton
repo_sha: eb5e9b9a7c1f3ef644dca91aafadc961a46f3615
url: https://github.com/MetaX-MACA/mcTriton/tree/eb5e9b9a7c1f3ef644dca91aafadc961a46f3615
source_category: repo-doc
chips: [c500]
tags: [mctriton, maca, codegen, lowering, mma, pipeline, autotune, compiler]
retrieved_at: '2026-11-30'
---

Primary mcTriton research line: branch 3.6, commit `eb5e9b9a` (2026-05-21). Branch 3.0
(`7dd407c`, 2026-06-02) is a comparison line; its later commit date does not make it
newer as a version.

Trace the compile chain: Python Triton DSL -> TTIR -> TTGIR (MACA MMA encoding/layout/
pipeline/prefetch) -> LLVM IR -> MACA builtins -> device code. Key files from the v2
plan: `MACAMmaEncodingAttr`, `AccelerateMETAXMatmul`, `MMAMACA.cpp`,
`PipelineMACABasic.cpp` (the real 3.6 pipeline), `OptimizeSmemUsage.cpp`,
`TargetInfo`. `PipelineAsyncBase.cpp`, `PipelineAsyncTN.cpp`,
`PipelineAsyncTT.cpp` and `AddPtrOpt.cpp` are present but their
`runOnOperation()` is empty at this pin, so they are registered no-ops rather
than working transformations. (`PipelineMACA.cpp`/`PrefetchMACA.cpp` are 3.0
files, not present at the 3.6 pin.)

Options to document per version: `num_warps`, `num_stages`, `pipeline`, `scenario`,
`warp_size`, `autotune`, persistent autotune, shared-memory swizzle.

The `third_party/fComp` submodule points to an internal Gerrit and is not initialized.
