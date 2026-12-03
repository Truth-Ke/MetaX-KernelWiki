---
id: lang-mctriton
title: mcTriton on MACA
type: language
chips: [c500, c550]
tags: [mctriton, triton, maca, codegen, lowering, mma, pipeline, autotune]
related: [lang-tilelang-maca, lang-cuda-cpp-maca, technique-software-pipeline, kernel-quantization]
sources: [repo-mctriton-maca-backend, sdk-maca-3-8-2-6, exp-c500-device-query, doc-metax-public-release-notes, exp-c500-mctriton-vector-add-matmul]
reproducibility: snippet
confidence: verified
evidence_basis: "The pinned mcTriton 3.6 source tree, installed wheel version, and one C500 vector-add/matmul lab are the primary evidence; autotune and pipelining claims are source-read unless noted."
---

# mcTriton on MACA

mcTriton is a MACA fork of Triton. The installed `triton 3.6.0+metax3.8.2.2` is the primary
runtime; the source branches `3.6` and `3.0` are separate research lines.

## Branch/version axes

| Line | Commit | Date | Triton version | Role |
|---|---|---|---|---|
| 3.6 | `eb5e9b9a` | 2026-05-21 | 3.6.0 repo / 3.6.0+metax3.8.2.2 installed | primary |
| 3.0 | `7dd407c2` | 2026-06-02 | 3.0.0 | comparison |

Branch 3.0 has a **newer commit date** but an older version. Do not order by date.

## Verbatim anchor

`third_party/metax/backend/compiler.py:449-458` at `eb5e9b9a7c1f3ef644dca91aafadc961a46f3615`:

```python
    def add_stages(self, stages, options, language):
        capability = self._parse_arch(options.arch)
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
        elif language == Language.GLUON:
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options, capability)
        stages["mlir"] = lambda src, metadata: self.make_mlir(src, metadata, options, capability)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, capability)
        stages["mcfatbin"] = lambda src, metadata: self.make_mcfatbin(src, metadata, options, capability)
```

The excerpt registers the five stage keys at the 3.6 pin; it does not prove the
MACA MMA encoding, what each lowering pass does, or that the installed
`3.6.0+metax3.8.2.2` backend is identical to this snapshot.

## Compile chain

Derived sketch (not verbatim); the stage keys are pinned in the anchor above:

```text
Python Triton DSL
  -> TTIR
  -> TTGIR (MACA MMA encoding, layout, pipeline, prefetch)
  -> MLIR
  -> LLVM IR (llvm.mxc.mma.*)
  -> mcfatbin
```

Observed artifacts: keys `ttir`, `ttgir`, `mlir`, `llir`, `mcfatbin`; `mcfatbin`
magic `__CLANG_`. The TTGIR contained `#ttg.maca_mma versionMajor=2,
warpsPerCTA=[2,2], elementsMNK=[1,1,4]`; LLIR contained
`llvm.mxc.mma.f32.16x16x16f16`.

## Target and options

- `GPUTarget('maca', arch=80, warp_size=64)` on C500.
- Launcher threads = `64 * num_warps`.
- `MACAOptions`: `num_warps=4` (power of two), `num_stages=3`, `warp_size=64`
  (declared; lowering hard-codes 64), `num_ctas` must be 1 at launch,
  `pipeline=basic` default, `scenario` is a `;`-separated string,
  `pipeline_load_num>=-1`, `inner_stages` length 2.
- Pipelines: `basic → PipelineMACABasic` (real implementation); `cpasync` /
  `cpasync-mixed` map to `AddPtrOpt + AsyncTN/TT/Base`, but in the pinned 3.6
  snapshot those passes have an empty `runOnOperation()` (registered no-ops),
  so do not assume the cpasync option changes the generated pipeline. Empty
  pipeline → standard Triton pipeline.
- `num_warps=3` is rejected; use a power of two.

## Measured examples (C500, MACA 3.8.2.6, torch 2.10.0+metax)

- vector add, 1<<20 fp32: exact (max diff 0.0), median 0.02330 ms.
- 256³ fp16 matmul: max abs 0.03125, mean rel 6e-7, median 0.02022 ms.
- `do_bench` defaults to **mean** in this build; medians were remeasured with
  `return_mode='median'`.

These are correctness/latency sanity checks, not peak performance.

## Differences 3.0 → 3.6

3.6 adds `PipelineMACABasic` (implemented), `OptimizeSmemUsage`,
`ChangeTransOpGraph`, scan/histogram/memory/fp4 lowerings; adds `inner_stages`,
`warp_size`, bf16x3/bf16x6 precision and `triton_dist`; removes the
`num_warps<=16` cap and `extra_options`. `AddPtrOpt` and
`PipelineAsyncBase/TN/TT` exist as registered no-op stubs at this pin, not
working transformations. 3.0 has `PipelineMACA.cpp`, `PrefetchMACA.cpp`,
`SharedToDotOperandMMAMACA` and related passes that 3.6 removed.

## Pitfalls

- No MACA-specific tests in core `test/` or `python/test/unit`; `is_maca()` exists
  but is unused. Tests live under `third_party/triton_dist/maca_tests`.
- The installed backend is a later patch of 3.6 (+31/−1 compiler lines), including
  xcore1500/xcore1600 offload-arch for capability 86/89 not in the snapshot; C500
  capability 80 does not exercise those paths.
- `pipeline`/`scenario` are accepted as kernel kwargs; do not assume NVIDIA PTX
  `cp.async` semantics from the name.
- Branch 3.0 documentation is not 3.6 capability.

## Code locator

- `https://github.com/MetaX-MACA/mcTriton/tree/eb5e9b9a7c1f3ef644dca91aafadc961a46f3615`
- `third_party/metax/backend/{compiler.py,driver.py,driver.c}`, `triton_metax.cc`,
  12 MACA passes; `MACAMmaEncodingAttr` in the TritonGPU dialect.
- Installed: `/opt/conda/lib/python3.12/site-packages/triton`.

## Related

`lang-tilelang-maca`, `lang-cuda-cpp-maca`, `technique-software-pipeline`.
