---
id: template-standalone-stencil-conv
title: Standalone FP32 NCHW 3x3 cross-correlation
type: template
library: standalone
language: cuda-cpp
chips:
- c500
tags:
- maca
- cuda-cpp
template_path: artifacts/templates/standalone-stencil-conv
artifact_dir: artifacts/templates/standalone-stencil-conv
operators:
- conv2d
source_repo: metax-eval
source_commit: 31fda2e9093e0d05fce715f8bae6e9324b151a15
source_paths:
- round-8/evidence/conv2d-3x3-fp32/src/kernel.cu
- round-8/evidence/conv2d-3x3-fp32/scripts
validation:
  status: verified
  chip: c500
  historical_run: run_001
  sdk: 3.8.2.6
  compiler: cucc 1.0.0
  replay: replay-c500/benchmark.json
related:
- template-kernel-archetypes
sources:
- sdk-maca-3-8-2-6
---

# Standalone FP32 NCHW 3x3 cross-correlation

Build, correctness and benchmark commands are in the [worked tree](../../artifacts/templates/standalone-stencil-conv/README.md). The [archived run](../../artifacts/templates/standalone-stencil-conv/evidence/benchmark.json) records the C500 comparison for `candidate_001 tiled_smem`.

The imported tree was rebuilt on C500, passed the independent reference and
KDA benchmark evidence check, and measured 8.36× on its main workload
against its task baseline. See the [replay record](../../artifacts/templates/standalone-stencil-conv/replay-c500/benchmark.json).
