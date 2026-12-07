---
id: template-standalone-swiglu
title: Standalone BF16 SwiGLU, aligned vec8 fast SiLU
type: template
library: standalone
language: cuda-cpp
chips:
- c500
tags:
- maca
- cuda-cpp
template_path: artifacts/templates/standalone-swiglu
artifact_dir: artifacts/templates/standalone-swiglu
operators:
- swiglu
source_repo: metax-eval
source_commit: 31fda2e9093e0d05fce715f8bae6e9324b151a15
source_paths:
- round-8/evidence/swiglu-bf16/src/kernel.cu
- round-8/evidence/swiglu-bf16/scripts
validation:
  status: verified
  chip: c500
  historical_run: run_003
  sdk: 3.8.2.6
  compiler: cucc 1.0.0
  replay: replay-c500/benchmark.json
related:
- template-kernel-archetypes
sources:
- sdk-maca-3-8-2-6
---

# Standalone BF16 SwiGLU, aligned vec8 fast SiLU

Build, correctness and benchmark commands are in the [worked tree](../../artifacts/templates/standalone-swiglu/README.md). The [archived run](../../artifacts/templates/standalone-swiglu/evidence/benchmark.json) records the C500 comparison for `candidate_003 vec8_fast`.

The imported tree was rebuilt on C500, passed the independent reference and
KDA benchmark evidence check, and measured 2.84× on its main workload
against its task baseline. See the [replay record](../../artifacts/templates/standalone-swiglu/replay-c500/benchmark.json).
