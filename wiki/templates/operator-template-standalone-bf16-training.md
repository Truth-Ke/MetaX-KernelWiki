---
id: template-standalone-bf16-training
title: Standalone tiled BF16 GEMM and RMSNorm backward
type: template
library: standalone
language: cuda-cpp
chips:
- c500
tags:
- maca
- cuda-cpp
dtypes:
- bf16
template_path: artifacts/templates/standalone-bf16-training
artifact_dir: artifacts/templates/standalone-bf16-training
operators:
- gemm
- rmsnorm-backward
source_repo: local
source_paths:
- kernels.cu
- build.sh
validation:
  status: verified
  chip: c500
related:
- template-kernel-archetypes
sources:
- sdk-maca-3-8-2-6
---

# Standalone tiled BF16 GEMM and RMSNorm backward

This [worked tree](../../artifacts/templates/standalone-bf16-training/README.md) implements the standalone round-10 contracts. See the README for buffer ownership, entry points and boundary conditions.

Both operators passed all five round-10 shapes on C500. The main case measured
1.75× for GEMM and 2.00× for RMSNorm backward against the included controls.
KDA accepted both benchmark records with a 2 ms window floor.
[GEMM evidence](../../artifacts/templates/standalone-bf16-training/replay-c500/gemm-benchmark.json) ·
[RMSNorm backward evidence](../../artifacts/templates/standalone-bf16-training/replay-c500/rms-benchmark.json)
