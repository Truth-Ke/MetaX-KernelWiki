---
id: template-standalone-row-ops
title: Standalone masked softmax and inclusive cumprod
type: template
library: standalone
language: cuda-cpp
chips:
- c500
tags:
- maca
- cuda-cpp
dtypes:
- fp32
template_path: artifacts/templates/standalone-row-ops
artifact_dir: artifacts/templates/standalone-row-ops
operators:
- masked-softmax
- cumprod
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

# Standalone masked softmax and inclusive cumprod

This [worked tree](../../artifacts/templates/standalone-row-ops/README.md) implements the standalone round-10 contracts. See the README for buffer ownership, entry points and boundary conditions.

Both operators passed all five round-10 shapes on C500. The main case measured
11.84× for masked softmax and 10.27× for cumprod against their row-serial
controls. KDA accepted both benchmark records with a 2 ms window floor.
[Softmax evidence](../../artifacts/templates/standalone-row-ops/replay-c500/softmax-benchmark.json) ·
[Cumprod evidence](../../artifacts/templates/standalone-row-ops/replay-c500/cumprod-benchmark.json)
