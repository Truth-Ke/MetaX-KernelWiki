---
id: template-standalone-decode-attention
title: Standalone BF16 grouped split-KV decode with a contiguous KV cache
type: template
library: standalone
language: cuda-cpp
chips:
- c500
tags:
- maca
- cuda-cpp
template_path: artifacts/templates/standalone-decode-attention
artifact_dir: artifacts/templates/standalone-decode-attention
operators:
- decode-attention
source_repo: metax-eval
source_commit: 31fda2e9093e0d05fce715f8bae6e9324b151a15
source_paths:
- round-8/evidence/attention-decode-bf16/src/kernel.cu
- round-8/evidence/attention-decode-bf16/scripts
validation:
  status: verified
  chip: c500
  historical_run: run_002
  sdk: 3.8.2.6
  compiler: cucc 1.0.0
  replay: replay-c500/benchmark.json
related:
- template-kernel-archetypes
sources:
- sdk-maca-3-8-2-6
---

# Standalone BF16 grouped split-KV decode with a contiguous KV cache

Build, correctness and benchmark commands are in the [worked tree](../../artifacts/templates/standalone-decode-attention/README.md). The [archived run](../../artifacts/templates/standalone-decode-attention/evidence/benchmark.json) records the C500 comparison for `candidate_001 grouped_splitkv`.

The imported tree was rebuilt on C500, passed the independent reference and
KDA benchmark evidence check, and measured 28.42× on its main workload
against its task baseline. See the [replay record](../../artifacts/templates/standalone-decode-attention/replay-c500/benchmark.json).
