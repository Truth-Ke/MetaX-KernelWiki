---
id: doc-metax-trace-report
title: MACA trace/profiling workflow (mcTracer, CycleTrace, mcProfiler)
source_category: guide
chips: [c500]
tags: [maca, profiling, debugging, optimization-guide, benchmark-suite]
url: local:metax_agent4kernel_all-master/trace-report/SKILL.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/trace-report/SKILL.md
---

# MACA trace/profiling workflow

Source: `trace-report/` (SKILL.md, reference/00-06, C500 architecture, NCU metric maps).

## Workflow

1. Collect with `scripts/collect_trace_profile.sh` (mcTracer + CycleTrace + mcProfiler).
2. Archive and parse with `scripts/trace_profile_pipeline.py`.
3. Classify bound (memory/compute/latency), compare versions, generate report.
4. Map metrics to modification directions via `reference/06-diagnosis-playbook.md`.

## Boundaries

- MACA metric names are not NCU metric names; keep raw reports and use the mapping table.
- Do not claim a kernel is memory-bound from throughput alone; require the documented
  stall/bandwidth evidence.
