---
id: doc-gemm-builtin-optimizer-playbook
title: gemm_builtin_optimizer shape-pattern playbook (local source)
source_category: repo-doc
chips: [c500]
tags: [maca, gemm, bf16, mma, optimization-guide, shared-memory-tiling, double-buffering, split-k, swizzling, vectorized-loads]
url: local:metax_agent4kernel_all-master/gemm_kernel_optimize_assistant/skills/gemm_builtin_optimizer/reference/optimization/gemm-shape-patterns.md
retrieved_at: '2026-12-22'
---

# gemm_builtin_optimizer shape-pattern playbook (local source)

Local source playbook for C500 BF16 MMA GEMM shape-based specialization and
the 9-step tuning order. Companion files in the same skill bundle:
`gemm_builtin_optimizer/SKILL.md`, `reference/index.md`, and
`gemm_kernel_optimize_assistant/readme.md`; `vllm_e2e/gemm/skills/gemm-gen-case/scripts/step02_gen.py`
and `SKILL.md` document the vLLM step-2 handoff boundary.

This is a source-reported static comparison, with no paired run logs or
benchmark environment. Do not treat its ratio table as measured performance.
