---
id: doc-gemm-builtin-handwritten-templates
title: Handwritten MACA BF16 GEMM templates (64_64_64 and vLLM CuTe/warp)
source_category: repo-doc
chips: [c500]
tags: [maca, gemm, bf16, mma, builtin, shared-memory, template-programming, test, optimization-guide]
url: local:metax_agent4kernel_all-master/gemm_kernel_optimize_assistant/skills/gemm_builtin_testgen/reference/template/64_64_64/
retrieved_at: '2026-12-22'
---

# Handwritten MACA BF16 GEMM templates (64_64_64 and vLLM CuTe/warp)

Local source bundle for three handwritten MACA BF16 GEMM templates that are
not mcTlass library code:

- `gemm_kernel_optimize_assistant/skills/gemm_builtin_testgen/reference/template/64_64_64/`
  (`inc/tmp_ori.cuh`, `inc/tmp_use.cuh`, `inc/kernel_utils.h`, `inc/ptx.h`,
  `src/tmp_test.cu`, `Makefile`, `run.sh`)
- `vllm_e2e/gemm/skills/gemm-gen-case/scripts/template/`
  (`inc/tmp_use.cuh`, `inc/tmp_warp_ori.cuh`, `inc/tmp_cute_ori.cuh`,
  `inc/kernel_utils.h`, `inc/ptx.h`, `src/tmp_test.cu`, `Makefile`)
- `vllm_e2e/gemm/skills/gemm-writeback/references/example_gate_up_proj_10_decode/inc/tmp_use.cuh`

The files contain template constants, 64-lane BF16 fragment mappings,
predicated-load macros, synchronous `ptx.h` CP_ASYNC stubs and known
source-comment/code contradictions. No file was compiled, loaded or run for
this wiki.
