---
id: doc-metax-mxmaca-language-compiler
title: MXMACA C++ language and compiler notes
source_category: guide
chips: [c500]
tags: [maca, mxcc, build, compile-artifact, codegen, limitations]
url: local:metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/mxmaca-language-compiler.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/mxmaca-language-compiler.md
---

# MXMACA C++ language and compiler notes

Source: `metax_kernelopt_wiki/wiki/arch/mxmaca-language-compiler.md`.

## Claims from the cited file

- The cited page covers the MACA C++ language surface, C500 ISA, the PTX Rejuvenator,
  bank behavior and mxcc usage. It does **not** enumerate `xcore1000/xcore1500`,
  `__MACA_ARCH__`, or a PTX/NVRTC support matrix.

## Claims from other evidence

- `exp-c500-device-query`: mxcc 1.0.0 on MACA 3.8.2.6; C500 reports compute capability 8.0.
- `repo-flashmla-kernel-traits`, `repo-flashattn-kernel-traits`: consumer code uses
  `__MACA_ARCH__ == 1000/1500`; this is file-level evidence, not a compiler manual.
- Do not assume NVIDIA inline PTX (`mma.sync`, `cp.async`, `mbarrier`, `griddepcontrol`)
  is portable. mcoplib contains such paths, but they are not proof of native MACA support.

## Use

Language facts are compiled from this page plus `exp-c500-device-query` (mxcc 1.0.0,
MACA 3.8.2.6) and consumer build flags. The tool names `cucc`, `mxcc`, `mxgpu_llvm`
are related but must be version-checked, not treated as synonyms.
