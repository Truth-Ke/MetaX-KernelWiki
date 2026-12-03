---
id: repo-vllm-metax-hc-prenorm
title: vLLM-MetaX HC prenorm GEMM (TileLang/mctlassEx)
repo: MetaX-MACA/vLLM-metax
repo_sha: 02de88f4cbfa8904c411b3835b37b363afebe405
url: https://github.com/MetaX-MACA/vLLM-metax/blob/02de88f4cbfa8904c411b3835b37b363afebe405/vllm_metax/model_executor/kernels/mhc/tilelang_kernels.py
source_category: repo-doc
chips: [c500]
tags: [maca, mctlass-ex, hc-prenorm-gemm, split-k, limitations]
retrieved_at: '2026-11-30'
---

Source for the HC prenorm path. The v2 plan records a concrete correctness constraint:
split-K is limited to verified buckets 1, 4 and 16; an SM-count heuristic can produce 28
and trigger a `MacaHcPrenormGemm` trap.

`mctlassEx.HcPrenormGEMM` itself takes `gemm_shapes, A, B, C, sqr_sum, num_splits` and
makes one unconditional pybind call. The valid split-K set must come from the consumer
or a test, not from the Python signature.
