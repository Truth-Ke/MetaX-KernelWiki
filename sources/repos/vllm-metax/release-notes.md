---
id: repo-vllm-metax-release-notes
title: vLLM-MetaX release notes (MCTlassEx/MCTlass features)
repo: MetaX-MACA/vLLM-metax
repo_sha: 02de88f4cbfa8904c411b3835b37b363afebe405
url: https://github.com/MetaX-MACA/vLLM-metax/tree/02de88f4cbfa8904c411b3835b37b363afebe405/docs/release
source_category: repo-doc
chips: [c500]
tags: [maca, mctlass-ex, release-notes, version, w4a16, w4a8, w8a8, fp8, moe]
retrieved_at: '2026-11-30'
---

# vLLM-MetaX release notes at the pinned snapshot

The pinned `docs/release/` tree contains vLLM-MetaX 0.24.0 through 0.29.0
(`docs/release/<version>/en.md`). Two releases carry MCTlass/MCTlassEx changes
relevant to this wiki.

## 0.24.0 (`docs/release/0.24.0/en.md`)

- MoE and quantization: add **mctlass FP8**, **mctlassEx W4A16 (BF16 path)**,
  and **fused MoE W4A8** support; remove inplace fused experts.
- Release line: MACA 3.8.2.x, PyTorch 2.10, mcoplib 0.4.9.
- Expert parallelism: adapt DeepEP and `BatchedTritonExperts` with expert
  filtering.

## 0.29.0 (`docs/release/0.29.0/en.md`)

- MoE and quantization: add **`filter_expert` support to the MCTlass MoE GEMM
  path**; route QuantFP8 group quantization through a fused MACA kernel; update
  AWQ layer skipping and compressed-tensors WNA16.
- Release line: `vLLM-metax-0.29.0_rel3.9.0`, MACA 3.9.0.x, PyTorch
  `2.10.0+metax3.9.0.8`, mcoplib `0.4.14+gf3794c4.maca3.9.0.31.torch2.10`,
  TileLang `0.1.12+maca`.
- Known issue: upstream FA3 FP8 KV-cache paths remain unavailable because MACA
  exposes FA2 only.

## Not in the pinned tree

The v2 plan's 3.7.0 / 3.7.1 / 3.8.2 / 3.10.1 / 3.10.2 feature map is **not**
present in `docs/release` at `02de88f4` (a `git grep` finds no such mapping).
It is not used as evidence by this wiki; any future use must cite the actual
MetaX release page or be removed.

Release notes prove that a feature was announced, not that a shape/dtype works
on the local SDK. Cross-check headers, package version and tests.
