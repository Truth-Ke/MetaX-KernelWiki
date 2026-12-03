---
id: doc-mcoplib-operator-manual
title: mcoplib operator manual (197 pages)
source_category: repo-doc
chips: [c500, c550]
tags: [maca, operator-manual, api-contract, rmsnorm, rope, moe, quantization, paged-attention]
url: https://github.com/MetaX-MACA/mcoplib/tree/39511c53f37e309128284b5fd0097cbe3ee721de/docs/mcoplib%20Operator%20Manual%20(Web%20Version)/operators
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/mcoplib/docs/mcoplib Operator Manual (Web Version)/operators
---

# mcoplib operator manual

197 standalone HTML operator pages at
`docs/mcoplib Operator Manual (Web Version)/operators/`.

The manual is the best source for operator signatures, input/output contracts, dtypes
and declared chip support. It is **not** proof of implementation behavior:

- `fused_add_rms_norm` manual says C500/C550, but the code contains C600-U specializations.
- `fused_moe_gate_deepseek` manual says A100/H100 (an upstream copy artifact).
- Several pages omit the actual dtype used by code (e.g. routing weights fp32 vs fp16).

Use the manual for contracts, then verify against the `.cu` and unit tests.
