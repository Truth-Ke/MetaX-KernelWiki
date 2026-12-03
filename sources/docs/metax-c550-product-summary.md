---
id: doc-metax-c550-product-summary
title: MetaX C550 product summary (user-provided, source-reported)
source_category: guide
chips: [c550]
tags: [maca, hardware, c550, power, hbm, metaxlink, limitations]
url: local:user-provided/2026-12-01/c550-product-summary
artifact_dir: artifacts/docs/metax-c550-product-summary
retrieved_at: '2026-12-01'
description: "Product-level C550 vs C500 comparison supplied by the user on 2026-12-01; no public URL. Product claims only, not measurements."
---

# MetaX C550 product summary (user-provided)

Product-level comparison supplied by the user on 2026-12-01. It has no public URL;
treat every number as a vendor/product claim (`source-report`), not a measurement on
this wiki's host. The user's scope decision is explicit: **C550 is a C500-class
iterative upgrade in the same XCORE 1.0 family; do not treat the two as unrelated
chips.**

## Recorded claims

| Property | C500 | C550 | Notes |
|---|---|---|---|
| Product form factor | PCIe board | OAM 1.5/2.0 module | C550 targets high-density AI servers |
| Architecture | XCORE 1.0 | XCORE 1.0 | Same family; family-inherited microarchitecture defaults are allowed |
| FP32 peak | 15 TFLOPS | 15 TFLOPS (estimated, same as C500) | Product claim |
| FP16/BF16 peak | ~280 TFLOPS (some sources say 240) | 280 TFLOPS | Source conflict on C500 only |
| INT8 peak | not stated in this summary | 560 TOPS | Product claim; distinct from the 584 OPS acceptance threshold |
| Memory capacity | 64 GB HBM2e | 64 GB HBM2e | Same capacity |
| HBM bandwidth | ~1200 GB/s (product class) | ~1600-1800 GB/s | Conflicts with this wiki's measured C500 1558 GB/s read-only; see below |
| TDP | 350 W | 450 W OAM (some sources say 250 W) | Unresolved source conflict |
| 8-card interconnect | not stated | 896 GB/s aggregate | Whole-system interconnect, not per-card HBM bandwidth |

## Conflicts and cautions

- **C500 HBM bandwidth:** the product summary says ~1200 GB/s, while this wiki's
  gpuBenchmark measured 1558 GB/s read-only and 1358 GB/s read+write on a C500
  (`c500-hbm-bandwidth-read-measured` / `-copy-measured`). The two are different
  quantities or different SKU/bin assumptions; do not overwrite the measurement with
  the product class number.
- **C550 TDP:** 450 W and 250 W both appear. The 450 W value is also in the C550
  acceptance config; 250 W may be a different configuration or measurement basis.
  Keep the conflict visible.
- **FP16/BF16 on C500:** 280 vs 240 TFLOPS appears in different sources; the C550
  figure is stated as 280.
- The summary does **not** state C550 AP count, wave size, shared-memory capacity,
  register file, L2 size, MMA instruction matrix, compile target, or FP8/FP4
  support. Those remain family-inherited hypotheses, not facts from this document.

## Use rule

C550 may inherit C500-class defaults for code paths with no C550-specific exclusion,
provided the claim is labeled `family-inherited` and a C550 host check is still listed
as the promotion step. Do not present these product claims as measured C550
performance.
