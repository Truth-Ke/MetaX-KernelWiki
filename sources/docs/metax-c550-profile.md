---
id: doc-metax-c550-profile
title: MetaX C550 product profile (source-reported)
source_category: guide
chips: [c550]
tags: [maca, hardware, c550, power, hbm, metaxlink, limitations]
url: local:MetaXWiki/topics/hardware/c550.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/sglang/.vscode/MetaXWiki/topics/hardware/c550.md
---

# MetaX C550 product profile (source-reported)

C550 is a 64 GB HBM2e (third-party), 450 W OAM card in the MXC500 family, with official
8-card aggregate interconnect 896 GB/s.

Critical limits:

- No official microarchitecture table equivalent to C500; no official HBM bandwidth.
- FP8 support is not listed; DeepSeek-V4.1 sparse-SWA fp8 KV was rejected by the kernel
  (source-reported, not retested here).
- FP4 capability is not given; do not borrow C600U conclusions.
- Shared-memory thresholds and wave size are not C550-specific in the material.
- OPS acceptance thresholds exist in a separate config
  (`metax_atomic_skills/skills/mxvs-ops-pcie-check/references/gpu_specs.yaml`,
  `MXC550.ops`: int8 584, bf16 292, fp16 292, tf32 146), but they are threshold
  config, not measured peaks, and the unit is not stated in the file (likely
  TFLOPS, inferred). They are **not** present in the cited `c550.md`.

Use `wiki/hardware/c550.md`; every unverified field stays `pending`.

**Update 2026-12-01:** a user-provided product summary adds product-level figures
that this 2026-11-30 profile does not contain: OAM 1.5/2.0, ~15 TFLOPS FP32,
~280 TFLOPS FP16/BF16, ~560 TOPS INT8, HBM bandwidth ~1600-1800 GB/s class,
and a 450 W/250 W TDP conflict. See `doc-metax-c550-product-summary`. The
"no official HBM bandwidth" statement above describes this earlier source only;
it is not a contradiction of the newer product-level summary.
