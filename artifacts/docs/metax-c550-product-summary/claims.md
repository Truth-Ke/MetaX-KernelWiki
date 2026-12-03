# C550 product claims (transcribed 2026-12-01)

| Property | C500 | C550 | Note |
|---|---|---|---|
| Form factor | PCIe board | OAM 1.5/2.0 module | C550 targets high-density servers |
| Architecture | XCORE 1.0 | XCORE 1.0 | Same family; family-inherited defaults allowed |
| FP32 peak | 15 TFLOPS | 15 TFLOPS (estimated, same as C500) | Product claim |
| FP16/BF16 peak | ~280 TFLOPS (some sources say 240) | 280 TFLOPS | C500-only source conflict |
| INT8 peak | not stated in this summary | 560 TOPS | Product claim; distinct from the 584 OPS acceptance threshold |
| Memory capacity | 64 GB HBM2e | 64 GB HBM2e | Same capacity |
| HBM bandwidth | ~1200 GB/s (product class) | ~1600-1800 GB/s | Product class, not the measured C500 1558 GB/s read-only |
| TDP | 350 W | 450 W OAM (some sources say 250 W) | Unresolved conflict retained |
| 8-card interconnect | not stated | 896 GB/s aggregate | Whole-system interconnect, not per-card HBM |

These are vendor/product claims supplied by the user; no C550 host run exists
in this corpus. The summary does not state C550 AP count, wave size, shared
memory, registers, L2, or FP8/FP4 support; those remain family-inherited.
