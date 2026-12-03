---
id: exp-c500-device-query
title: C500 runtime device query (2026-11-30)
chip: c500
maca_version: "3.8.2.6"
compiler_version: "mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: "python3 -c 'import torch; p=torch.cuda.get_device_properties(0); print(...)' ; mx-smi --show-version ; mxcc --version"
date: "2026-11-30"
results:
  - metric: ap_count
    unit: AP
    statistic: value
    value: 104
  - metric: wave_size
    unit: threads
    statistic: value
    value: 64
  - metric: max_threads_per_ap
    unit: threads
    statistic: value
    value: 2048
  - metric: max_threads_per_block
    unit: threads
    statistic: value
    value: 1024
  - metric: shared_memory_per_ap
    unit: bytes
    statistic: value
    value: 65536
  - metric: registers_per_ap
    unit: 32-bit registers
    statistic: value
    value: 131072
  - metric: l2_cache
    unit: bytes
    statistic: value
    value: 8388608
  - metric: memory_capacity
    unit: bytes
    statistic: value
    value: 68283269120
  - metric: memory_clock
    unit: MHz
    statistic: value
    value: 1800
  - metric: memory_bus_width
    unit: bits
    statistic: value
    value: 4096
artifact_dir: artifacts/compile/sdk-3.8.2.6
related_kernels: []
related_techniques: [technique-persistent-kernels]
---

# C500 runtime device query

This is the primary local hardware evidence for C500. It was captured on one
8×C500 host on 2026-11-30 with MACA 3.8.2.6, KMD 2.15.9, torch
2.10.0+metax3.8.2.2 and mxcc 1.0.0.

## Commands

```bash
python3 - <<'PY'
import torch
p = torch.cuda.get_device_properties(0)
for k in ["name","major","minor","total_memory","multi_processor_count",
          "warp_size","max_threads_per_multi_processor","max_threads_per_block",
          "shared_memory_per_multiprocessor","shared_memory_per_block",
          "regs_per_multiprocessor","L2_cache_size","memory_clock_rate",
          "memory_bus_width","clock_rate","pci_bus_id","uuid"]:
    print(k, getattr(p, k))
PY
mx-smi --show-version
mx-smi --show-memory
mx-smi --show-clock
mx-smi --show-board-power
mxcc --version
```

## Results

| Property | Value |
|---|---|
| Device | MetaX C500 |
| Compute capability | 8.0 (MACA compatibility number, not NVIDIA SM 8.0) |
| AP count | 104 |
| Wave size | 64 threads |
| Max threads/AP | 2048 |
| Max threads/block | 1024 |
| Shared memory/AP and /block | 65536 bytes each (torch device properties) |
| Registers/AP | 131072 × 32-bit |
| L2 | 8388608 bytes |
| Memory capacity | torch visible 68283269120 B (63.6 GiB); mx-smi `vis_vram total` 67108864 KB = 68719476736 B |
| Memory clock | 1800 MHz |
| Memory bus width | 4096 bit |
| Core clock | 1125 MHz observed (`mx-smi --show-clock`: `XCORE 1125 MHz`); a current clock, not a max |
| Board power limit | 350 W (`mx-smi --show-board-power`) |
| Derived HBM bandwidth | 1843.2 GB/s (`2 × 1800 MHz × 4096 / 8`; DDR factor assumed) |

## What this does not prove

- The derived bandwidth is arithmetic, not a microbenchmark. Measured
  gpuBenchmark values are recorded separately: 1558 GB/s read-only, 679 GB/s
  one-way copy, 1358 GB/s read+write. The 1843.2 GB/s arithmetic remains
  `inferred`; it is a ceiling, not an achieved number.
- The PEU/VPG/MTE breakdown and shared-memory latency/bandwidth are not exposed
  by this query; they remain source-reported from `doc-metax-c500-architecture`.
- C550 is not present on this host. Because C550 is the same XCORE 1.0 family,
  these values are the family-inherited starting point for C550, but they are
  C500 measurements: re-query a C550 device before treating them as C550 limits.

Raw command outputs are preserved in `artifacts/compile/sdk-3.8.2.6/`
(`torch-info.txt` has the full property dump including PCI bus and UUID;
`mx-smi-show-memory.txt` has the full 8-GPU memory view).
