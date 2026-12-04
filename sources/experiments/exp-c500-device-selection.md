---
id: exp-c500-device-selection
title: C500 mc runtime device selection and logical renumbering (2026-12-04)
chip: c500
maca_version: "3.8.2.6"
compiler_version: "mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: "bash run.sh (compile probe_device.cu with cucc; run explicit mcSetDevice cases and MACA_VISIBLE_DEVICES/CUDA_VISIBLE_DEVICES cases)"
date: "2026-12-04"
results:
  - metric: device_id_after_mcSetDevice_0
    unit: logical device index
    statistic: value
    value: 0
  - metric: device_id_after_mcSetDevice_1
    unit: logical device index
    statistic: value
    value: 1
  - metric: device_id_after_mcSetDevice_2
    unit: logical device index
    statistic: value
    value: 2
  - metric: device_id_after_mcSetDevice_3
    unit: logical device index
    statistic: value
    value: 3
  - metric: logical_device_with_maca_visible_devices_1
    unit: logical device index
    statistic: value
    value: 0
  - metric: pci_bus_id_with_maca_visible_devices_1
    unit: PCI bus id
    statistic: value
    value: "0x09"
  - metric: logical_device_with_cuda_visible_devices_2
    unit: logical device index
    statistic: value
    value: 0
  - metric: pci_bus_id_with_cuda_visible_devices_2
    unit: PCI bus id
    statistic: value
    value: "0x0e"
artifact_dir: artifacts/experiments/c500-device-selection
related_kernels: []
related_techniques: []
---

# C500 mc runtime device selection and logical renumbering

This experiment answers how the MACA mc runtime selects a physical GPU and how
the CUDA-style visibility variables interact with `mcSetDevice`.

## Setup

- 8 x MetaX C500, MACA 3.8.2.6, KMD 2.15.9, mxcc 1.0.0 (`890c70f3aa`).
- `probe_device.cu` calls `mcSetDevice(n)` only when given an argument, then
  prints `mcGetDevice()` and `mcGetDeviceProperties().pciBusID`.
- `mx-smi -L` gives the physical bus ids: GPU 0 `0x08`, GPU 1 `0x09`,
  GPU 2 `0x0e`, GPU 3 `0x11`.

## Results

| Case | `mcSetDevice` | `mcGetDevice` | `pciBusID` | Physical GPU |
|---|---|---|---|---|
| no filter | 0 | 0 | 0x08 | 0 |
| no filter | 1 | 1 | 0x09 | 1 |
| no filter | 2 | 2 | 0x0e | 2 |
| no filter | 3 | 3 | 0x11 | 3 |
| `MACA_VISIBLE_DEVICES=1` | none | 0 | 0x09 | 1 |
| `CUDA_VISIBLE_DEVICES=2` | none | 0 | 0x0e | 2 |
| both variables set | 1 | error | - | - |

The last row is `mcErrorInvalidDevice`: with a one-item visibility filter only
logical device 0 exists, so `mcSetDevice(1)` is invalid.

## Conclusion

- The visibility variables **do** select a physical device, but they renumber
  it to logical 0.
- `mcGetDevice()` returns the logical index, not the physical index. Use
  `pciBusID` or UUID for physical provenance.
- `mcSetDevice(n)` selects logical device `n` inside the visible set. Do not
  combine a one-item filter with `mcSetDevice(n>0)`.

## Caveats

- This is one host, one SDK. Torch's visibility semantics were not tested here;
  torch may use its own environment handling.
- `mcGetDevice()` has been observed to return `mcErrorInvalidValue` in some
  contexts even when `mcSetDevice` and `mcGetDeviceProperties` work; record the
  requested id as well.
