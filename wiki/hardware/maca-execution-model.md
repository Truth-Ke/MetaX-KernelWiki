---
id: hw-maca-execution-model
title: "MACA execution model: AP, PEU, VPG, wave and issue slots"
type: hardware
chips: [c500, c550]
tags: [maca, metax, xcore, hardware, wave64, peu, vpg, mte, matrix-core, shared-memory, register-file, limitations]
confidence: source-reported
related: [hw-c500, hw-c550, hw-memory-hierarchy, hw-matrix-compute, hw-compiler-targets]
sources: [exp-c500-device-query, exp-c500-device-selection, doc-metax-c500-architecture, doc-metax-c500-hw-limitations, doc-metax-kernel-optimization, doc-metax-mxmaca-language-compiler, repo-flashmla-kernel-traits, repo-flashattn-kernel-traits, repo-mctlass-readme-mx, repo-tilekernels-readme]
aliases: [MACA execution model, AP PEU VPG, wave 64, hardware wave, logical warp]
evidence_basis: >-
  The 104 AP count, 64-thread wave, 2048 threads/AP and 1024 threads/block are
  runtime-verified on C500. The block-to-AP and wave-to-PEU mapping, four PEU/AP,
  four VPG/PEU, eight resident waves/PEU, the VPG unit composition and the five issue
  slots are source-reported from the C500 architecture page. C550 is the same
  XCORE 1.0 family; its equivalents are family-inherited C500-class defaults,
  labeled as such and not measured on C550. The compiler logical-warp
  discussion is source-reported from mcTlass headers and TileKernels-Metax, and is a
  template/frontend convention, not a hardware guarantee.
---

# MACA execution model: AP, PEU, VPG, wave and issue slots

## Overview

MACA exposes a CUDA-like programming model but maps it to different hardware names.
The key distinction for kernel work is that the hardware scheduling unit on C500 is a
**64-thread wave**, not a 32-thread CUDA warp. Compiler frontends and CUTLASS-derived
templates may still use the word "warp" with a different width. An agent must know
which layer a width belongs to before sizing a block, writing a shuffle mask, or
computing occupancy.

## Device selection

MACA selects devices in two layers, and their indices are not interchangeable:

- `MACA_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` filter the process's device
  list and **renumber** the selected physical device to logical 0. On this host,
  `MACA_VISIBLE_DEVICES=1` gives logical 0 on physical GPU 1 (`pciBusID=0x09`)
  and `CUDA_VISIBLE_DEVICES=2` gives logical 0 on physical GPU 2
  (`pciBusID=0x0e`).
- `mcSetDevice(n)` selects logical device `n` inside the visible set. With a
  one-item filter only logical 0 exists; `mcSetDevice(1)` returns
  `mcErrorInvalidDevice`.

`mcGetDevice()` returns the logical index, not the physical index. Use
`mcGetDeviceProperties().pciBusID` or the device UUID when physical provenance
matters, and record the visibility variables alongside the requested logical
id. Source: `exp-c500-device-selection`.

## Hardware Model

### Software-to-hardware mapping

| Software abstraction | C500 hardware unit | Mapping rule | Evidence |
|---|---|---|---|
| Grid | GPU | One or more grids execute on the device | source-reported |
| Block | AP | A block is assigned to one AP and cannot span APs | source-reported |
| Wave (CUDA "warp") | PEU | A wave is scheduled onto one PEU | source-reported |
| Thread | Lane | 16 lanes per PEU | source-reported |

The C500 architecture page notes that many internal documents use "wave" and the
tutorial uses "Warp" interchangeably. This wiki standardizes on **wave** for the
64-thread hardware unit and reserves "logical warp" for compiler/template widths.

### C500 execution resources

| Resource | C500 value | Evidence | Locator |
|---|---|---|---|
| AP per GPU | 104 | runtime-verified | `exp-c500-device-query`, `multi_processor_count` |
| DPC per GPU | 8, with 13-14 AP each | source-reported | `doc-metax-c500-architecture`, "C500 (XCore) 架构" |
| PEU per AP | 4 | source-reported | `doc-metax-c500-architecture`, "PEU 内部结构 (VPG)" |
| Resident waves per PEU | 8, each with an independent PC | source-reported | same |
| VPG per PEU | 4 | source-reported | same |
| Lanes per PEU | 16 | source-reported | `doc-metax-c500-architecture`, software/hardware mapping table |
| Threads per wave | 64 | runtime-verified | `exp-c500-device-query`, `warp_size` |
| Threads per AP | 2048 | runtime-verified | `max_threads_per_multi_processor` |
| Threads per block | 1024 | runtime-verified | `max_threads_per_block` |
| AP execution units | STE (scalar), MTE/PEU (vector + memory), MMA (matrix) | source-reported | `doc-metax-c500-architecture`, "AP 内部结构" |
| Resource manager | RM checks registers/shared memory, assigns a WorkGroup to an AP, then splits it into waves | source-reported | `doc-metax-c500-architecture`, "RM" |

The per-AP residency arithmetic is consistent with the runtime limit:

```text
4 PEU/AP x 8 waves/PEU x 64 threads/wave = 2048 threads/AP
```

Only the 2048 result is runtime-verified. The 4-PEU and 8-wave factors are
source-reported.

### VPG composition

| Unit | Composition | Count per PEU |
|---|---|---|
| 1 VPG | 8 DPE (FP64) + 4 CPE (FP32) + 4 SPE + 8 MPE (matrix) + 1 TPE (transcendental) | 4 VPG |
| 1 PEU | 32 DPE + 16 CPE + 16 SPE + 32 MPE + 4 TPE | 1 PEU |

Source: `doc-metax-c500-architecture`, VPG table. The source calls SPE a non-compute
unit. C550 is the same XCORE 1.0 family, so this per-unit breakdown is the
family-inherited starting point; confirm it on a C550 host.

### Five issue slots per AP per cycle

| Slot | Instruction class |
|---|---|
| 1 | 1 scalar ALU or 1 scalar memory |
| 2 | 1 MMA or 1 vector ALU |
| 3 | 1 vector memory (global load/store/atomic) |
| 4 | 1 shared memory (load/store) |
| 5 | 1 MISC (branch and control) |

Source: `doc-metax-c500-architecture`, "AP 指令发射能力". Because MMA and vector ALU
share slot 2, and vector memory and shared memory have separate slots, a kernel can
overlap matrix math with memory traffic only when the instruction mix fills different
slots. "Five issue slots" is an issue-width statement, not a guarantee that five
independent instructions retire every cycle.

## Supported Instructions/APIs

The execution model exposes five instruction classes (table above), a 64-lane wave
with `warpSize == 64`, and subgroup shuffle intrinsics. mcTriton/TileLang and mcTlass
sit above this layer and may describe a "warp" of a different width.

```cpp
// C500 hardware wave = 64 lanes. A full-wave mask needs 64 bits.
unsigned long long full_wave = 0xffffffffffffffffULL;
float other_half = __shfl_xor_sync(full_wave, x, 32); // exchange lanes 0-31 and 32-63

// Bug pattern seen in CUDA-derived code:
// __shfl_down_sync(0xffffffff, x, 16) covers only half of a C500 wave.
```

The 64-bit mask pattern is used in the workbench reduction material
(`doc-metax-c500-architecture`; `doc-metax-kernel-optimization`). The workbench also
records 16-thread subgroup shuffle helpers such as `__shfl_down_sync_16` in mcoplib
C500 code; treat those as source-reported intrinsics whose availability must be
confirmed in the installed headers.

## Memory/Execution Constraints

| Constraint | Consequence | Evidence |
|---|---|---|
| Block -> AP | A block cannot use more than one AP; a large block still runs on one AP. | source-reported |
| Wave -> PEU | A wave cannot span PEUs; a block is split into waves after AP assignment. | source-reported |
| Waves per block | 1024 threads/block = 16 waves; with 4 PEUs that is 4 waves per PEU for one full block. Two such blocks can fill 8 waves/PEU. | inferred from runtime limits and source-reported mapping |
| Waves per AP | 2048/64 = 32 waves per AP at full residency. | inferred from runtime limits |
| Per-wave registers | max 256 MTREG and 104 STREG per wave | source-reported |
| Occupancy formula | `min(floor(2048/mtreg), floor(800/streg))` | source-reported formula |
| STREG-limited residency | at 104 STREG/wave, `floor(800/104) = 7` waves/PEU, below the hardware maximum of 8 | inferred from the source formula |
| Recommended occupancy | at least 8 active waves/AP (25%) | source-reported / experience |
| Block sizing | prefer block sizes that are multiples of 64; 128 threads is only 2 waves and fills only 2 of 4 PEUs | source-reported / experience |
| Shuffle width | use 64-lane masks for a hardware wave; 32-bit masks are a correctness bug | source-reported |
| Atomic support | limited; avoid hot-path global atomics | source-reported / experience |

### Hardware wave vs compiler logical warp

| Layer | "Warp" width | What it controls | Evidence |
|---|---|---|---|
| C500 hardware scheduling | 64 threads | residency, wave-to-PEU assignment, shuffle lanes, block splitting | runtime-verified for the 64 value |
| MACA kernel language | 64 (`warpSize`) | `__shfl_*` masks and wave-level algorithms | source-reported |
| TileLang-derived TileKernels | may be 64; the Engram/fused mapping sets `warp_size=64` | frontend logical warp used for tile/layout mapping | source-reported (`repo-tilekernels-readme`) |
| mcTriton | not covered by a source page here | version-dependent; inspect the generated code or frontend config | pending |
| mcTlass / CUTLASS-derived templates | may be 32; warp-level tile iterators declare `kThreads = 32` | template tile shapes and fragment ownership, not hardware scheduling | source-reported header (`/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/gemm/warp/mma_tensor_op_tile_iterator.h:139`) |

Rules for agents:

1. Use **64** for C500 occupancy, block splitting, and reduction masks.
2. A 32-thread `kThreads` in an mcTlass/CUTLASS header is a **template convention**
   inherited from NVIDIA CUTLASS; it is not evidence that C500 schedules 32-thread
   waves. The standalone mcTlass arch header still defines `Sm50`..`Sm86` tags with
   `kMinComputeCapability` values (`mcTlass/include/mctlass/arch/arch.h:67-90`), which
   are CUDA policy tags, not MACA chip IDs.
3. A 64-lane TileLang `warp_size` is a frontend choice. It does not by itself
   prove the C550 hardware wave, but C550 is the same XCORE 1.0 family, so 64 is
   the family-inherited starting value; confirm on a C550 host.

## C500/C550 Differences

| Property | C500 | C550 | Rule |
|---|---|---|---|
| AP/PEU/VPG model | source-reported 104 AP, 4 PEU/AP, 4 VPG/PEU | family-inherited (C500-class) | Starting point; verify AP count on C550. |
| Hardware wave | 64, runtime-verified | 64 (family-inherited) | Starting assumption; confirm on C550. |
| Resident waves/PEU | 8, source-reported | family-inherited (8) | Starting point; no C550 occupancy measurement yet. |
| Issue slots | 5, source-reported | family-inherited (5) | Starting point; confirm the C550 issue width. |
| Logical warp in frontends | frontend-dependent | frontend-dependent | Not a chip fact. |

## Compiler and SDK Requirements

| Item | C500 | C550 |
|---|---|---|
| Device image | `xcore1000` (source-reported) | unknown |
| `__MACA_ARCH__` | 1000 (C500 device branch; 1008 also C500 in mcoplib comments) | unknown |
| `warpSize` | 64 | pending |
| Block-size unit | 64 threads | pending |
| `__launch_bounds__` | use to cap registers and prevent spills; max block 1024 | do not assume C500 limits |

See `hw-compiler-targets` for the full target mapping and version pointer.

## Evidence

| Source ID | Exact path or locator | Supports |
|---|---|---|
| `exp-c500-device-query` | `sources/experiments/exp-c500-device-query.md`, results table | 104 AP, wave 64, 2048 threads/AP, 1024 threads/block |
| `doc-metax-c500-architecture` | `/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/c500-architecture.md`, "硬件并行性", "PEU 内部结构 (VPG)", "AP 指令发射能力" | block->AP, wave->PEU, 4 PEU/AP, 8 waves/PEU, 4 VPG/PEU, 5 issue slots, 8 DPC |
| `doc-metax-c500-hw-limitations` | `/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/hw-limitations.md`, "Private Memory", "Shuffle 延迟大" | 256 MTREG/wave, high shuffle latency, private memory |
| `doc-metax-kernel-optimization` | `/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/optimize/kernel-optimization.md` | occupancy formula, 8 active waves/AP recommendation, block sizing, GVM/BSM buffers |
| `doc-metax-mxmaca-language-compiler` | `/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/arch/mxmaca-language-compiler.md` | `warpSize` = 64, `__global__`/`__shared__` model, compiler flow |
| `repo-flashmla-kernel-traits` | `sources/repos/flashmla/kernel-traits.md`; header `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/flash_kernel/kernel_traits.h` | 4-wave/8-wave tile naming and MACA MMA atoms used by attention kernels |
| `repo-flashattn-kernel-traits` | `sources/repos/flashattn/kernel-traits.md`; header `/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h` | 4-wave/8-wave tile naming, 16x64x16 atom |
| `repo-mctlass-readme-mx` | `sources/repos/mctlass/README_MX.md`; header `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/gemm/warp/mma_tensor_op_tile_iterator.h:139`; `mcTlass/include/mctlass/arch/arch.h:67-90` | 32-thread template warp tile iterators and Sm50..Sm86 ArchTags |
| `repo-tilekernels-readme` | `sources/repos/tilekernels-metax/README.md` | TileLang-derived `warp_size=64` in Engram/fused mapping |

## Related Techniques

This page is the prerequisite for:

- `technique-occupancy-tuning` — waves/AP and register/shared-memory fit.
- `technique-wave-reduction` — 64-lane shuffle and reduction.
- `technique-persistent-kernels` — grid sizing from resident waves.
- `technique-tail-effect` and `technique-load-balancing` — wave-quantization losses.

They inherit C500 constants as family-inherited starting points; re-derive them
before publishing a measured C550 claim.

## Related Kernels

Execution-model assumptions are visible in these kernel pages:

- FlashMLA xcore1000 dense tiles 64x16/8 waves, 32x16/4 waves, 16x16/4 waves
  (`repo-flashmla-kernel-traits`).
- flashattn xcore1000 forward/backward kernels and split-KV combine
  (`repo-flashattn-kernel-traits`).
- mcTlass warp-level MMA tile iterators and 32-thread template convention
  (`repo-mctlass-readme-mx`).
