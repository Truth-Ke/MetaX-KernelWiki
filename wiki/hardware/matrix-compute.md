---
id: hw-matrix-compute
title: "MACA matrix compute: MMA units, shapes and operand layouts"
type: hardware
chips: [c500, c550, c600u]
tags: [maca, metax, xcore, hardware, matrix-core, mma, mctlass, arch-tag, tensorop-layout, limitations]
confidence: source-reported
related: [hw-c500, hw-c550, hw-maca-execution-model, hw-memory-hierarchy, hw-compiler-targets]
sources: [doc-metax-gemm-optimization, doc-metax-c500-architecture, repo-flashmla-kernel-traits, repo-flashattn-kernel-traits, repo-mctlass-readme-mx, doc-mcoplib-c600-optimization-guide, doc-metax-c550-profile, doc-metax-c600u-profile, repo-flashmla-readme, exp-c500-device-query]
aliases: [MACA MMA, MMA 16x16x16, MACA_16x16, matrix core, fmma, tensor core]
evidence_basis: >-
  The C500 builtin list and instruction geometry are source-reported from the C500
  GEMM/builtin workbench pages. The MACA_16x16x16/16x64x16 atoms and their internal
  composition are header-backed in the bundled mcTlass cute/arch/mma_sm80.hpp, but the
  chip applicability of each atom is source-reported; only the xcore guards in that
  header are direct. C550 MMA shapes are family-inherited from C500 (same XCORE 1.0); there is no
  C550-specific header audit. C600U fp8/fp4 claims are adjacent and source-reported,
  not C500/C550 evidence. The FP8 KV rejection is direct source-code
  evidence in FlashMLA.
---

# MACA matrix compute: MMA units, shapes and operand layouts


## C500 dense GEMM throughput

On a single C500 at 1125 MHz, the largest observed torch results were
225.45 TFLOPS for BF16 and 225.84 TFLOPS for FP16 at 8192³. The tested
64×64×64 TileLang implementation reached 37.53 BF16 and 37.34 FP16 TFLOPS
at 4096³. These are path- and protocol-specific measurements. See the
[full sweep](../../sources/experiments/exp-c500-dense-bf16-tflops.md) for
sizes, sampled correctness, clock readings and timing drift.

## Overview

C500 executes matrix multiply-accumulate instructions in the MMA unit inside each AP.
A single MMA is a wave-wide operation: one 64-thread C500 wave cooperates on one
16x16 output tile, whereas an NVIDIA A100 uses a 32-thread warp and two
`m16n8k16` instructions to cover the same 16x16 tile. This page records the
instruction shapes, the consumer atom names, and the traps that arise when an agent
mistakes an ArchTag or an FP8 GEMM instruction for a chip-level capability.

## Hardware Model

| Fact | C500 value | Evidence |
|---|---|---|
| Executing unit | MMA unit per AP; matrix work shares issue slot 2 with vector ALU | source-reported (`doc-metax-c500-architecture`; `doc-metax-gemm-optimization`) |
| Threads per MMA | 64, one full wave | source-reported |
| FP32 MMA work | one 16x16x4 MMA = 2048 FLOP | source-reported |
| MMA latency | `fmma` takes 32 cycles; most other instructions issue every 4 cycles | source-reported |
| Result placement | C accumulator is 4 FP32 values per thread for a 16x16 tile | source-reported |
| A100 comparison | 32 threads, two `m16n8k16` instructions for a 16x16 FP16 tile | source-reported |
| BF16 conversion | F32 -> BF16 is software (RNE rounding plus `__builtin_mxc_byte_perm`); no `cvt.rn.bf16.f32` assumption | source-reported |

## Supported Instructions/APIs

### Builtin instruction shapes

The names below follow the C500 builtin index
(`metax_kernelopt_wiki/wiki/ref/maca-builtins.md:17-27` and
`wiki/optimize/gemm-optimization.md:92-102`). Operand classes are the documented
vector classes, not a compile audit of every overload.

| Builtin | Input precision | A operand | B operand | Accumulator | K per instruction | Notes |
|---|---|---|---|---|---|---|
| `__builtin_mxc_mma_16x16x4f32` | FP32 | float | float | v4f32 | 4 | Base FP32 MMA; 2048 FLOP per instruction; `fmma` 32 cycles |
| `__builtin_mxc_mma_16x16x16f16` | FP16 | v4f16 | v4f16 | v4f32 | 16 | FP16 in, FP32 accumulate |
| `__builtin_mxc_mma_16x16x16bf16` | BF16 | v4f16 | v4f16 | v4f32 | 16 | BF16 in, FP32 accumulate |
| `__builtin_mxc_mma_16x16x8tf32` | TF32 | v2f32 | v2f32 | v4f32 | 8 | TF32 input |
| `__builtin_mxc_mma_16x16x16i8` | INT8 | int | int | v4i32 | 16 | INT8 in, INT32 accumulate |
| `__builtin_mxc_mma_16x16x16i8_clamp` | INT8 | int | int | v4i32 | 16 | INT8 plus clamp |
| `__builtin_mxc_mma_16x16x32i8` | INT8 | v2i32 | v2i32 | v4i32 | 32 | Wide-K INT8; atom gating differs by xcore target (below) |
| `__builtin_mxc_mma_16x16x32bf8` | BF8 | - | - | - | 32 | BF8 input; source index gives no operand classes |
| `__builtin_mxc_mma_16x16x32f8` | F8 | - | - | - | 32 | FP8 input; source index gives no operand classes |
| `__builtin_mxc_mma_16x16x4f64` | FP64 | double | double | v4f64 | 4 | Double precision |

Evidence: `doc-metax-gemm-optimization`; exact workbench paths
`/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/ref/maca-builtins.md:17-27`
and `.../wiki/optimize/gemm-optimization.md:92-102`. These are source-reported
interface facts, not a header audit of the installed SDK.

### Consumer atoms and their composition

The bundled mcTlass in FlashMLA/flashattn exposes `MACA_*` atoms in
`csrc/mctlass/include/cute/arch/mma_sm80.hpp`. A "16x16x32" atom name does not always
mean one 16x16x32 instruction.

| Atom | Geometry | Implementation in the header | xcore gating in the header | Locator |
|---|---|---|---|---|
| `MACA_16x16x16_F32F16F16F32` | 16x16x16 FP16 | one `__builtin_mxc_mma_16x16x16f16(b, a, ...)` | no guard shown | `mma_sm80.hpp:147-171` |
| `MACA_16x16x32_F32F16F16F32` | atom named 16x16x32 FP16 | **two** stacked 16x16x16 calls, K0 then K1 | no guard shown | `mma_sm80.hpp:174-206` |
| `MACA_16x16x16_F32BF16BF16F32` | 16x16x16 BF16 | one BF16 MMA | no guard shown | `mma_sm80.hpp:528-553` |
| `MACA_16x16x32_F32BF16BF16F32` | atom named 16x16x32 BF16 | stacked composition | no guard shown | `mma_sm80.hpp:555` |
| `MACA_16x16x16_I32I8I8I32` | 16x16x16 INT8 | one `__builtin_mxc_mma_16x16x16i8` | `CUTE_MACA_XCORE1000_ENABLED` | `mma_sm80.hpp:281-291` |
| `MACA_16x16x32_I32I8I8I32` | 16x16x32 INT8 | one `__builtin_mxc_mma_16x16x32i8` | `CUTE_MACA_XCORE1500_ENABLED` | `mma_sm80.hpp:295-316` |
| `MACA_16x64x16_F32F16F16F32` | 16x64x16 FP16, C = float[16] | flashattn-specific wide-N atom | not checked | `mma_sm80.hpp:211`; flashattn `kernel_traits.h:35-38` |
| `MACA_16x64x16_F32BF16BF16F32` | 16x64x16 BF16 | flashattn-specific | not checked | `mma_sm80.hpp:592` |

Consequences for agents:

1. A 16x16x32 FP16/BF16 "instruction" in consumer code is a two-instruction atom,
   not a wider single MMA. Do not infer a 32-deep hardware K from the atom name.
2. The bundled 16x16x32 INT8 atom is compiled only under
   `CUTE_MACA_XCORE1500_ENABLED`. The C500 builtin index still lists
   `__builtin_mxc_mma_16x16x32i8`; that does not prove this atom is usable on C500.
   Verify the installed SDK header and compile for xcore1000 before relying on it.
3. 16x64x16 is a consumer atom used by flashattn, not part of the base C500 builtin
   list. Treat it as a template composition unless the target header says otherwise.

### Operand and lane layouts

| Geometry | A per thread | B per thread | C per thread | Lane mapping | Confidence |
|---|---|---|---|---|---|
| 16x16x4 FP32 | 1 FP32 in 1 MTREG | 1 FP32 in 1 MTREG | 4 FP32 in 4 MTREG | `A[row][k] -> tid = k*16 + row`; `B[k][col] -> tid = k*16 + col`; C rows 0-3 on tid 0-15, 4-7 on 16-31, 8-11 on 32-47, 12-15 on 48-63 | source-reported; diagram reconstructed |
| 16x16x16 FP16/BF16 | 4 FP16 in 2 MTREG | 4 FP16 in 2 MTREG | 4 FP32 in 4 MTREG | `tid = (k_base/4)*16 + row`, `k_base` in {0,4,8,12}; B analogous with `col` | source-reported; whether lane0..3 inside `v4f16` map to increasing K is unconfirmed |
| 16x16x16 INT8 | 4 INT8 packed in 1 MTREG | 4 INT8 packed in 1 MTREG | 4 INT32 in 4 MTREG | same `k_base/4*16 + row/col` mapping | source-reported; byte order inside the packed `int` is unconfirmed |

Sources: `metax_kernelopt_wiki/wiki/ref/mma-fp32-in-fp32-out-16x16x4-layout.md`,
`.../mma-fp16-in-fp32-out-16x16x16-layout.md`,
`.../mma-int8-in-int32-out-16x16x16-layout.md`, summarized by `doc-metax-gemm-optimization`.
Layout diagrams are reconstructions; the lane-order caveats are explicit in the source.

### ArchTag is not a chip

| Tag / name | What it is | What it does not prove |
|---|---|---|
| `Sm50`, `Sm60`, `Sm70`, `Sm75`, `Sm80`, `Sm86` | mcTlass policy tags in `mctlass/arch/arch.h`, each with a CUDA `kMinComputeCapability` number; `Sm80` is `80` | Not a MACA chip ID and not proof that C500 implements NVIDIA SM80 features |
| `cute/arch/mma_sm80.hpp` | File name inherited from the CUTLASS/CuTe lineage | Does not mean the atoms are NVIDIA instructions; the `MACA_*` atoms call `__builtin_mxc_mma_*` |
| `Sm90` headers in bundled mcTlass | NVIDIA CUTLASS path present in the bundle | Not used by the xcore1000/xcore1500 kernels; `kernel_traits_sm90.h` includes an unavailable `cutlass/cutlass.h` |
| Runtime compute capability `8.0` | MACA compatibility number reported for C500 | Not NVIDIA SM 8.0; do not assume `cvt.rn.bf16.f32`, `cp.async` wait-group semantics, or sparse tensor-core features |

Exact locators: `mcTlass/include/mctlass/arch/arch.h:67-90` defines the Sm tags;
`repo-mctlass-readme-mx` documents that the public standalone snapshot is MCTLASS
2.10-era and lacks the `cute/` atoms that consumer bundles add; `repo-flashattn-kernel-traits`
notes that `kernel_traits_sm90.h` is the NVIDIA path and is not used by xcore kernels.

### C500 FP8 KV counterexample

An FP8 MMA instruction is not an FP8 attention or KV-cache capability. FlashMLA
contains explicit rejections:

```cpp
// FlashMLA csrc/flash_api/flash_api.cpp
TORCH_CHECK(false, "Sparse fp8 MLA is not supported.");          // :69-70
TORCH_CHECK(!is_fp8_kvcache, "FP8 KV Cache is not supported.");  // :85
TORCH_CHECK(!is_fp8_kvcache, "flash mla with kvcache api not support fp8 now"); // :122
```

flashattn likewise has INT8 KV dequant and no FP8 KV path (`repo-flashattn-kernel-traits`).
The C500 builtin index nevertheless lists `16x16x32f8` and `16x16x32bf8`. The correct
conclusion is: generic FP8 GEMM instructions may exist and be usable, while FP8 KV
attention was explicitly rejected by the consumer implementation on C500. Always check
the operator path, not just the MMA table.

## Memory/Execution Constraints

| Constraint | Rule | Evidence |
|---|---|---|
| Wave cooperation | one 64-thread wave per 16x16 MMA; A/B/C fragments are distributed across all 64 lanes | source-reported |
| Accumulator footprint | 4 FP32 MTREGs per 16x16 tile per thread | source-reported |
| Per-wave register budget | 256 MTREG maximum; large M/N tiles and multiple accumulators consume it quickly | source-reported |
| MMA latency | `fmma` 32 cycles; most instructions 4 cycles; interleave global loads with the current MMA and keep enough MMAs per loop | source-reported |
| K tail | predicate the K tail; `MACA_ICMP_SLT` is used for K-tail protection in the builtin mapping | source-reported |
| Shared layout | consumer attention kernels use 424/242/333 swizzles; xcore1500 uses `LDS_TRANS` plus K242, xcore1000 uses plain copies | source-reported (`repo-flashmla-kernel-traits`) |
| FP32 work per MMA | 16 x 16 x 4 x 2 = 2048 FLOP for one 16x16x4 instruction | source-reported |
| BF16 conversion | software rounding plus byte permute; budget instructions for conversion | source-reported |

## C500/C550 Differences

| Property | C500 | C550 | Rule |
|---|---|---|---|
| MMA matrix | source-reported table above | family-inherited C500 shapes | Start from the C500 table; confirm the selected atom on a C550 build. |
| FP8 | FP8 MMA builtins listed; FP8 KV rejected by FlashMLA | C500-class FP8 GEMM family-inherited; FP8 attention/KV restricted (sparse-SWA fp8 KV rejected, source-reported) | Do not enable FP8 attention/KV without a C550 correctness run. |
| FP4 | not recorded in this C500 page | unknown | C600U FP4 claims do not transfer. |
| Wave per MMA | 64 | 64 (family-inherited) | Starting assumption; confirm on C550. |
| Compile target | xcore1000 / `__MACA_ARCH__` 1000 | xcore1000 (C500/C550) | Same platform target. |

### Adjacent C600U (not C500/C550 evidence)

| Claim | Value | Evidence |
|---|---|---|
| Native FP8 + FP4 | claimed, not retested | `doc-metax-c600u-profile` (commit-message claim) |
| FP8 pack builtin | `__builtin_mxc_cvt_pk4_f32tof8` gated by `__MACA_ARCH__ >= 1600 && < 1700` | `mcoplib/op/scale_dynamic_quant.cu:67-85`; `doc-mcoplib-c600-optimization-guide` |
| FP8 MMA geometry | 16x16x32, source-reported | `data/chip-capabilities.yaml` c600u row; `doc-mcoplib-c600-optimization-guide` |
| FP4 MMA geometry | unknown | `data/chip-capabilities.yaml` |

C600U compile-target evidence is itself conflicted: mcoplib comments equate
`__MACA_ARCH__ == 1600` with C600-U, while the chip-capability registry lists
`xcore1500` as a source-reported C600U target. See `hw-compiler-targets`. Do not
resolve that conflict by assuming C550 behaves like either.

## Compiler and SDK Requirements

| Item | C500 | C550 |
|---|---|---|
| Intrinsic family | `__builtin_mxc_mma_*` via mxcc / cu-bridge | unknown |
| Header atoms | `MACA_16x16*` in bundled mcTlass `cute/arch/mma_sm80.hpp`; standalone public mcTlass lacks them | unknown |
| Device image | `xcore1000` (source-reported) | unknown |
| `__MACA_ARCH__` | 1000 | unknown |
| SDK / compiler on verified host | MACA 3.8.2.6, mxcc 1.0.0 | unknown |

Header-backed call shape (from the bundled atom, not a standalone compilable sample):

```cpp
// csrc/mctlass/include/cute/arch/mma_sm80.hpp:169
VectorType a = {a0, a1};   // 4 FP16 in two 32-bit registers
VectorType b = {b0, b1};   // 4 FP16 in two 32-bit registers
auto result = __builtin_mxc_mma_16x16x16f16(b, a, {c0, c1, c2, c3});
```

Guard architecture-specific paths explicitly; do not key on `Sm80`:

```cpp
#if defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1000)
    // xcore1000 path: C500 device image (source-reported mapping).
    // Select the MACA_16x16x16 atom for the target dtype here.
#elif defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1500)
    // xcore1500 path: source-reported C600 mapping, not C550.
    // Verify the atom and operand types in the target SDK headers.
#endif
```

## Evidence

| Source ID | Exact path or locator | Supports |
|---|---|---|
| `doc-metax-gemm-optimization` | `/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/optimize/gemm-optimization.md:88-120` | MMA variant table, 64-thread wave per MMA, 2048 FLOP, 32-cycle `fmma`, A100 comparison |
| Workbench builtin index | `/mnt2/kezengxiang/inference/sglang/.vscode/metax_agent4kernel_all-master/metax_kernelopt_wiki/wiki/ref/maca-builtins.md:17-27`; `.../wiki/ref/mma-*-layout.md` | Builtin names, operand classes, layout diagrams |
| `repo-flashmla-kernel-traits` | `sources/repos/flashmla/kernel-traits.md`; `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/flash_kernel/kernel_traits.h:27-34`; `FlashMLA/csrc/mctlass/include/cute/arch/mma_sm80.hpp:147-316` | MACA atoms, 16x16x32 composition, xcore int8 gating, swizzles |
| `repo-flashattn-kernel-traits` | `sources/repos/flashattn/kernel-traits.md`; `/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h:26-38` | 16x64x16 atom, INT8 KV dequant, no FP8 KV, Sm90 header is NVIDIA-only |
| `repo-mctlass-readme-mx` | `sources/repos/mctlass/README_MX.md`; `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/arch/arch.h:67-90`; `mcTlass/include/mctlass/gemm/warp/mma_tensor_op_tile_iterator.h:139` | Sm50..Sm86 ArchTags, 32-thread template warp, standalone lacks cute atoms |
| `doc-metax-c550-profile` | `sources/docs/metax-c550-profile.md`, "计算约束" | FP8 not listed, sparse-SWA fp8 KV rejected, no C550 MMA table |
| `repo-flashmla-readme` | `sources/repos/flashmla/README.md`; `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/flash_api/flash_api.cpp:69-122` | FP8 KV rejection strings |
| `doc-mcoplib-c600-optimization-guide` | `/mnt2/kezengxiang/inference/kerenl/mcoplib/Skills/optimized-cuda-kernels/references/c600-optimization-guide.md:1015-1022` | C600-U `__MACA_ARCH__ == 1600` and packed FP8 conversion, adjacent scope |
| `exp-c500-device-query` | `sources/experiments/exp-c500-device-query.md` | C500 compute capability 8.0 as a MACA compatibility number |

## Related Techniques

Matrix-compute prerequisites:

- `technique-shared-memory-tiling` and `technique-swizzling` — operand staging and layout.
- `technique-double-buffering` and `technique-software-pipeline` — multistage overlap.
- `technique-split-k` — K-parallel accumulation.
- `technique-register-budgeting` — accumulator and per-wave MTREG limits.
- `technique-epilogue-fusion` — applying scale/bias without a round trip.

All depend on the operand layout caveats above and on the per-wave MTREG cap.

## Related Kernels

Matrix instructions are consumed by these kernel pages:

- FlashMLA MLA decode (MACA_16x16x16/32 FP16/BF16 atoms, INT8 16x16x32 atom on
  xcore1500) (`repo-flashmla-kernel-traits`).
- flashattn FA2 forward/backward, including the 16x64x16 atom
  (`repo-flashattn-kernel-traits`).
- mcTlass GEMM templates and device GEMM (`repo-mctlass-readme-mx`).
