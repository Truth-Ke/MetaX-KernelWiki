---
id: technique-shared-memory-tiling
title: Shared-memory tiling and BSM occupancy
type: technique
chips: [c500, c550, c600u]
tags: [maca, optimization-guide, shared-memory-tiling, shared-memory, bank-conflict-avoidance, occupancy-tuning, gemm, attention]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "A block maps to one AP; shared memory is the BSM/WSM on-chip array per AP"
  - "C500 wave is 64 threads and shared memory is banked 32 x 4 B"
related:
  - technique-swizzling
  - technique-double-buffering
  - technique-vectorized-loads
  - technique-async-copy-maca
sources:
  - doc-metax-c500-architecture
  - doc-metax-kernel-optimization
  - doc-metax-mxmaca-language-compiler
  - doc-mcoplib-c500-optimization-guide
  - doc-mcoplib-c600-optimization-guide
  - repo-flashmla-kernel-traits
  - repo-mcoplib-readme
  - repo-tileops-readme
  - exp-c500-device-query
symptoms:
  - shared-memory-pressure
  - low-occupancy
  - bank-conflict
  - pipeline-stalls
evidence_basis: "Architecture guide, runtime device query, and verbatim FlashMLA launch policy; performance claims are source-reported."
---

# Shared-memory tiling and BSM occupancy

## Problem

Global memory latency on C500 is several hundred cycles and bandwidth is shared
by all APs. A kernel that reloads operands from global memory for every MMA or
every reduction step cannot reach the compute roofline. Tiling copies a
threadblock-sized operand tile into shared memory once, then reuses it across
many arithmetic operations. The cost is on-chip capacity: shared memory is a
hard per-AP resource, and a large tile can collapse occupancy. The technique is
therefore a joint tile-shape and occupancy decision, not just a `__shared__`
declaration.

## Mechanism

### C500 shared-memory facts

- `64 KB/AP` shared memory; runtime query on 2026-11-30 reported
  `65536 B` (`exp-c500-device-query`).
- 32 banks, 4 B per bank; one 512x32 two-port RAM per bank with 1R/1W per cycle;
  aggregate bandwidth about 128 B/cycle/AP and latency about 60 cycles
  (`doc-metax-c500-architecture`).
- A block maps to an AP; a warp maps to a PEU and is 64 threads. A 64-lane wave
  is served as two 32-thread phases for 32-bit shared accesses
  (`doc-metax-kernel-optimization`).
- BSM issue is per AP over two channels (PEU0/1 share one channel, PEU2/3 the
  other). The BSM buffer holds 16 entries, four consecutive BSM instructions
  from four PEUs can saturate the channel, and `sts` cannot issue in consecutive
  cycles (`doc-metax-kernel-optimization`).

### Why tiling raises arithmetic intensity

For a GEMM tile `BM x BN` with a `BK`-deep K step, block tiling raises the
global arithmetic intensity to about `BM*BN / (2*(BM+BN))`. Thread-level tiling
then raises the shared-memory intensity to `TM*TN / (2*(TM+TN))`, which must
exceed the shared-memory compute-to-bandwidth ratio or the kernel becomes
shared-memory bound (`doc-metax-gemm-optimization`). On C500 the documented
shared-memory bandwidth is much larger than HBM, so a modest block tile is
usually enough to move the bottleneck from global memory to the MMA pipe.

### Occupancy tradeoff

The AP can host up to 2048 threads (32 waves). Occupancy is limited by the
minimum of shared memory, MTREG and STREG:

- one 512-thread block that requests the full 64 KB leaves one block per AP,
  i.e. 8 waves;
- two 256-thread blocks at 32 KB each also give 8 waves total, but allow the
  scheduler to overlap one block's barrier with the other block's compute;
- a 256-thread/32 KB and a 512-thread/64 KB pairing are the two configurations
  explicitly recommended by the optimization guide.

The guide also recommends at least 8 active warps per AP (25% occupancy) and,
for compute-bound kernels, active warps at least four times the AP count.
Register limits (`min(floor(2048/mtreg), floor(800/streg))`) can bind before
shared memory does. Adding shared memory to a kernel with no data reuse only
adds a barrier and reduces occupancy; mcoplib's `store_kv` deliberately uses no
shared memory for this reason.

## MACA implementation

- Declare the tile with static `__shared__` when the size is compile-time
  constant; use dynamic shared memory plus
  `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, n)`
  when the tile depends on a template parameter and exceeds the default limit.
- Keep the transfer layout and the compute layout separate in the design, but
  verify the reorder cost. A swizzled compute layout may require a swizzled
  store or a shared-memory transpose (see `technique-swizzling`).
- Size the tile so the shared footprint leaves the intended number of blocks
  per AP. A 64 KB tile is an occupancy decision, not a neutral choice.
- For a 64-thread wave, judge bank conflicts in 32-thread phases for `b16`/`b32`
  accesses, 16-thread groups for `b64`, and 8-thread groups for `b128`.

## Applicable chips and shapes

| Chip | Shared memory | Evidence |
|---|---|---|
| C500 | 64 KB/AP, runtime-verified 65536 B | `exp-c500-device-query` |
| C600U | 128 KB/AP source-reported; 4 PEUs share it | `doc-mcoplib-c600-optimization-guide` |
| C550 | 64 KiB / 32 banks family-inherited; no C550 run | Start here; confirm capacity and bank behavior on C550 |

Good fits: GEMM/attention tiles with reuse, reductions with one block per row,
transposes with a shared staging tile, and multi-input concat/pad kernels.
Poor fits: pure streaming elementwise kernels, gather with no reuse, and shapes
whose tile is smaller than one vector per thread.

## Code example

Verbatim excerpt from FlashMLA
`csrc/flash_dispatch/flash_fwd_launch_template.h:37-42` at commit
`b246af19465084b1a97d4de480c3ea0c1b356e4c`. It is the smem policy inside
`run_flash_splitkv_fwd_mla`; grid setup and the launch are omitted.

```cpp
void run_flash_splitkv_fwd_mla(Flash_fwd_mla_params &params, cudaStream_t stream) {
    constexpr int max_smem_size = arch == Arch::xcore1000 ? 64 * 1024 : 128 * 1024;
    constexpr int smem_size = std::min(Kernel_traits::kSmemSize, max_smem_size);
    // const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    const int num_m_block = cute::ceil_div(params.seqlen_q, Kernel_traits::kBlockM);
```

Before launch the function calls `cudaFuncSetAttribute` whenever
`smem_size >= 32 * 1024`, so the dynamic request is legal. The 64 KiB/128 KiB
split is an xcore1000/xcore1500 policy; it is not a C550 statement.

## Kernels that use it

- FlashMLA dense/sparse MLA decode stages Q/K/V in shared memory with a
  64 KiB (xcore1000) or 128 KiB (xcore1500) cap.
- flashattn forward/split/backward kernels use the same xcore-specific cap.
- McFlashInfer grouped GEMM uses `DefaultGemmGrouped` with a `128x128x32`
  threadblock, `64x64x32` warp and a stage count of 4 when the per-SM shared
  limit is at least 147968 B, else 2 (`include/flashinfer/gemm/group_gemm.cuh`).
- mcoplib `rms_norm`/`qk_rms_norm` use small shared reduction arrays
  (`op/vllm/layernorm_kernels.cu`, `op/qk_rms_norm.cu`).
- TileOPs-Metax sets `device_smem_budget()` to 65536 B on MACA and sizes
  grouped-GEMM stages from that budget (`repo-tileops-readme`).

## Success and failure cases

Successes (source-reported unless noted):

- Attention kernels keep Q in registers and K/V in a staged shared tile; the
  shared tile is what makes the 576-wide MLA head fit the 64 KiB xcore1000
  budget.
- The C500 guide recommends 256 threads/32 KB and 512 threads/64 KB as balanced
  starting points for tiled kernels.
- A shared-memory transpose removes uncoalesced global reads in mcoplib's
  reshape/cache path (C600-U case H: 210 to 647 GB/s). That is a C600-U number.

Failures:

- Requesting the full 64 KB with one block per AP removes inter-block latency
  hiding; a barrier now stalls the whole AP.
- Over-wide shared vectors increase BSM/WSM pressure and can stall the issue
  pipe; `sts` cannot retire on consecutive cycles.
- Staging a zero-reuse elementwise kernel adds `__syncthreads()` and consumes
  occupancy with no bandwidth benefit.
- A tile larger than the per-AP budget fails launch or is silently clamped by
  the driver policy; always set the dynamic-smem attribute explicitly.

## Version dependencies

The 64 KiB figure is runtime-verified for this C500 host and conflicts with a
"164 KB max" code comment in the mcoplib C500 guide; the runtime value wins for
this SDK. C600-U reports 128 KB/AP in the C600 guide. Dynamic-smem limits,
default carveout and the `cudaFuncSetAttribute` behavior are SDK/driver
dependent; re-query on each platform. C550 is family-inherited from the C500 model; no C550 measurement exists.

## Evidence

- `doc-metax-c500-architecture`: 64 KB/AP, 32 banks, 128 B/cycle, latency.
- `doc-metax-kernel-optimization`: bank phases, BSM 16-entry/two-channel buffer,
  occupancy formula and recommended block sizes.
- `doc-metax-mxmaca-language-compiler`: 64 KB/AP and 64-thread wave in the
  language model.
- `exp-c500-device-query`: 104 AP, 65536 B shared/AP, 2048 threads/AP, wave 64.
- `repo-flashmla-kernel-traits`: xcore1000 64 KiB / xcore1500 128 KiB caps.
- `doc-mcoplib-c500-optimization-guide`: shared-memory conflict and guidance;
  case numbers are source-reported.
- `doc-mcoplib-c600-optimization-guide`: 128 KB/AP C600-U claim (C600-U only).
- `repo-tileops-readme`: 64 KiB MACA shared budget in TileOPs.
- `repo-mcoplib-readme`: pinned mcoplib commit
  `39511c53f37e309128284b5fd0097cbe3ee721de`.
