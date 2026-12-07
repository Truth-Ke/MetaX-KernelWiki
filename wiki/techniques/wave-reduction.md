---
id: technique-wave-reduction
title: "Wave reductions with 64-lane and 16-lane shuffles: softmax and normalization"
type: technique
chips: [c500, c550, c600u]
tags: [maca, wave-reduction, warp-shuffle, reduction, wave64, shared-memory, barrier, attention, softmax, normalization, quantization]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The hardware wave is 64 threads, not the 32-thread CUDA warp"
  - "The reduction mask and shuffle width match the group being reduced"
related:
  - technique-persistent-kernels
  - technique-split-k
  - technique-fine-grained-quantization
  - technique-vectorized-loads
  - template-standalone-row-ops
  - kernel-rmsnorm
sources:
  - doc-metax-mxmaca-language-compiler
  - doc-metax-kernel-optimization
  - doc-metax-c500-hw-limitations
  - doc-metax-c500-architecture
  - doc-mcoplib-c500-optimization-guide
  - exp-c500-device-query
  - repo-mcoplib-readme
  - repo-flashattn-readme
symptoms:
  - reduction-bottleneck
  - numerical-mismatch
  - atomic-contention
  - low-throughput
evidence_basis: "Runtime wave query, vendor guides, and verbatim mcoplib reductions. Speedups are source-reported."
---

# Wave reductions with 64-lane and 16-lane shuffles

## Row reductions in softmax and normalization

Pick the reduction state from the operator contract, then pick the lane group
and number of rows per block. A small row can use a subgroup per row. Wider
rows can pool partial results in shared memory. Measure both few-row and
many-row shapes, since they expose different launch and bandwidth limits.

| Row operation | Reduction state | Boundary to verify |
|---|---|---|
| Masked softmax | Max of kept logits, then sum of shifted exponentials | Define the all-masked result in the contract. Keep masked lanes out of both reductions and test a non-aligned tail. |
| LayerNorm forward | Mean and variance before normalization and affine transform | Test nearly constant rows with a stable reference. Epsilon and the centering step are part of the contract. |
| RMSNorm | Mean square in forward. The backward path adds a dot product and may aggregate weight gradients across rows. | Test the backward output and weight gradient separately. Recheck traffic and register pressure when changing the vector width. |
| Per-row quantization | Absmax followed by a scale and convert pass | Define the scale and output for an all-zero row. |

The [C500 worked template](../templates/operator-template-standalone-row-ops.md)
uses a block reduction for **FP32 masked softmax** with at least one kept element
per row. For BF16 softmax, accumulate max and sum in FP32 as a starting point
and test the chosen input and output conversions. The FP32 replay covers
FP32 buffers only.

### FlashAttn Layer Norm forward source

At FlashAttn `8f279843ce18cb5c1c9e695267e28060d0b6273c`,
`csrc/layer_norm/ln_api.cpp` selects a forward launcher by hidden size and
dtype tuple. Follow `csrc/layer_norm/ln_fwd_kernels.cuh` and `ln.h` for the
reduction and output conversion. The v20 C500 campaign measures a standalone
forward port. See the [improvement record](../../docs/kernelwiki-improvement-plan-2026-12.md)
for the evidence locator. The repository also includes dropout, residual and
backward paths with their own contracts.

## Problem

A reduction that assumes a 32-thread warp is wrong on C500. The hardware wave is
64 threads, the shuffle mask is 64 bits, and a `0xffffffff` mask in
`__shfl_down_sync` leaves lanes 32-63 out of the reduction. The result is not
merely slow: half the wave contributes garbage or stale values, which is the
"half of a C500 wave is abnormal" failure recorded in the precision-guard
material. Even with the right mask, a shared-memory tree over 64 lanes costs
`log2` barriers and bank-conflict risk. The efficient C500 pattern reduces
within 16-lane subgroups first, then merges the four subgroup leaders.

## Mechanism

### Hardware shape

- C500 wave = 64 threads; C600U also 64. The runtime query reports wave size 64
  and 2048 threads/AP (`exp-c500-device-query`).
- The architecture page maps a wave to a PEU and a thread to a lane; the
  C600-U guide and mcoplib both use 16-thread shuffle subgroups, and a
  16-lane reduction is the natural sub-unit of the 64-lane wave.
- Warp shuffle width must be a power of two and at most `warpSize` (64).
  `__shfl_sync`, `__shfl_up_sync`, `__shfl_down_sync` and `__shfl_xor_sync`
  take a 64-bit mask on C500. `__ballot_sync`, `__activemask` and the vote
  intrinsics also use 64-bit values (`doc-metax-mxmaca-language-compiler`).

### Two-level reduction

For a 64-lane absmax/sum:

1. Each lane reduces its private values.
2. Run `offset = 8, 4, 2, 1` with `width = 16`. After this, lane 0 of each
   16-lane group holds the group result.
3. Either store the four group leaders into shared memory and run a second
   16-lane reduction, or broadcast each leader within its group and merge the
   four leaders with `xor(16)` and `xor(32)`.
4. Broadcast the final value to all 64 lanes if every lane needs it.

The first variant costs one shared array of `NUM_THREADS/16` floats and one
`__syncthreads()`; the second costs two extra cross-lane steps but no shared
memory. mcoplib uses both, depending on the kernel.

### Why 16-lane groups

- A 16-lane reduction has four steps instead of six for 64 lanes, and the
  hardware supports the 16-wide shuffle directly.
- Four independent token/group reductions can run in one wave, which is exactly
  what per-token quantization and per-head normalization need.
- The four subgroup leaders are the only values that cross into shared memory,
  so the shared footprint shrinks by 16x and bank conflicts become trivial.

### Atomics and determinism

Prefer one block (or one wave) per row/token and a deterministic tree. Atomics
are appropriate only for cross-block accumulation (split-K, global histograms);
they add contention and make the reduction order nondeterministic, which can
change the low bits of an FP32 sum. If a cross-block reduction is unavoidable,
write per-block partials and run a second deterministic reduce kernel.

## MACA implementation

- mcoplib defines `__shfl_down_sync_16(mask, val, offset)` as
  `__shfl_down_sync(mask, val, offset, 16)` and uses it in RMSNorm, INT8
  quantization and SwiGLU kernels. `qk_rms_norm.cu` uses the xor form
  `__shfl_xor_sync_16`.
- `dynamic_scaled_int8_quant_kernel_sreg_opt` uses a two-level tree:
  16-lane shuffle -> `sm_max[NUM_THREADS>>4]` -> 16-lane shuffle of the partials
  -> `sm_max2[sm_size>>4]` -> final max. This is the shared-partial pattern.
- `moe_swiglu_dq.cu` uses a full 64-lane `warp_absmax`: four 16-lane down
  steps, a 64-wide broadcast of each group leader, then `xor(16)` and `xor(32)`.
- The C500 hardware-limitations page records high shuffle latency and advises
  avoiding unnecessary cross-lane operations; the reduction tutorial recommends
  the builtin `__warp_reduce_sum()` where it fits, rather than a long
  hand-written shuffle chain.
- FlashMLA's metadata kernel launches exactly 32 threads and uses a 32-bit
  `uint32_t(-1)` mask; that is correct only because the block has 32 threads.
  It is not a 64-lane wave reduction and must not be copied as one.
- mcoplib's vLLM port defines `WARP_SIZE 32` in its CUDA compatibility header.
  The upstream paged-attention and layernorm kernels reduce over 32-lane
  groups; that is a compatibility layer, not evidence that C500's native wave is
  32.

## Applicable chips and shapes

| Chip | Wave | Shuffle subgroup | Evidence |
|---|---|---|---|
| C500 | 64 | 16 | runtime query; architecture page; mcoplib code |
| C600U | 64 | 16 | C600 guide; McFlashInfer xcore code |
| C550 | 64-lane wave / 16-lane subgroup family-inherited | Start here; re-check the C550 wave query before publishing |

Good fits: RMSNorm/LayerNorm per row, softmax/top-k per row, per-token absmax,
per-head QK norm, and any reduction whose group size is a multiple of 16.
Poor fits: reductions across a non-power-of-two group without a padding/mask
strategy, and cross-block reductions that need atomics.

## Code example

Verbatim excerpt from mcoplib `op/moe_swiglu_dq.cu:88-101` at commit
`39511c53f37e309128284b5fd0097cbe3ee721de`. This absmax helper assumes a
full 64-lane wave with every lane participating. In a standalone C500
translation unit, expand `__shfl_down_sync_16(mask, v, delta)` to
`__shfl_down_sync(mask, v, delta, 16)` and use the MACA 64-bit mask.

```cpp
// 64-lane full-warp absmax reduction: fast intra-16 steps then merge 4 groups
// via broadcast reads (xor across 16-groups is the slow path but only 2 steps).
__device__ __forceinline__ float warp_absmax(float v) {
    v = fmaxf(v, __shfl_down_sync_16(0xffffffffffffffffULL, v, 8));
    v = fmaxf(v, __shfl_down_sync_16(0xffffffffffffffffULL, v, 4));
    v = fmaxf(v, __shfl_down_sync_16(0xffffffffffffffffULL, v, 2));
    v = fmaxf(v, __shfl_down_sync_16(0xffffffffffffffffULL, v, 1));
    // now lane 0 of each 16-group holds that group's max; broadcast within group
    v = __shfl_sync(0xffffffffffffffffULL, v, (threadIdx.x & 48), 64);
    // merge the 4 group leaders (lanes 0,16,32,48) via xor(16),xor(32)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffULL, v, 16, 64));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffULL, v, 32, 64));
    return v;
}
```

## Kernels that use it

- mcoplib `rms_norm`/`fused_add_rms_norm` in
  `op/vllm/layernorm_kernels.cu` (16-lane shuffles plus shared partials).
- mcoplib `qk_rms_norm.cu` (`__shfl_xor_sync_16`).
- mcoplib `int8_quant_kernels.cu` and `moe_swiglu_dq.cu` (per-token/per-group
  absmax).
- mcoplib `moe_softmax_topk.cu` (bitonic network over 16-lane groups).
- TileKernels-Metax Engram/mHC kernels use `warp_size=64` and 64 threads; they
  are source-only MACA evidence.
- FlashMLA metadata and mcoplib paged attention contain 32-lane groups that are
  valid only inside their 32-thread/upstream-compat scopes.

## Success and failure cases

Successes (source-reported):

- The C500 guide reports warp-shuffle subgroup reduction as 2-3x faster than a
  shared-memory tree reduction for the fused quant case.
- C600-U case L (`moe_softmax_topk`) replaced a serial 8x argmax with a bitonic
  network, reduced critical-path shuffles from 32 to 3, and improved 192 to
  277 GB/s. That is a C600-U number.
- The two-level shared-partial pattern reduces shared traffic by 16x versus a
  per-lane tree.

Failures:

- A `0xffffffff` mask on a 64-lane wave reduces only half the lanes; this is a
  documented C500 precision failure mode.
- A shuffle `width` that does not match the mask/group produces plausible but
  wrong results; width must divide the 64-lane wave and the mask must cover the
  participating lanes.
- Divergent lanes inside a `__shfl_*_sync` call make the result undefined; the
  mask must name exactly the active participants.
- A shared-memory tree with a stride that maps to the same bank serializes; use
  padding or the 16-lane shuffle tree.
- Atomics on the output tile create contention and nondeterminism; reserve them
  for cross-block accumulation.
- Copying a 32-lane CUDA reduction (or mcoplib's `WARP_SIZE 32` compatibility
  path) into a native kernel is the most common wrong-port pattern.

## Version dependencies

The wave size is a hardware/driver property reported as 64 on this C500 host;
the 64-bit mask and `width <= warpSize` rule come from the MACA programming
model. Availability of `__warp_reduce_sum()` and the exact shuffle latency are
SDK/compiler-dependent. C600U also reports 64; C550 is family-inherited;
re-query the device and re-run a known reduction before porting a mask. The
bundled attention kernels may contain 32-lane compatibility code that is not a
native wave contract.

## Evidence

- `doc-metax-mxmaca-language-compiler`: 64-lane wave, 64-bit shuffle/vote
  masks, width rules, C500 bank behavior.
- `doc-metax-kernel-optimization`: C500 wave-64 bank-conflict phases and
  wave-primitive guidance.
- `doc-metax-c500-hw-limitations`: high shuffle latency; avoid unnecessary
  cross-lane operations.
- `doc-metax-c500-architecture`: wave-to-PEU mapping, 16 lanes per PEU/VPG.
- `doc-mcoplib-c500-optimization-guide`: 16-thread sub-warp reduction mask,
  shuffle-vs-shared reduction claims and the `fused_silu_mul_per_group_quant`
  case (source-reported).
- `exp-c500-device-query`: wave size 64, 2048 threads/AP, 104 AP.
- `repo-mcoplib-readme` (commit `39511c53`): pinned source for the verbatim
  `warp_absmax` and the 16-lane kernels.
