---
id: technique-double-buffering
title: Multistage double buffering
type: technique
chips: [c500, c550, c600u]
tags: [maca, optimization-guide, double-buffering, software-pipeline, shared-memory, barrier, occupancy-tuning, gemm, attention]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Shared-memory tiling is already in place; the tile has reuse"
  - "The kernel has an asynchronous global-to-shared path or can issue loads ahead of use"
related:
  - technique-async-copy-maca
  - technique-shared-memory-tiling
  - technique-persistent-kernels
  - technique-split-k
sources:
  - doc-metax-gemm-optimization
  - doc-metax-kernel-optimization
  - doc-mcoplib-c500-optimization-guide
  - doc-mcoplib-c600-optimization-guide
  - repo-mctlass-readme-mx
  - repo-flashmla-kernel-traits
  - sdk-maca-3-8-2-6
  - exp-c500-device-query
symptoms:
  - pipeline-stalls
  - shared-memory-pressure
  - register-pressure
  - low-throughput
evidence_basis: "Vendor guides, mcoplib case studies, and verbatim mcTlass/FlashMLA stage code. All speed ratios are source-reported."
---

# Multistage double buffering

## Problem

A single-buffered mainloop loads tile `k`, waits, computes tile `k`, waits
again. Global memory latency is hidden by nothing, and each `__syncthreads()`
drains the AP. The kernel's arithmetic units idle for the whole load and the
load pipe idles for the whole compute. Double buffering (more generally,
multistage pipelining) splits shared memory into a ring of stages so the load of
stage `k+1` overlaps the MMA of stage `k`. The cost is shared-memory capacity,
extra in-flight transfers and a more fragile wait/barrier contract.

## Mechanism

### Stage ring

The mcTlass multistage threadblock MMA keeps `kStages` copies of the operand
tile. Two indices chase each other:

- `smem_write_stage_idx` starts at `kStages - 1` and advances after each stage's
  copies are issued;
- `smem_read_stage_idx` starts at 0 and advances after the warp MMA consumes a
  stage;
- both wrap with a negative tile offset of `-kStages`, which returns the
  iterator to the start of the circular buffer.

The mainloop runs while `gemm_k_iterations > (-kStages + 1)`, so the last
`kStages - 1` iterations drain the pipeline rather than issuing new loads. This
is the canonical software pipeline: prologue fills `kStages - 1` stages, the
steady state overlaps one load group with one compute group, and the epilogue
drains.

### Pressure points

- Shared memory: each extra stage costs one more `BM*BK + BN*BK` slice. At
  `64 KB/AP` a 4-stage fp16 tile can monopolize the AP and drop occupancy.
- GVM buffer: the guide records `<=12` in-flight GVM entries as safe, `13-16`
  as congested and `>=17` as severe. Too many outstanding stage copies stall
  the issue pipe even if shared memory fits.
- BSM buffer: 16 entries over two channels; four consecutive BSM instructions
  from four PEUs can saturate a channel, and `sts` cannot issue on consecutive
  cycles. A stage copy that is split into many narrow shared stores loses the
  benefit of the pipeline.
- Registers: the warp-level pipeline also double-buffers fragments
  (`warp_loaded_frag_A[2]`, `warp_transformed_frag_A[2]`) so shared-to-register
  loads overlap MMA. Each register buffer competes with occupancy; the stage
  count and the register count must be tuned together.

### Stage count vs shape

- Shallow K: a single stage or no pipeline can win, because the loop never
  reaches steady state and the extra shared memory is wasted.
- Deep K: 2-4 stages usually pay off, provided the tile still leaves at least
  8 active warps per AP.
- Small M/N: reduce the tile before increasing stages; a 4-stage tiny tile
  often has no real overlap.

## MACA implementation

- mcTlass `gemm/threadblock/mma_multistage.h` parameterizes the pipeline on
  `Stages`, uses `mctlass::arch::cp_async<...>` for the copies, and replaces the
  CUDA `cp_async_wait<kStages-2>` with `__builtin_mxc_arrive(64)` plus
  `__builtin_mxc_barrier()` in the MACA path. See `technique-async-copy-maca`
  for why the PTX wait is not the mechanism.
- FlashMLA dispatches `Num_Stages = 2` for its dense MLA tiles, except the
  16x16/4-wave `seqlen_q < 32` variant, which uses 1 stage. The launch caps
  dynamic shared memory at 64 KiB on xcore1000 and 128 KiB on xcore1500, which
  bounds the legal stage count.
- flashattn sets `Num_Stages = (kHeadDim == 128 || kBlockKSmem == 32) ? 2 : 1`
  in its traits, another shape-driven stage choice.
- McFlashInfer's grouped GEMM uses 4 stages when the per-SM shared limit is at
  least 147968 B, else 2 (`DISPATCH_SMEM_CONFIG`).
- mcoplib's `dsv3_fused_a_gemm` computes `stage_cnt` from a shared-memory budget
  at compile time; the Marlin W4A16 path uses a 4-stage ring with raw PTX
  `cp.async.commit_group`/`wait_group`. Both are source-reported and upstream
  derived; neither is the mcTlass MACA builtin path.

## Applicable chips and shapes

| Chip | Practical stage budget | Evidence |
|---|---|---|
| C500 | 64 KB/AP; shipped kernels use 2-4 stages for 128x128/128x64 fp16/bf16 tiles, subject to the tile budget | `exp-c500-device-query`, guides |
| C600U | 128 KB/AP; McFlashInfer selects 4 stages when the per-SM shared limit permits, else 2 | `doc-mcoplib-c600-optimization-guide`, McFlashInfer code |
| C550 | Family-inherited C500 stage budget; no C550 run | Start from C500 stage counts; confirm the C550 shared-memory limit |

Good fits: GEMM with `K` large enough for steady state, attention with a
K/V loop, grouped GEMM with many equal K tiles. Poor fits: shallow K, tiny
tiles, kernels dominated by a single load, and zero-reuse elementwise kernels.

## Code example

Verbatim excerpt from mcTlass
`include/mctlass/gemm/threadblock/mma_multistage.h:618-636` at commit
`3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`. `Base::kStages` is declared at line
162; the copy issue and MMA body around this excerpt are omitted.

```cpp
          if (smem_write_stage_idx == (Base::kStages - 1)) {
            this->smem_iterator_A_.add_tile_offset({0, -Base::kStages});
            this->smem_iterator_B_.add_tile_offset({-Base::kStages, 0});
            smem_write_stage_idx = 0;
          } else {
            ++smem_write_stage_idx;
          }

          if (smem_read_stage_idx == (Base::kStages - 1)) {
            this->warp_tile_iterator_A_.add_tile_offset(
                {0, -Base::kStages * Policy::kPartitionsK *
                        Base::kWarpGemmIterations});
            this->warp_tile_iterator_B_.add_tile_offset(
                {-Base::kStages * Policy::kPartitionsK *
                     Base::kWarpGemmIterations,
                 0});
            smem_read_stage_idx = 0;
          } else {
            ++smem_read_stage_idx;
          }
```

## Kernels that use it

- mcTlass `mma_multistage` / `mma_pipelined` threadblock mainloops, used by
  McFlashInfer's grouped GEMM and by many Base GEMM configurations.
- FlashMLA dense/sparse MLA decode (`Num_Stages` 1 or 2 by tile).
- flashattn forward, split-KV and backward kernels.
- mcoplib `dsv3_fused_a_gemm` and Marlin W4A16 (source-reported, separate
  async mechanisms).
- C500 guide double-buffer case studies: `dsv3_fused_a_gemm` (mbarrier),
  Marlin W4A16 (`cp.async.commit_group`) and QServe W4A8 (`__pipeline_*`).

## Success and failure cases

The clearest source-reported GEMM case is shape `128_512_1124` on C500 with
256 threads and `BM=32` (the workbench's GEMM shape-pattern reference, a static
A/B comparison against cuBLAS):

| Configuration | Ratio vs cuBLAS |
|---|---:|
| BK=16, scalar loads | 7.10x |
| BK=32, scalar loads | 2.88x |
| BK=64, scalar loads | 5.91x (regression) |
| BK=64, int4 wide loads | 1.44x (best shown) |

The lesson is that a deeper K tile only helps when the load width grows with
it. Doubling `BK` while keeping scalar loads doubles the load instruction count
and cancels the barrier reduction. The hard rule recorded in that reference is
to switch to `int4` when `LOAD_VEC = BK / (THREADS_PER_BLOCK / BM) >= 8`.

Other successes and failures:

- Success: the C500 guide reports 128-bit loads plus 2-4 stage pipelining as the
  single most impactful change for memory-bound GEMM/quantization kernels.
- Failure: too many stages congest the GVM buffer (>=17 severe) and can be
  slower than 2 stages.
- Failure: a wait placed too early removes overlap; a wait placed too late
  consumes incomplete data. Place the wait immediately before the first read.
- Failure: a barrier per tiny operation creates pipeline bubbles; batch the
  copies and use one barrier per stage.
- Failure: a stage tile that consumes the whole 64 KB budget leaves one block
  per AP and removes inter-block latency hiding.

## Version dependencies

Stage counts and shared-memory caps are compile-time template choices tied to
the chip target and SDK. The mcTlass public snapshot (`3d125cdd`, branch
2.20.2) is not the SDK header set; the bundled consumer copies and the local
MACA 3.8.2.6 headers are the compile-time truth. C600-U stage guidance does not
apply to C500; both are family-inherited starting points for C550 and need re-measurement.

## Evidence

- `doc-metax-gemm-optimization`: multistage mainloop, GVM thresholds, split of
  load and MMA latency, stage/BK interaction.
- `doc-metax-kernel-optimization`: GVM and BSM buffer limits, `sts` issue rule,
  occupancy formula.
- `doc-mcoplib-c500-optimization-guide`: double-buffer case studies and the
  `128_512_1124` table (source-reported).
- `doc-mcoplib-c600-optimization-guide`: C600-U stage and bandwidth cases
  (source-reported, C600-U only).
- `repo-mctlass-readme-mx`: mcTlass snapshot identity and limits.
- `repo-flashmla-kernel-traits`: MLA stage counts and 64/128 KiB caps.
- `sdk-maca-3-8-2-6`: local compiler/SDK version used for header claims.
