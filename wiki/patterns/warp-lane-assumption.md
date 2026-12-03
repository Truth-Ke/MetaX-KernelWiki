---
id: pattern-warp-lane-assumption
title: "32-lane warp assumptions in hand-written reductions and scans"
type: pattern
chips: [c500, c550]
tags: [maca, metax, wave64, reduction, scan, warp-shuffle, numerical-mismatch, debugging, test]
symptoms:
  - numerical-mismatch
  - precision-loss
candidate_techniques:
  - technique-wave-reduction
  - technique-host-device-geometry-parity
related:
  - kernel-reduction-scan
  - pattern-wave64-partial-mask
  - hw-maca-execution-model
sources:
  - commit-tileops-metax-73995db72b31
  - exp-c500-tileops-scan-segments
  - repo-flashmla-readme
  - repo-flashattn-readme
  - repo-mcflashinfer-readme
confidence: source-reported
---

# 32-lane warp assumptions in hand-written reductions and scans

CUDA-shaped code folds a warp as 32 lanes. On C500/C550 the hardware wave is
64 threads. A hand-written fold that combines "warp" partials with a hardcoded
32-lane width can be correct in the first segment and wrong everywhere after
it.

## Symptom

- A scan/reduction is exact for short rows (one segment) and wrong for long
  rows (multiple segments).
- The first block or segment is correct; later segments drift.
- No launch error; the result is plausible but numerically wrong (sometimes
  `inf` or a value far above the true one).
- The same code passes on an NVIDIA 32-lane target and fails on MACA.

## Mechanism

The segmented scan at TileOPs `73995db7` replaced `T.reduce_sum` with:

- per-thread local accumulation,
- `_warp_combine` over `WARP_LANES = 32`,
- a shared `warp_parts` array,
- a thread-0 serial combine.

The carry for the next segment uses the same fold. With a 64-thread wave, the
assumed 32-lane partial mapping does not match the backend's lane grouping, so
each segment total is wrong after the first. `segments_row` admits the path for
long rows and the arch gate `[80, 86, 89, 90]` admits C500.

Measured (`exp-c500-tileops-scan-segments`):

| Case | `73995db7` | torch / parent |
|---|---|---|
| cumsum last, `(2, 65536)` | 1,065,353,728 | 65,536 |
| cumprod `[0, 8190]`, `(2, 16384)`, 1.001 | `inf` | 3,594.87 |
| cumsum last, `(2, 8192)` | 8,192 | 8,192 |

### mcTlass vendor evidence (header-only, no run record)

Two vendored mcTlass copies show both halves of the hazard: a 64-thread warp
in the warp/GEMM layer, and 32-lane maps/guards in the scale/bias and epilogue
layers. Both slices are dormant at their pins (no non-vendor include of the
named paths), so this is source-level pattern evidence, not a measured failure.

| Tree | Locators | Evidence |
|---|---|---|
| FlashMLA `csrc/mctlass` @ `b246af19` | `epilogue/threadblock/epilogue.h:181`; `epilogue_base_streamk.h:72` | epilogue block is `64*WarpCount`; stream-K base is `32*WarpCount` |
| same | `epilogue/threadblock/epilogue.h:67-109,434-464`; `epilogue_with_broadcast.h:436-489`; `epilogue_planar_complex.h:268-306` | width-64 accumulator exchange between lane halves; free shuffle templates are no-ops outside int32/float/half |
| same | `epilogue/threadblock/predicated_tile_iterator.h:456,952,1266`; `predicated_tile_iterator_affine.h:552`; `predicated_tile_iterator_blas3.h:561`; `predicated_tile_iterator_strided_dgrad.h:415`; `epilogue/warp/tile_iterator_simt.h:222-228`; `epilogue/warp/tile_iterator_tensor_op_mixed.h:331-338` | stores gated by `threadIdx.x < kThreads` or `__lane_id() < 32`; the matching loads carry no thread gate |
| same | `epilogue/warp/tile_iterator_tensor_op.h:215-290` | MACA-only store body uses `threadIdx.x % 64` lane maps; a no-op off MACA |
| flashattn `csrc/mctlass` @ `8f27984` | `gemm/warp/mma.h:51` | `WarpSize<OperatorClass>::value = 64`; the 32 line is commented out |
| same | `gemm/warp/scale_bias_tile_iterator.h:118,180-183,233,385` | hard-codes `kThreads = 32`; ctor lane map `((lane_id>>3)&1)*Shape::kContiguous/kEPA + (lane_id>>4)` yields extra offsets 2/3 for lanes 32-63; `operator--` is `assert(0)` with no return |
| same | `gemm/threadblock/mma_layernorm_mainloop_fusion_multistage.h:241-243` | passes `lane_idx` unchanged into three warp tile iterators |
| same | `gemm/threadblock/mma_sparse_multistage.h:188` | `kValidWarps = IteratorE::ThreadMap::kThreads / 32` |
| same | `gemm/threadblock/default_mma_core_sm80.h:2016-2017,2028,2171-2172,2328-2329,2340` | SIMT warp cores hard-code 4x8 thread tiles and `Shape::kK/32` padding |
| same | `gemm/warp/mma_tensor_op_tile_iterator_sm80.h:2512,2556-2560,2754,2798-2802` | `kThreads = half_t ? 64 : 32`; non-half 64b wrappers compress 64 lanes into 32 slots with `t_id=(lane_id&7)*4+((lane_id>>4)&3)`; half passes `lane_id` through |
| same | `gemm/warp/mma_tensor_op_tile_iterator.h:1159,1517,3142` | block-wide `__syncthreads()` inside warp load paths; a divergent caller can deadlock |

Resolving which kernel actually launches which width needs the mma-core and
epilogue selection, which was outside these slices.

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-wave-reduction` | Fold with the backend wave width, not a hardcoded 32 |
| `technique-host-device-geometry-parity` | Share segment/wave constants between host and device |

## Detection

1. Grep for hardcoded lane/warp constants: `WARP_LANES`, `32`, `0x1f`,
   `__shfl_down_sync` masks, `threadIdx.x % 32`.
2. Compare against the backend wave width (`warpSize` 64 on MACA), not
   against a template's `NUM_THREADS_PER_WARP`.
3. Test a scan or reduction that crosses at least two segments
   (`N > segment_size`), and compare every segment boundary, not just the
   final sum.
4. Differential-test against the parent commit or a torch reference on C500;
   a smoke test on another arch does not clear it.

## Rules

- Read the lane width from the backend at compile time or launch time; do not
  hardcode 32 in a fold that runs on MACA.
- Prefer a shared-memory tree reduction with `T.sync_threads` over a
  hand-written warp fold when portability is required.
- If the fold must stay hand-written, assert the wave width and add a
  multi-segment test on C500.
- A first-segment-correct/later-segment-wrong pattern points at the segment
  total fold, not at the scan arithmetic.

## Scope

The TileOPs snapshot uses `WARP_LANES = 32` in other places (softmax warp rows,
sampling). Those are not confirmed failures; this page records one measured
case and the generic hazard. C550 is family-inherited and untested.
