<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By problem / symptom

Symptom → pattern page → candidate techniques. Pattern pages separate confirmed root causes from hypotheses; read the page before optimizing.

## atomic-contention

- [`pattern-atomic-contention`](../wiki/patterns/atomic-contention.md) — Atomic contention and emulated atomics — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-split-k`, `technique-epilogue-fusion`, `technique-persistent-kernels`, `technique-thread-coarsening`, `technique-load-balancing`
- [`pattern-reduction-bottleneck`](../wiki/patterns/reduction-bottleneck.md) — Reduction bottlenecks (shuffle, shared partials, atomics) — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-vectorized-loads`, `technique-thread-coarsening`, `technique-shared-memory-tiling`, `technique-persistent-kernels`, `technique-epilogue-fusion`

## bank-conflict

- [`pattern-shared-memory-pressure`](../wiki/patterns/shared-memory-pressure.md) — Shared-memory pressure and BSM limits — source-reported
  - candidate techniques: `technique-shared-memory-tiling`, `technique-swizzling`, `technique-double-buffering`, `technique-async-copy-maca`, `technique-split-k`, `technique-epilogue-fusion`

## compute-bound

- [`pattern-compute-bound`](../wiki/patterns/compute-bound.md) — Compute-bound kernels (GEMM roofline and MMA utilization) — source-reported
  - candidate techniques: `technique-shared-memory-tiling`, `technique-double-buffering`, `technique-swizzling`, `technique-async-copy-maca`, `technique-split-k`, `technique-epilogue-fusion`, `technique-fine-grained-quantization`, `technique-persistent-kernels`

## launch-bound

- [`pattern-launch-bound`](../wiki/patterns/launch-bound.md) — Launch-bound workloads and small-kernel overhead — source-reported
  - candidate techniques: `technique-persistent-kernels`, `technique-epilogue-fusion`, `technique-thread-coarsening`, `technique-grouped-gemm-persistent`, `technique-ping-pong-scheduling`, `technique-load-balancing`
- [`pattern-moe-expert-imbalance`](../wiki/patterns/moe-expert-imbalance.md) — MoE expert imbalance, padding and kernel-M — source-reported
  - candidate techniques: `technique-grouped-gemm-persistent`, `technique-load-balancing`, `technique-persistent-kernels`, `technique-split-k`, `technique-tail-effect`, `technique-fine-grained-quantization`, `technique-epilogue-fusion`

## low-occupancy

- [`pattern-low-occupancy`](../wiki/patterns/low-occupancy.md) — Low occupancy and latency hiding — source-reported
  - candidate techniques: `technique-occupancy-tuning`, `technique-thread-coarsening`, `technique-persistent-kernels`, `technique-split-k`, `technique-shared-memory-tiling`, `technique-vectorized-loads`
- [`pattern-pipeline-stalls`](../wiki/patterns/pipeline-stalls.md) — Pipeline stalls and GVM/BSM congestion — source-reported
  - candidate techniques: `technique-double-buffering`, `technique-async-copy-maca`, `technique-shared-memory-tiling`, `technique-swizzling`, `technique-persistent-kernels`, `technique-ping-pong-scheduling`
- [`pattern-register-pressure`](../wiki/patterns/register-pressure.md) — Register pressure, spills and private memory — source-reported
  - candidate techniques: `technique-thread-coarsening`, `technique-occupancy-tuning`, `technique-vectorized-loads`, `technique-split-k`, `technique-double-buffering`, `technique-epilogue-fusion`
- [`pattern-shared-memory-pressure`](../wiki/patterns/shared-memory-pressure.md) — Shared-memory pressure and BSM limits — source-reported
  - candidate techniques: `technique-shared-memory-tiling`, `technique-swizzling`, `technique-double-buffering`, `technique-async-copy-maca`, `technique-split-k`, `technique-epilogue-fusion`

## low-throughput

- [`pattern-arch-gated-kernel`](../wiki/patterns/arch-gated-kernel.md) — Architecture-gated kernels and MACA refusals — source-reported
  - candidate techniques: `technique-occupancy-tuning`, `technique-async-copy-maca`, `technique-persistent-kernels`
- [`pattern-atomic-contention`](../wiki/patterns/atomic-contention.md) — Atomic contention and emulated atomics — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-split-k`, `technique-epilogue-fusion`, `technique-persistent-kernels`, `technique-thread-coarsening`, `technique-load-balancing`
- [`pattern-build-reproducibility`](../wiki/patterns/build-reproducibility.md) — Compiler build reproducibility and benchmark provenance — source-reported
  - candidate techniques: `lang-mxcc`
- [`pattern-compute-bound`](../wiki/patterns/compute-bound.md) — Compute-bound kernels (GEMM roofline and MMA utilization) — source-reported
  - candidate techniques: `technique-shared-memory-tiling`, `technique-double-buffering`, `technique-swizzling`, `technique-async-copy-maca`, `technique-split-k`, `technique-epilogue-fusion`, `technique-fine-grained-quantization`, `technique-persistent-kernels`
- [`pattern-launch-bound`](../wiki/patterns/launch-bound.md) — Launch-bound workloads and small-kernel overhead — source-reported
  - candidate techniques: `technique-persistent-kernels`, `technique-epilogue-fusion`, `technique-thread-coarsening`, `technique-grouped-gemm-persistent`, `technique-ping-pong-scheduling`, `technique-load-balancing`
- [`pattern-low-occupancy`](../wiki/patterns/low-occupancy.md) — Low occupancy and latency hiding — source-reported
  - candidate techniques: `technique-occupancy-tuning`, `technique-thread-coarsening`, `technique-persistent-kernels`, `technique-split-k`, `technique-shared-memory-tiling`, `technique-vectorized-loads`
- [`pattern-memory-bound`](../wiki/patterns/memory-bound.md) — Memory-bound kernels (HBM/L2 saturation) — source-reported
  - candidate techniques: `technique-vectorized-loads`, `technique-thread-coarsening`, `technique-shared-memory-tiling`, `technique-double-buffering`, `technique-persistent-kernels`, `technique-epilogue-fusion`, `technique-fine-grained-quantization`
- [`pattern-moe-expert-imbalance`](../wiki/patterns/moe-expert-imbalance.md) — MoE expert imbalance, padding and kernel-M — source-reported
  - candidate techniques: `technique-grouped-gemm-persistent`, `technique-load-balancing`, `technique-persistent-kernels`, `technique-split-k`, `technique-tail-effect`, `technique-fine-grained-quantization`, `technique-epilogue-fusion`
- [`pattern-pipeline-stalls`](../wiki/patterns/pipeline-stalls.md) — Pipeline stalls and GVM/BSM congestion — source-reported
  - candidate techniques: `technique-double-buffering`, `technique-async-copy-maca`, `technique-shared-memory-tiling`, `technique-swizzling`, `technique-persistent-kernels`, `technique-ping-pong-scheduling`
- [`pattern-reduction-bottleneck`](../wiki/patterns/reduction-bottleneck.md) — Reduction bottlenecks (shuffle, shared partials, atomics) — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-vectorized-loads`, `technique-thread-coarsening`, `technique-shared-memory-tiling`, `technique-persistent-kernels`, `technique-epilogue-fusion`
- [`pattern-register-pressure`](../wiki/patterns/register-pressure.md) — Register pressure, spills and private memory — source-reported
  - candidate techniques: `technique-thread-coarsening`, `technique-occupancy-tuning`, `technique-vectorized-loads`, `technique-split-k`, `technique-double-buffering`, `technique-epilogue-fusion`
- [`pattern-shared-memory-pressure`](../wiki/patterns/shared-memory-pressure.md) — Shared-memory pressure and BSM limits — source-reported
  - candidate techniques: `technique-shared-memory-tiling`, `technique-swizzling`, `technique-double-buffering`, `technique-async-copy-maca`, `technique-split-k`, `technique-epilogue-fusion`
- [`pattern-silent-no-launch`](../wiki/patterns/silent-no-launch.md) — Silent no-launch and no-op paths — source-reported
  - candidate techniques: `technique-persistent-kernels`, `technique-split-k`, `technique-async-copy-maca`
- [`pattern-wave-tail`](../wiki/patterns/wave-tail.md) — Wave tail and grid quantization — source-reported
  - candidate techniques: `technique-tail-effect`, `technique-split-k`, `technique-persistent-kernels`, `technique-load-balancing`, `technique-thread-coarsening`, `technique-grouped-gemm-persistent`

## memory-bound

- [`pattern-memory-bound`](../wiki/patterns/memory-bound.md) — Memory-bound kernels (HBM/L2 saturation) — source-reported
  - candidate techniques: `technique-vectorized-loads`, `technique-thread-coarsening`, `technique-shared-memory-tiling`, `technique-double-buffering`, `technique-persistent-kernels`, `technique-epilogue-fusion`, `technique-fine-grained-quantization`

## nan-inf

- [`pattern-attention-merge-empty-state`](../wiki/patterns/attention-merge-empty-state.md) — Attention state merge — source-reported
  - candidate techniques: `technique-stride-and-empty-state-contract`, `technique-wave-reduction`
- [`pattern-cache-layout-mismatch`](../wiki/patterns/cache-layout-mismatch.md) — KV-cache layout and dtype mismatches — source-reported
  - candidate techniques: `technique-fine-grained-quantization`, `technique-vectorized-loads`
- [`pattern-int-overflow`](../wiki/patterns/int-overflow.md) — Integer overflow in offsets, page strides and top-k bounds — source-reported
  - candidate techniques: `technique-vectorized-loads`, `technique-shared-memory-tiling`
- [`pattern-moe-routing-corruption`](../wiki/patterns/moe-routing-corruption.md) — MoE routing corruption: wrong expert ids, offsets and sorted rows — source-reported
  - candidate techniques: `technique-moe-align-barrier-sentinel`, `technique-topk-aligned-vectorization`, `technique-grouped-gemm-persistent`
- [`pattern-silent-wrong-answer`](../wiki/patterns/silent-wrong-answer.md) — Silent wrong answers: aliasing, layout and dtype traps — source-reported
  - candidate techniques: `technique-fine-grained-quantization`, `technique-vectorized-loads`, `technique-shared-memory-tiling`
- [`pattern-vector-access-boundary-fault`](../wiki/patterns/vector-access-boundary-fault.md) — Vector access boundary faults: alignment, tails and ticket bounds — source-reported
  - candidate techniques: `technique-topk-aligned-vectorization`, `technique-moe-align-barrier-sentinel`, `technique-vectorized-loads`
- [`pattern-wave64-partial-mask`](../wiki/patterns/wave64-partial-mask.md) — Wave-64 partial masks, padded lanes and sentinel values — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-occupancy-tuning`, `technique-vectorized-loads`

## numerical-mismatch

- [`pattern-arch-gated-kernel`](../wiki/patterns/arch-gated-kernel.md) — Architecture-gated kernels and MACA refusals — source-reported
  - candidate techniques: `technique-occupancy-tuning`, `technique-async-copy-maca`, `technique-persistent-kernels`
- [`pattern-attention-merge-empty-state`](../wiki/patterns/attention-merge-empty-state.md) — Attention state merge — source-reported
  - candidate techniques: `technique-stride-and-empty-state-contract`, `technique-wave-reduction`
- [`pattern-build-reproducibility`](../wiki/patterns/build-reproducibility.md) — Compiler build reproducibility and benchmark provenance — source-reported
  - candidate techniques: `lang-mxcc`
- [`pattern-cache-layout-mismatch`](../wiki/patterns/cache-layout-mismatch.md) — KV-cache layout and dtype mismatches — source-reported
  - candidate techniques: `technique-fine-grained-quantization`, `technique-vectorized-loads`
- [`pattern-int-overflow`](../wiki/patterns/int-overflow.md) — Integer overflow in offsets, page strides and top-k bounds — source-reported
  - candidate techniques: `technique-vectorized-loads`, `technique-shared-memory-tiling`
- [`pattern-moe-routing-corruption`](../wiki/patterns/moe-routing-corruption.md) — MoE routing corruption: wrong expert ids, offsets and sorted rows — source-reported
  - candidate techniques: `technique-moe-align-barrier-sentinel`, `technique-topk-aligned-vectorization`, `technique-grouped-gemm-persistent`
- [`pattern-op-schema-drift`](../wiki/patterns/op-schema-drift.md) — Operator schema drift between wheel, HEAD and framework — source-reported
  - candidate techniques: `technique-fine-grained-quantization`
- [`pattern-reduction-bottleneck`](../wiki/patterns/reduction-bottleneck.md) — Reduction bottlenecks (shuffle, shared partials, atomics) — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-vectorized-loads`, `technique-thread-coarsening`, `technique-shared-memory-tiling`, `technique-persistent-kernels`, `technique-epilogue-fusion`
- [`pattern-silent-no-launch`](../wiki/patterns/silent-no-launch.md) — Silent no-launch and no-op paths — source-reported
  - candidate techniques: `technique-persistent-kernels`, `technique-split-k`, `technique-async-copy-maca`
- [`pattern-silent-wrong-answer`](../wiki/patterns/silent-wrong-answer.md) — Silent wrong answers: aliasing, layout and dtype traps — source-reported
  - candidate techniques: `technique-fine-grained-quantization`, `technique-vectorized-loads`, `technique-shared-memory-tiling`
- [`pattern-split-k-accumulation-drift`](../wiki/patterns/split-k-accumulation-drift.md) — Split-K accumulation drift: uninitialized or double-counted output — source-reported
  - candidate techniques: `technique-split-k`, `technique-fine-grained-quantization`
- [`pattern-strided-layout-misread`](../wiki/patterns/strided-layout-misread.md) — Strided-view misread: shape arithmetic on a non-contiguous tensor — source-reported
  - candidate techniques: `technique-stride-and-empty-state-contract`, `technique-vectorized-loads`
- [`pattern-vector-access-boundary-fault`](../wiki/patterns/vector-access-boundary-fault.md) — Vector access boundary faults: alignment, tails and ticket bounds — source-reported
  - candidate techniques: `technique-topk-aligned-vectorization`, `technique-moe-align-barrier-sentinel`, `technique-vectorized-loads`
- [`pattern-warp-lane-assumption`](../wiki/patterns/warp-lane-assumption.md) — 32-lane warp assumptions in hand-written reductions and scans — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-host-device-geometry-parity`
- [`pattern-wave64-partial-mask`](../wiki/patterns/wave64-partial-mask.md) — Wave-64 partial masks, padded lanes and sentinel values — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-occupancy-tuning`, `technique-vectorized-loads`

## pipeline-stalls

- [`pattern-low-occupancy`](../wiki/patterns/low-occupancy.md) — Low occupancy and latency hiding — source-reported
  - candidate techniques: `technique-occupancy-tuning`, `technique-thread-coarsening`, `technique-persistent-kernels`, `technique-split-k`, `technique-shared-memory-tiling`, `technique-vectorized-loads`
- [`pattern-pipeline-stalls`](../wiki/patterns/pipeline-stalls.md) — Pipeline stalls and GVM/BSM congestion — source-reported
  - candidate techniques: `technique-double-buffering`, `technique-async-copy-maca`, `technique-shared-memory-tiling`, `technique-swizzling`, `technique-persistent-kernels`, `technique-ping-pong-scheduling`

## precision-loss

- [`pattern-cache-layout-mismatch`](../wiki/patterns/cache-layout-mismatch.md) — KV-cache layout and dtype mismatches — source-reported
  - candidate techniques: `technique-fine-grained-quantization`, `technique-vectorized-loads`
- [`pattern-silent-wrong-answer`](../wiki/patterns/silent-wrong-answer.md) — Silent wrong answers: aliasing, layout and dtype traps — source-reported
  - candidate techniques: `technique-fine-grained-quantization`, `technique-vectorized-loads`, `technique-shared-memory-tiling`
- [`pattern-split-k-accumulation-drift`](../wiki/patterns/split-k-accumulation-drift.md) — Split-K accumulation drift: uninitialized or double-counted output — source-reported
  - candidate techniques: `technique-split-k`, `technique-fine-grained-quantization`
- [`pattern-strided-layout-misread`](../wiki/patterns/strided-layout-misread.md) — Strided-view misread: shape arithmetic on a non-contiguous tensor — source-reported
  - candidate techniques: `technique-stride-and-empty-state-contract`, `technique-vectorized-loads`
- [`pattern-warp-lane-assumption`](../wiki/patterns/warp-lane-assumption.md) — 32-lane warp assumptions in hand-written reductions and scans — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-host-device-geometry-parity`

## reduction-bottleneck

- [`pattern-atomic-contention`](../wiki/patterns/atomic-contention.md) — Atomic contention and emulated atomics — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-split-k`, `technique-epilogue-fusion`, `technique-persistent-kernels`, `technique-thread-coarsening`, `technique-load-balancing`
- [`pattern-reduction-bottleneck`](../wiki/patterns/reduction-bottleneck.md) — Reduction bottlenecks (shuffle, shared partials, atomics) — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-vectorized-loads`, `technique-thread-coarsening`, `technique-shared-memory-tiling`, `technique-persistent-kernels`, `technique-epilogue-fusion`

## register-pressure

- [`pattern-register-pressure`](../wiki/patterns/register-pressure.md) — Register pressure, spills and private memory — source-reported
  - candidate techniques: `technique-thread-coarsening`, `technique-occupancy-tuning`, `technique-vectorized-loads`, `technique-split-k`, `technique-double-buffering`, `technique-epilogue-fusion`

## runtime-error

- [`pattern-arch-gated-kernel`](../wiki/patterns/arch-gated-kernel.md) — Architecture-gated kernels and MACA refusals — source-reported
  - candidate techniques: `technique-occupancy-tuning`, `technique-async-copy-maca`, `technique-persistent-kernels`
- [`pattern-int-overflow`](../wiki/patterns/int-overflow.md) — Integer overflow in offsets, page strides and top-k bounds — source-reported
  - candidate techniques: `technique-vectorized-loads`, `technique-shared-memory-tiling`
- [`pattern-moe-routing-corruption`](../wiki/patterns/moe-routing-corruption.md) — MoE routing corruption: wrong expert ids, offsets and sorted rows — source-reported
  - candidate techniques: `technique-moe-align-barrier-sentinel`, `technique-topk-aligned-vectorization`, `technique-grouped-gemm-persistent`
- [`pattern-op-schema-drift`](../wiki/patterns/op-schema-drift.md) — Operator schema drift between wheel, HEAD and framework — source-reported
  - candidate techniques: `technique-fine-grained-quantization`
- [`pattern-silent-no-launch`](../wiki/patterns/silent-no-launch.md) — Silent no-launch and no-op paths — source-reported
  - candidate techniques: `technique-persistent-kernels`, `technique-split-k`, `technique-async-copy-maca`
- [`pattern-vector-access-boundary-fault`](../wiki/patterns/vector-access-boundary-fault.md) — Vector access boundary faults: alignment, tails and ticket bounds — source-reported
  - candidate techniques: `technique-topk-aligned-vectorization`, `technique-moe-align-barrier-sentinel`, `technique-vectorized-loads`
- [`pattern-wave64-partial-mask`](../wiki/patterns/wave64-partial-mask.md) — Wave-64 partial masks, padded lanes and sentinel values — source-reported
  - candidate techniques: `technique-wave-reduction`, `technique-occupancy-tuning`, `technique-vectorized-loads`

## shared-memory-pressure

- [`pattern-shared-memory-pressure`](../wiki/patterns/shared-memory-pressure.md) — Shared-memory pressure and BSM limits — source-reported
  - candidate techniques: `technique-shared-memory-tiling`, `technique-swizzling`, `technique-double-buffering`, `technique-async-copy-maca`, `technique-split-k`, `technique-epilogue-fusion`

## slow-small-shape

- [`pattern-compute-bound`](../wiki/patterns/compute-bound.md) — Compute-bound kernels (GEMM roofline and MMA utilization) — source-reported
  - candidate techniques: `technique-shared-memory-tiling`, `technique-double-buffering`, `technique-swizzling`, `technique-async-copy-maca`, `technique-split-k`, `technique-epilogue-fusion`, `technique-fine-grained-quantization`, `technique-persistent-kernels`
- [`pattern-launch-bound`](../wiki/patterns/launch-bound.md) — Launch-bound workloads and small-kernel overhead — source-reported
  - candidate techniques: `technique-persistent-kernels`, `technique-epilogue-fusion`, `technique-thread-coarsening`, `technique-grouped-gemm-persistent`, `technique-ping-pong-scheduling`, `technique-load-balancing`
- [`pattern-moe-expert-imbalance`](../wiki/patterns/moe-expert-imbalance.md) — MoE expert imbalance, padding and kernel-M — source-reported
  - candidate techniques: `technique-grouped-gemm-persistent`, `technique-load-balancing`, `technique-persistent-kernels`, `technique-split-k`, `technique-tail-effect`, `technique-fine-grained-quantization`, `technique-epilogue-fusion`
- [`pattern-wave-tail`](../wiki/patterns/wave-tail.md) — Wave tail and grid quantization — source-reported
  - candidate techniques: `technique-tail-effect`, `technique-split-k`, `technique-persistent-kernels`, `technique-load-balancing`, `technique-thread-coarsening`, `technique-grouped-gemm-persistent`

## uncoalesced-access

- [`pattern-memory-bound`](../wiki/patterns/memory-bound.md) — Memory-bound kernels (HBM/L2 saturation) — source-reported
  - candidate techniques: `technique-vectorized-loads`, `technique-thread-coarsening`, `technique-shared-memory-tiling`, `technique-double-buffering`, `technique-persistent-kernels`, `technique-epilogue-fusion`, `technique-fine-grained-quantization`

## wave-tail

- [`pattern-moe-expert-imbalance`](../wiki/patterns/moe-expert-imbalance.md) — MoE expert imbalance, padding and kernel-M — source-reported
  - candidate techniques: `technique-grouped-gemm-persistent`, `technique-load-balancing`, `technique-persistent-kernels`, `technique-split-k`, `technique-tail-effect`, `technique-fine-grained-quantization`, `technique-epilogue-fusion`
- [`pattern-wave-tail`](../wiki/patterns/wave-tail.md) — Wave tail and grid quantization — source-reported
  - candidate techniques: `technique-tail-effect`, `technique-split-k`, `technique-persistent-kernels`, `technique-load-balancing`, `technique-thread-coarsening`, `technique-grouped-gemm-persistent`
