<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By technique

Technique → chips, confidence, reproducibility, source count.

## Asynchronous global-to-shared copy on MACA (`technique-async-copy-maca`)

- path: `wiki/techniques/async-copy-maca.md`
- chips: c500, c550, c600u
- confidence: source-reported; reproducibility: snippet
- sources: 8

## Measured dispatch and split-K cost models (`technique-dispatch-cost-model`)

- path: `wiki/techniques/dispatch-cost-model.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 3

## Multistage double buffering (`technique-double-buffering`)

- path: `wiki/techniques/double-buffering.md`
- chips: c500, c550, c600u
- confidence: source-reported; reproducibility: snippet
- sources: 8

## Elementwise fusion (`technique-elementwise-fusion`)

- path: `wiki/techniques/elementwise-fusion.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 3
- used by kernel pages: `kernel-layernorm`

## Epilogue fusion and scaled output (`technique-epilogue-fusion`)

- path: `wiki/techniques/epilogue-fusion.md`
- chips: c500, c550, c600u
- confidence: source-reported; reproducibility: snippet
- sources: 6

## Fine-grained quantization and scale layouts (`technique-fine-grained-quantization`)

- path: `wiki/techniques/fine-grained-quantization.md`
- chips: c500, c550, c600u
- confidence: source-reported; reproducibility: snippet
- sources: 6

## Persistent grouped GEMM (`technique-grouped-gemm-persistent`)

- path: `wiki/techniques/grouped-gemm-persistent.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 5

## One geometry function shared by host launch and device branch predicates (`technique-host-device-geometry-parity`)

- path: `wiki/techniques/host-device-geometry-parity.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 4

## Kernel fusion (`technique-kernel-fusion`)

- path: `wiki/techniques/kernel-fusion.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 3

## Load balancing for irregular work (`technique-load-balancing`)

- path: `wiki/techniques/load-balancing.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 4

## mcTlass optimization-to-knob map (`technique-mctlass-optimization-map`)

- path: `wiki/techniques/mctlass-optimization-map.md`
- chips: c500, c550, c600u
- confidence: source-reported; reproducibility: snippet
- sources: 6

## MoE align block sizing (`technique-moe-align-barrier-sentinel`)

- path: `wiki/techniques/moe-align-barrier-sentinel.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 3
- used by kernel pages: `kernel-moe`

## Occupancy tuning on C500 (`technique-occupancy-tuning`)

- path: `wiki/techniques/occupancy-tuning.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 5

## Persistent kernels and tile scheduling (`technique-persistent-kernels`)

- path: `wiki/techniques/persistent-kernels.md`
- chips: c500, c550, c600u
- confidence: inferred; reproducibility: snippet
- sources: 6

## Ping-pong and warp-specialized scheduling (`technique-ping-pong-scheduling`)

- path: `wiki/techniques/ping-pong-scheduling.md`
- chips: c500, c550
- confidence: inferred; reproducibility: snippet
- sources: 4

## Register budgeting and spill avoidance (`technique-register-budgeting`)

- path: `wiki/techniques/register-budgeting.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 4

## Shared-memory tiling and BSM occupancy (`technique-shared-memory-tiling`)

- path: `wiki/techniques/shared-memory-tiling.md`
- chips: c500, c550, c600u
- confidence: source-reported; reproducibility: snippet
- sources: 9
- used by kernel pages: `kernel-stencil-conv`

## Software pipelining and multistage mainloops (`technique-software-pipeline`)

- path: `wiki/techniques/software-pipeline.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 5

## Split-K and split-KV reduction (`technique-split-k`)

- path: `wiki/techniques/split-k.md`
- chips: c500, c550, c600u
- confidence: source-reported; reproducibility: snippet
- sources: 6

## Carry caller strides and handle empty states explicitly (`technique-stride-and-empty-state-contract`)

- path: `wiki/techniques/stride-and-empty-state-contract.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 3
- used by kernel pages: `kernel-rmsnorm`

## Shared-memory swizzling and LDS transpose (`technique-swizzling`)

- path: `wiki/techniques/swizzling.md`
- chips: c500, c550, c600u
- confidence: source-reported; reproducibility: snippet
- sources: 8
- used by kernel pages: `kernel-transpose`

## Tail-effect reduction (`technique-tail-effect`)

- path: `wiki/techniques/tail-effect.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 4

## Thread coarsening (`technique-thread-coarsening`)

- path: `wiki/techniques/thread-coarsening.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 4

## Aligned-middle vectorization for radix top-k, with scalar prefix/tail (`technique-topk-aligned-vectorization`)

- path: `wiki/techniques/topk-aligned-vectorization.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 4
- used by kernel pages: `kernel-sampling`

## Vectorized loads and 128 B transactions (`technique-vectorized-loads`)

- path: `wiki/techniques/vectorized-loads.md`
- chips: c500, c550, c600u
- confidence: source-reported; reproducibility: snippet
- sources: 6
- used by kernel pages: `kernel-elementwise`, `kernel-layernorm`

## Wave-filling tile selection for GEMM and attention (`technique-wave-filling-tiles`)

- path: `wiki/techniques/wave-filling-tiles.md`
- chips: c500, c550
- confidence: source-reported; reproducibility: snippet
- sources: 4

## Wave reductions with 64-lane and 16-lane shuffles: softmax and normalization (`technique-wave-reduction`)

- path: `wiki/techniques/wave-reduction.md`
- chips: c500, c550, c600u
- confidence: source-reported; reproducibility: snippet
- sources: 8
- used by kernel pages: `kernel-layernorm`, `kernel-reduction-scan`
