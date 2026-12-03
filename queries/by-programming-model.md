<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By programming model

Three primary routes plus the CUDA-compatible C++ fallback. Do not translate low-level details across routes.

## mctlass-base

- [`api-mctlass-arch-mma`](../wiki/api/mctlass-arch-mma.md) — mcTlass arch MMA and MACA builtins
- [`api-mctlass-authoring-guide`](../wiki/api/mctlass-authoring-guide.md) — mcTlass operator authoring guide
- [`api-mctlass-conv`](../wiki/api/mctlass-conv.md) — mcTlass convolution (Conv2d / Conv3d implicit GEMM)
- [`api-mctlass-cute-layer`](../wiki/api/mctlass-cute-layer.md) — mcTlass vendored CuTe layer
- [`api-mctlass-default-gemm`](../wiki/api/mctlass-default-gemm.md) — mcTlass DefaultGemm selection
- [`api-mctlass-device-gemm`](../wiki/api/mctlass-device-gemm.md) — mcTlass device GEMM
- [`api-mctlass-epilogue`](../wiki/api/mctlass-epilogue.md) — mcTlass epilogue
- [`api-mctlass-example-dense-gemm`](../wiki/api/mctlass-example-dense-gemm.md) — mcTlass dense GEMM example (C500, FP16/BF16)
- [`api-mctlass-gemm-kernel-catalog`](../wiki/api/mctlass-gemm-kernel-catalog.md) — mcTlass GEMM kernel-class catalog
- [`api-mctlass-layout`](../wiki/api/mctlass-layout.md) — mcTlass tensor-op layouts
- [`api-mctlass-multistage`](../wiki/api/mctlass-multistage.md) — mcTlass multistage and MACA async copy
- [`api-mctlass-public-core`](../wiki/api/mctlass-public-core.md) — mcTlass public core utilities
- [`api-mctlass-public-transform`](../wiki/api/mctlass-public-transform.md) — mcTlass transform iterators and thread maps
- [`api-mctlass-reduction`](../wiki/api/mctlass-reduction.md) — mcTlass reduction (TensorReduction, ReduceSplitK, thread/CTA reductions)
- [`api-mctlass-threadblock-catalog`](../wiki/api/mctlass-threadblock-catalog.md) — mcTlass threadblock operator catalog
- [`api-mctlass-threadblock-mma`](../wiki/api/mctlass-threadblock-mma.md) — mcTlass threadblock MMA mainloop
- [`api-mctlass-warp-mma`](../wiki/api/mctlass-warp-mma.md) — mcTlass warp MMA
- [`api-mctlass-warp-policy-catalog`](../wiki/api/mctlass-warp-policy-catalog.md) — mcTlass warp MMA policy and conversion catalog
- [`lang-mctlass`](../wiki/languages/mctlass.md) — mcTlass C++ template model

## mctlass-ex

- [`api-mctlass-ex-contiguous-grouped-gemm`](../wiki/api/mctlass-ex-contiguous-grouped-gemm.md) — MCTlassEx contiguous grouped GEMM
- [`api-mctlass-ex-fused-moe`](../wiki/api/mctlass-ex-fused-moe.md) — MCTlassEx fused MoE GEMM
- [`api-mctlass-ex-hc-prenorm-gemm`](../wiki/api/mctlass-ex-hc-prenorm-gemm.md) — MCTlassEx HC prenorm GEMM
- [`api-mctlass-ex-linear-combination-scale`](../wiki/api/mctlass-ex-linear-combination-scale.md) — MacaLinearCombinationScale epilogue
- [`api-mctlass-ex-masked-grouped-gemm`](../wiki/api/mctlass-ex-masked-grouped-gemm.md) — MCTlassEx masked grouped GEMM
- [`api-mctlass-ex-scaled-gemm`](../wiki/api/mctlass-ex-scaled-gemm.md) — MCTlassEx ScaledGEMM

## tilelang-maca

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU)
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8)
- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA
- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA
- [`kernel-linear-attention`](../wiki/kernels/linear-attention.md) — Linear attention (DeltaNet, GDN, KDA, GLA) on MACA
- [`kernel-mctlass-integration`](../wiki/kernels/mctlass-integration.md) — mcTlass consumer integration and reachability
- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA
- [`kernel-paged-attention`](../wiki/kernels/paged-attention.md) — Paged attention (decode and prefill) on MACA
- [`kernel-quantization`](../wiki/kernels/quantization.md) — Quantization and low-precision GEMM on MACA
- [`kernel-reduction-scan`](../wiki/kernels/reduction-scan.md) — Cumulative scan (cumsum/cumprod) on TileOPs-MACA
- [`kernel-rmsnorm`](../wiki/kernels/rmsnorm.md) — RMSNorm and fused-add RMSNorm on MACA
- [`kernel-rope`](../wiki/kernels/rope.md) — Rotary Position Embedding (RoPE) on MACA
- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA
- [`lang-tilelang-maca`](../wiki/languages/tilelang-maca.md) — TileLang on MACA

## mctriton

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU)
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8)
- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA
- [`lang-mctriton`](../wiki/languages/mctriton.md) — mcTriton on MACA

## cuda-cpp-maca

- [`lang-cuda-cpp-maca`](../wiki/languages/cuda-cpp-maca.md) — CUDA-compatible C++ on MACA
