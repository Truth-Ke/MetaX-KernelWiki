<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By language / DSL

## Language guides

- [`lang-cuda-cpp-maca`](../wiki/languages/cuda-cpp-maca.md) — CUDA-compatible C++ on MACA — verified
- [`lang-mctlass`](../wiki/languages/mctlass.md) — mcTlass C++ template model — verified
- [`lang-mctriton`](../wiki/languages/mctriton.md) — mcTriton on MACA — verified
- [`lang-mxcc`](../wiki/languages/mxcc.md) — mxcc compiler and MACA targets — verified
- [`lang-tilelang-maca`](../wiki/languages/tilelang-maca.md) — TileLang on MACA — verified

## cuda-cpp

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) — source-reported
- [`kernel-flash-attention`](../wiki/kernels/flash-attention.md) — FlashAttention-2 forward and backward on MACA — source-reported
- [`kernel-flashmla`](../wiki/kernels/flashmla.md) — FlashMLA and MLA decode on MACA — source-reported
- [`kernel-gather-scatter`](../wiki/kernels/gather-scatter.md) — Row gather and standalone scatter-add — source-reported
- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA — source-reported
- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA — source-reported
- [`kernel-linear-attention`](../wiki/kernels/linear-attention.md) — Linear attention (DeltaNet, GDN, KDA, GLA) on MACA — source-reported
- [`kernel-mctlass-integration`](../wiki/kernels/mctlass-integration.md) — mcTlass consumer integration and reachability — source-reported
- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA — source-reported
- [`kernel-paged-attention`](../wiki/kernels/paged-attention.md) — Paged attention (decode and prefill) on MACA — source-reported
- [`kernel-quantization`](../wiki/kernels/quantization.md) — Quantization and low-precision GEMM on MACA — source-reported
- [`kernel-rmsnorm`](../wiki/kernels/rmsnorm.md) — RMSNorm and fused-add RMSNorm on MACA — source-reported
- [`kernel-rope`](../wiki/kernels/rope.md) — Rotary Position Embedding (RoPE) on MACA — source-reported
- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA — inferred
- [`kernel-stencil-conv`](../wiki/kernels/stencil-conv.md) — Standalone direct Conv2d stencil — source-reported
- [`kernel-transpose`](../wiki/kernels/transpose.md) — Standalone tiled 2D transpose — source-reported

## mctlass-cpp

- [`api-mctlass-arch-mma`](../wiki/api/mctlass-arch-mma.md) — mcTlass arch MMA and MACA builtins — verified
- [`api-mctlass-authoring-guide`](../wiki/api/mctlass-authoring-guide.md) — mcTlass operator authoring guide — verified
- [`api-mctlass-conv`](../wiki/api/mctlass-conv.md) — mcTlass convolution (Conv2d / Conv3d implicit GEMM) — verified
- [`api-mctlass-cute-layer`](../wiki/api/mctlass-cute-layer.md) — mcTlass vendored CuTe layer — verified
- [`api-mctlass-default-gemm`](../wiki/api/mctlass-default-gemm.md) — mcTlass DefaultGemm selection — verified
- [`api-mctlass-device-gemm`](../wiki/api/mctlass-device-gemm.md) — mcTlass device GEMM — verified
- [`api-mctlass-epilogue`](../wiki/api/mctlass-epilogue.md) — mcTlass epilogue — verified
- [`api-mctlass-ex-contiguous-grouped-gemm`](../wiki/api/mctlass-ex-contiguous-grouped-gemm.md) — MCTlassEx contiguous grouped GEMM — verified
- [`api-mctlass-ex-fused-moe`](../wiki/api/mctlass-ex-fused-moe.md) — MCTlassEx fused MoE GEMM — verified
- [`api-mctlass-ex-linear-combination-scale`](../wiki/api/mctlass-ex-linear-combination-scale.md) — MacaLinearCombinationScale epilogue — verified
- [`api-mctlass-ex-masked-grouped-gemm`](../wiki/api/mctlass-ex-masked-grouped-gemm.md) — MCTlassEx masked grouped GEMM — verified
- [`api-mctlass-example-dense-gemm`](../wiki/api/mctlass-example-dense-gemm.md) — mcTlass dense GEMM example (C500, FP16/BF16) — verified
- [`api-mctlass-gemm-kernel-catalog`](../wiki/api/mctlass-gemm-kernel-catalog.md) — mcTlass GEMM kernel-class catalog — source-reported
- [`api-mctlass-layout`](../wiki/api/mctlass-layout.md) — mcTlass tensor-op layouts — verified
- [`api-mctlass-multistage`](../wiki/api/mctlass-multistage.md) — mcTlass multistage and MACA async copy — verified
- [`api-mctlass-public-core`](../wiki/api/mctlass-public-core.md) — mcTlass public core utilities — verified
- [`api-mctlass-public-transform`](../wiki/api/mctlass-public-transform.md) — mcTlass transform iterators and thread maps — verified
- [`api-mctlass-reduction`](../wiki/api/mctlass-reduction.md) — mcTlass reduction (TensorReduction, ReduceSplitK, thread/CTA reductions) — verified
- [`api-mctlass-threadblock-catalog`](../wiki/api/mctlass-threadblock-catalog.md) — mcTlass threadblock operator catalog — verified
- [`api-mctlass-threadblock-mma`](../wiki/api/mctlass-threadblock-mma.md) — mcTlass threadblock MMA mainloop — verified
- [`api-mctlass-warp-mma`](../wiki/api/mctlass-warp-mma.md) — mcTlass warp MMA — verified
- [`api-mctlass-warp-policy-catalog`](../wiki/api/mctlass-warp-policy-catalog.md) — mcTlass warp MMA policy and conversion catalog — verified
- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) — source-reported
- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA — source-reported
- [`kernel-mctlass-integration`](../wiki/kernels/mctlass-integration.md) — mcTlass consumer integration and reachability — source-reported
- [`kernel-quantization`](../wiki/kernels/quantization.md) — Quantization and low-precision GEMM on MACA — source-reported

## python

- [`api-mctlass-authoring-guide`](../wiki/api/mctlass-authoring-guide.md) — mcTlass operator authoring guide — verified
- [`api-mctlass-ex-contiguous-grouped-gemm`](../wiki/api/mctlass-ex-contiguous-grouped-gemm.md) — MCTlassEx contiguous grouped GEMM — verified
- [`api-mctlass-ex-fused-moe`](../wiki/api/mctlass-ex-fused-moe.md) — MCTlassEx fused MoE GEMM — verified
- [`api-mctlass-ex-hc-prenorm-gemm`](../wiki/api/mctlass-ex-hc-prenorm-gemm.md) — MCTlassEx HC prenorm GEMM — source-reported
- [`api-mctlass-ex-masked-grouped-gemm`](../wiki/api/mctlass-ex-masked-grouped-gemm.md) — MCTlassEx masked grouped GEMM — verified
- [`api-mctlass-ex-scaled-gemm`](../wiki/api/mctlass-ex-scaled-gemm.md) — MCTlassEx ScaledGEMM — verified
- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) — source-reported
- [`kernel-mctlass-integration`](../wiki/kernels/mctlass-integration.md) — mcTlass consumer integration and reachability — source-reported

## tilelang

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) — source-reported
- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA — source-reported
- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA — source-reported
- [`kernel-linear-attention`](../wiki/kernels/linear-attention.md) — Linear attention (DeltaNet, GDN, KDA, GLA) on MACA — source-reported
- [`kernel-mctlass-integration`](../wiki/kernels/mctlass-integration.md) — mcTlass consumer integration and reachability — source-reported
- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA — source-reported
- [`kernel-paged-attention`](../wiki/kernels/paged-attention.md) — Paged attention (decode and prefill) on MACA — source-reported
- [`kernel-quantization`](../wiki/kernels/quantization.md) — Quantization and low-precision GEMM on MACA — source-reported
- [`kernel-reduction-scan`](../wiki/kernels/reduction-scan.md) — Cumulative scan (cumsum/cumprod) on TileOPs-MACA — source-reported
- [`kernel-rmsnorm`](../wiki/kernels/rmsnorm.md) — RMSNorm and fused-add RMSNorm on MACA — source-reported
- [`kernel-rope`](../wiki/kernels/rope.md) — Rotary Position Embedding (RoPE) on MACA — source-reported
- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA — inferred

## triton

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) — source-reported
- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA — inferred
