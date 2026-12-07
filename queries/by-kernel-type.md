<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By kernel type

## activation

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)

## attention

- [`kernel-flash-attention`](../wiki/kernels/flash-attention.md) — FlashAttention-2 forward and backward on MACA (chips: c500, c550, unknown; correctness: unverified; benchmark: unmeasured)
- [`kernel-flashmla`](../wiki/kernels/flashmla.md) — FlashMLA and MLA decode on MACA (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)
- [`kernel-paged-attention`](../wiki/kernels/paged-attention.md) — Paged attention (decode and prefill) on MACA (chips: c500, c550; correctness: unverified; benchmark: unmeasured)

## cache

- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)

## contiguous-grouped-gemm

- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)

## convolution

- [`kernel-stencil-conv`](../wiki/kernels/stencil-conv.md) — Standalone direct Conv2d stencil (chips: c500; correctness: verified; benchmark: benchmarked)

## decode

- [`kernel-flashmla`](../wiki/kernels/flashmla.md) — FlashMLA and MLA decode on MACA (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)
- [`kernel-paged-attention`](../wiki/kernels/paged-attention.md) — Paged attention (decode and prefill) on MACA (chips: c500, c550; correctness: unverified; benchmark: unmeasured)

## deltanet

- [`kernel-linear-attention`](../wiki/kernels/linear-attention.md) — Linear attention (DeltaNet, GDN, KDA, GLA) on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## dequantization

- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)
- [`kernel-quantization`](../wiki/kernels/quantization.md) — Quantization and low-precision GEMM on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## elementwise

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)
- [`kernel-elementwise`](../wiki/kernels/elementwise.md) — Streaming elementwise ops: add, bias add and dropout (chips: c500, c550; correctness: partial; benchmark: measured-unverified)

## flash-attention

- [`kernel-flash-attention`](../wiki/kernels/flash-attention.md) — FlashAttention-2 forward and backward on MACA (chips: c500, c550, unknown; correctness: unverified; benchmark: unmeasured)

## flash-mla

- [`kernel-flashmla`](../wiki/kernels/flashmla.md) — FlashMLA and MLA decode on MACA (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)

## gated-delta-net

- [`kernel-linear-attention`](../wiki/kernels/linear-attention.md) — Linear attention (DeltaNet, GDN, KDA, GLA) on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## gating

- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## gelu

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)

## gemm

- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) (chips: c500, c550, unknown; correctness: partial; benchmark: measured-unverified)
- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)
- [`kernel-mctlass-integration`](../wiki/kernels/mctlass-integration.md) — mcTlass consumer integration and reachability (chips: c500, c550; correctness: unverified; benchmark: unmeasured)
- [`kernel-quantization`](../wiki/kernels/quantization.md) — Quantization and low-precision GEMM on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## grouped-gemm

- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)
- [`kernel-mctlass-integration`](../wiki/kernels/mctlass-integration.md) — mcTlass consumer integration and reachability (chips: c500, c550; correctness: unverified; benchmark: unmeasured)
- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## kda

- [`kernel-linear-attention`](../wiki/kernels/linear-attention.md) — Linear attention (DeltaNet, GDN, KDA, GLA) on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## kv-cache

- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)

## layernorm

- [`kernel-layernorm`](../wiki/kernels/layernorm.md) — LayerNorm and fused LayerNorm on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)

## linear-attention

- [`kernel-linear-attention`](../wiki/kernels/linear-attention.md) — Linear attention (DeltaNet, GDN, KDA, GLA) on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## masked-grouped-gemm

- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)

## mla

- [`kernel-flashmla`](../wiki/kernels/flashmla.md) — FlashMLA and MLA decode on MACA (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)
- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)

## moe

- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## normalization

- [`kernel-layernorm`](../wiki/kernels/layernorm.md) — LayerNorm and fused LayerNorm on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)
- [`kernel-rmsnorm`](../wiki/kernels/rmsnorm.md) — RMSNorm and fused-add RMSNorm on MACA (chips: c500, c550, c600u; correctness: partial; benchmark: measured-unverified)

## paged-attention

- [`kernel-paged-attention`](../wiki/kernels/paged-attention.md) — Paged attention (decode and prefill) on MACA (chips: c500, c550; correctness: unverified; benchmark: unmeasured)

## positional-encoding

- [`kernel-rope`](../wiki/kernels/rope.md) — Rotary Position Embedding (RoPE) on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)

## prefill

- [`kernel-flash-attention`](../wiki/kernels/flash-attention.md) — FlashAttention-2 forward and backward on MACA (chips: c500, c550, unknown; correctness: unverified; benchmark: unmeasured)

## quantization

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)
- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)
- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)
- [`kernel-quantization`](../wiki/kernels/quantization.md) — Quantization and low-precision GEMM on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## reduction

- [`kernel-gather-scatter`](../wiki/kernels/gather-scatter.md) — Row gather and standalone scatter-add (chips: c500; correctness: verified; benchmark: benchmarked)
- [`kernel-reduction-scan`](../wiki/kernels/reduction-scan.md) — Cumulative scan (cumsum/cumprod) on TileOPs-MACA (chips: c500, c550; correctness: failed; benchmark: unmeasured)
- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)

## rmsnorm

- [`kernel-rmsnorm`](../wiki/kernels/rmsnorm.md) — RMSNorm and fused-add RMSNorm on MACA (chips: c500, c550, c600u; correctness: partial; benchmark: measured-unverified)

## rope

- [`kernel-rope`](../wiki/kernels/rope.md) — Rotary Position Embedding (RoPE) on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)

## routing

- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## sampling

- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)

## scaled-gemm

- [`kernel-quantization`](../wiki/kernels/quantization.md) — Quantization and low-precision GEMM on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)

## scan

- [`kernel-linear-attention`](../wiki/kernels/linear-attention.md) — Linear attention (DeltaNet, GDN, KDA, GLA) on MACA (chips: c500, c550, c600u, unknown; correctness: partial; benchmark: unmeasured)
- [`kernel-reduction-scan`](../wiki/kernels/reduction-scan.md) — Cumulative scan (cumsum/cumprod) on TileOPs-MACA (chips: c500, c550; correctness: failed; benchmark: unmeasured)

## silu

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)

## sparse-attention

- [`kernel-flashmla`](../wiki/kernels/flashmla.md) — FlashMLA and MLA decode on MACA (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)

## swiglu

- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) (chips: c500, c550, unknown; correctness: partial; benchmark: unmeasured)

## topk

- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)

## topp

- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA (chips: c500, c550; correctness: partial; benchmark: unmeasured)

## transpose

- [`kernel-transpose`](../wiki/kernels/transpose.md) — Standalone tiled 2D transpose (chips: c500; correctness: verified; benchmark: benchmarked)
