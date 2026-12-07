<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By operator

## conv2d

- `conv2d-direct-nchw-3x3` [kernel-stencil-conv](../wiki/kernels/stencil-conv.md)
- [`template-standalone-stencil-conv`](../wiki/templates/operator-template-standalone-stencil-conv.md) — Standalone FP32 NCHW 3x3 cross-correlation

## cumprod

- `cumprod-row-fp32` [kernel-reduction-scan](../wiki/kernels/reduction-scan.md)
- [`template-standalone-row-ops`](../wiki/templates/operator-template-standalone-row-ops.md) — Standalone masked softmax and inclusive cumprod

## decode-attention

- [`template-standalone-decode-attention`](../wiki/templates/operator-template-standalone-decode-attention.md) — Standalone BF16 grouped split-KV decode with a contiguous KV cache

## gemm

- `gemm-standalone-row-bf16` [kernel-dense-gemm](../wiki/kernels/dense-gemm.md)
- [`template-standalone-bf16-training`](../wiki/templates/operator-template-standalone-bf16-training.md) — Standalone tiled BF16 GEMM and RMSNorm backward

## grouped-gemm

- `grouped-gemm-contiguous` [kernel-grouped-gemm](../wiki/kernels/grouped-gemm.md)
  - Variants: `grouped-mcoplib-mctlass-int8`, `grouped-mctlass-device`, `grouped-tileops-general`, `grouped-mcflashinfer-segment`

## masked-grouped-gemm

- `masked-grouped-gemm-api` [api-mctlass-ex-masked-grouped-gemm](../wiki/api/mctlass-ex-masked-grouped-gemm.md)
- `masked-grouped-gemm` [kernel-grouped-gemm](../wiki/kernels/grouped-gemm.md)
  - Variants: `grouped-mcoplib-tn-config`

## masked-softmax

- `masked-softmax-row-fp32` [template-kernel-archetypes](../wiki/templates/kernel-archetypes.md)
- [`template-standalone-row-ops`](../wiki/templates/operator-template-standalone-row-ops.md) — Standalone masked softmax and inclusive cumprod

## qk-rmsnorm

- `rmsnorm-qk-per-head` [kernel-rmsnorm](../wiki/kernels/rmsnorm.md)
  - Variants: `rmsnorm-mcoplib-qk`

## rmsnorm

- `rmsnorm-textbook` [kernel-rmsnorm](../wiki/kernels/rmsnorm.md)
  - Variants: `rmsnorm-mcoplib-default-op`, `rmsnorm-mcoplib-vllm-c`, `rmsnorm-tileops-tilelang`, `rmsnorm-mcflashinfer`

## rmsnorm-backward

- `rmsnorm-backward` [kernel-rmsnorm](../wiki/kernels/rmsnorm.md)
- [`template-standalone-bf16-training`](../wiki/templates/operator-template-standalone-bf16-training.md) — Standalone tiled BF16 GEMM and RMSNorm backward

## rmsnorm-fused-add

- `rmsnorm-fused-add` [kernel-rmsnorm](../wiki/kernels/rmsnorm.md)
  - Variants: `rmsnorm-mcoplib-default-op`, `rmsnorm-mcoplib-vllm-c`, `rmsnorm-mcflashinfer`

## scaled-gemm-w8a8

- `scaled-gemm-w8a8-dense` [api-mctlass-ex-scaled-gemm](../wiki/api/mctlass-ex-scaled-gemm.md)

## scatter-add

- `scatter-add-rows-fp32` [kernel-gather-scatter](../wiki/kernels/gather-scatter.md)
- [`template-standalone-scatter-add`](../wiki/templates/operator-template-standalone-scatter-add.md) — Standalone FP32 scatter-add with repeated int32 indices

## segmented-scan

- `scan-single-segment` [kernel-reduction-scan](../wiki/kernels/reduction-scan.md)
  - Variants: `scan-tileops-segmented-c500`, `scan-tileops-pre-segment`
- `scan-multi-segment` [kernel-reduction-scan](../wiki/kernels/reduction-scan.md)
  - Variants: `scan-tileops-segmented-c500`, `scan-tileops-pre-segment`

## swiglu

- [`template-standalone-swiglu`](../wiki/templates/operator-template-standalone-swiglu.md) — Standalone BF16 SwiGLU, aligned vec8 fast SiLU

## transpose

- `transpose-2d-bf16` [kernel-transpose](../wiki/kernels/transpose.md)
