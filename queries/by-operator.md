<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By operator

## bias-dropout

- `elementwise-bias-dropout` [kernel-elementwise](../wiki/kernels/elementwise.md)
  - Variants: `elem-mcoplib-fused-bias-dropout`, `elem-tileops-add`, `elem-tileops-dropout`

## conv2d

- `conv2d-direct-nchw-3x3` [kernel-stencil-conv](../wiki/kernels/stencil-conv.md)

## cumprod

- `cumprod-row-fp32` [kernel-reduction-scan](../wiki/kernels/reduction-scan.md)
- [`template-standalone-row-ops`](../wiki/templates/operator-template-standalone-row-ops.md) — Standalone masked softmax and inclusive cumprod

## gemm

- `gemm-standalone-row-bf16` [kernel-dense-gemm](../wiki/kernels/dense-gemm.md)
- [`template-standalone-bf16-training`](../wiki/templates/operator-template-standalone-bf16-training.md) — Standalone tiled BF16 GEMM and RMSNorm backward

## grouped-gemm

- `grouped-gemm-contiguous` [kernel-grouped-gemm](../wiki/kernels/grouped-gemm.md)
  - Variants: `grouped-mcoplib-mctlass-int8`, `grouped-mctlass-device`, `grouped-tileops-general`, `grouped-mcflashinfer-segment`

## indexer-norm-rope

- `layernorm-k-rope` [kernel-layernorm](../wiki/kernels/layernorm.md)
  - Variants: `layernorm-mcoplib-indexer-k`

## layernorm

- `layernorm` [kernel-layernorm](../wiki/kernels/layernorm.md)
  - Variants: `layernorm-tileops-fragment`, `layernorm-tileops-warp-row`, `layernorm-flashattn-csrc`

## layernorm-ada

- `layernorm-ada` [kernel-layernorm](../wiki/kernels/layernorm.md)
  - Variants: `layernorm-tileops-ada`

## layernorm-backward

- `layernorm-backward` [kernel-layernorm](../wiki/kernels/layernorm.md)
  - Variants: `layernorm-flashattn-csrc`

## layernorm-fused-add

- `layernorm-fused-add` [kernel-layernorm](../wiki/kernels/layernorm.md)
  - Variants: `layernorm-tileops-fused-add-fragment`, `layernorm-tileops-fused-add-held`, `layernorm-flashattn-csrc`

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

## segmented-scan

- `scan-single-segment` [kernel-reduction-scan](../wiki/kernels/reduction-scan.md)
  - Variants: `scan-tileops-segmented-c500`, `scan-tileops-pre-segment`
- `scan-multi-segment` [kernel-reduction-scan](../wiki/kernels/reduction-scan.md)
  - Variants: `scan-tileops-segmented-c500`, `scan-tileops-pre-segment`

## transpose

- `transpose-2d-bf16` [kernel-transpose](../wiki/kernels/transpose.md)

## vector-add

- `elementwise-vector-add` [kernel-elementwise](../wiki/kernels/elementwise.md)
  - Variants: `elem-mcoplib-fused-bias-dropout`, `elem-tileops-add`
