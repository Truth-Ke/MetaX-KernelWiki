---
id: technique-vpt-row-norm-softmax-dispatch
title: PPL/Torch row norm and softmax dispatch (VPT, BlockDoubleReduce, dim=49)
type: technique
chips: [c500]
tags: [maca, normalization, layernorm, rmsnorm, softmax, reduction, wave-reduction, optimization-guide]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The target row length N or softmax dim is known on the host; the multi-version dispatch thresholds are being adapted to the target resources."
  - "VPT semantics are identified as row-VPT (softmax) or reduction-VPT (LayerNorm)."
related:
  - technique-row-wise-norm-softmax-specialization
  - technique-ppl-thread-coarsening-patterns
  - kernel-layernorm
  - kernel-rmsnorm
  - technique-thread-coarsening
  - pattern-reduction-bottleneck
sources:
  - doc-metax-kernelopt-wiki-torch-pages
  - doc-metax-kernelopt-wiki-operator-notes
evidence_basis: "Local PPL/Torch normalization and softmax Markdown pages with inline excerpts; no PPL/Torch .cuh/.cu source files, compile, test, or measured timing."
---

# PPL/Torch row norm and softmax dispatch

Implementation-specific counterpart to
`technique-row-wise-norm-softmax-specialization`: PPL/Torch kernel names,
host thresholds, and 64-lane load arithmetic from the local source notes.

## PPL LayerNorm / FusedAddLayerNorm

`operator-normalization.md:9-165`:

- **LayerNorm (5 kernels).** `LayernormForward_fp16_Mutiples_VPT` uses
  `idx = normalize_shape*blockIdx.x + threadIdx.x*VPT`; each thread loads VPT
  halves into `inputLocal[VPT]`, accumulates `loc.x = sum(x)` and
  `loc.y = sum(x^2)` in one loop, then calls
  `BlockDoubleReduceSum<float>(loc.x, loc.y)`. It computes
  `mu = loc.x / normalize_shape` and
  `rsigma = rsqrt(loc.y / normalize_shape - mu*mu + eps)`, then applies
  gamma/beta to VPT elements and writes out. `LayernormForward_int8` also
  exists.
- **FusedAddLayerNorm (15 kernels).**
  `ppl_cukernel_fused_add_layernorm_fp16_double_output_multiple_VPT` fuses Add
  and LayerNorm into two outputs (normalized + residual): add inputs in
  registers, compute mean/variance, normalize, and output `residual=sum`;
  the source says this avoids writing the intermediate `input_0 + input_1` to
  global memory. Variants include `double_output_broadcast_multiple_VPT` and
  other fp16/VPT/broadcast combinations. The code excerpt for the main path is
  mostly commented pseudocode (`:79-82`), so synchronization and boundaries
  cannot be reconstructed from it.
- **GroupNorm / InstanceNorm (10 kernels).** Fuse optional ReLU/Swish;
  `instancenorm_fusion`, `instancenorm_cache_fusion_nhwc16_opt_align`, etc.,
  use shared memory, uint64 vectorization, and DivModFast.

## PPL Softmax

`operator-softmax.md:17-133`:

- **Three-step algorithm:** max reduction, `exp(x - max)` and sum, divide by
  sum. `SoftmaxThreadImpl_opt` uses `float2` I/O, `outer_stride`, and
  `num_per_batch`; per-thread arrays are `val[VPT*reduce_size]`,
  `max_val_t[VPT]`, `sum_val_t[VPT]`.
- **VPT meaning:** outer `j < VPT` indexes VPT independent `outer_line`
  instances (each with its own max/sum); inner `i < reduce_size` strides by
  `outer_stride`. The source example computes `outer_line = tid %
  outer_stride` and `outer_batch = tid / outer_stride` with ordinary
  division/modulo (`:24-43`). Excerpt `:40`'s `copy_convert<VPT>` is repeated
  inside the `j` loop and `index` ignores `j`; the destination
  `&val[i * VPT]` is the VPT-element block base, and adding `+j` would
  overflow. Treat the excerpt as an index/loop inconsistency.
- **Torch softmax (15 kernels):** `dim=32/49/64/128` specializations (float32
  or half/bhalf), arbitrary-dimension double `softmax_warp_forward_double`,
  warp softmax with one instance per warp and per-dimension lane loads,
  persistent softmax for large batches, and backward kernels
  (`cunn_SpatialSoftMaxBackward`, `softmax_backward_*`).

## Torch LayerNorm host dispatch and persistent softmax

`torch-normalization-softmax.md:9-125`:

**LayerNorm (12 kernels) host order:**

1. `N <= 256` -> `vectorized_layer_norm_kernel_opt_fp_256`
2. mean/rstd outputs not needed -> `vectorized_layer_norm_kernel_opt_discard`
3. `N < 1024` -> `vectorized_layer_norm_kernel_opt_wave1`
4. otherwise -> `vectorized_layer_norm_kernel_opt` (general multi-wave for
   `N >= 1024`)

`wave1` covers the whole row in one CTA when `N < 1024`: no multi-block sync,
no global intermediate statistics, reduction in registers. `pass1` is the
first pass of the two-pass mean/variance algorithm. Backward has `grad_input`
and a `grad_input_kernel_fp_256` for `N <= 256`.

- **GroupNorm (5 kernels):**
  `block40960VectorizedRowwiseMomentsCUDAKernel` (block 40960) and
  `block512VectorizedRowwiseMomentsCUDAKernel` (block 512), both row-wise
  statistics, plus backward variants.
- **BatchNorm backward (6 kernels):** channels-last, Half specialization,
  float accumulation
  (`batch_norm_backward_reduce_channels_last_kernel_opt<ELEMENTS_PER_ITER,
  at::Half, float, float>`).
- **Persistent Softmax (9 kernels):** specialized for `dim=32/49/64/128`.
  `softmax_warp_forward_dim_49_half_bhalf` uses `WARP_SIZE=64`,
  `WARP_ITERATIONS=2`, `WARP_BATCH=2`; load split solves `x + y = 32`,
  `x*2 + y*1 = 49` -> `x=17, y=15`: in each 32-thread half-warp, 17 threads
  read two elements and 15 read one, while the 64-lane warp handles two batches
  at once. `softmax_warp_forward_double` takes `element_count` and optional
  `const bool* mask = nullptr`.
- **SoftMax.cu / SoftMax.cuh (6 kernels):**
  `cunn_SpatialSoftMaxForward`, `cunn_SpatialSoftMaxBackward`,
  `host_softmax_backward`, using shared memory and uint64 vectorization.

## Evidence boundary and excerpt defects

- Sources are Markdown pages and code excerpts; the PPL/Torch `.cuh`/`.cu`
  implementation files are not in the local workspace. No compile, test, or
  timing data exists. The `dim=49` `17x2+15x1` split is a source-level
  allocation scheme, not a measurement.
- **VPT semantics differ:** softmax VPT holds VPT independent outer rows;
  LayerNorm VPT holds VPT reduction-dimension elements. Both change registers
  and per-thread work but target different parallel axes; do not mix them.
- Excerpt defects: softmax `:40` repeats `copy_convert<VPT>` in the `j` loop
  with `index` independent of `j` (destination `&val[i * VPT]` must not get
  `+j`); FusedAddLayerNorm is pseudocode; several templates are excerpts.
  Recheck complete implementations before reuse.
