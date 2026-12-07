---
id: kernel-layernorm
title: LayerNorm and fused LayerNorm on MACA
type: kernel
chips: [c500, c550]
tags:
  - maca
  - metax
  - normalization
  - layernorm
  - kernel-fusion
  - elementwise-fusion
  - vectorized-loads
  - wave-reduction
  - warp-shuffle
  - occupancy-tuning
  - test
  - benchmark-suite
confidence: source-reported
reproducibility: snippet
kernel_types: [normalization, layernorm]
languages: [cuda-cpp, tilelang]
dtypes: [fp16, bf16, fp32]
related: [kernel-rmsnorm, kernel-quantization, kernel-rope, technique-wave-reduction, technique-vectorized-loads, technique-elementwise-fusion, pattern-silent-wrong-answer, hw-c500, hw-c550]
sources:
  - repo-tileops-readme
  - repo-flashattn-readme
  - repo-mcoplib-readme
  - doc-mcoplib-operator-manual
  - commit-tileops-metax-987134ed35cf
  - commit-flashattn-3251083f4baa
  - commit-flashattn-b04811c0e4c5
  - commit-mcoplib-39511c53f37e
  - exp-c500-device-query
  - sdk-maca-3-8-2-6
contracts:
  - contract_id: layernorm
    operator: layernorm
    operator_aliases: [layer-norm, layer_norm, ln]
    semantics: "y = weight * (x - mean(x, dim=-1)) / sqrt(var(x, dim=-1) + eps) + bias"
    variants:
      - layernorm-tileops-fragment
      - layernorm-tileops-warp-row
      - layernorm-flashattn-csrc
    routes: [tilelang, cuda-cpp]
    match:
      layout: row-major
      affine: optional
      fused_add: false
      mutation: none
    fields:
      mean_variance: "Mean and biased variance (correction=0) over the trailing row, accumulated in fp32. TileOPs computes a raw mean then a masked centered second pass; its fused-add kernels center on a row element before the reductions. flash-attn uses Welford statistics."
      affine: "TileOPs weight and bias are optional; flash-attn requires gamma and takes beta optionally; all are 1-D [N]."
      epsilon: "Added inside the rsqrt. TileOPs LayerNormFwdOp defaults to 1e-5; flash-attn takes the caller's epsilon."
      cast_order: "Statistics and normalization in fp32; one cast to the input dtype on store."
      layout: "Row is the last dimension; TileOPs makes the input contiguous, flash-attn requires contiguous 2-D input."
    pending: [epsilon_value, weight_dtype, cast_order, input_stride, variance_algorithm, c550_execution]
    variant_conditions:
      layernorm-tileops-fragment: "N_padded = align_up(N, 256); block/fragment body; threads 256 only when rows <= SM count and N_padded >= 8192"
      layernorm-tileops-warp-row: "N % 256 != 0, N divisible by the 16-byte vector width, N <= 1536 fp32 or <= 3840 fp16/bf16"
      layernorm-flashattn-csrc: "requires a standalone dropout_layer_norm build, which the pinned MACA package does not produce"
    boundary: "Not RMSNorm: mean subtraction is required; use kernel-rmsnorm for the no-mean contract. Not fused-add: use layernorm-fused-add when a residual is supplied. mcoplib has no standalone LayerNorm: its layernorm-named files are RMSNorm, and its only LayerNorm is fused into the indexer K path. No MACA execution is recorded."
    evidence: [repo-tileops-readme, repo-flashattn-readme, commit-tileops-metax-987134ed35cf, commit-flashattn-3251083f4baa]
  - contract_id: layernorm-fused-add
    operator: layernorm-fused-add
    operator_aliases: [fused_add_layer_norm, fused-add-layernorm, add-layernorm]
    semantics: "r = x + residual; y = weight * (r - mean(r, dim=-1)) / sqrt(var(r, dim=-1) + eps) + bias; residual_out = r"
    variants:
      - layernorm-tileops-fused-add-fragment
      - layernorm-tileops-fused-add-held
      - layernorm-flashattn-csrc
    routes: [tilelang, cuda-cpp]
    match:
      layout: row-major
      affine: true
      fused_add: true
      residual_output: true
      mutation: none
    fields:
      residual: "r is computed in the storage dtype and returned as a separate tensor; the residual input is not modified in place."
      outputs: "Two tensors: y and residual_out. TileOPs returns (y, residual_out); flash-attn returns x = r in its result vector."
      affine: "TileOPs requires weight and bias [N]; flash-attn requires gamma and takes beta optionally."
      epsilon: "TileOPs FusedAddLayerNormFwdOp defaults to 1e-6, the flash_attn layer_norm_fn convention; flash-attn takes the caller's epsilon."
    pending: [residual_dtype, residual_stride, in_place, eps_value, bias_optional, cast_order, c550_execution]
    variant_conditions:
      layernorm-tileops-fused-add-fragment: "rows the held kernel refuses; N_padded = align_up(N, 256) with host-side F.pad of both rows and both affine tensors"
      layernorm-tileops-fused-add-held: "arch < 90 runs cluster = 1; N divisible by the widest 16-byte divisor that divides the row"
      layernorm-flashattn-csrc: "dropout_add_ln_fwd with residual_ set and dropout_p = 0; not built by the pinned MACA package"
    boundary: "residual_out is a new tensor; neither implementation performs the in-place residual update of fused_add_rms_norm. Not RMSNorm; use kernel-rmsnorm for the fused-add RMS contract. No MACA execution is recorded."
    evidence: [commit-tileops-metax-987134ed35cf, repo-tileops-readme, repo-flashattn-readme]
  - contract_id: layernorm-ada
    operator: layernorm-ada
    operator_aliases: [ada-layernorm, adaln, adaln-zero, adaptive-layernorm]
    semantics: "y = gate * (scale * (x - mean(x, dim=-1)) / sqrt(var(x, dim=-1) + eps) + shift); gate only for AdaLN-Zero"
    variants:
      - layernorm-tileops-ada
    routes: [tilelang]
    match:
      layout: row-major
      affine: false
      modulation: per-token
      gate: optional
      fused_add: false
    fields:
      scale_shift: "Per-token [*B, N] tensors in the input dtype, precomputed by the caller; not learned [N] affine parameters."
      gate: "Per-token [*B, N] multiplier; AdaLayerNormFwdOp omits it, AdaLayerNormZeroFwdOp requires it."
      epsilon: "AdaLayerNormFwdOp defaults to 1e-5."
      maca_policy: "use_cp_async is forced false when is_maca(); non-aligned rows use predicated loads instead of cp.async prefetch."
    pending: [gate_semantics, eps_value, scale_shift_dtype, cast_order, c550_execution]
    boundary: "Not plain LayerNorm: the caller supplies per-token modulation, and no [N] weight/bias affine is applied. Only a TileLang route exists. No MACA execution is recorded."
    evidence: [repo-tileops-readme, commit-tileops-metax-987134ed35cf]
  - contract_id: layernorm-backward
    operator: layernorm-backward
    operator_aliases: [layer-norm-backward, layernorm-grad, layer_norm_bwd]
    semantics: "grad_x, grad_weight and grad_bias for weighted LayerNorm; flash-attn also returns grad_residual for the fused residual path"
    variants:
      - layernorm-flashattn-csrc
    routes: [cuda-cpp]
    match:
      layout: row-major
      affine: true
      saved_stats: [mu, rsigma]
      fused_add: optional
    fields:
      saved_stats: "mu and rsigma are fp32 [rows], saved by dropout_add_ln_fwd."
      outputs: "dx0 in the input dtype; dgamma/dbeta in the weight dtype; dresidual when has_residual."
      epsilon: "Not a backward input; rs is read from the saved rsigma."
    pending: [grad_weight_accumulation, in_place, dropout, c550_execution]
    variant_conditions:
      layernorm-flashattn-csrc: "dropout_add_ln_bwd; dropout_add_ln_parallel_residual_bwd for the two-input parallel-residual form"
    boundary: "Only the vendored flash-attn extension implements a LayerNorm backward; TileOPs has LayerNorm forward only, and mcoplib's only LayerNorm is fused into the indexer K path and has no backward. The extension is not built by the pinned MACA package. No MACA execution is recorded."
    evidence: [repo-flashattn-readme, commit-flashattn-3251083f4baa]
  - contract_id: layernorm-k-rope
    operator: indexer-norm-rope
    operator_aliases: [indexer_norm_rope, indexer-k-layernorm-rope, fused-k-layernorm-rope]
    semantics: "per K head: k_n = (k - mean(k, D)) / sqrt(var(k, D) + eps) * k_weight + k_bias, then RoPE; per Q head: q_n = q / sqrt(mean(q^2, D) + eps) * (q_weight + q_weight_bias), then RoPE"
    variants:
      - layernorm-mcoplib-indexer-k
    routes: [cuda-cpp]
    match:
      layout: packed-head
      affine: true
      fused_add: false
      mean_subtraction: k_path_only
      rope: fused
    fields:
      q_path: "Mean is forced to zero and variance is mean(q^2); this is the RMS path, not LayerNorm."
      k_path: "Mean and variance use E[x^2] - mean^2 over head_dim=256; affine k_weight + k_bias, then RoPE."
      epsilon: "Caller-supplied; the test uses 1e-6."
      rope: "rotary_dim=16 means 32 rotated dims; cos/sin are bf16 [max_seq, 16]."
      layout: "Separate [T, H*D] or [T, H, D] contiguous tensors, or one packed [T, (QH+2KH)*D] tensor."
    pending: [q_path_contract, eps_value, rope_layout, head_dim, c550_execution]
    variant_conditions:
      layernorm-mcoplib-indexer-k: "K path only subtracts a mean; Q path uses mean=0, and both paths apply RoPE"
    boundary: "Fused indexer operator, not a general LayerNorm: Q heads use the zero-mean RMS path, both Q and K receive RoPE, and only head_dim=256 with rotary_dim=16 is accepted. No standalone mcoplib LayerNorm exists. No C550 execution is recorded."
    evidence: [commit-mcoplib-39511c53f37e, repo-mcoplib-readme]
variants:
  - variant_id: layernorm-tileops-fragment
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/norm/layer_norm.py
    code_sha256: 277dde17f91ea92ed55febf51e4f14f51b8ae7bd67cc02ca34f9a2c8a2098ab5
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "x [*B, *normalized_shape]; weight and bias optional [*normalized_shape] in the input dtype"
        - "N = prod(normalized_shape) padded to a 256-element multiple inside the kernel; non-aligned tails tested at N=3000 and N=1152"
        - "supported_archs [80, 86, 89, 90]; the C500 target reports compute capability 8.0; no C550 run exists"
        - "threads: 256 when rows <= SM count and N_padded >= 8192, else 128; one block may hold block_m rows"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_layer_norm.py
        - tests/ops/test_norm_conformance.py
        - tests/ops/test_norm_compile.py
      tolerance: "plain LayerNorm: atol=rtol 1e-5 fp32, 1e-3 fp16, 1e-2 bf16; large-offset fp32 uses atol=1e-1, rtol=5e-2 with max_abs_err < 1"
      notes: "Tests were read at the pin, not executed on this wiki host. Fixtures cover non-contiguous, 3-D, tail-M and affine-optional calls; no C550/C600 run exists."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_norm.py (manifest LayerNormFwdOp cases); no result record"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Default plain LayerNorm path; LayerNormWarpRowKernel takes the narrow rows this one pads."
  - variant_id: layernorm-tileops-warp-row
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/norm/layer_norm_warp_row.py
    code_sha256: 8088880f6912fcff4f1d5fd8ff228b937b80764f3160747eca6d6a14df1ae158
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "x [*B, *normalized_shape]; weight and bias optional; one 32-lane group normalizes one row"
        - "refuses N % 256 == 0, N not divisible by the 16-byte vector width, and N > 1536 fp32 or N > 3840 fp16/bf16"
        - "no padding; each lane reads whole 16-byte vectors and the last vectors are guarded"
        - "supported_archs [80, 86, 89, 90]; no MACA execution record"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_layer_norm.py
        - tests/ops/test_norm_compile.py
      tolerance: "plain LayerNorm: atol=rtol 1e-5 fp32, 1e-3 fp16, 1e-2 bf16; large-offset fp32 uses atol=1e-1, rtol=5e-2"
      notes: "Fixtures 1025x1152 bf16, 1025x1000 fp32 and 4x1020 fp32 exercise this body; tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_norm.py (manifest LayerNormFwdOp cases); no result record"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Selected by refusal for unaligned narrow rows; do not force it for N divisible by 256 or N past its register width."
  - variant_id: layernorm-tileops-fused-add-fragment
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/norm/fused_add_norm.py
    code_sha256: 629d5af329a512e89406edd313d52c66014180105ef70cab1bc8f8680fab968b
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "x, residual [*B, N]; weight and bias required [N]; both outputs y and residual_out are [*B, N]"
        - "N padded to 256 elements by the host with F.pad; padded copies of both rows and both affine tensors are allocated"
        - "FusedAddLayerNormKernel serves rows that FusedAddLayerNormHeldKernel refuses (queued past a thread's registers)"
        - "supported_archs [80, 86, 89, 90]; no MACA execution record"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_layer_norm.py
        - tests/ops/test_norm_compile.py
      tolerance: "dtype defaults atol=rtol 1e-5 fp32, 1e-3 fp16, 1.6e-2 bf16"
      notes: "Fused-add fixtures cover N=3000, 6531, 12288 and far-from-zero rows; tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_norm.py (manifest FusedAddLayerNormFwdOp cases); no result record"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Fragment fallback for queued rows past the held kernel's register budget."
  - variant_id: layernorm-tileops-fused-add-held
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/norm/fused_add_norm.py
    code_sha256: 629d5af329a512e89406edd313d52c66014180105ef70cab1bc8f8680fab968b
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "x, residual [*B, N]; weight and bias required [N]; both outputs y and residual_out are [*B, N]"
        - "one CTA per row on arch < 90 (cluster = 1); SM90 may split a row across a cluster"
        - "N divisible by the widest 16-byte divisor that divides the row; the row is held in registers, with no host padding"
        - "supported_archs [80, 86, 89, 90]; no MACA execution record"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_layer_norm.py
        - tests/ops/test_norm_compile.py
      tolerance: "dtype defaults atol=rtol 1e-5 fp32, 1e-3 fp16, 1.6e-2 bf16"
      notes: "Held-kernel fixtures include 4096- and 1536-wide rows, N=3000/32768, and far-from-zero rows; tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_norm.py (manifest FusedAddLayerNormFwdOp cases); no result record"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Register-held path chosen when rows fit or SMs would otherwise idle; the fragment kernel takes the rest."
  - variant_id: layernorm-tileops-ada
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/norm/ada_layer_norm.py
    code_sha256: e2d5a05d47bd59bcd616700d8bacad031893bcec7dbe869e1b58990cb5a2dac6
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "x, scale, shift [*B, N]; gate [*B, N] only for AdaLayerNormZeroFwdOp; all tensors in the input dtype"
        - "N padded to 256 for shared-memory copies; non-aligned N tested at 3000 and 1152"
        - "use_cp_async is forced false when is_maca(); supported_archs [80, 86, 89, 90]"
        - "no MACA execution record"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_ada_layer_norm.py
        - tests/ops/test_norm_compile.py
      tolerance: "dtype defaults atol=rtol 1e-5 fp32, 1e-3 fp16, 1.6e-2 bf16; large-offset fp32 uses atol=1e-1, rtol=5e-2 with max_abs_err < 1"
      notes: "Fixtures cover AdaLN and AdaLN-Zero at N=4096/3000/1152, tail-M, 3-D and off-vector-boundary tensors; tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_norm.py (manifest AdaLayerNormFwdOp and AdaLayerNormZeroFwdOp cases); no result record"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Only adaptive LayerNorm implementation in the corpus; caller supplies per-token modulation."
  - variant_id: layernorm-flashattn-csrc
    repository: flashattn
    source_commit: 8f279843ce18cb5c1c9e695267e28060d0b6273c
    code_path: csrc/layer_norm/ln_api.cpp
    code_sha256: def884940bc47f2b481066be62fd9d588eab086d19e894e1c5a86b016d1439c0
    backend: cuda
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "dropout_add_ln_fwd/dropout_add_ln_bwd take contiguous 2-D [rows, cols]; H = cols, H % 8 == 0 and H <= 8192"
        - "hidden size rounds up to 256/512/1024 and selects one of the registered launchers for 256..8192"
        - "gamma [H] required; beta optional; input fp16/bf16/fp32, residual fp32 or input dtype, output = input dtype, compute fp32"
        - "residual_ adds x + residual into a new tensor; dropout, rowscale, colscale, x0_subset and z_subset are optional; is_rms_norm switches the same kernel to RMSNorm"
        - "NOT BUILT on MACA: csrc/layer_norm/setup.py calls nvcc and emits sm70/80/90; the top-level setup.py does not list this directory; no tests in the snapshot"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "none recorded; the pinned snapshot has no test for this extension"
      notes: "The directory is an Apex FastLayerNorm derivative vendored at root commit 3251083; b04811c only removed TODO comments and fixed a newline. Its README says it was tested on A100s and is no longer used upstream. No MACA build or run exists."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none in the snapshot; TileOPs uses flash_attn.ops.triton.layer_norm as a baseline, not this extension"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Only select if the caller builds the standalone dropout_layer_norm extension; do not assume the installed flash_attn wheel or the TileOPs target provides it."
  - variant_id: layernorm-mcoplib-indexer-k
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/indexer_norm_rope.cu
    code_sha256: f11be28d12c360f9752042670780d5177249baa9d4f40b85b35c5cab38d7ec57
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [bf16]
      shape_constraints:
        - "indexer_norm_rope(q, k, z, qw, kw, kb, cos, sin, positions, head_dim, rotary_dim, eps, q_weight_bias); separate and packed [T, (QH+2KH)*D] entry points"
        - "head_dim must be 256; rotary_dim must be 16 (32 rotated dims); all tensors contiguous bf16; positions contiguous int32 [T]"
        - "K path is LayerNorm: mean = sum/256, variance = E[x^2] - mean^2, then k_weight + k_bias; Q path forces mean=0 and adds q_weight_bias, so it is RMS"
        - "RoPE follows the affine transform on dims [0,32); Z is returned bit-exactly and is not normalized"
        - "8 threads per head, 128 threads per block; vectorized RoPE when QH=16 and T>=512, packed values when T>=4096"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_indexer_norm_rope.py
      tolerance: "max_abs <= 2 * 2^-7 * peak(bf16 reference) on q_out and k_out; z_out bitwise equal and same pointer"
      notes: "Tests cover tokens 1..8192, q_heads 4/16, q_weight_bias 0/1, 3-D inputs and packed vs separate calls; read, not executed here. The reference confirms the K mean subtraction and the Q zero-mean path. C600u benchmark CSV rows exist; no C500/C550 run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/mcoplib_mxbenchmark_ops.py registers indexer_norm_rope; benchmark/statistics/mcoplib_ops_performance_C600u.csv has C600u rows only"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Only for the fused indexer Q/K norm+RoPE entry; do not treat the Q path as LayerNorm."
correctness_status: partial
benchmark_status: unmeasured
hardware_validation: unverified
performance_claims: []
summary: True standalone LayerNorm (mean subtraction) exists in TileOPs-Metax TileLang kernels and a vendored, unbuilt flash-attn Apex extension. mcoplib has no standalone LayerNorm; its layernorm-named files are RMSNorm, and one fused indexer K path does subtract a mean. No MACA execution or benchmark is recorded.
---

# LayerNorm and fused LayerNorm on MACA

## Overview

LayerNorm normalizes each row by its own mean and variance:

```text
y = weight * (x - mean(x, dim=-1)) / sqrt(var(x, dim=-1) + eps) + bias
```

The mean subtraction is the contract boundary with
[kernel-rmsnorm](rmsnorm.md): RMSNorm divides by the root mean square and
never subtracts a mean. A fused LayerNorm variant adds a residual before the
statistics; a quantized-output variant would write low-precision codes, but no
standalone LayerNorm implementation in this corpus does that.

At the pinned commits, true standalone LayerNorm exists in two places:

- **TileOPs-Metax** at `916221870e092fff9c2219ef7d15f2e52299e141`: five
  TileLang forward kernels (plain block/fragment, warp-row, fused-add
  fragment, fused-add held, Ada/Ada-Zero).
- **flashattn** at `8f279843ce18cb5c1c9e695267e28060d0b6273c`: a vendored
  Apex FastLayerNorm extension under `csrc/layer_norm/` with forward,
  backward, dropout, residual and parallel-residual paths. It is not wired
  into the MACA build.

mcoplib at `39511c53f37e309128284b5fd0097cbe3ee721de` has no standalone
LayerNorm. Six files with `layernorm` in their names implement RMSNorm; see
[the name trap](#the-mcoplib-name-trap). There is one fused exception:
`op/indexer_norm_rope.cu` computes a true per-head mean/variance LayerNorm
for the K path, forces mean=0 on the Q path, and applies RoPE to both. The
mcoplib operator manual has no LayerNorm page: its normalization pages 012,
014, 024, 025, 051, 052 and 182 are all RMSNorm variants
(`doc-mcoplib-operator-manual`).

## Contract routing

| Caller condition | Contract | Candidate variants | Check before use |
|---|---|---|---|
| Plain LayerNorm, optional weight/bias | `layernorm` | `layernorm-tileops-fragment`, `layernorm-tileops-warp-row`, `layernorm-flashattn-csrc` | weight/bias presence, epsilon, dtype, contiguity, whether the extension was built |
| Residual supplied; caller wants `y` and `x + residual` | `layernorm-fused-add` | `layernorm-tileops-fused-add-fragment`, `layernorm-tileops-fused-add-held`, `layernorm-flashattn-csrc` | residual is not updated in place; bias optionality; epsilon default 1e-6 |
| Per-token scale/shift, optional gate | `layernorm-ada` | `layernorm-tileops-ada` | gate is required only for AdaLN-Zero; modulation tensors are caller-computed |
| Backward for weighted LayerNorm | `layernorm-backward` | `layernorm-flashattn-csrc` | saved fp32 `mu`/`rsigma`; extension build |
| Per-head K LayerNorm + affine + RoPE, Q heads on the zero-mean path | `layernorm-k-rope` | `layernorm-mcoplib-indexer-k` | head_dim=256, rotary_dim=16, bf16, K-only mean subtraction |
| LayerNorm plus quantized output | no contract in this corpus | none | the mcoplib `layernorm*quant*` files are RMSNorm, not LayerNorm |
| RMSNorm, no mean subtraction | see [kernel-rmsnorm](rmsnorm.md) | RMSNorm page | do not use any entry on this page |

`query.py --operator layernorm --contract fused_add=false` returns the plain
contract; `--operator layernorm-fused-add --contract mutation=none` returns
the fused-add contract; `--operator layernorm-ada` returns the adaptive
contract. Each prints its matched variants and pending fields.

## Pins and variants

All TileOPs variants are at tileops-metax
`916221870e092fff9c2219ef7d15f2e52299e141`; the flashattn variant is at
`8f279843ce18cb5c1c9e695267e28060d0b6273c`; `layernorm-mcoplib-indexer-k`
is at mcoplib `39511c53f37e309128284b5fd0097cbe3ee721de`. Every SHA256
below is the digest of the file at that commit.

| Variant | Code path | SHA256 |
|---|---|---|
| `layernorm-tileops-fragment` | `src/tileops/_kernels/norm/layer_norm.py` | `277dde17f91ea92ed55febf51e4f14f51b8ae7bd67cc02ca34f9a2c8a2098ab5` |
| `layernorm-tileops-warp-row` | `src/tileops/_kernels/norm/layer_norm_warp_row.py` | `8088880f6912fcff4f1d5fd8ff228b937b80764f3160747eca6d6a14df1ae158` |
| `layernorm-tileops-fused-add-fragment` | `src/tileops/_kernels/norm/fused_add_norm.py` | `629d5af329a512e89406edd313d52c66014180105ef70cab1bc8f8680fab968b` |
| `layernorm-tileops-fused-add-held` | `src/tileops/_kernels/norm/fused_add_norm.py` | `629d5af329a512e89406edd313d52c66014180105ef70cab1bc8f8680fab968b` |
| `layernorm-tileops-ada` | `src/tileops/_kernels/norm/ada_layer_norm.py` | `e2d5a05d47bd59bcd616700d8bacad031893bcec7dbe869e1b58990cb5a2dac6` |
| `layernorm-flashattn-csrc` | `csrc/layer_norm/ln_api.cpp` | `def884940bc47f2b481066be62fd9d588eab086d19e894e1c5a86b016d1439c0` |
| `layernorm-mcoplib-indexer-k` | `op/indexer_norm_rope.cu` | `f11be28d12c360f9752042670780d5177249baa9d4f40b85b35c5cab38d7ec57` |

The two fused-add records share one file because the fragment and held
kernels are classes `FusedAddLayerNormKernel` and
`FusedAddLayerNormHeldKernel` in that file, selected by a refusal rule.

## MACA implementations

### TileOPs-Metax

**Plain LayerNorm.** `LayerNormKernel` holds a row block in a register
fragment, pads the row to 256 elements, and reduces mean and centered
variance with `T.reduce_sum`. A partial-per-thread shared-memory walk is used
when the grid oversubscribes the device and each thread would own at least 64
elements; otherwise the fragment is reduced directly. The code is explicit
that padding zeros contribute zero to the mean and are masked out of the
centered variance:

```python
# src/tileops/_kernels/norm/layer_norm.py:140-153 @ 916221870e09, excerpt
T.reduce_sum(x_f32, acc, dim=1)
for i in T.Parallel(block_m):
    mean_val[i] = acc[i] / float(N)

for i, j in T.Parallel(block_m, N_padded):
    x_f32[i, j] = T.if_then_else(
        j < N,
        (x_f32[i, j] - mean_val[i]) * (x_f32[i, j] - mean_val[i]),
        0.0,
    )

T.reduce_sum(x_f32, acc, dim=1)
for i in T.Parallel(block_m):
    rstd[i] = T.rsqrt(acc[i] / float(N) + eps)
```

`LayerNormWarpRowKernel` is the narrow-row alternative: one 32-lane group per
row, 16-byte vector loads, and a shuffle butterfly over the partial sums. It
refuses rows divisible by 256, rows not divisible by the vector width, and
rows wider than 1536 fp32 or 3840 fp16/bf16 elements.

**Fused add.** `FusedAddLayerNormKernel` adds `x + residual` in the storage
dtype, writes `residual_out`, computes the shifted mean and centered variance
in fp32, and writes `y`. It pads N to 256 on the host with `F.pad`, including
copies of weight and bias. `FusedAddLayerNormHeldKernel` instead holds the row
in registers with one CTA per row on arch < 90; its cluster split is gated on
SM90 and therefore does not activate on a C500-class target. Both return
`(y, residual_out)`. Commit `987134ed35cf` records the fix that subtracts a
row element before the fused-add statistics to avoid cancellation.

**Adaptive LayerNorm.** `AdaLayerNormKernel` applies caller-supplied per-token
scale and shift, and `AdaLayerNormZeroKernel` adds a per-token gate. The only
explicit MACA branch in these kernels is
`use_cp_async = False if is_maca() else ...`, which disables the cp.async
prefetch of the modulation tensors on MACA; non-aligned rows use predicated
loads.

All five TileOPs kernels declare `supported_archs: [80, 86, 89, 90]`. The
C500 target reports compute capability 8.0 (`exp-c500-device-query`), so arch
80 admits them; no MACA execution record exists. The plain and fused-add
kernels have no `is_maca()` branch of their own.

### flash-attn vendored extension

`csrc/layer_norm/ln_api.cpp` exposes `dropout_add_ln_fwd`/`_bwd` and
`dropout_add_ln_parallel_residual_fwd`/`_bwd`, registered in a
`dropout_layer_norm` extension. It computes Welford mean and centered
variance and applies the textbook formula, with a switch that turns the same
kernel into RMSNorm:

```cuda
// csrc/layer_norm/ln_fwd_kernels.cuh @ 8f279843, ln_fwd_kernel
compute_t rs = rsqrtf(m2 * params.inverse_cols + params.epsilon
                      + (!params.is_rms_norm ? 0.f : mu * mu));
// ...
compute_t y_ij = compute_t(
    rs * (xf[it * NUM_ELTS + jt] - (!params.is_rms_norm ? mu : 0.f)));
```

The Python wrapper is `flash_attn/ops/layer_norm.py`, which imports the
`dropout_layer_norm` module. The extension's own `setup.py` hardcodes nvcc,
CUDA 12.1 and `sm_70/sm_80/sm_90`; the repository's top-level `setup.py` does
not build `csrc/layer_norm`. The extension README says it was tested only on
A100s and is no longer used by upstream flash-attention, which moved to a
Triton implementation. The root commit `3251083` vendored it; `b04811c`, its
only later change in the snapshot, removes TODO comments and adds a missing
trailing newline across 19 files and adds no MACA branch. Treat it as
source-only on MACA.

### mcoplib fused indexer exception

`op/indexer_norm_rope.cu` is the only mcoplib source that subtracts a mean.
It normalizes packed per-head Q/K tensors for the indexer, then applies RoPE
to both. The K path is a true LayerNorm over `head_dim=256`; the Q path sets
`mean=0`, so it is the RMS form:

```cuda
// op/indexer_norm_rope.cu @ 39511c53, indexer_norm_rope_kernel
float const mean = is_q ? 0.0f : sum / static_cast<float>(kHeadDim);
// Match the official deployed LayerNorm reduction: E[x^2] - E[x]^2.
float const variance = sum_sq / static_cast<float>(kHeadDim) -
                       (is_q ? 0.0f : mean * mean);
float const rstd = rsqrtf(variance + eps);
// ...
values[i] = (values[i] - mean) * rstd *
            (w + (is_q ? q_weight_bias : 0.0f));
if (!is_q) { values[i] += target_to_float<bfloat16>(kbi); }
```

The host restricts `head_dim` to 256 and `rotary_dim` to 16 (32 rotated
dims), takes contiguous bf16 tensors and int32 positions, and exposes
separate and packed entry points. This is a fused Q/K norm+RoPE operator,
not a general LayerNorm: the Q path is RMS, both paths get RoPE, and there
is no backward. The contract is `layernorm-k-rope`, not `layernorm`.

### The mcoplib name trap

These files at mcoplib `39511c53f37e309128284b5fd0097cbe3ee721de` have
`layernorm` in the filename but implement RMSNorm: they accumulate `x*x`,
never `x - mean`, and apply `rsqrt(mean(x^2)+eps)`.

| File | Exported symbol | Arithmetic |
|---|---|---|
| `op/vllm/layernorm_kernels.cu` | `rms_norm`, `fused_add_rms_norm` | RMSNorm, zero-centered weight option |
| `op/vllm/layernorm_quant_kernels.cu` | `rms_norm_static_fp8_quant`, `fused_add_rms_norm_static_fp8_quant` | RMSNorm + static FP8 |
| `op/vllm/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu` | `rms_norm_dynamic_per_token_quant`, `rms_norm_per_block_quant` | RMSNorm + dynamic per-token/per-block quant |
| `op/sglang/csrc/elementwise/fused_layernorm_dynamic_per_group_quant.cu` | `rms_norm_dynamic_per_group_quant` | RMSNorm + per-128-group quant |
| `op/sglang/csrc/elementwise/fused_layernorm_dynamic_per_token_quant_custom.cu` | `rms_norm_dynamic_per_token_quant_custom` | RMSNorm + per-token quant |
| `op/fused_add_layernorm_per_token_quant_padding_output.cu` | `fused_add_rms_norm_dynamic_per_token_quant_padding_output` | residual + RMSNorm + quant, padded output |

File digests at the same commit (for rejection by exact pin):

```text
de515ef378c8efef4843557e2593fbb9418f11070c434a0c62d4e331207841af  op/vllm/layernorm_kernels.cu
d83158b5879a7c0368ef8dad461fadeeb71d0ab033edefe33d4db21667dd9641  op/vllm/layernorm_quant_kernels.cu
1acec973d985877905e5751bd12b647e29880443eb6fe2230f937c101da69055  op/vllm/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu
9ca6a857b138348731212329e0e0a11ed3d026f3f2141e059f102e31e1aeafa5  op/sglang/csrc/elementwise/fused_layernorm_dynamic_per_group_quant.cu
fc80622f8a71750832c5fc4a283362e9c91ef28fe7b82a44336268dd97effc4f  op/sglang/csrc/elementwise/fused_layernorm_dynamic_per_token_quant_custom.cu
45b1e2475dae6561ec0ccd3812ddb943f0ebb3cbcd417ae46e7c942e94ff0568  op/fused_add_layernorm_per_token_quant_padding_output.cu
```

These six are RMSNorm variants; route them through
[kernel-rmsnorm](rmsnorm.md) and [kernel-quantization](quantization.md), not
through the LayerNorm contracts. `op/indexer_norm_rope.cu` is the separate
fused K-path exception described above.

## Correctness and tests

All test sources below were read at the pin, not executed on this wiki host.
No C550 or C600 run exists for any variant.

| Variant | Test source | Reference | Tolerance |
|---|---|---|---|
| `layernorm-tileops-fragment`, `layernorm-tileops-warp-row` | `tests/ops/test_layer_norm.py` | `torch.nn.functional.layer_norm` in fp32 | fp32 1e-5, fp16 1e-3, bf16 1e-2 (atol=rtol); large-offset fp32 atol=1e-1, rtol=5e-2, max_abs_err < 1 |
| `layernorm-tileops-fused-add-fragment`, `layernorm-tileops-fused-add-held` | `tests/ops/test_layer_norm.py` | fp32 add then `F.layer_norm` | dtype defaults: fp32 1e-5, fp16 1e-3, bf16 1.6e-2 (atol=rtol) |
| `layernorm-tileops-ada` | `tests/ops/test_ada_layer_norm.py` | `F.layer_norm` then per-token scale/shift/gate | dtype defaults: fp32 1e-5, fp16 1e-3, bf16 1.6e-2 |
| `layernorm-flashattn-csrc` | none in snapshot | upstream Apex reference only | not recorded |
| `layernorm-mcoplib-indexer-k` | `unit_test/test_indexer_norm_rope.py` | fp32 K mean/variance, fp32 Q RMS, then RoPE | max_abs <= 2 * 2^-7 * peak; z_out bitwise equal |

TileOPs coverage includes aligned 4096/8192 rows, non-power-of-two N=3000,
5120, 1152 and 1000, tail-M rows, non-contiguous slices, 3-D inputs,
off-vector-boundary base pointers, affine-optional calls, and adversarial
large-offset/low-variance rows. `tests/ops/test_norm_conformance.py` checks
`normalized_shape` handling; `tests/ops/test_norm_compile.py` compiles each
norm op. The plain LayerNorm tests are the only ones that use a dedicated
tolerance table; fused-add and Ada fall back to the workload dtype defaults.
The indexer test compares against an fp32 reference that performs the K
mean/variance subtraction explicitly and keeps the Q path zero-mean, then
checks `z_out` by bitwise equality and pointer identity.

## Performance evidence

No C500/C550 benchmark record exists for any LayerNorm variant, and
`performance_claims` is empty. The harness inputs are:

- TileOPs `benchmarks/ops/bench_norm.py`, which builds cases from the
  manifest `LayerNormFwdOp`, `FusedAddLayerNormFwdOp`, `AdaLayerNormFwdOp`
  and `AdaLayerNormZeroFwdOp` rows. Its baselines are flaggems `layer_norm`,
  flashinfer `layernorm` and `flash_attn.ops.triton.layer_norm`; the snapshot
  contains no timing results and no MACA run.
- flashattn has no benchmark for `csrc/layer_norm` in the pinned snapshot.
- mcoplib has no standalone LayerNorm benchmark; its fused indexer op has
  C600u CSV rows only (`benchmark/statistics/mcoplib_ops_performance_C600u.csv`),
  outside the C500/C550 target scope.

Do not transfer the RMSNorm bandwidth numbers from
`exp-c500-mcoplib-rms-norm` to this page; those kernels do not subtract a
mean.

## Known issues and traps

- **Filename does not imply LayerNorm.** The six mcoplib files above are
  RMSNorm. Selecting one for a LayerNorm contract silently omits the mean
  term. See [pattern-silent-wrong-answer](../patterns/silent-wrong-answer.md).
  The exception is `op/indexer_norm_rope.cu`: its K path subtracts a mean,
  but its Q path does not and both paths apply RoPE, so it satisfies
  `layernorm-k-rope`, not `layernorm`.
- **mcoplib's only true LayerNorm is fused.** `op/indexer_norm_rope.cu` is
  per-head (head_dim=256), bf16-only, always applies RoPE, and has no
  counterpart for a full hidden row. Do not use it as a general LayerNorm
  replacement.
- **The flash-attn extension is not built on MACA.** It is upstream Apex
  code with an NVIDIA-only `setup.py`; the top-level MACA build does not
  include it and the snapshot has no tests. Availability in the installed
  `flash_attn` wheel is not evidence that `dropout_layer_norm` exists.
- **`is_rms_norm=true` reuses the flash-attn API.** The same `ln_fwd_kernel`
  computes RMSNorm when the flag is set; do not call that path LayerNorm.
- **No in-place residual update.** Both fused-add routes return a new
  `residual_out`; the input residual tensor is unchanged. A caller that needs
  the `residual <- x + residual` side effect of `fused_add_rms_norm` must
  copy or change the contract.
- **Epsilon defaults differ.** TileOPs plain and Ada default to 1e-5;
  `FusedAddLayerNormFwdOp` defaults to 1e-6 to match flash-attn's
  `layer_norm_fn`; the flash-attn extension always takes the caller's value.
- **TileOPs arch gate is 80/86/89/90.** The C500 target reports 8.0, so the
  gate admits the kernels, but that is a selection fact, not an execution
  result. C550 is family-inherited from C500; there is no C550 host or run.
- **The warp-row body has strict refusals.** N divisible by 256, N not
  divisible by the vector width, or N past 1536 fp32 / 3840 fp16-bf16 falls
  back to the fragment kernel; forcing it outside those bounds is a contract
  violation.
- **Fused-add fragment padding is a host allocation.** N is padded to 256
  with `F.pad`, which allocates padded rows, weight and bias. The held kernel
  avoids that copy but requires a register fit.
- **No LayerNorm + quantized output exists.** All quantized-output
  normalization kernels in the corpus are RMSNorm; see
  [kernel-quantization](quantization.md) for the quant contracts.
- **The active upstream flash-attn LayerNorm is Triton.** The pinned fork
  still carries `flash_attn/ops/triton/layer_norm.py`, which TileOPs uses as
  a reference/baseline; no MACA execution record for it is captured here.

## Related pages

- [kernel-rmsnorm](rmsnorm.md) — the no-mean contract and its fused-add form.
- [kernel-quantization](quantization.md) — the RMSNorm + quant kernels that
  use `layernorm` in their filenames.
- [kernel-rope](rope.md) — the RoPE that follows the fused indexer K-path
  normalization.
- [technique-wave-reduction](../techniques/wave-reduction.md) — row
  reduction state, 64-lane wave and 16-lane subgroup behavior.
- [technique-vectorized-loads](../techniques/vectorized-loads.md) —
  16-byte vector access used by both implementations.
- [technique-elementwise-fusion](../techniques/elementwise-fusion.md) —
  residual add and affine transform fusion.
- [hw-c500](../hardware/c500.md), [hw-c550](../hardware/c550.md) — target
  properties; C550 evidence is family-inherited.
- [flash-attention](flash-attention.md) — the surrounding flash-attn port.

## Sources

- `repo-tileops-readme` — TileOPs-Metax pin `91622187`, manifest/status
  context and MACA wiring caveats.
- `repo-flashattn-readme` — flashattn pin `8f279843`, repo inventory and
  build context used to check whether `csrc/layer_norm` is wired in.
- `repo-mcoplib-readme` — mcoplib pin `39511c53` and the operator inventory.
- `doc-mcoplib-operator-manual` — 197 pages; its normalization pages are
  RMSNorm, with no LayerNorm page.
- `commit-tileops-metax-987134ed35cf` — fused-add LayerNorm statistics fix
  that subtracts a row element before the reduction.
- `commit-flashattn-3251083f4baa` — root import that vendors
  `csrc/layer_norm`.
- `commit-flashattn-b04811c0e4c5` — the only later change to
  `csrc/layer_norm` in the snapshot: comment removals and a newline fix.
- `commit-mcoplib-39511c53f37e` — pin for every mcoplib file and digest in
  the name-trap table and for the fused indexer K-path LayerNorm.
- `exp-c500-device-query` — C500 compute capability 8.0, 64-thread wave,
  104 APs, 64 KiB shared memory per AP.
- `sdk-maca-3-8-2-6` — local SDK/compiler environment and the absence of a
  C550 host.
