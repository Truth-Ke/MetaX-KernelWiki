---
id: kernel-rmsnorm
title: RMSNorm and fused-add RMSNorm on MACA
type: kernel
chips: [c500, c550, c600u]
tags:
  - maca
  - metax
  - normalization
  - rmsnorm
  - kernel-fusion
  - elementwise-fusion
  - vectorized-loads
  - wave-reduction
  - warp-shuffle
  - occupancy-tuning
  - operator-manual
  - benchmark-suite
  - test
confidence: source-reported
reproducibility: snippet
kernel_types: [normalization, rmsnorm]
languages: [cuda-cpp, tilelang]
dtypes: [fp16, bf16, fp32]
related: [kernel-rope, kernel-moe, kernel-quantization, kernel-paged-attention, pattern-strided-layout-misread, technique-stride-and-empty-state-contract]
sources:
  - doc-mcoplib-operator-manual
  - repo-mcoplib-readme
  - doc-mcoplib-c600-optimization-guide
  - doc-mcoplib-c500-optimization-guide
  - commit-mcoplib-bb5fab97837e
  - commit-mcoplib-39511c53f37e
  - commit-tileops-metax-53fd52a1bf1f
  - exp-c500-mcoplib-rms-norm
  - exp-c500-mcoplib-rmsnorm-rope-20261218
version_sensitive: vs-mcoplib-0.4.10-runtime
contracts:
  - contract_id: rmsnorm-backward
    operator: rmsnorm-backward
    operator_aliases: [rmsnorm backward, rmsnorm gradient]
    routes: [cuda-cpp]
    semantics: Compute grad_x and grad_weight for weighted RMSNorm without residual.
    match: {layout: row-major, dtype: bf16, epsilon_value: 0.00001, reduction_dtype: fp32, grad_weight_dtype: fp32}
    fields:
      grad_x: One BF16 round-to-nearest-even after FP32 reduction.
      grad_weight: FP32 token-axis sum, independent of the grad_x rounding.
    pending: [input_stride, saved_rms, hidden_size]
    boundary: Standalone round-10 task contract for contiguous tensors. Validation data below covers forward implementations.
  - contract_id: rmsnorm-textbook
    operator: rmsnorm
    operator_aliases: [rms-norm, rms_norm, rmsnorm]
    semantics: "y = weight * (x * rsqrt(mean(x^2, dim=-1) + eps)); no mean subtraction"
    variants:
      - rmsnorm-mcoplib-default-op
      - rmsnorm-mcoplib-vllm-c
      - rmsnorm-tileops-tilelang
      - rmsnorm-mcflashinfer
    match:
      residual: false
      mutation: none
      layout: row-major
      weight: [required, optional]
      zero_centered: [no, yes]
    fields:
      weight: "1D [H] or 2D [tokens,H]; fp32 or input dtype; optional in some entries"
      epsilon: "scalar added to the fp32 mean square"
      residual: "none for plain RMSNorm"
      zero_centered: "effective weight w+1 when true; vLLM _C entry only"
      cast_order: "fp32 square-mean/rsqrt, multiply weight, cast to output dtype"
    pending: [epsilon_value, weight_shape, cast_order, input_stride]
    variant_conditions:
      rmsnorm-mcoplib-default-op: "set rms_div=False; the default rms_div=True divides by RMS instead"
      rmsnorm-mcoplib-vllm-c: "zero_centered=false; the installed 4-arg wheel has no zero_centered argument"
    boundary: "Not LayerNorm: RMSNorm has no mean subtraction; use kernel-layernorm for mean-centered normalization. Not fused-add: use rmsnorm-fused-add when a residual input and in-place residual update are required. C550 is family-inherited; no C550 run exists."
    evidence: [exp-c500-mcoplib-rms-norm, doc-mcoplib-operator-manual, commit-mcoplib-bb5fab97837e]
  - contract_id: rmsnorm-fused-add
    operator: rmsnorm-fused-add
    operator_aliases: [fused_add_rmsnorm, fused-add-rmsnorm, add-rmsnorm]
    semantics: "r = x + residual; y = weight * (r * rsqrt(mean(r^2, dim=-1) + eps)); residual <- r"
    variants:
      - rmsnorm-mcoplib-default-op
      - rmsnorm-mcoplib-vllm-c
      - rmsnorm-mcflashinfer
    match:
      residual: true
      mutation: in-place-residual
      layout: row-major
      weight: [required, optional]
    fields:
      residual: "caller-supplied tensor; updated in place with x+residual when the API says so"
      epsilon: "scalar added to the fp32 mean square"
      zero_centered: "effective weight w+1 when true; vLLM _C entry only"
      cast_order: "fp32 add and square-mean/rsqrt, multiply weight, cast to output dtype"
    pending: [residual_dtype, residual_stride, zero_centered, cast_order, epsilon_value]
    boundary: "Requires a residual input and the documented in-place residual update. A plain RMSNorm entry cannot satisfy this contract. No executed fused-add result is recorded; the installed-wheel lab covered the plain entry only. C550 is family-inherited; no C550 run exists."
    evidence: [doc-mcoplib-operator-manual, commit-mcoplib-39511c53f37e, exp-c500-mcoplib-rms-norm]
  - contract_id: rmsnorm-qk-per-head
    operator: qk-rmsnorm
    operator_aliases: [qk-rms-norm, qk_rms_norm]
    semantics: "normalize each Q/K head row in place; copy the V region bit-exactly"
    variants: [rmsnorm-mcoplib-qk]
    match:
      residual: false
      mutation: in-place-input
      layout: packed-head
    fields:
      head_dim: "multiple of the 16-lane subgroup width"
      qk_regions: "Q and K head blocks normalized; V untouched"
    pending: [head_dim, qk_packing, epsilon_value]
    boundary: "Per-head QK normalization only; not a full-row RMSNorm and not a fused-add entry."
    evidence: [doc-mcoplib-operator-manual, commit-mcoplib-39511c53f37e]
variants:
  - variant_id: rmsnorm-mcoplib-default-op
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/fused_rms_norm_dq.cu
    code_sha256: 0ca7012d39d5e3b5ab4c5ee2d0e7471220367838d0d407893923cfeb6b98dc93
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "input/out/after_res are row-major [..., H]; H is the last dimension"
        - "hidden_size divisible by vector width on the aligned path; otherwise the per-token fallback runs"
        - "weight is [H] fp32 or input dtype; a 2D per-token weight is not accepted by this entry"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_rms_norm.py
        - unit_test/test_fused_rms_norm_dq.py
        - unit_test/test_head_rms_norm.py
      tolerance: "test_rms_norm.py: torch.testing.assert_close(atol=1e-5, rtol=1e-5) on out and after_res"
      notes: "Tests exist and were read but not executed on this wiki host. The only active invocation uses float32 even though manual 014 documents fp16/bf16."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "no benchmark config for mcoplib.op.rms_norm; benchmark/config/rms_norm.json targets torch.ops._C.rms_norm"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Use when the caller needs the after_res/residual/rms_div signature of mcoplib.op."
  - variant_id: rmsnorm-mcoplib-vllm-c
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/layernorm_kernels.cu
    code_sha256: de515ef378c8efef4843557e2593fbb9418f11070c434a0c62d4e331207841af
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550, c600u]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "out must be contiguous; input may have non-unit outer strides but stride(-1)==1"
        - "weight is 1D [H] or 2D [tokens, H]; weight dtype fp32 or input dtype"
        - "zero_centered=true requires a weight tensor"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_op_vllm_rms_norm.py
        - unit_test/test_fused_add_rms_norm.py
        - unit_test/test_rms_norm_optional_weight.py
        - unit_test/test_rms_norm_fp32_weight.py
      tolerance: "cosine similarity >= 0.99999 (test_op_vllm_rms_norm.py); >= 0.9999 (test_fused_add_rms_norm.py)"
      notes: "The installed wheel (0.4.10+g9ca2367) passed test_op_vllm_rms_norm.py 59/59 with cos_sim=1.000000 on C500, but that build's full SHA is unresolved and its _C schema is 4-arg (no zero_centered); the pinned 5-arg source commit was not built or run. bb5fab97837e fixed non-contiguous input handling in this file."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/rms_norm.json and benchmark/config/fused_add_rms_norm.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "This is the torch.ops._C entry that the rms_norm benchmark runner exercises."
  - variant_id: rmsnorm-mcoplib-qk
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/qk_rms_norm.cu
    code_sha256: 3948750582c510451dffd0336c4a5787edd2663d22e779896bd905d3e8ea4b71
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550, c600u]
      dtypes: [bf16]
      shape_constraints:
        - "per-head QK norm, in place"
        - "head_dim a multiple of the 16-lane subgroup width"
        - "Q and K regions normalized; the V region is copied unchanged"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_qk_rms_norm.py
        - unit_test/test_op_qk_rms_norm_inplace_cuda.py
      tolerance: "rtol=atol=1e-2 plus bitwise equality of the V region (test_qk_rms_norm.py)"
      notes: "Dedicated C500/xcore1000-shaped tests exist; not executed here."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/qk_rms_norm.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Use only for per-head QK normalization; not a drop-in for the full-row RMSNorm entries."
  - variant_id: rmsnorm-tileops-tilelang
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/norm/rms_norm.py
    code_sha256: a397214c35e8155e5177bb0bcefb427c50dccb9c4cc22c2c6246b55308988835
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "x [*B, *normalized_shape]; weight optional [*normalized_shape]"
        - "three bodies selected by row width: warp_rows, held_row, fragment"
        - "rows past 8192 use the two-pass body; workloads cover 128..262144 elements"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_rms_norm.py
      tolerance: "workloads/numerics.py defaults: fp16 rtol=atol=1e-3, bf16 1.6e-2"
      notes: "Manifest RMSNormFwdOp at src/tileops/manifest/spec/norm.yaml:3; tests were read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_norm.py (manifest workloads)"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Spec-driven TileLang path; the generic kernel has no RMSNorm-specific is_maca branch, but supports arch 80."
  - variant_id: rmsnorm-mcflashinfer
    repository: mcflashinfer
    source_commit: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
    code_path: csrc/norm.cu
    code_sha256: 395065f6fde7b5b252958e4f2e5898b5c7107cb30360992e30a194b138b6af45
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "rmsnorm(output, input, weight, eps) and fused_add_rmsnorm(input, residual, weight, eps)"
        - "vector width selected by VEC_SIZE; tests cover d=37..16384 and batch=1..733"
    correctness:
      status: partial
      test_sources:
        - src/test_norm.cu
      tolerance: "atol=rtol=1e-3 in the GoogleTest reference comparison"
      notes: "The GoogleTest source is not wired into a CMake target; no Python tests exist in the fork."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "src/bench_norm.cu (nvbench, source-only)"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Only relevant when the caller already uses the McFlashInfer AOT package; build/test wiring is incomplete."
correctness_status: partial
benchmark_status: measured-unverified
hardware_validation: verified-on-chip
performance_claims:
  - chip: c500
    dtype: bf16
    shape: "(8192, 7168) rows x hidden 7168; weight [7168]"
    metric: effective global-memory bandwidth
    unit: GB/s
    statistic: mean
    value: 1341.0
    source_id: exp-c500-mcoplib-rms-norm
    evidence_level: measured
    maca_version: "3.8.2.6"
    compiler_version: "mxcc 1.0.0 (890c70f3aa)"
    driver_version: "KMD 2.15.9"
    baseline: "1358 GB/s measured C500 read+write HBM envelope (c500-hbm-bandwidth-copy-measured)"
    benchmark_source: exp-c500-mcoplib-rms-norm
    warmup: 5
    repetitions: 20
    source_locator: "results.txt, shape=(8192,7168), Peak bandwidth line"
  - chip: c600u
    dtype: bf16
    shape: "guide case A, shape not stated in the pinned source summary"
    metric: effective global-memory bandwidth
    unit: GB/s
    statistic: throughput
    value: 1257
    source_id: doc-mcoplib-c600-optimization-guide
    evidence_level: source-reported
    variant_id: rmsnorm-mcoplib-vllm-c
    source_locator: "case A, fused_add_rmsnorm, L225-252"
    baseline: "924 GB/s before the NT=128/reg4 rewrite"
  - chip: c600u
    dtype: bf16
    shape: "guide case F, shape not stated in the pinned source summary"
    metric: effective global-memory bandwidth
    unit: GB/s
    statistic: throughput
    value: 929
    source_id: doc-mcoplib-c600-optimization-guide
    evidence_level: source-reported
    variant_id: rmsnorm-mcoplib-qk
    source_locator: "case F, qk_rms_norm, L609-698"
    baseline: "285 GB/s before the rewrite"
summary: Find forward plain, fused-add and Q/K RMSNorm contracts, plus the standalone backward contract. Existing device runs apply to forward variants. Check layout, epsilon, affine weight and output dtypes for the selected contract.
---

# RMSNorm and fused-add RMSNorm on MACA

## Standalone backward contract

For each row t, `r[t] = sqrt(mean(x[t,:]^2) + eps)` and
`a[t,j] = w[j] * grad_y[t,j]`. Then
`grad_x[t,j] = a[t,j]/r[t] - x[t,j]*sum_h(a[t,h]*x[t,h])/(H*r[t]^3)` and
`grad_weight[j] = sum_t(grad_y[t,j]*x[t,j]/r[t])`. Round-10 specifies
contiguous BF16 inputs, epsilon 1e-5, FP32 reductions, one BF16 RNE cast on
grad_x and FP32 grad_weight. Validate each gradient independently. Negative
controls omit the second grad_x term, ignore w, or omit x/r in grad_weight.
The forward evidence on this page covers different contracts.

> **Verdict.** For plain BF16 RMSNorm on C500 with no residual, start with
> `rmsnorm-mcoplib-vllm-c`: it has the most source test coverage and one
> installed-wheel C500 run (59/59, cosine >= 0.99999), but the wheel build SHA
> is unresolved and the installed schema lacks `zero_centered`, so it is
> partial/unmeasured, not preferred. For fused-add with an in-place residual,
> use `rmsnorm-mcoplib-default-op` or the vLLM `_C` fused-add entry and confirm
> the `rms_div` convention first. This page is **not** LayerNorm: no
> implementation here subtracts the mean; use `kernel-layernorm` for the
> mean-centered contract.

## Contract routing

| Caller condition | Contract | Candidate variants | Check before use |
|---|---|---|---|
| plain RMSNorm, no residual input | `rmsnorm-textbook` | `rmsnorm-mcoplib-vllm-c`, `rmsnorm-mcoplib-default-op` (`rms_div=False`), `rmsnorm-tileops-tilelang`, `rmsnorm-mcflashinfer` | weight shape/dtype, epsilon, zero_centered, cast order, input stride |
| residual input, caller observes `input`/`residual` updated in place | `rmsnorm-fused-add` | `rmsnorm-mcoplib-default-op`, `rmsnorm-mcoplib-vllm-c`, `rmsnorm-mcflashinfer` | residual dtype/stride, zero_centered, whether both outputs are written |
| per-head Q/K normalization, V copied unchanged | `rmsnorm-qk-per-head` | `rmsnorm-mcoplib-qk` | head_dim multiple of 16 lanes, packed Q/K layout |
| LayerNorm (mean subtraction) | `layernorm` / `layernorm-fused-add` | `kernel-layernorm` | do not use RMSNorm; the formula differs by the mean term |

`query.py --operator rmsnorm --contract residual=false` returns the textbook
contract; `--operator rmsnorm-fused-add --contract mutation=in-place-residual`
returns the fused-add contract. Both print the matched variants and the pending
fields. A fused-add-only implementation is excluded from the plain contract by
`residual=false`.

## Operator Contract

RMSNorm normalizes the last dimension of each row:

```text
r = x                              (no residual)
r = x + residual                   (fused add, optional)
y = r * rsqrt(mean(r^2, dim=-1) + eps) * w
```

**Default-entry caveat.** The formula above is textbook RMSNorm. The mcoplib
default op `rms_norm(..., rms_div=True)` divides by RMS, i.e. multiplies by
`sqrt(mean(r^2)+eps)`, not by `rsqrt`; requesting the textbook form requires
`rms_div=False`. The vLLM `_C` entry and TileOPs implement the textbook form.
See "Arithmetic caveat (`rms_div`)" below.

`fused_add_rms_norm` also writes `r` back to the residual buffer. The mcoplib
default op exposes an explicit `rms_div` switch, and the vLLM `_C` entry exposes
`zero_centered` (effective weight `w + 1`).

| Entry | Signature | Shapes | Dtypes | Notes |
|---|---|---|---|---|
| `mcoplib.op.rms_norm` | `rms_norm(out, input, weight, var_epsilon, after_res=None, residual=None, rms_div=True)` | `out`/`input`/`after_res`/`residual` `[B,S,H]` (any `[...,H]`), `weight` `[H]` | fp16, bf16 (manual 014 says fp32 unsupported) | manual page 014; `weight` may be fp32 or input dtype |
| `torch.ops._C.rms_norm` | `rms_norm(Tensor! out, Tensor input, Tensor? weight, float epsilon, bool zero_centered=False)` | `[...,H]`, weight 1D `[H]` or 2D `[tokens,H]` | fp16, bf16, fp32; mixed fp32 weight | `out` contiguous; `input.stride(-1)==1`; non-unit outer strides accepted after `bb5fab9` |
| `torch.ops._C.fused_add_rms_norm` | in-place `fused_add_rms_norm(input, residual, weight?, epsilon, zero_centered=False)` | `[...,H]` | fp16, bf16, fp32 | `residual <- input+residual`; `input <- RMSNorm(residual)*w` |
| `mcoplib.op.qk_rms_norm_inplace_cuda` | in-place per-head QK norm | packed Q/K head blocks | bf16 | V region copied bit-exactly |
| `tileops.norm.RMSNormFwdOp` | `x [*B,*normalized_shape]`, optional weight | any flattened row | fp16, bf16 | manifest `norm.yaml:3` |
| McFlashInfer `rmsnorm` | `rmsnorm(output, input, weight, eps)` | `[batch, d]` | fp16, bf16 | vector-width template |

Layouts are row-major; the row is the last dimension. The mcoplib default path
requires contiguous `out`, `input`, `weight`, and the optional buffers. The vLLM
path only requires a unit last stride on `input` and a contiguous output; the
`bb5fab9` fix ("rms_norm support uncontinguous input") touched exactly this file.

## Implementations (cross-repo)

- **mcoplib, default op** (`op/fused_rms_norm_dq.cu`, `mcoplib.op.rms_norm`):
  the `rms_norm_kernel_align` / `rms_norm_per_token_kernel` pair with float4 or
  float2 vector loads, a `cub::BlockReduce` sum, and optional residual/after_res.
  The same file also hosts `head_rms_norm` and
  `rms_norm_dynamic_per_token_quant`.
- **mcoplib, vLLM `_C`** (`op/vllm/layernorm_kernels.cu`): a separate
  implementation with warp, subwarp, default, cached, multirow-cached, and
  `mixed_4096` kernels. It contains explicit C600-U kernels
  (`FusedAddRMSNormKernelPairedScalarFmaC600U`,
  `FusedAddRMSNormKernelPairedLaunchContractC600U`) and a runtime
  `prop.sharedMemPerBlock > 65536` probe. This is the entry the benchmark runner
  calls.
- **mcoplib, QK norm** (`op/qk_rms_norm.cu`): per-head in-place Q/K
  normalization used by DeepSeek-style QK-norm, with a 16-lane subgroup
  reduction and an environment-tunable thread count.
- **TileOPs-Metax** (`src/tileops/_kernels/norm/rms_norm.py`): four TileLang
  schedules (base, on-chip, staged, streaming) plus two-pass and paired bodies.
  The body is chosen from row width and dtype, not from the launch config.
- **McFlashInfer** (`csrc/norm.cu`): FlashInfer's template `RMSNormKernel` /
  `FusedAddRMSNormKernel`, compiled for MACA by cucc; the GoogleTest source
  exists but the fork has no CMake target.

Two implementations under the same bare name `rms_norm` are not interchangeable:
`mcoplib.op.rms_norm` and `torch.ops._C.rms_norm` have different schemas,
dtypes, and arithmetic. Always key on the namespace.

## Variant ledger

The five variant records (commit, path, SHA256, applicability, correctness and
selection) live in the page frontmatter and the generated variant ledger. Use
`get_code.py --kernel kernel-rmsnorm --list-variants` for the ranked list and
`get_code.py --kernel kernel-rmsnorm --variant <id>` for a pinned body. This
page does not duplicate the ledger as a table; the contract routing above is
the selection view.

## MACA Implementation

The default-op host function (`op/fused_rms_norm_dq.cu:1331`) launches one block
per token and chooses the vector width from `sizeof(scalar_t)` plus
`hidden_size` alignment. The aligned kernel loads 16-byte vectors (`float4`,
or `float2` for fp16/bf16), reduces `sum(x^2)` with `cub::BlockReduce`, and
applies the weight in registers:

```cuda
// op/fused_rms_norm_dq.cu @ 39511c53, rms_norm_kernel_align
__shared__ float s_rms;
if (threadIdx.x == 0) {
  s_rms = rsqrtf(ss / hidden_size + var_epsilon);
}
__syncthreads();
rms = s_rms;
float div_rms = 0.0f;
if (rms_div) {
  div_rms = 1.0f / rms;
} else {
  div_rms = rms;
}
// ...
ptr_reg_dst[j] = float_to_dstT<scalar_t>(
    reg_input[k][j] * div_rms *
    convert_to_float<scalar_weight_t>(ptr_local_weight[j]));
```

The vLLM host (`op/vllm/layernorm_kernels.cu:1168`) uses a one-block-per-token
grid and dispatches rank 2/3/4 row strides. A `rms_norm_mixed_4096_kernel` and
decode/small mixed kernels handle the fp32-weight-on-bf16-input case. The
C600-U path is selected by `is_c600 = prop.sharedMemPerBlock > 65536` and by a
device-name check in `op/vllm/fused_add_rms_norm_extended.cuh`; it uses paired
scalar-FMA and launch-contract kernels at 128 threads.

The QK kernel (`op/qk_rms_norm.cu`) uses `__shfl_xor_sync_16` with a 64-bit
mask, `kMinBlocksPerAP = 8`, and `MCOPLIB_QK_RMS_NORM_THREADS_PER_HEAD` as an
override.

TileOPs implements the same math in TileLang. `RMSNormKernel` picks a body from
`(n, n_padded, elem_bytes)`: warp lanes per row for 256-2048, a register-held
row past 4096, and a fragment body otherwise. `RMSNormTwoPassKernel` reads rows
past 8192 twice, and `RMSNormPairedKernel` holds two 16-byte vectors per thread.

McFlashInfer's `RMSNormKernel` and `FusedAddRMSNormKernel` are generic CUDA
templates; the MACA port comes from the cucc build flags, not a file-local
architecture branch.

## Optimization Techniques

- **Vectorized loads**: 16-byte `float4`/`float2` accesses dominate this
  memory-bound op. The mcoplib C500 guide and C600-U guide both make
  vectorization the first optimization.
- **Sub-warp reduction**: 16-lane `__shfl_down_sync_16` / `__shfl_xor_sync_16`
  matches the reported 16-thread shuffle subgroup and avoids a shared-memory
  tree. The C500 guide claims a 2-3x gain over a shared-memory tree for fused
  quant reductions.
- **Register-resident rows**: `rms_norm_kernel_align` keeps the row in
  registers and writes once; TileOPs uses the same idea in its held-row body.
- **Small-row batching**: `rms_norm_multirow_cached_kernel` and the mixed
  decode kernels reduce launch and cache overhead for many narrow rows.
- **Launch tuning**: the C600-U guide's case A reports 924 -> 1257 GB/s for
  `fused_add_rmsnorm` with a 128-thread/4-register configuration; a 64-thread/
  8-register configuration collapsed to 423 GB/s. This is source-reported and
  C600-U only.
- **QK-specific**: `kMinBlocksPerAP = 8` and a per-head thread count target
  occupancy while keeping the V region untouched.

## Hardware Applicability

**C500.** The default op is documented by manual page 014 for
C500/C550/C588/C600, but the artifact only has `c500`/`c550` as covered chip
ids here. The runtime host reports 104 APs, a 64-thread wave, 2048 threads/AP,
and 64 KiB shared memory per AP (`exp-c500-device-query`). The default op and
the QK op have no C500-specific compile-time image; they are compiled for
xcore1000/xcore1008 by the mcoplib CMake.

**C550.** The manual claims C550 support for the default and vLLM entries. No
C550 host was available (`sdk-maca-3-8-2-6`), and no file contains a C550-only
branch. Treat C550 as source-reported, not verified.

**C600-U.** The vLLM file contains explicit C600-U kernels and a runtime
shared-memory probe; the C600-U optimization guide has measured case studies.
The manual's `fused_add_rms_norm` page (049) still says C500/C550 only, which
contradicts the code. Do not transfer C600-U bandwidth numbers to C500/C550.

## Installed-wheel observation (2026-12-18)

A one-card C500 GPU 0 run (seed `20261218`) of installed
`mcoplib 0.4.13+g7419a0a` (op binary SHA256 `e645d538...1e23`, runtime MACA
3.10.1.11) called `mcoplib.op.rms_norm` with BF16 input/weight/out at
`eps=1e-6`, `after_res=None`, `residual=None`, `rms_div=False`. Shapes
`[1,4096]`, `[4,4096]`, and `[3,3584]` passed 3/3 against the FP32 PyTorch
reference at `atol=rtol=1e-2`, `cos>=0.9999`, and
`max|out - bf16(ref)| = 0.0`.

This is an installed-wheel observation only: the wheel reports short build
commit `7419a0a` (full source SHA unknown), so it does not bind to the pinned
`39511c53` variants, fused-add/residual, other dtypes/shapes, C550/C600U, or
performance. Evidence: `exp-c500-mcoplib-rmsnorm-rope-20261218`.

## Correctness

Reference implementations and tolerances differ by entry point:

| Test | Reference | Tolerance |
|---|---|---|
| `unit_test/test_rms_norm.py` | torch mean-square + rsqrt, fp32 | `assert_close(atol=1e-5, rtol=1e-5)` on out and after_res |
| `unit_test/test_op_vllm_rms_norm.py` | fp32 torch reference, zero_centered aware | cosine >= 0.99999 |
| `unit_test/test_fused_add_rms_norm.py` | fp32 add + RMSNorm | cosine >= 0.9999 on both outputs |
| `unit_test/test_qk_rms_norm.py` | torch per-head reference | `assert_close(rtol=1e-2, atol=1e-2)`; V region `torch.equal` |
| TileOPs `tests/ops/test_rms_norm.py` | `torch.nn.functional.rms_norm` | fp16 1e-3, bf16 1.6e-2 (workload defaults) |
| McFlashInfer `src/test_norm.cu` | CPU reference | atol=rtol=1e-3 |

Boundary coverage in the mcoplib tests: hidden sizes 128 through 16384,
non-contiguous input (regression `bb5fab9`), optional weight, fp32 weight,
`zero_centered`, and a `num_tokens == 0` early return in the vLLM host. The
default-op test's only active invocation is `test_rms_norm(4096, 4096,
torch.float32)`, which contradicts manual 014's "float32 unsupported" note for
that entry.

**Executed evidence (installed wheel only).** The vLLM `_C` entry was run on a
C500 through the installed `mcoplib 0.4.10+g9ca2367`, not the pinned source
commit. 59/59 executed configs passed at `cos_sim=1.000000`; the
`zero_centered` variants were skipped because the installed schema has no such
argument. Artifacts and environment are in
`artifacts/examples/mcoplib/rms_norm_c500/`. The upstream test wrapper's silent
fallback to the torch reference was removed before the run.

### Arithmetic caveat (`rms_div`)

The default op stores `s_rms = rsqrt(mean(x^2)+eps)`, then multiplies by
`1/s_rms` when `rms_div=true` and by `s_rms` when `false`. The test reference
mirrors the true branch (`after_res / torch.rsqrt(...)`), so the test is
self-consistent but is not the textbook RMSNorm formula. The vLLM `_C` entry
and TileOPs implement the textbook formula. Callers must confirm which
convention they need; this is the highest-risk contract detail on this page.

## Performance

One executed lab exists (`exp-c500-mcoplib-rms-norm`), and it targets the
installed wheel, not a pinned source commit. On a C500, `torch.ops._C.rms_norm`
(bf16, fp32 reference, cosine gate 0.99999) passed 59/59 executed configs and
reached 1341.0 GB/s effective bandwidth at `(8192, 7168)` — 98.7% of the
1358 GB/s read+write envelope measured on this chip, and a saved rerun matched
within 0.1% (1339.7 GB/s). The wheel's build commit
`9ca2367` is not resolvable (HTTP 404 on the public repository, absent from the
local clone), so the number is evidence, not a promotion: no variant below is
marked `benchmark`ed. The installed `_C` schema also lacks `zero_centered`,
so that path is untested.

Existing harness inputs:

- `benchmark/config/rms_norm.json` and `..._runners/mcoplib_mxbenchmark_rms_norm_runners.py`
  exercise `torch.ops._C.rms_norm` across B x S x H and the C500/C600-UL/C600-U
  device lists.
- `benchmark/config/fused_add_rms_norm.json` and `benchmark/config/qk_rms_norm.json`
  cover the fused-add and QK entries.
- The default `mcoplib.op.rms_norm` has no dedicated benchmark config.
- The benchmark harness verifies against a golden with a cosine gate (default
  0.999999) before timing, then uses 10 warmup iterations and 100 samples.

Source-reported C600-U numbers are recorded in `performance_claims` above. They
were not reproduced, and they do not apply to C500/C550.

## Variant Selection

Selection is conditional; there is no global winner.

1. **Existing vLLM integration / `_C` schema / `zero_centered`**:
   `rmsnorm-mcoplib-vllm-c`. It is the entry with the most test coverage, the
   only one with a C600-U specialization, and the only entry with executed
   on-chip evidence — but that run used an unresolved installed build with a
   four-argument schema; check `zero_centered` support before relying on it.
2. **Default mcoplib op with `after_res`, `residual`, and `rms_div`**:
   `rmsnorm-mcoplib-default-op`, after confirming the `rms_div` convention.
3. **Per-head QK normalization**: `rmsnorm-mcoplib-qk`; do not use a full-row
   RMSNorm kernel for this.
4. **Spec-driven TileLang / cross-target experimentation**:
   `rmsnorm-tileops-tilelang`; the manifest and workload rows are the contract.
5. **Caller already on McFlashInfer AOT**: `rmsnorm-mcflashinfer` is the only
   matching API, but its test/bench files are unwired and the JIT path is
   explicitly discouraged by the upstream README.

## Known Issues

- **Rank-3/4 non-contiguous input flattened rows with `stride(-2)`**, causing
  the qwen3 accuracy anomaly fixed by `bb5fab9`. See
  `pattern-silent-wrong-answer`.

- **`rms_div` semantics** are inverted relative to the textbook formula; the
  test reference mirrors the code (see above). Confirm before use.
- **Manual 014 vs code**: the manual says fp32 is unsupported for
  `mcoplib.op.rms_norm`; the active test invocation is fp32.
- **Manual 049 vs code**: `fused_add_rms_norm` is documented as C500/C550 only,
  but `op/vllm/layernorm_kernels.cu` contains C600-U-only kernels and a runtime
  C600 probe.
- **Two `rms_norm` namespaces** with different dtypes, schemas, and arithmetic;
  the benchmark runner uses `_C`, the manual page 014 describes `mcoplib.op`.
- **Executed evidence covers one build**: the installed wheel
  (`0.4.10+g9ca2367`, four-argument `_C` schema, no `zero_centered`) passed the
  vLLM RMSNorm test 59/59 on C500, but its full commit SHA is unresolved, so no
  pinned variant is marked verified. The default op, QK, TileOPs and
  McFlashInfer entries were read but not executed.
- **The upstream test wrapper can lie**: `run_cuda_rms_norm` in
  `unit_test/test_op_vllm_rms_norm.py` falls back to the torch reference on
  almost any exception, so a missing or broken kernel can still print
  `cos_sim=1.0`. The lab removed that fallback before running.
- **TileOPs `RMSNormStagedKernel` is dead on C500**: at `53fd52a1` it declares
  arch 80, but a direct C500 build fails with
  `tvm.error.InternalError: Unresolved call Op(tir.ptx_commit_group)`; its smem
  refusal rejects every admitted N on a 64 KiB device, and its only test is
  `@pytest.mark.sm90`. Do not select it from the arch gate.
- **TileOPs paired RMSNorm is mis-fitted for C500**: measured +6.4% at
  (9984,2048) bf16 and +1.0% at (39936,2048) bf16, but **-5.7%** at
  (79872,1024) fp16, which its `_MIN_WAVES=6` rule admits (24 waves). Re-measure
  per shape before enabling.
- **TileOPs snapshot needs TileLang >= 0.1.11**: `autotune.py:25` imports
  `tilelang.backend.target`, which the documented installed `0.1.9+maca` lacks;
  attention/elementwise imports also need `PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE`
  and `tvm.tirx`. The build-target branch and `streaming_load_maca.h` enter at
  merge `294267db`, not at the RMSNorm commits.
- **No C550 hardware validation**: C550 claims come from the manual only.
- **QK test tolerance is loose** (1e-2) compared with the full-row tests, but it
  also requires bitwise equality of the V region.

## Re-verification checklist

1. Record the actual build identity: full commit, file SHA256, compiler flags,
   package version and the loaded `_C` schema. An unresolved wheel build is not
   a pinned variant run.
2. Run the plain and fused-add entries separately, with and without
   `zero_centered`, against an FP32 reference (`mean(x^2)`, `rsqrt`, multiply
   weight, cast). Freeze per-element tolerances before the run; cosine alone is
   not enough.
3. Cover a small-batch decode shape and a larger contiguous shape, a tail
   `H`/stride case, and the `rms_div` switch. Check both outputs of fused-add
   and confirm the residual buffer is updated in place.
4. Keep the C500 result separate from C550; repeat the same inputs on a C550
   host before changing the C550 applicability text.
5. Only then update `correctness.status` and `performance.status`; `preferred`
   still requires a scoped `preferred_for` and a comparable baseline.

## Sources

- `doc-mcoplib-operator-manual` — manual pages 014 (`rms_norm`), 049
  (`fused_add_rms_norm`), 013 (`head_rms_norm`), 012
  (`rms_norm_dynamic_per_token_quant`), 108 (`sgl_fused_add_rmsnorm`).
- `repo-mcoplib-readme` — pinned mcoplib README and build context.
- `doc-mcoplib-c600-optimization-guide` — case A and case F source-reported
  numbers and C600-U hardware model.
- `doc-mcoplib-c500-optimization-guide` — vectorization, sub-warp reduction,
  occupancy guidance.
- `commit-mcoplib-bb5fab97837e` — non-contiguous RMSNorm input fix.
- `commit-mcoplib-39511c53f37e` — snapshot head used for every code path and
  SHA256 on this page.
- `exp-c500-device-query` — C500 runtime properties.
- `exp-c500-mcoplib-rms-norm` — executed installed-wheel RMSNorm lab: 59/59
  correctness and 1341.0 GB/s peak, with the provenance gap and the removed
  reference fallback documented.
- `sdk-maca-3-8-2-6` — compile-time environment and C550 absence.
