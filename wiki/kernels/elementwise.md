---
id: kernel-elementwise
title: "Streaming elementwise ops: add, bias add and dropout"
type: kernel
chips: [c500, c550]
tags:
  - maca
  - metax
  - elementwise
  - elementwise-fusion
  - kernel-fusion
  - vectorized-loads
  - coalescing
  - memory-bound
  - in-place-update
  - fused-add
  - row-major
  - contiguous
  - operator-manual
  - test
  - benchmark-suite
confidence: source-reported
reproducibility: snippet
kernel_types: [elementwise]
languages: [cuda-cpp, tilelang]
dtypes: [fp16, bf16, fp32, int32]
related:
  - template-kernel-archetypes
  - kernel-activation
  - technique-vectorized-loads
  - pattern-silent-wrong-answer
  - kernel-flash-attention
  - kernel-rmsnorm
sources:
  - commit-mcoplib-39511c53f37e
  - doc-mcoplib-operator-manual
  - repo-mcoplib-readme
  - repo-tileops-readme
  - exp-c500-mctriton-vector-add-matmul
  - exp-c500-gpubenchmark-memory
  - exp-c500-device-query
  - doc-metax-c550-product-summary
contracts:
  - contract_id: elementwise-vector-add
    operator: vector-add
    operator_aliases: [elementwise add, add, vector add, residual add, bias add]
    routes: [cuda-cpp, tilelang]
    semantics: "out = a + b with alpha=1; TileOPs broadcasts per torch.broadcast_shapes, mcoplib requires identical shapes."
    variants:
      - elem-mcoplib-fused-bias-dropout
      - elem-tileops-add
    match:
      layout: contiguous
      dtype: [bool, uint8, int8, int32, fp16, bf16, fp32]
      broadcast: [none, bidirectional]
      inplace: false
      alpha: 1
    fields:
      broadcast: "TileOPs: torch.broadcast_shapes(A,B); ranks are left-padded with 1, size-1 dims expand, output is [*broadcast(A,B)]. mcoplib: no broadcast; both operands are flat-indexed as equal shapes."
      alpha: "TileOPs AddFwdOp computes input + alpha*other; alpha is keyword-only and baked into the kernel (default 1). mcoplib has no alpha."
      inplace: "Both variants allocate a new output; neither has an out= or in-place add form."
      dtype: "TileOPs add admits bool/uint8/int8/int16/int32/int64/fp16/bf16/fp32 in its manifest; the match and variant lists use the controlled-vocabulary subset (int16/int64 are omitted). mcoplib admits fp16/bf16 only."
    pending: [input_stride, broadcast_pair, alpha_value, numel_alignment, out_alias]
    variant_conditions:
      elem-tileops-add: "AddFwdOp(alpha=1); any torch-broadcastable pair; arithmetic width follows the input dtype."
      elem-mcoplib-fused-bias-dropout: "call with dropout_prob=0.0; equal-shape contiguous fp16/bf16; the `residual` argument is the second addend."
    boundary: "Plain add only (alpha=1). Residual add is the same contract with b=residual; mcoplib's entry is a p=0 add. Broadcast bias add requires TileOPs. No variant offers an out= or in-place add. Vector scale is not a variant here: use a broadcast MulFwdOp or a fused quant kernel."
    evidence: [commit-mcoplib-39511c53f37e, repo-tileops-readme, doc-mcoplib-operator-manual]
  - contract_id: elementwise-bias-dropout
    operator: bias-dropout
    operator_aliases: [fused_bias_dropout, bias add dropout, dropout add, bias-dropout]
    routes: [cuda-cpp, tilelang]
    semantics: "out = dropout(x + bias): inverted dropout keeps (x+bias)/(1-p) and zeros dropped entries; p=0 reduces to x+bias; training=False is identity."
    variants:
      - elem-mcoplib-fused-bias-dropout
      - elem-tileops-add
      - elem-tileops-dropout
    match:
      layout: contiguous
      dtype: [fp16, bf16, fp32]
      dropout_p: "0..1"
      seed: [fixed, generator]
      inplace: [false, true]
    fields:
      bias: "TileOPs AddFwdOp applies a broadcastable [H] bias; mcoplib passes bias=nullptr and adds `residual`, which manual page 001 calls residual/bias."
      dropout: "Inverted dropout: kept elements scale by 1/(1-p); p=1 zeros; p=0 identity; training=False identity. mcoplib implements only p=0."
      seed: "TileOPs seed=k uses the Philox stream k at offset 0; seed=None reads torch's default CUDA generator seed/offset and advances the offset. Same seed and same compiled thread layout replay the mask; a different threads/num_per_thread config draws a different mask. The mask is TileOPs' own, not torch's."
      inplace: "TileOPs DropoutFwdOp(inplace=True) runs the out-of-place kernel, copies the result into input and returns input; no variant fuses the write. mcoplib always allocates a new output."
    pending: [bias_shape, dropout_p, seed, training, inplace, input_stride]
    variant_conditions:
      elem-mcoplib-fused-bias-dropout: "dropout_prob must be 0.0; computes input+residual; bias is ignored (nullptr)."
      elem-tileops-add: "supplies the x+bias pass; run it before dropout."
      elem-tileops-dropout: "supplies dropout(y) alone; no bias."
    boundary: "No variant executes dropout(x+bias) in one pass. mcoplib fused_bias_dropout rejects dropout_prob != 0 with 'Dropout not implemented yet' and ignores bias; TileOPs AddFwdOp and DropoutFwdOp are two launches, so composition costs an extra read and write of the intermediate. flashattn has dropout fused inside attention only (kernel-flash-attention), not a standalone entry, and its hdim512 forward has a sign bug. There is no standalone dropout tree in mcoplib."
    evidence: [commit-mcoplib-39511c53f37e, doc-mcoplib-operator-manual, repo-tileops-readme]
variants:
  - variant_id: elem-mcoplib-fused-bias-dropout
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/fused_bias_dropout.cu
    code_sha256: 4863784a78b9850f691022d5f23f8f7f3c89d32fa94b5805a7392fe975910652
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "input, residual and output are equal-shape contiguous CUDA tensors; output = empty_like(input); numel is input.numel()"
        - "numel % 8 == 0 takes fused_bias_add_kernel (8 elements per thread via float4); numel % 8 != 0 takes fused_bias_add_kernel_na (scalar tail)"
        - "dropout_prob must be 0.0; any other value raises TORCH_CHECK; the bias argument is passed as nullptr"
        - "the aligned kernel guards idx < numel but accesses idx << 3, so exact coverage needs numel a multiple of blockDim*8 = 4096; other multiples of 8 overrun (see Known issues)"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_bias_dropout.py
      tolerance: "torch.allclose(atol=1e-4, rtol=1e-4) against F.dropout(p=0, training=True) + residual"
      notes: "Only (4096,4096) fp16/bf16; the bias tensor is passed but never used; p > 0 asserts. The pinned C500 CSV reports Acc_Pass=Yes with Cos_Dist 0.0..-1.19e-7 across 11 shapes, but the aligned-path boundary is not covered. Tests read, not run."
    performance:
      status: measured-unverified
      claims: []
      benchmark_source: "benchmark/statistics/mcoplib_ops_performance_C500.csv (prob=0.0 rows); runner benchmark/runners/mcoplib_mxbenchmark_fused_bias_dropout_runners.py; config benchmark/config/fused_bias_dropout.json"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Use only as a p=0 same-shape residual add. It is neither a dropout nor a bias implementation, and the aligned path overruns for numel not a multiple of 4096."
  - variant_id: elem-tileops-add
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/elementwise/arithmetic.py
    code_sha256: 0da77989e3c27b9c7247accb22395cda8bafa7be0fec0dd79d4e02bbef064d89
    backend: maca
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [bool, uint8, int8, int32, fp16, bf16, fp32]
      shape_constraints:
        - "manifest AddFwdOp: input [*A], other [*B], output [*broadcast(A,B)]; T includes bool/uint8/int8/int16/int32/int64/fp16/bf16/fp32; alpha is keyword-only, default 1"
        - "supported_archs [80,86,89,90]; C500 reports compute capability 8.0, so it is admitted"
        - "strategy: register_copy for same-shape operands, explicit_parallel for broadcast, direct for bool; 16 B per thread by default"
        - "the op wrapper calls .contiguous() on both operands; no out= or in-place form"
        - "broadcast lowering coalesces adjacent dims and synthesizes compile-time divmod offsets, with stride 0 where an operand broadcasts"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_elementwise_binary_broadcast.py
        - tests/ops/test_elementwise_compile.py
      tolerance: "workloads/numerics.py compare_outputs; float references are computed in fp32 (_in_float32); most non-add ops use Exact()"
      notes: "AddFwdOp cases include (3,1)x(1,4) bidirectional broadcast, the (4,1088)/(5,1088)/(3,5000) tails and the compile test; the ragged channel-broadcast and bias-row grids exercise other binary ops. AddFwdOp has no entry in tests/xfail_whitelist.py. Tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_elementwise.py; on MACA it runs compare_torch (verify and time); no stored result"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "The only broadcast-capable add here; the manifest and workload rows are the contract."
  - variant_id: elem-tileops-dropout
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/elementwise/dropout.py
    code_sha256: e81976dc64e0c2fb2368a86ea9702d6abf99b5e825764870cd49569065d2ae47
    backend: maca
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "DropoutFwdOp: input [*S], output same shape/dtype; p in [0,1]; training bool; inplace and seed are keyword-only"
        - "the op short-circuits p=0 (clone or input), p=1 (zeros or input.zero_()) and training=False (clone or input); the kernel handles 0 < p < 1"
        - "kernel: flat N elements, threads 256, num_per_thread 4 for fp32 and 8 for 16-bit; per-thread T.rng_init(seed, off=offset) plus T.rng_rand_float (Philox4_32_10 by default)"
        - "supported_archs [80,86,89,90]; the mask depends on the compiled thread layout; seed=None reads and advances torch's default CUDA generator offset, which is not allowed during CUDA graph capture"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_dropout.py
        - tests/ops/test_elementwise_compile.py
      tolerance: "kept elements exactly x/(1-p) (got == where(got != 0, scaled, 0)); drop count within 6 sigma + 1 on 4M elements; p=0/p=1 exact; determinism by torch.equal"
      notes: "Tests cover statistical rate p in {0.1,0.3,0.5}, scale, same-seed replay, different seeds, p=0/p=1/training=False, shape preservation, fresh masks, inplace, and torch.compile(fullgraph). Mask-level parity with torch is deliberately not asserted. Tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_elementwise.py::test_dropout_bench; on MACA it runs compare_torch (verify and time); no stored result"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "The only standalone dropout here; pair it with elem-tileops-add for the x+bias input."
correctness_status: partial
benchmark_status: measured-unverified
hardware_validation: source-reported
performance_claims:
  - chip: c500
    dtype: fp16
    shape: "(16384, 4096), prob=0.0, equal-shape vector/residual add"
    metric: effective global-memory bandwidth
    unit: GB/s
    statistic: throughput
    value: 1368.4
    source_id: commit-mcoplib-39511c53f37e
    evidence_level: source-reported
    variant_id: elem-mcoplib-fused-bias-dropout
    baseline: "1358 GB/s C500 read+write envelope (exp-c500-gpubenchmark-memory); BWUtil 0.742 against the tool's 1843 GB/s peak"
    benchmark_source: "benchmark/statistics/mcoplib_ops_performance_C500.csv"
    repetitions: 10198
    source_locator: "row op_name=fused_bias_dropout, Shape=(16384 4096), dtype=float16; GPU Time=0.0002942438411712647 s; GlobalMem BW=1368433685467.1348 B/s; BWUtil=0.7424"
  - chip: c500
    dtype: fp32
    shape: "1<<20 elements, flat vector add, BLOCK_SIZE=1024"
    metric: vector-add latency
    unit: ms
    statistic: median
    value: 0.0233
    source_id: exp-c500-mctriton-vector-add-matmul
    evidence_level: measured
    maca_version: "3.8.2.6"
    compiler_version: "mxcc 1.0.0 (890c70f3aa)"
    driver_version: "KMD 2.15.9"
    source_locator: "artifacts/examples/mctriton/vector_add_matmul/results.txt: 'VECADD median_ms 0.02330 mean_ms 0.02375'; max_abs_diff 0.0"
    benchmark_source: exp-c500-mctriton-vector-add-matmul
---

# Streaming elementwise ops: add, bias add and dropout

## Overview

These are the **Streaming** basis: each output element reads the same position in
one or two inputs and writes once. There is no cross-lane dependence, no
reduction, no shared memory and no barrier. An FP16 add moves 6 bytes (2 reads +
1 write) for one flop, so the kernel is bandwidth-bound and the only levers are
vector width, coalescing, alignment and avoiding extra passes. This page is the
concrete home of the Elementwise card in
[kernel archetypes](../templates/kernel-archetypes.md).

Two real worked trees exist:

- **mcoplib CUDA-C++** `fused_bias_dropout`: despite the name it is `x + residual`
  at `dropout_prob == 0`; dropout and bias are not implemented.
- **TileOPs-Metax TileLang** `AddFwdOp` (broadcast add, `a + alpha*b`) and
  `DropoutFwdOp` (standalone inverted dropout with Philox seeds).

**Requested ops with no standalone worked tree.** `dropout(x + bias)` fused in one
kernel has no implementation in these trees: mcoplib rejects `p != 0` and ignores
bias, and TileOPs composes two launches. A separate vector-scale kernel also does
not exist here; scale is a broadcast multiply or a fused quant kernel. flashattn
dropout exists only fused inside attention (see [kernel-flash-attention](flash-attention.md)),
so it is not a variant on this page.

## Contract routing

| Caller condition | Contract | Candidate variants | Check before use |
|---|---|---|---|
| same-shape add / residual add, fp16/bf16, contiguous | `elementwise-vector-add` | `elem-mcoplib-fused-bias-dropout` (p=0), `elem-tileops-add` | equal shape, contiguous, aligned-path `numel` multiple of 4096 for mcoplib |
| broadcast add or bias add `[H]` over `[M,H]` | `elementwise-vector-add` | `elem-tileops-add` only | broadcast pair, `alpha`, dtype |
| dropout(x), training, `0 < p < 1` | `elementwise-bias-dropout` (partial) | `elem-tileops-dropout` | seed/offset, `p`, `inplace`, mask is not torch's |
| dropout(x + bias) in one pass | `elementwise-bias-dropout` | none; compose `elem-tileops-add` + `elem-tileops-dropout` | extra read/write of the intermediate |
| dropout p=0 (identity add) | either contract | mcoplib (add) or TileOPs add / dropout short-circuit | p=0 path launches no RNG kernel |
| standalone dropout from flashattn | no contract here | none | fused in attention only |

`query.py --operator vector-add --contract broadcast=bidirectional` returns only
the TileOPs candidate; `--operator bias-dropout --contract dropout_p=any` returns
the two composition pieces plus the p=0 mcoplib entry. Read each contract's
`pending` fields before dispatching.

## Variant ledger (exact pins)

| Variant | Repository | Commit | Path | SHA256 |
|---|---|---|---|---|
| `elem-mcoplib-fused-bias-dropout` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/fused_bias_dropout.cu` | `4863784a78b9850f691022d5f23f8f7f3c89d32fa94b5805a7392fe975910652` |
| `elem-tileops-add` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/elementwise/arithmetic.py` | `0da77989e3c27b9c7247accb22395cda8bafa7be0fec0dd79d4e02bbef064d89` |
| `elem-tileops-dropout` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/elementwise/dropout.py` | `e81976dc64e0c2fb2368a86ea9702d6abf99b5e825764870cd49569065d2ae47` |

- **mcoplib.** Manual page 001 declares C500/C550/C588/C600, fp16/bf16, equal
  shapes, `dropout_prob=0.0` only. The host launches 512 threads and one block per
  4096 elements; `numel % 8 == 0` selects the 8-element `float4` kernel, otherwise
  `_na` handles a scalar tail. The `bias` argument is commented out and the host
  passes `nullptr` at `op/fused_bias_dropout.cu:39,48,59,68`.
- **TileOPs add.** `AddFwdKernel` is `AlphaScaledBinaryKernel` with
  `_combine = a + scaled_b` (`arithmetic.py:56-63`); `alpha=1` skips the scalar
  multiply. `BinaryKernel` lowers broadcast dimensions to compile-time zero strides
  and one flat output (`_base.py:289-459`).
- **TileOPs dropout.** Inverted dropout with `scale = 1/(1-p)`; the op wrapper
  short-circuits p=0/p=1/training=False and flattens the input before the kernel
  (`_ops/elementwise/dropout.py:75-110`).

## Kernel shape

The mcoplib aligned kernel is the whole Streaming pattern in 20 lines: one
16-byte vector per thread, `half2`/`bfloat162` adds, one store.

```cuda
// kernel/fused_bias_dropout_kernel.h:13-32 @ 39511c53 (verbatim)
int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx < numel) {
    T2 input_val[4];
    // T2 bias_val[4];
    T2 residual_val[4];
    T2 output_val[4];

    *(float4*)(&input_val[0]) = *(float4*)(&input[idx << 3]);
    // *(float4*)(&bias_val[0]) = *(float4*)(&bias[idx << 3]);
    *(float4*)(&residual_val[0]) = *(float4*)(&residual[idx << 3]);

    LOOP_UNROLL
    for (int i = 0; i < 4; i++) {
        output_val[i] = __hadd2(input_val[i], residual_val[i]);
    }

    *(float4*)(&output[idx << 3]) = *(float4*)(&output_val[0]);
}
```

The TileOPs dropout kernel binds the seed and offset as launch arguments and draws
one uniform per element from per-thread RNG state:

```python
# src/tileops/_kernels/elementwise/dropout.py:94-105 @ 91622187 (verbatim)
with T.Kernel(T.ceildiv(N, block_size), threads=threads_arg) as bx:
    T.rng_init(seed, off=offset)
    for i, j in T.Parallel(threads_arg, npt_arg):
        idx = (bx * threads_arg + i) * npt_arg + j
        rand_val = T.rng_rand_float()
        if idx < N:
            keep = rand_val >= T.cast(p, "float32")
            y[idx] = T.if_then_else(
                keep,
                x[idx] * T.cast(scale, x[idx].dtype),
                T.cast(0.0, x[idx].dtype),
            )
```

## Correctness and tests

No kernel on this page was executed on a C500/C550 by the wiki; statuses come from
reading the in-repo tests and from the pinned benchmark CSV.

- **mcoplib add.** `unit_test/test_bias_dropout.py` checks
  `F.dropout(p=0, training=True) + residual` with `allclose(atol=1e-4, rtol=1e-4)`
  on `(4096,4096)` fp16 and bf16. The `bias` tensor is passed but never used, and
  `p > 0` asserts. The test's shape is exactly aligned (`numel = 16,777,216` is a
  multiple of 4096), so it cannot catch the guard bug below. The stored C500 CSV
  reports `Acc_Pass=Yes` and `Cos_Dist` between `0.0` and `-1.19e-7` for 11 shapes.
- **TileOPs add.** Bidirectional broadcast `(3,1)x(1,4)`, channel broadcast with a
  ragged inner dim, staged row broadcast, and bias-row grids are compared against
  torch; float references run in fp32. `AddFwdOp` is registered in the compile
  contract and is not in the MACA xfail whitelist.
- **TileOPs dropout.** Tests check exact `1/(1-p)` scaling of kept elements, a
  six-sigma drop rate on 4M elements, same-seed replay (`torch.equal`), different
  seeds, p=0/p=1/training=False, shape preservation, a fresh mask per call,
  in-place identity, and `torch.compile(fullgraph)`. Mask-level parity with torch
  is intentionally not asserted because the Philox layout is TileOPs' own.

All three variants are `partial`: tests exist and were read, but no test run is
bound to the pinned commit. The stored C500 rows are a repo benchmark record, not
a wiki re-run.

## Performance evidence

Two real records exist; neither promotes a variant to `benchmarked`.

| Record | Chip / dtype | Shape | Metric | Value | Provenance |
|---|---|---|---|---|---|
| mcoplib add, p=0 | C500 / fp16 | (16384, 4096) | GPU time / effective BW | 0.294 ms / 1368.4 GB/s | `benchmark/statistics/mcoplib_ops_performance_C500.csv` @ `39511c53` |
| mcoplib add, p=0 | C500 / fp16 | (8192, 4096) | GPU time / effective BW | 0.158 ms / 1277.4 GB/s | same CSV |
| mcTriton vector add | C500 / fp32 | 1<<20 elements | median latency | 23.30 us | `exp-c500-mctriton-vector-add-matmul` |

The mcoplib numbers are the repo's stored mxbench rows: the runner counts two
reads plus one write (`3 * numel * 2` bytes for fp16), `Samples=10198` for the two
large shapes, and the tool reports `BWUtil=0.742` against its 1843 GB/s peak. The
1368.4 GB/s row is within ~1% of the 1358 GB/s read+write envelope measured by
gpuBenchmark on a C500 (`exp-c500-gpubenchmark-memory`), so it is at the copy
roofline by inference, not by a same-traffic measurement. Small rows are
launch-bound: `(1, 2048)` records
16.9 us cold / 22.7 us batch, and its bytes model gives well under 1 GB/s.

The mcTriton lab is one shape on one installed build (`triton 3.6.0+metax3.8.2.2`,
MACA 3.8.2.6), exact against `x + y` (max diff 0.0). The page records latency only;
no GB/s was recorded, so it is not used as a bandwidth claim.

The TileOPs variants are **unmeasured**. `benchmarks/ops/bench_elementwise.py` on
MACA runs `compare_torch` (verify plus time) but stores no result, and no C500/C550
run is recorded. Do not transfer the fp16 mcoplib number to TileLang.

## Known issues and traps

1. **mcoplib aligned-path out-of-bounds guard.** The kernel indexes
   `input[idx << 3]` / `output[idx << 3]` but guards `idx < numel` (element
   count), at `kernel/fused_bias_dropout_kernel.h:13-32`. With 512 threads and 8
   elements per thread, exact coverage requires `numel` to be a multiple of 4096.
   For any other multiple of 8 the last block runs past the tensor: `(1, 2048)`
   launches 512 threads that cover 4096 elements, overrunning by 2048 elements
   (4 KiB fp16); `numel=8` overruns by 56 elements. The only unit-test shape is
   exactly aligned, so it cannot catch this. Source-read; no runtime test. This is
   a [silent wrong answer](../patterns/silent-wrong-answer.md) / memory-corruption
   trap, not a wrong on-tensor value in the covered portion.
2. **mcoplib checks neither shape nor stride.** `numel` comes from `input` and
   the residual is indexed as if it had the same element count
   (`op/fused_bias_dropout.cu:37-73`); a shorter residual reads out of bounds.
   Dtype is checked incidentally: `residual.data_ptr<at::Half>()` raises
   `expected scalar type Half but found Float` before launch. The manual's
   "shapes and dtypes must match" is therefore only half-enforced.
3. **mcoplib bias is dead.** The bias loads and adds are commented out and the host
   passes `nullptr`; the test passes a bias tensor but never references it. Manual
   page 001 still calls the second argument residual/bias.
4. **mcoplib dropout is dead.** `dropout_prob != 0` raises
   `"Dropout not implemented yet"` (`op/fused_bias_dropout.cu:78-80`); there is no
   seed or offset API. The autograd wrapper's backward is only the add derivative.
5. **Mask vs scale.** Inverted dropout scales kept elements by `1/(1-p)`; the mask
   is not recorded. TileOPs' mask is Philox-derived and differs from torch's for
   the same generator state. Same seed and same compiled layout replay; changing
   `threads`/`num_per_thread` changes the mask. `seed=None` reads and advances
   torch's generator offset, which is illegal during CUDA graph capture, so a
   captured call needs an explicit `seed`.
6. **In-place aliasing.** Neither kernel writes in place. TileOPs
   `DropoutFwdOp(inplace=True)` copies the out-of-place result back, so it still
   needs both buffers; the add has no inplace/`out=` form at all. A caller that
   assumes a single-pass in-place write may alias an input the kernel still reads.
7. **Broadcasting.** mcoplib has no broadcast and no shape check: a `[H]` bias
   cannot be passed as `residual` for an `[M,H]` input. TileOPs constructs
   zero-stride broadcast operands; the usual trap is indexing a bias with
   `idx % hidden_size` so that a 16-byte vector crossing a row reads the wrong
   lane. Use `AddFwdOp` instead of hand-rolling the bias index. The op wrapper
   calls `.contiguous()` on non-contiguous operands, which is correct but adds a
   hidden copy and its traffic.
8. **Alignment and vector width.** mcoplib uses 16-byte `float4` loads and
   `__hadd2`; the `numel % 8 != 0` path is per-element `_na`. TileOPs defaults to
   16 bytes per thread and picks `register_copy`/`explicit_parallel`/`direct` from
   the shape and dtype. A scalar tail or a non-multiple hidden size is a separate
   path; benchmark it separately.
9. **flashattn dropout is not stand-alone.** It is fused inside attention
   (`kernel-flash-attention`), and the hdim512 dense forward applies dropout with
   the wrong sign encoding (`flash_fwd_kernel_k256.h:495`), turning dropped P
   entries into `-p`. Do not treat it as a general dropout implementation.
10. **TileOPs supported_archs is `[80,86,89,90]`.** C500 reports compute
    capability 8.0, so it passes; C550 is family-inherited from C500 with no C550
    run. C600U is not claimed here.

## Related pages

- [Kernel archetype cards](../templates/kernel-archetypes.md) — the Elementwise
  card this page implements.
- [Gated activations](activation.md) — the same 128-bit streaming pattern with
  fused bias/GELU/SwiGLU variants.
- [Vectorized loads and 128 B transactions](../techniques/vectorized-loads.md) —
  the access-width rules behind both kernels.
- [Silent wrong answers](../patterns/silent-wrong-answer.md) — aliasing, layout
  and guard traps, including the mcoplib overrun above.
- [FlashAttention-2](flash-attention.md) — dropout fused inside attention, not a
  stand-alone variant.
- [RMSNorm](rmsnorm.md) — residual add fused with a row reduction; not a plain
  streaming add.

## Sources

- `commit-mcoplib-39511c53f37e` — mcoplib snapshot head; every mcoplib path,
  SHA256 and the stored C500 benchmark CSV.
- `doc-mcoplib-operator-manual` — page 001 `fused_bias_dropout`: C500/C550
  support, equal-shape residual add, fp16/bf16, `dropout_prob=0.0` only.
- `repo-mcoplib-readme` — mcoplib namespace and build context.
- `repo-tileops-readme` — TileOPs snapshot at `91622187` and its MACA state.
- `exp-c500-mctriton-vector-add-matmul` — executed C500 vector-add lab
  (1<<20 fp32, exact, median 23.30 us).
- `exp-c500-gpubenchmark-memory` — 1358 GB/s C500 read+write bandwidth envelope.
- `exp-c500-device-query` — C500 compute capability 8.0, 64-thread wave, 64 KiB
  shared memory.
- `doc-metax-c550-product-summary` — C550 is the same XCORE 1.0 family as C500;
  C550 applicability is family-inherited, not measured.
