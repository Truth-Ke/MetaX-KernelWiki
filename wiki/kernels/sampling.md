---
id: kernel-sampling
title: Sampling and top-k selection on MACA
type: kernel
chips: [c500, c550]
tags:
  - maca
  - metax
  - sampling
  - topk
  - topp
  - reduction
  - scan
  - persistent-kernels
  - benchmark-suite
  - test
confidence: inferred
reproducibility: snippet
kernel_types: [sampling, topk, topp, reduction]
languages: [cuda-cpp, triton, tilelang]
dtypes: [fp32, bf16, int32]
related: [kernel-moe, kernel-quantization, kernel-flash-attention, pattern-vector-access-boundary-fault, technique-topk-aligned-vectorization]
sources:
  - doc-mcoplib-operator-manual
  - repo-mcoplib-readme
  - repo-mcflashinfer-readme
  - repo-tileops-readme
  - exp-c500-device-query
  - sdk-maca-3-8-2-6
  - exp-c500-sglang-sampling-20261218
variants:
  - variant_id: sampling-mcoplib-gumbel
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: mcoplib/triton_gumbel_sample.py
    code_sha256: 4b5368bda01a6de90059cf9c099856ceebdc5bbb9ed1a4588c0d027dbca49b1e
    backend: maca
    language: triton
    applicability:
      chips: [c500, c550]
      dtypes: [fp32, bf16]
      shape_constraints:
        - "logits [num_tokens, vocab_size]; expanded_idx_mapping [num_tokens]"
        - "temperature/seed [max_num_reqs]; pos [num_tokens]; optional logits_cache [reqs, cols, vocab]"
        - "apply_temperature, is_drafting, use_fp64, all_greedy flags; all_greedy requires every request temperature 0"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_triton_gumbel_sample.py
      tolerance: "bitwise determinism across repeats; fp64 reference path and abnormal-input cases in the test"
      notes: "Test read, not run. Triton kernel, not a C++ MACA kernel."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "no dedicated config; the test includes timing helpers"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Use for Gumbel-max categorical sampling, including speculative drafting and cached logits."
  - variant_id: sampling-mcoplib-persistent-topk
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/topk.cu
    code_sha256: b68ea37d42510d6d7d3064dced13328b8e8b6044df56b73d11e9ba04e3e78f81
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp32, int32]
      shape_constraints:
        - "logits [rows, cols] float32; lengths int32 1D or 2D; output [rows, topk] int32"
        - "logits/workspace on device; workspace uint8; topk template-dispatched"
        - "long sequences may take the sampled_topk path; otherwise the persistent filtered-topk path"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_persistent_topk.py
        - unit_test/test_topk.py
        - unit_test/test_large_context_topk.py
      tolerance: "top-k index equality against the reference in the tests"
      notes: "Tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/persistent_topk.json, fast_topk.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Float32 logits only; occupancy-tuned persistent grid."
  - variant_id: sampling-mcoplib-sampler
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/vllm/sampler.cu
    code_sha256: c313005c3062de1036b256ce35c96ee5cfe072e2f084db68df80ec777265b0fe
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp32, bf16, int32]
      shape_constraints:
        - "apply_repetition_penalties_(logits, prompt_mask, output_mask, repetition_penalties)"
        - "top_k_per_row_decode/prefill over logits [rows, cols] with row ends and next_n"
        - "indices int32; ties handled by the kernel's stable ordering"
    correctness:
      status: partial
      test_sources:
        - unit_test/test_top_k_per_row.py
        - unit_test/test_top_k_per_row_prefill_decode.py
      tolerance: "exact index equality (rtol=0, atol=0); tie and repeatability checks in test_top_k_per_row.py"
      notes: "Tests read, not run. No dedicated apply_repetition_penalties test was found."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmark/config/apply_repetition_penalties.json, top_k_per_row_decode.json"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Use for repetition penalties and row-wise top-k in the vLLM sampler."
  - variant_id: sampling-mcflashinfer
    repository: mcflashinfer
    source_commit: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
    code_path: csrc/sampling.cu
    code_sha256: c977eebc95b200f3e6d23b3030fbafa4fccc34b6d3c7e52a66d83565cdc44b68
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp32]
      shape_constraints:
        - "probs [batch, vocab] float32; uniform_samples [batch]; samples int32 [batch]"
        - "top-k, top-p, min-p, top-k+top-p, renorm, top-k mask, chain speculative sampling"
        - "vocab up to 128000 in tests; batch {1,7,333}"
    correctness:
      status: partial
      test_sources:
        - src/test_sampling.cu
      tolerance: "exact sampled-token equality for deterministic cases; statistical high-probability membership otherwise"
      notes: "GoogleTest source is not wired into a CMake target."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "src/bench_sampling.cu (nvbench, source-only)"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Only for a McFlashInfer AOT stack; tests are source-only."
  - variant_id: sampling-tileops
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/sampling/sampling_from_probs.py
    code_sha256: f7a396e036ef00fb8100abf80c76d5b77dc309d72e9c616bdef37728b4b4c06a
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp32]
      shape_constraints:
        - "SamplingFromProbsFwdOp: probs [B,V] float32, seed int64 [1], offset int64 [1], samples int32 [B]"
        - "each row finite, non-negative, positive total; zero-weight token is never drawn"
        - "MACA disables row splitting (parts=1); vec width from dtype; Philox RNG"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_sampling.py
      tolerance: "workloads/numerics.py defaults for floating outputs; indices compared exactly"
      notes: "Manifest SamplingFromProbsFwdOp at sampling.yaml:122; tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_sampling_from_probs.py"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "Spec-driven TileLang alternative; MACA row-split is disabled by design."
correctness_status: partial
benchmark_status: unmeasured
hardware_validation: source-reported
performance_claims: []
---

# Sampling and top-k selection on MACA

## Operator Contract

Sampling turns a row of logits/probabilities into one token id. The common
primitives are:

```text
categorical:  u ~ U(0,1); find first i with cumsum(probs[0..i]) > u
gumbel-max:   argmax(logits / temperature + Gumbel(0,1))
top-k:        keep the k largest logits, renormalize (optional)
top-p:        keep the smallest prefix whose cumulative probability >= p
min-p:        keep tokens with prob >= min_p * max_prob
penalty:      logits[token] /= penalty if token appeared in the prompt/output
```

| Entry | Inputs | Outputs | Dtypes |
|---|---|---|---|
| `mcoplib.triton_gumbel_sample.gumbel_sample` | `logits [T,V]`, `expanded_idx_mapping [T]`, `temperature [R]`, `seed [R]`, `pos [T]`, `apply_temperature`, `is_drafting`, optional `logits_cache`, `logits_cache_col`, `use_fp64`, `all_greedy` | sampled token ids | fp32/bf16 logits; int64 output |
| `persistent_topk` | `logits [rows,cols]`, `lengths`, `output [rows,topk]`, workspace | top-k ids | fp32 logits, int32 output |
| `apply_repetition_penalties_` | `logits`, `prompt_mask`, `output_mask`, `repetition_penalties` | in-place logits | fp32 |
| `top_k_per_row_decode/prefill` | `logits [rows,cols]`, row ends, `top_k`, `next_n` | int32 indices | fp32/bf16 logits |
| McFlashInfer `sampling_from_probs`, `top_k/p/min_p`, `chain_speculative_sampling` | `probs [batch,vocab]` fp32, `uniform_samples [batch]` | int32 samples, success flags | fp32 |
| TileOPs `SamplingFromProbsFwdOp` | `probs [B,V]` fp32, `seed [1]`, `offset [1]` | `samples [B]` int32 | fp32 |

This is the **thinnest evidence area** in the kernel corpus. Several entries
have only a source file and a test script; none has a stored benchmark result.

## Implementations (cross-repo)

- **mcoplib Gumbel sampling** (`mcoplib/triton_gumbel_sample.py`): a Triton
  implementation with `tl_rand32`/`tl_rand64` Philox helpers, a precompile-once
  path, a compute-bound grid, a split grid sized from a device profile, an
  `all_greedy` argmax fast path, optional fp64 accumulation, and draft-logits
  caching. It is Python/Triton, not a C++ MACA kernel.
- **mcoplib persistent top-k** (`op/vllm/topk.cu` + `persistent_topk.cuh`,
  `sampled_topk.cuh`): a persistent filtered-top-k kernel with an occupancy
  query, a workspace, and a `sampled_topk` path for long sequences. It also
  supports radix-style selection. Logits must be float32.
- **mcoplib vLLM sampler** (`op/vllm/sampler.cu`): `apply_repetition_penalties_`,
  `top_k_per_row_prefill`, and `top_k_per_row_decode`, with many specialized
  kernels (`topKPerRowPrefill`, `topKPerRowSingleBlockKernel`, `topkEmitKernel`,
  `topkRefineKernel`, `topkOverflowKernel`, one-shot/split/chunk-local/merge
  decode variants).
- **mcoplib SGLang/vLLM peers**: `op/sglang/csrc/speculative/speculative_sampling.cu`
  (`tree_speculative_sampling_target_only`), `eagle_utils.cu`, `packbit.cu`,
  and `op/vllm/candidate_blocks.cu`, `prepare_topk_scores.cu`,
  `region_topk_ids.cu`, `attention/dcp_stable_topk.cu`. These are separate
  surface areas; do not merge them into `persistent_topk`.
- **McFlashInfer** (`csrc/sampling.cu` + `include/flashinfer/sampling.cuh`):
  `SamplingFromProb`, `TopKSamplingFromProb`, `TopPSamplingFromProb`,
  `MinPSamplingFromProb`, `TopKTopPSamplingFromProb`, `TopPRenormProb`,
  `TopKMaskLogits`, `TopKRenormProb`, and `ChainSpeculativeSampling`.
- **TileOPs-Metax** (`src/tileops/_kernels/sampling/`): one seeded
  inverse-CDF draw per row, Philox RNG, `top_k_mask.py`, `top_p_mask.py`,
  `min_p_mask.py`, `top_k_top_p_mask.py`, and
  `chain_speculative_sampling.py`. The manifest family has six ops.

## Variants

| Variant | Repository | Commit | Path | Correctness | Selection |
|---|---|---|---|---|---|
| `sampling-mcoplib-gumbel` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `mcoplib/triton_gumbel_sample.py` | partial | supported |
| `sampling-mcoplib-persistent-topk` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/vllm/topk.cu` | partial | supported |
| `sampling-mcoplib-sampler` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/vllm/sampler.cu` | partial | supported |
| `sampling-mcflashinfer` | mcflashinfer | `4d23f89fab846c48f40dc096a90fcb2b3ea3e006` | `csrc/sampling.cu` | partial | experimental |
| `sampling-tileops` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/sampling/sampling_from_probs.py` | partial | supported |

Commit URLs:
`https://github.com/MetaX-MACA/mcoplib/commit/39511c53f37e309128284b5fd0097cbe3ee721de`,
`https://github.com/MetaX-MACA/McFlashInfer/commit/4d23f89fab846c48f40dc096a90fcb2b3ea3e006`,
`https://github.com/MetaX-MACA/TileOPs-Metax/commit/916221870e092fff9c2219ef7d15f2e52299e141`.

## MACA Implementation

The Gumbel sampler is a Triton kernel with explicit device profiling:

```python
# mcoplib/triton_gumbel_sample.py @ 39511c53
def gumbel_sample(
    logits,                    # [num_tokens, vocab_size]
    expanded_idx_mapping,      # [num_tokens]
    temperature,               # [max_num_reqs]
    seed,                      # [max_num_reqs]
    pos,                       # [num_tokens]
    apply_temperature,
    is_drafting,
    logits_cache=None,
    logits_cache_col=None,
    use_fp64=False,
    all_greedy=False,
):
    ...
    if all_greedy and logits_cache is None:
        return logits.argmax(dim=-1).view(-1)
```

The kernel chooses between a compute-bound grid
(`num_tokens x ceil(vocab/1024)`, one pass each) and a split grid sized from
`prof.num_cu * prof.programs_per_cu`. `all_greedy` is a caller-attested
property; the function does not synchronize to check temperatures.

`persistent_topk` (`op/vllm/topk.cu`) is a C++ persistent kernel. It queries
occupancy for `P::persistent_topk_kernel<TopK, VS>`, allocates a uint8
workspace, and dispatches `sampled_topk` when the sequence is long enough.
The host checks float32 logits, int32 lengths, int32 output, and 2D logits.

`op/vllm/sampler.cu` is the vLLM sampler. `apply_repetition_penalties_`
launches a grid over rows and vocab; `top_k_per_row_decode` selects among
one-shot, split, chunk-local, merge, and 2-pass row kernels based on shape and
shared memory. `top_k_per_row_prefill` has separate insertion/radix paths.
The decode tests assert exact index equality, including tie and repeatability
cases.

TileOPs' `SamplingFromProbsFwdKernel` is TileLang. It folds `vec` weights per
thread, folds a warp, and builds a segment table; the final search re-reads
only 32 vectors of the winning warp's lane. Float32 folds cover a warp's
groups, and sums above them are float64. On MACA, row splitting is disabled
(`parts = 1`), so one block owns a row.

McFlashInfer's sampling kernels are generic CUDA: `DeviceSamplingFromProb` is
shared by the plain/top-k/top-p/min-p/top-k-top-p kernels, with
scan/reduce algorithm and vector-size template parameters.

## Optimization Techniques

- **Persistent top-k**: one persistent grid and an occupancy query avoid
  per-row launch overhead and adapt to the device's resident blocks.
- **Radix / split selection**: the sampler uses radix and split-kernel paths
  for large vocabularies, with a refine pass to produce exact indices.
- **Gumbel-max**: replaces a cumulative-sum search with an argmax over
  perturbed logits; the Philox RNG makes the perturbation reproducible from
  `(seed, pos)`.
- **All-greedy fast path**: skips sampling entirely when every request has
  temperature 0 (caller-attested).
- **Cached logits**: speculative drafting can reuse a logits cache instead of
  recomputing the LM head.
- **Float64 accumulation**: optional `use_fp64` reduces draw-point drift for
  reproducibility-sensitive workloads.
- **Row-split control**: TileOPs disables row splitting on MACA (`parts=1`)
  because the device profile and shared-memory budget differ from NVIDIA.
- **Exact tie handling**: the sampler tests require stable, repeatable index
  selection; the kernels use min-index tie-breaks and deterministic radix
  passes.

## Hardware Applicability

**C500.** All five variants are compiled/run on C500 in their repositories.
The C500 device query reports 104 APs, a 64-thread wave, 2048 threads/AP, and
64 KiB shared memory. TileOPs' `get_sm_count` and `is_maca()` drive the
row-split decision; the Gumbel sampler profiles `num_cu`.

**C550.** Manual pages 050/085/179 claim C500/C550 (or wider) for the mcoplib
sampling/top-k ops. No C550 host was available and no file has a C550 branch;
source-reported only.

**C600-U.** No sampling variant has a C600-U-specific kernel or test. The
manual's chip strings for `persistent_topk` and `top_k_per_row_decode` include
C600/C600U, but there is no code or benchmark evidence.

## Installed-package observation (2026-12-18)

A one-card C500 GPU 0 run of SGLang `0.5.19+512ddff883.maca3.10.1.13`
(seed `20261218`) recorded 37/37 CPU/Python-only `SamplingParams` behavior
cases and 5/5 device renorm cases (`top_p_renorm_probs`/`top_k_renorm_probs`,
float32 `[3,16]`, `atol=rtol=1e-5`, zero-mask exact, row-sum error
`<=1.19e-7`). Greedy `temperature=0` normalizes to `temperature=1.0, top_k=1`;
invalid limits raise `ValueError`.

The package version embeds short commit `512ddff883` (full source SHA
unknown); results bind only to the recorded file/binary hashes. No server,
model forward, KV-cache, min-p/`sampling_from_probs`, other shapes/platforms,
or performance was tested. Evidence: `exp-c500-sglang-sampling-20261218`.

## Correctness

| Test | Method | Tolerance |
|---|---|---|
| `test_triton_gumbel_sample.py` | repeatability, fp64 path, abnormal inputs | bitwise determinism; fp64 reference |
| `test_persistent_topk.py`, `test_topk.py`, `test_large_context_topk.py` | torch top-k | index equality |
| `test_top_k_per_row.py` | torch top-k | exact (`rtol=0, atol=0`), ties and repeatability |
| McFlashInfer `src/test_sampling.cu` | CPU reference | exact token equality or statistical membership |
| TileOPs `tests/ops/test_sampling.py` | torch categorical reference | shared dtype table; exact indices |

Boundary cases: zero-temperature (greedy), all-zero/negative/NaN probabilities,
vocab not divisible by the vector width, top-k larger than the row length,
top-p exactly at a token boundary, repeated tokens for penalties, and
speculative chain rejection at the first draft.

No test was executed on this wiki host. `correctness_status` is `partial`
because test sources exist but none was run; the page's `confidence` is
`inferred` because the evidence is thin and the performance surface is
unmeasured.

## Performance

No benchmark was run. Available inputs:

- `benchmark/config/persistent_topk.json`, `fast_topk.json`,
  `fast_topk_transform_fused.json`, `fast_topk_transform_ragged_fused.json`,
  `apply_repetition_penalties.json`, `apply_candidate_mask.json`,
  `select_candidate_blocks.json`, `top_k_per_row_decode.json`,
  `region_topk_ids.json`, `prepare_topk_scores.json`,
  `stable_topk_gathered.json`, and the speculative/sampling configs.
- McFlashInfer `src/bench_sampling.cu` (nvbench, source-only).
- TileOPs `benchmarks/ops/bench_sampling_from_probs.py` and the five mask
  benchmarks.

No stored latency, throughput, or draw-quality result exists in the
repository for these variants. Do not cite a sampling number without a shape,
vocab, dtype, chip, and statistic.

## Variant Selection

1. **Gumbel-max sampling with drafting/cached logits**:
   `sampling-mcoplib-gumbel` (Triton).
2. **Long-context top-k over float32 logits**:
   `sampling-mcoplib-persistent-topk`.
3. **Repetition penalties or row-wise top-k in a vLLM-style sampler**:
   `sampling-mcoplib-sampler`.
4. **Already on McFlashInfer AOT**: `sampling-mcflashinfer`, experimental and
   untested.
5. **Spec-driven TileLang categorical draw**: `sampling-tileops`.

No variant is preferred: none has both a passing correctness run and a
benchmark run.

## Known Issues

- **Minimal evidence overall**: no benchmark was run, and several entries have
  only one test script. This page should not be used to justify a performance
  claim.
- **The Gumbel sampler is Triton, not a C++ MACA kernel**; its device profile
  is read at runtime and its split-grid heuristic depends on that profile.
- **`all_greedy` is caller-attested**; passing it incorrectly changes the
  algorithm to argmax without a GPU-side check.
- **`persistent_topk` accepts float32 logits only**; bf16/fp16 callers must
  convert first.
- **`apply_repetition_penalties_` has no dedicated test** in the unit_test
  directory; the top-k tests cover a different entry.
- **McFlashInfer tests/benchmarks are source-only** (no CMake target), and the
  README recommends AOT over JIT.
- **TileOPs disables row splitting on MACA**; a configuration tuned for NVIDIA
  row-split behavior will not match C500.
- **Tie semantics differ by kernel**: the sampler tests demand exact,
  repeatable indices; a kernel that changes tie-breaking is a correctness
  regression even if the top-k set is the same.
- **C600U sampling support is unverified** despite manual chip strings.
- **Do not merge the `topk_softmax` MoE gate with logits top-k**: they are
  different ops with different contracts (see `kernel-moe`).

## Sources

- `doc-mcoplib-operator-manual` — pages 050
  (`apply_repetition_penalties_`), 085 (`top_k_per_row_decode`), 179
  (`persistent_topk`), 088 (`topk_softmax`, a different MoE op), 187
  (`stable_topk_gathered`).
- `repo-mcoplib-readme` — pinned repository and build context.
- `repo-mcflashinfer-readme` — AOT/JIT guidance and unwired tests.
- `repo-tileops-readme` — sampling manifest family and MACA row-split policy.
- `exp-c500-device-query` — C500 runtime properties.
- `sdk-maca-3-8-2-6` — compile-time environment and C550 absence.
