---
id: template-kernel-archetypes
title: "Kernel archetype cards for operator templates"
type: template
library: shared
language: mixed
chips: [c500]
tags: [maca, metax, moe, gemm, attention, normalization, routing, topk, reduction, scan, paged-attention, cuda-cpp, mctlass-cpp, python, build, jit]
template_path: artifacts/templates
source_repo: shared
source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
source_paths:
  - op/fused_moe_gate_deepseek.cu
  - kernel/fused_moe_gate_deepseek.cuh
  - csrc/batch_decode.cu
  - include/flashinfer/attention/decode.cuh
  - include/mctlass/gemm/device/gemm_grouped.h
validation:
  status: partial
  chip: c500
  verified_cards: [gemm, attention, moe, elementwise, stencil, gather-scatter, transpose, row-reduction, scan]
  unverified_cards: []
contracts:
  - contract_id: masked-softmax-row-fp32
    operator: masked-softmax
    operator_aliases: [masked softmax, softmax masked]
    routes: [cuda-cpp]
    semantics: Normalize FP32 scores across the last axis using only kept entries.
    match: {layout: row-major, dtype: fp32, mask_dtype: uint8, axis: last, all_masked: excluded}
    fields:
      reference: Stable softmax after setting masked positions to negative infinity.
    pending: [hidden_size, input_stride]
    boundary: Contract from the round-10 standalone task. At least one uint8 keep value per row is required.
related:
  - template-mcoplib-moe-gate
  - template-mctlass-dense-gemm
  - template-mcflashinfer-batch-decode
  - pattern-memory-bound
  - pattern-compute-bound
sources:
  - repo-mcoplib-readme
  - repo-mcflashinfer-readme
  - repo-mctlass-readme-mx
  - sdk-maca-3-8-2-6
confidence: source-reported
---

# Kernel archetype cards for operator templates

The library templates fix the build, host binding, reference, test and benchmark
skeleton. These cards fix the part that changes with the kernel shape: thread
and block mapping, memory layout, launch, test shapes and the failure modes that
the shape introduces. A card is not a full implementation; the worked template
is the code, the card is the map for adapting it.

Every card in the table below has a recorded C500 evidence source. Library
templates cover GEMM, attention and MoE routing; standalone templates cover
elementwise, row-reduction and scan, stencil/convolution, and gather/scatter.
Transpose has an archived round-6 run but no local worked tree. The frontmatter
`source_commit` is the mcoplib pin;
the attention card also uses McFlashInfer `4d23f89fab846c48f40dc096a90fcb2b3ea3e006`
and the GEMM card uses mcTlass `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`.

| Card | Worked template | C500 evidence |
|---|---|---|
| GEMM | `template-mctlass-dense-gemm` | compile + run |
| Attention | [Contiguous decode](../kernels/paged-attention.md#worked-template), `template-mcflashinfer-batch-decode` | CUDA-C++ contiguous or paged library run |
| MoE routing | `template-mcoplib-moe-gate` | run |
| Elementwise | [SwiGLU](../kernels/activation.md#worked-template) | archived C500 run |
| Row reduction | [Masked softmax](operator-template-standalone-row-ops.md) | round-10 C500 replay |
| Scan / recurrent | [Inclusive cumprod](operator-template-standalone-row-ops.md) | round-10 C500 replay |
| Stencil / convolution | [Direct Conv2d](../kernels/stencil-conv.md#worked-template) | archived C500 run |
| Gather / scatter | [Scatter-add](../kernels/gather-scatter.md#worked-template) | archived C500 run |
| Transpose / layout | [Tiled transpose](../kernels/transpose.md) | round-6 |

## Stencil and direct convolution

Map one block to an output tile. Load the input tile plus its halo, with zero
for padding, then synchronize before reusing the tile across outputs. Predicate
tail stores. Compare to cross-correlation with asymmetric weights and nonzero
bias. Test no padding, flipped weights and omitted bias as negative controls.
Benchmark tile and tail shapes separately. See [Conv2d](../kernels/stencil-conv.md).

## Gather and scatter

Map adjacent lanes to adjacent columns. Zero scatter-add's destination, then
use global atomics or combine duplicate updates in shared memory. Compare hot
and distributed indices, including untargeted rows, with a fresh `np.add.at`
reference. Use a fixed-order reduction if bitwise repeatability is required.
See [scatter-add](../kernels/gather-scatter.md).

## Transpose and layout

Coalesce global reads and writes across a shared tile. Swizzle or pad the tile
to reduce bank conflicts. Use independent row and column bounds for rectangles
and partial tiles. Check odd dimensions bitwise and benchmark the aligned path
separately from the scalar tail. See [transpose](../kernels/transpose.md).

## Elementwise and fused elementwise

Use when each output element depends on the same position in one or two inputs
and an optional per-channel parameter: bias, GELU, SiLU, RoPE, residual add.

- **Mapping.** One thread per 16-byte vector. `vec = 16 / sizeof(T)`;
  `blocks = ceil(numel / (block * vec))`. The last vector is a scalar tail.
- **Memory.** Coalesced loads and stores; no shared memory; no
  synchronization.
- **Launch.** 256 or 512 threads; the block size trades occupancy against
  per-thread work.
- **Reference and test.** Aligned and unaligned hidden sizes, FP16/BF16/FP32,
  and a dtype the kernel rejects. Compare with a torch expression in FP32.
- **Benchmark.** Large `numel` is bandwidth-bound; a small tensor is dominated
  by the event-timer floor. Report bytes moved and use a burst between one
  event pair.
- **Failure modes.** A `float4` cast requires 16-byte alignment; a bias indexed
  with `idx % hidden_size` is wrong when the vector crosses a row; half and
  bfloat16 need an FP32 intermediate; in-place aliasing changes the reference.

Sources: `mcoplib/op/fused_bias_gelu.cu`,
`mcoplib/kernel/fused_gelu_kernel.h`, `McFlashInfer/csrc/activation.cu`.

## Row reduction (RMSNorm, LayerNorm, softmax)

Use when each row produces a scalar or a small state, then the row is scaled:
RMSNorm, LayerNorm, softmax, per-token quantization.

- **Mapping.** One block per row when `hidden` fits the block's vector budget;
  otherwise split the row across blocks and combine, or keep multiple rows per
  block. The reduction is warp-level first, then shared memory across warps.
- **Accumulation.** Sum in FP32 even when the input is FP16/BF16. The output is
  cast back to the input dtype.
- **Launch.** Block size follows `hidden / vec`; a row shorter than one vector
  needs a masked tail.
- **Reference and test.** Rows that are not a multiple of the block size,
  `hidden` values such as 37, 128, 512, 1002, 3072, 4096, 8192 and 16384,
  non-contiguous inputs, and a row shorter than one vector.
- **Benchmark.** The kernel is bandwidth-bound: count the row read, the weight
  read and the output write.
- **Failure modes.** A partial row reads past the allocation; a non-contiguous
  row changes the stride; accumulating in FP16 loses the mean; `eps` placement
  differs between `rsqrt(mean + eps)` and `1 / sqrt(mean + eps)`.

Sources: `mcoplib/kernel/rms_norm_vllm.cuh`,
`mcoplib/op/qk_rms_norm.cu`, `McFlashInfer/include/flashinfer/norm.cuh`,
`McFlashInfer/csrc/flashinfer_norm_ops.cu`. LayerNorm's mean-centered contract
and its TileOPs / flash-attn evidence are on `kernel-layernorm`; do not map
RMSNorm sources to it.

## Scan and recurrent state

Use when the output at position `t` depends on the state at `t-1`: chunked
delta rule, KDA, prefix scan, recurrent gated update, mamba.

- **Mapping.** One block per sequence or per chunk. The sequential dependency
  stays inside the block; chunks are combined by a second pass or by a
  prefix-scan kernel. The state lives in registers or shared memory between
  positions.
- **Launch.** The grid covers `batch * chunks`; the block covers the state and
  the feature tile.
- **Reference and test.** Short sequences, long sequences, chunk-boundary
  lengths, batch zero and state reset between calls. Compare the full state
  trajectory, not only the last position.
- **Benchmark.** Time scales with sequence length and state size; report both
  a short and a long sequence.
- **Failure modes.** A missing cross-chunk prefix produces a correct first
  chunk and wrong later chunks; a state that is not reset leaks between
  sequences; a different reduction order changes the low bits; workspace
  offsets must match the plan.

Sources: `mcoplib/op/chunk_gated_delta_rule_fwd_h_native.cu`,
`mcoplib/op/fused_sigmoid_gating_delta_rule_update_native.cu`.

## GEMM (dense and grouped)

Use for `C = A @ B` with an optional bias/epilogue, dense or grouped by expert.

- **Mapping.** CTA tile 128x128x128 for the validated C500 TN path; shared
  memory stages the A and B tiles; the warp-level MMA consumes them; the
  epilogue applies bias, activation or a direct store.
- **Layouts.** NT is the default (`A [M,K]`, `B [N,K]`), but NN, TN and TT are
  separate template arguments. The shape pre-check is `N % 4 == 0` and
  `K % 8 == 0` for the validated path; the kernel's `can_implement()` does not
  validate the shape.
- **Launch.** The grid covers `M/128 x N/128`; grouped GEMM adds a problem
  count and a per-group pointer/stride array.
- **Reference and test.** M=1 decode, square, wide and tall shapes; FP16 and
  BF16; FP32 accumulate; compare `max_abs` and `rmse`, not only allclose.
- **Benchmark.** Report GFLOPS and the shape; a small GEMM measures launch
  overhead, not the tensor core.
- **Failure modes.** Dense `device::MacaGemmUniversal` does not compile in SDK
  3.8.2.6; the generic `device::Gemm` path is a no-op/partial result on MACA;
  the grouped TN 128x128x128 specialization is the compile-verified path.
  `MacaSpecialTag == true` only says the specialization exists, not that the
  shape is valid.

Sources: `/opt/maca/include/mctlass/gemm/device/maca_gemm_grouped.h`
(MCTLASS 2.10.0 in MACA 3.8.2.6), `wiki/api/mctlass-example-dense-gemm.md`;
the public lineage header is `mcTlass/include/mctlass/gemm/device/gemm_grouped.h`.

## Attention (decode, prefill, MLA)

Use for paged KV decode, batched prefill, MLA or cascade attention.

- **Mapping.** Decode: one block per `(batch, q-head group)`, with the KV pages
  walked in tiles; prefill: one block per `(batch, q-tile)` with the causal
  mask. Online softmax keeps the running max and sum; split-K adds a workspace
  and a combine step.
- **Plan and run.** The library separates `plan` (page table, work
  partitioning, workspace) from `run` (the kernel). The plan depends on batch,
  page size, head counts and sequence lengths; the run depends on the current
  Q and KV contents.
- **Layouts.** NHD and HND page layouts; GQA repeats each KV head across
  `num_qo_heads / num_kv_heads` Q heads; head dim 128 or 256.
- **Reference and test.** Page sizes 1/16/32, sequence lengths 1 and long,
  GQA group sizes 1/4/8, FP16/BF16, an invalid page id, and a last page that is
  partially filled.
- **Benchmark.** Report batch, sequence length, page size, head counts and
  head dim. Exclude the plan from the run timing; state whether the plan is
  reused.
- **Failure modes.** A plan built for one batch cannot be reused for another;
  the page-table layout is not the tensor layout; the scale is
  `1/sqrt(head_dim)` unless overridden; LSE is optional and changes the
  reference; workspace sizes are part of the ABI.

Sources: `McFlashInfer/csrc/batch_decode.cu`,
`McFlashInfer/include/flashinfer/attention/decode.cuh`,
`McFlashInfer/src/test_batch_decode.cu`,
`McFlashInfer/src/bench_batch_decode.cu`.

## MoE routing (gate, top-k, scatter)

Use for the gate before the expert GEMMs: sigmoid or softmax scores,
correction bias, grouped top-k, renormalization, routed scaling and optional
shared experts.

- **Mapping.** One block per token. The block size is the expert count; each
  thread owns one expert score. A warp-level sort selects the top-k; the group
  mask keeps only the top groups; the selected ids are scattered to the output.
- **Outputs.** Routing weights in FP32 and expert ids in INT32, both
  `[tokens, topk]`; the caller preallocates them.
- **Reference and test.** Expert counts 256, 320, 384 and 448; top-k 8 and 9;
  group counts 8 and 1; FP16/BF16/FP32; renormalize on and off; a scale factor
  other than 1. Compare sorted rows because the top-k order is not stable.
- **Benchmark.** Tokens 4096 with 256 experts; the kernel is bandwidth-bound
  on the score matrix.
- **Failure modes.** The top-k order differs from the reference but the sorted
  set is equal; the group mask must use `scores + bias` for selection but the
  un-biased score for the returned weight; DeepSeek and SGLang apply the
  routed scale in opposite directions; shared experts change the valid top-k;
  the weight tensor must be FP32 even when the scores are BF16.

Sources: `mcoplib/op/fused_moe_gate_deepseek.cu`,
`mcoplib/kernel/fused_moe_gate_deepseek.cuh`,
`mcoplib/unit_test/test_fused_moe_gate_deepseek.py`,
`mcoplib/benchmark/runners/mcoplib_mxbenchmark_fused_moe_gate_deepseek_runners.py`.
