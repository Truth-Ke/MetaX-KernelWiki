---
id: technique-split-k
title: Split-K and split-KV reduction
type: technique
chips: [c500, c550, c600u]
tags: [maca, split-k, paged-attention, flash-mla, attention, reduction, tile-scheduling, decode, gemm]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The MxN (or head x batch) plane does not provide enough tiles to fill 104 APs"
  - "A workspace and a combine/reduction step are available"
related:
  - technique-persistent-kernels
  - technique-wave-reduction
  - technique-double-buffering
  - technique-epilogue-fusion
sources:
  - doc-metax-gemm-optimization
  - repo-flashmla-kernel-traits
  - repo-flashmla-readme
  - repo-flashattn-kernel-traits
  - repo-mcoplib-readme
  - repo-mctlass-readme-mx
symptoms:
  - reduction-bottleneck
  - atomic-contention
  - wave-tail
  - low-throughput
evidence_basis: "Verbatim FlashMLA combine and mcoplib paged-attention v2 launchers plus vendor GEMM notes. No split-K benchmark was run for this page."
---

# Split-K and split-KV reduction

## Problem

Decode GEMMs and attention have a small M (tokens or heads) and a large K (the
contraction or KV length). Tiling MxN alone can produce fewer threadblocks than
the 104 C500 APs, so most of the GPU idles even though each block has plenty of
work. Split-K partitions the K dimension across extra blocks: each block
computes a partial result over its K bucket, and a second step reduces the
partials. The technique buys occupancy at the cost of a workspace, extra global
traffic and a reduction step. It is the right tool only when plane parallelism
is insufficient.

## Mechanism

### GEMM modes

The MACA GEMM notes describe two split-K modes:

- **AtomicAdd mode**: initialize `C0 = C0 * beta`, then each K partition does
  `C0 += partial * alpha` with atomics. No workspace, but the result depends on
  atomic order and contention grows with the number of partitions.
- **Reduction mode**: each partition writes a separate `C[1..nk]` buffer, then
  `CalcDstReduction` sums them. Deterministic and contention-free, but it needs
  `nk` output buffers and a reduction pass.

The same notes require support for a K tail (`K % 32 != 0`) and list the
per-partition variables: `kslice`, `ksplit`, `kbegin`, `ktail = (k-1)%32+1`,
and the `bidz` mapping to a K partition. Split-K is recommended for deep K with
narrow N, not as a default.

### Attention split-KV

Attention splits the KV axis. Each split computes a partial output and a local
log-sum-exp (LSE). The combine step rescales each partial by
`exp(lse_i - lse_total)` and sums. The reduction is over `splits * head_dim`
values, so the split count must be chosen to fill the APs without making the
combine the new bottleneck.

### Bucket sizing

- Too few splits: the original under-utilization remains.
- Too many splits: partial-output traffic, combine launch and LSE traffic grow
  linearly; each split also re-reads the query and its K bucket metadata.
- Uneven buckets (variable sequence lengths, ragged batches) leave a tail; the
  scheduler should assign splits by estimated block count, not by a fixed
  per-sequence split count.
- Atomic mode avoids a workspace but loses determinism; reduction mode costs
  memory and a kernel launch but is reproducible.

## MACA implementation

### FlashMLA split-KV MLA

FlashMLA's metadata kernel computes, per batch, a `num_splits` value and a
tile-scheduler interval. The dense/sparse MLA kernel writes partial output and
LSE into buffers shaped `[batch + num_sm_parts, heads, seqlen_q, ...]`. The
combine kernel:

- early-returns when `actual_num_splits == 1`;
- stages LSE values in `sLSE[kMaxSplits][kBlockM + 1]` (the `+1` reduces bank
  conflicts);
- supports `kMaxSplits = 1 << Log_max_splits`, with dispatch log values 1..8
  (up to 256 splits);
- selects `kBlockM` 1/2/4/16 by shape and 64/128/256 threads (`kBlockM == 1`
  uses 64 threads, `kBlockM == 2` uses 128, otherwise 256).

The combine kernel is a normal grid launch, not part of the persistent main
kernel, so its launch cost is part of the split-K tradeoff.

### mcoplib paged attention v2

`paged_attention_v2` is the upstream vLLM split-KV path:

- `PARTITION_SIZE = 512`; `max_num_partitions = ceil(max_seq_len / 512)`.
- main grid `(num_heads, num_seqs, max_num_partitions)` writes
  `tmp_out`, `exp_sums` and `max_logits`;
- a second `paged_attention_v2_reduce_kernel` combines them;
- reduction shared memory is `2 * max_num_partitions * sizeof(float)`.

The main kernel is templated on `PARTITION_SIZE` and `USE_PARTITIONING`.
Important caveat: the mcoplib vLLM port defines `WARP_SIZE 32` in its CUDA
compatibility header and the upstream attention kernels assume 32-lane groups.
That is a portability assumption, not evidence that the C500 wave is 32 lanes;
do not reuse the reduction masks in a native 64-lane kernel. The inventory also
found no unit test for `paged_attention_v2`.

### flashattn and mcTlass

- flashattn at `8f279843` has `flash_fwd_splitkv_kernel` plus
  `combine_attn_seqk_parallel`, with `Split`, `Append_KV`, `Is_page_attn`
  flags. The generated split sets are 96 xcore1000 + 54 xcore1500 full-kernel
  TUs and 28 + 16 launch wrappers; the default dispatch references 32 split
  specializations (`flash_fwd_dispatch_template.h`). Split is selected only
  for `num_splits > 1` or a forced call (`flash_run/run_mha_fwd.cpp:10-14`;
  kvcache/append/paged forces at `flash_api/flash_api_fwd_kvcache.cpp:281-282`);
  `num_splits=0` is not an automatic heuristic. The combine kernel hardcodes
  256 threads regardless of `Kernel_traits::kNThreads`
  (`flash_fwd_split_combine_kernel.h:33`) and carries an unresolved
  hdim256/kBlockM4 FIXME barrier (`:181-183`).
- mcTlass Base has `gemm/device/gemm_splitk_parallel.h`,
  `gemm/kernel/gemm_splitk_parallel.h` and
  `reduction/kernel/reduce_split_k.h`; the reduction path uses separate
  partition buffers, matching the "Reduction mode" description.

## Applicable chips and shapes

| Chip | Evidence | Caveat |
|---|---|---|
| C500 | FlashMLA combine, flashattn split-KV, mcoplib v2 | Split counts are shape-specific |
| C600U | xcore1500 split kernels and combine in flashattn/FlashMLA | Do not copy C500 split counts |
| C550 | Family-inherited split-K applicability; no C550 run | Split counts are shape-specific; re-measure on C550 |

Good fits: decode with long KV and few heads/tokens, deep-K narrow-N GEMM,
ragged batches where a static partition leaves a tail. Poor fits: prefill or
large-batch GEMM where MxN already fills the APs; shallow K; tiny output where
the combine kernel equals the main kernel cost.

## Code example

Verbatim excerpt from FlashMLA
`csrc/flash_kernel/flash_fwd_splitkv_mla_combine_kernel.h:20-44` at commit
`b246af19465084b1a97d4de480c3ea0c1b356e4c`. This is the combine kernel body
header, not a standalone kernel.

```cpp
    using index_t = typename Kernel_traits::index_t;
    constexpr int kMaxSplits = 1 << Log_max_splits;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kNThreads = kBlockM == 1 ? 64 : (kBlockM == 2 ? 128 : 256);/*Kernel_traits::kNThreads*/;

    // static_assert(kMaxSplits <= 128, "kMaxSplits must be <= 128");
    static_assert(kBlockM == 1 || kBlockM == 2 || kBlockM == 4 || kBlockM == 8 || kBlockM == 16 || kBlockM == 32, "kBlockM must be 1, 2, 4, 8, 16 or 32");
    static_assert(kNThreads == 64 || kNThreads == 128 || kNThreads == 256, "We assume that each block has 64, 128 or 256 threads");

    // Shared memory.
    // kBlockM + 1 instead of kBlockM to reduce bank conflicts.
    __shared__ ElementAccum sLSE[kMaxSplits][kBlockM + 1];

    // The thread and block index.
    const int tidx = threadIdx.x;
    const int bidx = blockIdx.x;

    const int hs = params.h * params.seqlen_q;
    const int batch_idx = (bidx * kBlockM) / hs;
    const int hs_idx = (bidx * kBlockM) % hs;
    const int split_offset = params.num_splits_ptr[batch_idx];
    const int actual_num_splits = params.num_splits_ptr[batch_idx + 1] - split_offset;

    FLASH_DEVICE_ASSERT(actual_num_splits <= kMaxSplits);
    if (actual_num_splits == 1) return;
```

Verbatim excerpt from mcoplib `op/vllm/attention/paged_attention_v2.cu:85-94` at
commit `39511c53f37e309128284b5fd0097cbe3ee721de`, showing the bucket size and
the two-launch structure:

```cpp
  int max_num_partitions = DIVIDE_ROUND_UP(max_seq_len, PARTITION_SIZE);
  int logits_size = PARTITION_SIZE * sizeof(float);
  int outputs_size = (NUM_WARPS / 2) * head_size * sizeof(float);

  // For paged attention v2 kernel.
  dim3 grid(num_heads, num_seqs, max_num_partitions);
  int shared_mem_size = std::max(logits_size, outputs_size);
  // For paged attention v2 reduce kernel.
  dim3 reduce_grid(num_heads, num_seqs);
  int reduce_shared_mem_size = 2 * max_num_partitions * sizeof(float);
```

## Kernels that use it

- FlashMLA `flash_fwd_splitkv_mla_kernel` + `flash_fwd_splitkv_mla_combine_kernel`
  (dense and sparse; sparse reuses the xcore1000 kernel on xcore1500).
- mcoplib `paged_attention_v2_kernel` + `paged_attention_v2_reduce_kernel`.
- flashattn `flash_fwd_splitkv_kernel` + `combine_attn_seqk_parallel`.
- mcTlass `GemmSplitKParallel` and `reduce_split_k.h`.
- Split-K heuristics appear in the C500 GEMM shape-pattern guidance for narrow
  N + deep K, but that is advice, not a wired kernel.

## Success and failure cases

Successes (source-reported):

- Decode with a long KV: splitting KV across APs turns an under-filled grid into
  a full one; the combine is small relative to the main pass.
- FlashMLA's metadata scheduler computes splits from the actual block count, so
  a short sequence naturally gets one split and the combine early-returns.
- The mcoplib v2 path exposes `exp_sums`/`max_logits`/`tmp_out` as reusable
  workspace, which avoids an allocation inside the kernel.

Failures:

- When MxN already fills 104 APs, split-K adds workspace traffic and a combine
  without adding useful parallelism.
- Too many splits make the reduction bandwidth-bound; bucket size must grow
  with output size, not shrink blindly.
- Atomic mode is nondeterministic and can contend on a single output tile.
- A K tail that is not predicated correctly reads out of bounds; the GEMM notes
  explicitly call out `K % 32 != 0`.
- The vLLM `WARP_SIZE 32` compatibility assumption can produce wrong reductions
  if transplanted into a native 64-lane kernel.
- `paged_attention_v2` has no unit test in mcoplib; treat it as source-only
  until a correctness run exists.
- flashattn's Python split path is effectively C-API-only: `num_splits=0`
  does not trigger a heuristic and `num_splits>1` has no accumulator
  allocation in the torch path (see `kernel-flash-attention` Known Issues).

## Version dependencies

FlashMLA's combine layout, `TileSchedulerMetaDataSize`, `num_splits_ptr` and the
metadata kernel form one internal ABI; mixing commits breaks the schedule. The
mcoplib v2 path is upstream-derived and depends on the port's `WARP_SIZE`
compatibility layer, whose version is not the same axis as the MACA SDK. The
mcTlass split-K device API belongs to the Base snapshot and is not the
mcTlassEx path. C550 split-K is family-inherited; no C550 measurement exists.

## Evidence

- `doc-metax-gemm-optimization`: atomic vs reduction modes, K-tail variables,
  split-K applicability.
- `repo-flashmla-kernel-traits` (commit `b246af19`): combine kernel, split
  dispatch and tile tables.
- `repo-flashmla-readme`: pinned FlashMLA commit and decode scope.
- `repo-flashattn-kernel-traits` (commit `8f279843`): split-KV kernels,
  generated 96/54 full-kernel sets and combine symbol.
- `repo-mcoplib-readme` (commit `39511c53`): paged-attention v2 launcher and
  the unbuilt/unverified caveat.
- `repo-mctlass-readme-mx`: `GemmSplitKParallel` and reduction headers in the
  Base snapshot.
