---
id: pattern-silent-wrong-answer
title: "Silent wrong answers: aliasing, layout and dtype traps"
type: pattern
chips: [c500, c550, c600u]
tags: [maca, metax, attention, kv-cache, gemm, quantization, numerical-mismatch, precision-loss, debugging, test]
symptoms:
  - numerical-mismatch
  - precision-loss
  - nan-inf
candidate_techniques:
  - technique-fine-grained-quantization
  - technique-vectorized-loads
  - technique-shared-memory-tiling
related:
  - kernel-flashmla
  - kernel-flash-attention
  - kernel-kv-cache
  - kernel-activation
  - kernel-quantization
  - kernel-dense-gemm
  - kernel-paged-attention
  - pattern-silent-no-launch
sources:
  - commit-flashmla-48b347b79493
  - commit-mcoplib-d664aeb3731e
  - commit-mcoplib-bb5fab97837e
  - commit-mcoplib-39511c53f37e
  - commit-mcoplib-f325795aac1e
  - commit-mcoplib-8aada6c7bfcc
  - exp-c500-mctlass-base-gemm-mismatch
confidence: source-reported
version_sensitive: vs-mctlassex-0.1.1
---

# Silent wrong answers: aliasing, layout and dtype traps

The kernel returns success, launches, and produces plausible numbers — but the
answer is wrong. This is the highest-cost failure class because no status,
return code or exception points at it. Each case is traceable to pinned source,
a recorded lab, or the linked page that carries that evidence; rows marked
"static inference" or "source-read" were not run.

## Symptom

- `Status::kSuccess`, no stderr, but a full-tensor reference comparison fails.
- A spot check (e.g. `C[0,0]`) passes while most elements are wrong.
- Results differ only for certain layouts, dtypes, empty rows, or when a
  separately allocated tensor is passed.
- The same shape passes with one weight/activation dtype and fails with another.

## Confirmed cases

| Case | Mechanism | Evidence |
|---|---|---|
| ScaledGEMM scale-axis pairing | The header pairs TNT with `b_scales (1,N)` and TTT with `(N,1)`; only TNT is instantiated in the shipped library, and pairing a storage with the other scale axis is inconsistent | `api-mctlass-ex-scaled-gemm` |
| Generic `mctlass::gemm::device::Gemm` | Compiles/launches through an empty/no-op specialization; `C[0,0]` matched, other elements did not (max_abs 0.0554119) | `exp-c500-mctlass-base-gemm-mismatch` |
| MLA vcache ignored | After `48b347b`, V is taken as `K[:, :512]` via `sV` aliasing `sK`; a distinct vcache is accepted, shape-checked and never read | `commit-flashmla-48b347b79493`; `wiki/kernels/flashmla.md` |
| `mul_and_silu` half | Applies SiLU to the second half, not the gate half; a caller assuming the opposite gets a plausible but wrong gated output | `commit-mcoplib-39511c53f37e`; `wiki/kernels/activation.md` |
| FP8 E5M2 mis-encoded | `op/vllm/cache_kernels.cu:292` hardcodes `Float8_e4m3fn` for every non-auto/non-int8 `kv_dt` while dispatch instantiates E5M2 | `commit-mcoplib-39511c53f37e`; `wiki/kernels/kv-cache.md` (source inspection; no runtime test) |
| HND misclassified as NHD | `reshape_and_cache_flash` selects layout from `stride(2)==head_size`; a physically HND tensor fails that test | `wiki/kernels/kv-cache.md` |
| Empty tensor / d==0 | Kernel returns without writing; output is whatever the allocator left | `commit-mcoplib-39511c53f37e`; `wiki/kernels/activation.md` |
| FP8 fusion granularity | Per-tensor/per-block/per-group/per-token/smooth-scale/UE8M0 scales are not interchangeable | `commit-mcoplib-39511c53f37e`; `wiki/kernels/activation.md` |
| Non-contiguous LSE merge | Attention merge reads `*_lse` with shape-derived strides; a transposed/non-contiguous view gives wrong merge weights | `commit-mcoplib-f325795aac1e`; `wiki/kernels/paged-attention.md` |
| flashattn xcore1500 append+rotary | Split-KV append with rotary (head_dim 64/128) runs with Q never loaded: the Q copy/rotary branch is commented out; K is rotated. `k_` forces the split kernel and the API allows rotary only for head_dim 64/128, so the path is reachable | `wiki/kernels/flash-attention.md` (pin `8f279843`); source-read, no runtime test |
| flashattn hdim512 dropout sign | `flash_fwd_kernel_k256.h:495` applies dropout with sign-encoding immediately before `gemm_rs`, so dropped P entries become `-p`; only the Return_softmax copy at `:488` should encode. Other fwd families use `encode=false` | `wiki/kernels/flash-attention.md` (pin `8f279843`); high-confidence source bug, no hdim512+dropout numeric run |
| flashattn dequant scale mask | `copy_b32_scale_page_one` computes row/col masks but issues an unmasked `ldg_b32` (`utils.h:2467-2477`); the page resolver indexes `block_table` with the unvalidated row (`:2058-2064`), so tail blocks can read scales or page ids out of range. Dequant is selected for head_dim128 + paged KV + `dequant_group>0` at any power-of-two page size (`flash_fwd_split_kernel.h:708-712`; `flash_api/flash_api_fwd_kvcache.cpp:353,378,567`); severity depends on block-table padding (wrong scales vs fault) | `wiki/kernels/paged-attention.md` (pin `8f279843`); source-read, runtime unverified |
| GLM MoE partial wave | Full 64-lane sort over `NUM_EXPERTS % 64 != 0`, padded lanes with 0.0 sentinel: wrong experts and NaN | `commit-mcoplib-8aada6c7bfcc`; `pattern-wave64-partial-mask` |
| MLA head-grid mismatch | Host grid and device branch boundaries diverge for `KV_LORA_RANK=512`; q rows garbage, k/v unwritten | `commit-mcoplib-d664aeb3731e`; `commit-mcoplib-d63f1b4d27c5` |
| RMSNorm non-contiguous rank 3/4 | Flattened rows use `stride(-2)`; qwen3 accuracy anomaly for non-contiguous input | `commit-mcoplib-bb5fab97837e` |
| MLA 128-head offsets | Bulk `39511c53` writes K rows at offsets valid only for 128 heads; other head counts read wrong rows | `commit-mcoplib-39511c53f37e` |

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-fine-grained-quantization` | Make scale granularity and zero-point explicit |
| `technique-vectorized-loads` | Alignment/tail rules that avoid silent partial writes |
| `technique-shared-memory-tiling` | Deterministic shared-memory staging and layouts |

## Detection

1. Compare the **whole tensor** against an FP32 reference; never accept a spot
   check. Report max_abs, RMSE and cosine; a cosine near 1 can still hide a
   wrong row.
2. Pass a **distinct sentinel tensor** for every optional input (vcache,
   residual, scales, zero-points) so an ignored input changes the result.
3. Test both layouts and both dtype combinations explicitly; assert the layout
   the wrapper actually selected.
4. Include empty, zero-length, single-row, odd-last-dim and boundary shapes.
5. For a new implementation, first prove the selected specialization is
   non-empty (see `pattern-silent-no-launch`), then compare numerics.

## Stop condition

Do not call a variant correct until a whole-tensor reference check passes on the
exact chip/dtype/layout. A compile or `Status::kSuccess` is not correctness.
