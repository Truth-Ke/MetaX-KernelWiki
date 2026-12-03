---
id: technique-stride-and-empty-state-contract
title: "Carry caller strides and handle empty states explicitly"
type: technique
chips: [c500, c550]
tags: [maca, metax, layout, strided, contiguous, softmax, rmsnorm, attention, debugging]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Any tensor argument may be a view: transpose, slice, storage offset, rank 3/4"
  - "A softmax/merge over log-sum-exp values must handle both sides at -inf"
related:
  - pattern-strided-layout-misread
  - pattern-attention-merge-empty-state
  - technique-vectorized-loads
  - technique-wave-reduction
sources:
  - commit-mcoplib-bb5fab97837e
  - commit-mcoplib-f325795aac1e
  - commit-mcoplib-c41be95f5d95
evidence_basis: >-
  Fixed in mcoplib RMSNorm bb5fab97837e, attention-merge f325795aac1e and
  merge-state c41be95f5d95 commits.
---

# Carry caller strides and handle empty states explicitly

Two failure classes share one root cause: the kernel derives an address or a
merge weight from the logical shape while the caller supplied a different
memory layout or an empty state. Both are silent.

## Verbatim anchor

`op/vllm/attention/merge_attn_states.cu:99-102` at `f325795aac1e`:

```cpp
float p_lse = prefix_lse[head_idx * prefix_lse_head_stride +
                         token_idx * prefix_lse_token_stride];
float s_lse = suffix_lse[head_idx * suffix_lse_head_stride +
                         token_idx * suffix_lse_token_stride];
```

This is the fixed indexing form. The empty-state branch (`max_lse` is `-inf`)
is the second rule; the excerpt does not cover it.

## Rule 1: pass strides, do not infer them

- For 2-D LSE / prefix state, pass `stride(0)` and `stride(1)`; index
  `base + token * stride(0) + head * stride(1)`. The parent code used
  `lse[head * T + token]`, which assumes a contiguous `[H, T]` tensor; a
  transposed `[T, H]` view gives wrong merge weights (`f325795aac1e`).
- For RMSNorm rank 2/3/4, dispatch on rank and decompose
  `(batch, seq, head)` using `size(-2/-3)` and `stride(-2/-3)`. Flattening
  rows with a single `stride(-2)` is wrong for rank-3/4 views
  (`bb5fab97837e`).
- If the general stride form is too expensive, reject with `TORCH_CHECK`
  instead of silently misreading. A copy to contiguous is a behavior change:
  it allocates, changes latency and changes aliasing.

```cpp
// host
auto lse = lse_.contiguous();            // only if last dim is not contiguous
int64_t s0 = lse.stride(0), s1 = lse.stride(1);
// device
float v = lse[token * s0 + head * s1];
```

## Rule 2: empty state is a first-class branch

An attention merge computes `w = exp(lse_side - max_lse)`. When both sides
are `-inf`, `max_lse = -inf`, `-inf - (-inf) = NaN`, and the whole output
becomes NaN (`c41be95f5d95`). Check the state before the exponential:

```cpp
if (isinf(max_lse)) {          // both sides empty
  output = prefix_state;       // or zero
  out_lse = -INFINITY;
  return;
}
```

Also handle one side `-inf` (weight 0) and zero-length prefixes. A random
test that guarantees "not both `-inf`" never exercises this branch.

## Verification

- For every tensor argument, test `.t()`, `x[::2]`, `x[:, 1:]`, an
  `as_strided` view and a storage-offset slice; compare against a contiguous
  float reference.
- For merges, test (a) both LSEs `-inf`, (b) one `-inf`, (c) transposed LSE,
  (d) prefix and suffix with different head strides, (e) non-contiguous
  output LSE.
- Print the strides the kernel received in a debug build; assert they match
  the layout the kernel assumes.

## Evidence

- mcoplib `f325795aac1e`: `merge_attn_states` indexed LSE by shape; the test
  used only contiguous LSE.
- mcoplib `bb5fab97837e`: RMSNorm rank-3/4 non-contiguous rows used one
  `stride(-2)`; fix adds rank dispatch and a vectorized contiguous copy.
- mcoplib `c41be95f5d95`: both LSEs `-inf` produced NaN; fix copies the prefix
  and `-inf` LSE.

## Boundary

Stride handling and the `-inf` branch are necessary, not sufficient. Compare
against a float reference on the exact view and empty-state configuration.
