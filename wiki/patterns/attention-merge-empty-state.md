---
id: pattern-attention-merge-empty-state
title: "Attention state merge"
type: pattern
chips: [c500, c550]
tags: [maca, metax, attention, mla, flash-mla, softmax, online-softmax, debugging, test]
symptoms:
  - nan-inf
  - numerical-mismatch
candidate_techniques:
  - technique-stride-and-empty-state-contract
  - technique-wave-reduction
related:
  - pattern-strided-layout-misread
  - pattern-silent-wrong-answer
  - kernel-flashmla
  - kernel-flash-attention
sources:
  - commit-mcoplib-c41be95f5d95
  - commit-mcoplib-f325795aac1e
confidence: source-reported
---

# Attention state merge

Chunked prefill and MLA merge two online-softmax states. Two independent bugs
live here: an empty side makes the merge arithmetic `NaN`, and a transposed
LSE view makes the merge weights wrong.

## Symptom

- NaN output for some chunked-prefill batches, often the first or last chunk,
  while other batches are exact.
- Plausible but wrong output when the LSE tensor is a view; the error is
  proportional to the difference between the two sides' log-sum-exp.
- The kernel returns success; only a full-tensor comparison catches it.

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-stride-and-empty-state-contract` | Explicit `-inf` branch and caller-stride indexing |
| `technique-wave-reduction` | Correct 64-lane merge/reduction mapping |

## Mechanism 1: both sides `-inf`

```cpp
max_lse = max(p_lse, s_lse);        // -inf when both are -inf
w = exp(lse - max_lse);             // exp(-inf - -inf) = exp(NaN) = NaN
```

The denominator becomes NaN and every output element is NaN (`c41be95f5d95`).
Fix before the exponential:

```cpp
if (isinf(max_lse)) {               // both sides empty
  output = prefix_state;
  out_lse = -INFINITY;
  return;
}
```

One side `-inf` must also yield weight 0, not `exp(-inf - finite) = 0` by
accident of the arithmetic. A test that guarantees "not both `-inf`" never
covers the NaN path.

## Mechanism 2: strided LSE

`lse[head * T + token]` assumes a contiguous `[H, T]` tensor. A backend that
returns `[T, H]` and transposes the view gives different merge weights
(`f325795aac1e`). Pass `.stride(0)` and `.stride(1)` and index
`lse[token * s0 + head * s1]`.

At HEAD the suffix output still reuses `prefix_head_stride`; if prefix and
suffix can have different head strides, check equality or reject the
configuration.

## Tests

- Both LSEs `-inf`; one `-inf`, one finite.
- Transposed LSE `[T, H]`.
- Prefix and suffix with different head strides.
- Non-contiguous output LSE.
- Compare against a float reference, not against another kernel that shares
  the same stride assumption.

## Stop condition

A contiguous LSE and a random test that avoids `-inf` prove neither path.
The merge contract must state the empty-state branch and the stride
arithmetic.
