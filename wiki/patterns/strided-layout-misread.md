---
id: pattern-strided-layout-misread
title: "Strided-view misread: shape arithmetic on a non-contiguous tensor"
type: pattern
chips: [c500, c550]
tags: [maca, metax, layout, strided, contiguous, rmsnorm, attention, flash-mla, debugging, test]
symptoms:
  - numerical-mismatch
  - precision-loss
candidate_techniques:
  - technique-stride-and-empty-state-contract
  - technique-vectorized-loads
related:
  - pattern-silent-wrong-answer
  - pattern-cache-layout-mismatch
  - kernel-rmsnorm
  - kernel-flashmla
  - kernel-flash-attention
sources:
  - commit-mcoplib-bb5fab97837e
  - commit-mcoplib-f325795aac1e
  - commit-mcoplib-39511c53f37e
  - commit-mcoplib-d664aeb3731e
confidence: source-reported
---

# Strided-view misread: shape arithmetic on a non-contiguous tensor

The kernel computes an address from the logical shape (`head * T + token`,
`row * stride(-2) + idx`) while the caller passed a transpose, slice, storage
offset or rank-3/4 view. The kernel returns success and the error grows with
the number of outer rows.

## Symptom

- Correct on contiguous inputs, wrong on views; the mismatch scales with
  heads/batch, not with the last dimension.
- A `TORCH_CHECK(stride(-1) == 1)` may abort for a valid layout, or the
  kernel silently ignores the strides.
- A whole head or a shifted row is wrong; other heads are exact.
- Result changes when the same tensor is `.contiguous()`-ed before the call.

## Trigger matrix

| Layout | What breaks |
|---|---|
| LSE transposed `[T, H]` -> `[H, T]` | merge weights computed with `lse[head*T + token]` read the wrong element (`f325795aac1e`) |
| RMSNorm rank-3 `[B, H, D]` / rank-4 `[B, S, H, D]` | flattened rows use one `stride(-2)`; batch/seq/head decomposition missing (`bb5fab97837e`) |
| Sliced row `x[:, 1:]` or `x[::2]` | row start not at element 0; alignment and address both wrong |
| Storage-offset view | `data_ptr()` already includes the offset, but shape arithmetic may re-add it |
| Padded leading dimension | `row * D` instead of `row * stride(1)` |

## Two verified cases

1. **RMSNorm rank-3/4.** Parent addressed
   `input[blockIdx.x * stride(-2) + idx]`. For a non-contiguous q/k view this
   reads the wrong row; the fix dispatches on rank and computes
   `(batch, seq, head)` offsets, with a vectorized contiguous copy as the
   fallback.
2. **Attention merge LSE.** Parent indexed `lse[head * T + token]`. A backend
   returning `[T, H]` and transposing the view produced plausible but wrong
   merge weights. The fix passes `.stride(0)` / `.stride(1)`. At HEAD the
   suffix output still reuses `prefix_head_stride`; unequal strides must be
   checked or rejected.

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-stride-and-empty-state-contract` | Pass caller strides and reject unsupported layouts explicitly |
| `technique-vectorized-loads` | Keep vector alignment correct after a storage offset |

## Rule

1. Pass the strides the kernel needs (`stride(0)`, `stride(1)`,
   `stride(-2/-3/-4)`) as explicit arguments; never derive an address from
   `size()` alone.
2. If the general stride form is too expensive, reject with `TORCH_CHECK`.
   Silently assuming contiguous is the failure.
3. `input.contiguous()` is a behavior change: it allocates, changes latency
   and aliasing; keep the local alive across the launch and document it.
4. Vector alignment must be computed from the actual `data_ptr()` after the
   storage offset.

## Detection

- Run every tensor argument through `.t()`, `x[::2]`, `x[:, 1:]`, an
  `as_strided` view and a storage-offset slice; compare against a contiguous
  float reference.
- Assert the strides the kernel received match what it assumes; print them in
  a debug build.
- Do not compare two kernels that share the same contiguous assumption; both
  can be wrong identically.

## Stop condition

A contiguous-input test proves nothing about the stride contract. The
contract must state either "accepts arbitrary strides, here is the arithmetic"
or "requires contiguous, checked by `TORCH_CHECK`".
