---
id: pattern-vector-access-boundary-fault
title: "Vector access boundary faults: alignment, tails and ticket bounds"
type: pattern
chips: [c500, c550]
tags: [maca, metax, vectorized-loads, aligned, shared-memory, topk, moe, debugging, test]
symptoms:
  - runtime-error
  - numerical-mismatch
  - nan-inf
candidate_techniques:
  - technique-topk-aligned-vectorization
  - technique-moe-align-barrier-sentinel
  - technique-vectorized-loads
related:
  - pattern-int-overflow
  - pattern-wave64-partial-mask
  - pattern-silent-wrong-answer
  - kernel-moe
  - kernel-sampling
sources:
  - commit-mcoplib-74deb608248c
  - commit-mcoplib-ffedb5c11a1c
  - commit-mcoplib-e80a8a19ca1d
  - commit-mcoplib-39511c53f37e
confidence: source-reported
---

# Vector access boundary faults: alignment, tails and ticket bounds

Vector loads/stores assume alignment, a whole number of vectors and an index
inside the buffer. Each assumption fails at a boundary: a row start, the last
partial vector, or a saturated atomic counter.

## Symptom

- "Kernel trap", misaligned-address or illegal access only for some row
  starts or lengths.
- A few elements at the end of a row are stale or sentinel instead of
  computed.
- Intermittent corruption in a buffer adjacent to the output.
- An index derived from an atomic ticket exceeds the output length.

## Three mechanisms

1. **Alignment.** `reinterpret_cast<const float4*>(input + row_start)` with
   `row_start % 4 != 0` traps. `-O3` does not make it legal; the compiler may
   split the load on one target and not another (`74deb608248c` ->
   `ffedb5c11a1c`).
2. **Tail.** `ceil(N / 4)` vector stores write past an `N`-element
   allocation; the correct count is `N / 4` full vectors plus a scalar tail
   (`e80a8a19ca1d` wrote 1-3 ints past `sorted_token_ids`).
3. **Ticket bound.** `atomicAdd(&counter, 1)` results used directly as an
   output index overflow when more threads pass the predicate than there are
   slots. Check `pos < TopK` before the store (`ffedb5c11a1c`).

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-topk-aligned-vectorization` | Scalar prefix/tail with a guarded vector middle |
| `technique-moe-align-barrier-sentinel` | Tail-safe sentinel fill for align buffers |
| `technique-vectorized-loads` | Alignment and tail rules for vector loads/stores |

## Correct pattern

```cpp
uintptr_t base = reinterpret_cast<uintptr_t>(row);
int prefix = (alignof(float4) - base % alignof(float4)) % alignof(float4) / sizeof(float);
int vecs   = (len - prefix) / 4;
int tail   = len - prefix - 4 * vecs;
// scalar [0, prefix), float4 [prefix, prefix + 4*vecs), scalar tail
int pos = atomicAdd(&counter, 1);
if (pos < capacity) out[pos] = value;
```

## Detection

- Lengths around every vector-width multiple: `4k-1`, `4k`, `4k+1`; row starts
  with `base % 16` in {0, 4, 8, 12}.
- Canary word after every output allocation; check after the kernel.
- Memory checker and race checker where available.
- For every atomic-derived index, prove the bound in the source, not in a
  comment.

## Stop condition

A compile with `-O3` and a default-aligned test tensor does not clear the
kernel. The vector contract must state alignment, vector count and tail
handling explicitly.
