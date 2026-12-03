---
id: technique-topk-aligned-vectorization
title: "Aligned-middle vectorization for radix top-k, with scalar prefix/tail"
type: technique
chips: [c500, c550]
tags: [maca, metax, topk, vectorized-loads, aligned, atomic, reduction, sampling, debugging]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "A row start is an arbitrary element offset, not necessarily 16-byte aligned"
  - "The radix threshold is a cumulative count; ties at exactly TopK are legal"
related:
  - pattern-vector-access-boundary-fault
  - pattern-moe-routing-corruption
  - technique-vectorized-loads
  - technique-wave-reduction
sources:
  - commit-mcoplib-74deb608248c
  - commit-mcoplib-ffedb5c11a1c
  - commit-mcoplib-39511c53f37e
  - commit-mcoplib-ee45feb45fa8
evidence_basis: >-
  Crash chain and optimization mined from mcoplib commits 74deb608248c,
  ffedb5c11a1c, 39511c53f37e and ee45feb45fa8.
---

# Aligned-middle vectorization for radix top-k, with scalar prefix/tail

Top-k over rows that start at arbitrary offsets cannot assume 16-byte
alignment. The fast pattern is a scalar prefix, an aligned vector body and a
scalar tail — plus a threshold predicate that never reads a stale bin.

## Verbatim anchor

`op/sglang/csrc/elementwise/topk.cu:111-130` at `ffedb5c11a1c`:

```cpp
const int vec_length = length / VEC_SIZE;

// stage 1: 8bit coarse histogram
for (int idx = tx; idx < vec_length; idx += BLOCK_SIZE) {
  const int base = idx * VEC_SIZE;
  float fvals[VEC_SIZE];
#pragma unroll
  for (int v = 0; v < VEC_SIZE; ++v) {
    fvals[v] = input[row_start + base + v];
  }
  ::atomicAdd(&s_histogram[convert_to_uint8(fvals[0])], 1);
  // ...
}

const int remaining_start = vec_length * VEC_SIZE;
for (int idx = remaining_start + tx; idx < length; idx += BLOCK_SIZE) {
  ::atomicAdd(&s_histogram[convert_to_uint8(input[idx + row_start])], 1);
}
```

This fix removes the unaligned `float4` cast from `row_start` and makes the
tail explicit. The prefix/vector pattern above is the generalized form, not
this exact code.

## Alignment pattern

```cpp
uintptr_t base = reinterpret_cast<uintptr_t>(row);
int prefix = (alignof(float4) - base % alignof(float4)) % alignof(float4) / sizeof(float);
int vecs   = (len - prefix) / 4;
int tail   = len - prefix - 4 * vecs;
// scalar prefix [0, prefix), float4 body [prefix, prefix+4*vecs), scalar tail
```

An unaligned `reinterpret_cast<const float4*>(row)` traps on MACA. `-O3` does
not make it legal; the compiler may split it on one target and not another
(`74deb608248c` -> `ffedb5c11a1c`).

## Threshold and ticket rules

- Radix threshold predicate: `hist[tx] >= topk && hist[tx+1] < topk`. Keep a
  `threshold_found` flag; if the scan ends without a deciding bin (exact
  cumulative tie or non-finite values), take the fallback path instead of
  using a stale bin.
- Every `atomicAdd(&counter, 1)` ticket is checked `pos < TopK` before it is
  used as an output index. An unchecked ticket writes past the output
  (`ffedb5c11a1c`).
- Reset per-round state (`s_last_remain`) at the start of each round; a stale
  shared variable silently changes the threshold.
- Zero-threshold prepass only when `!nonfinite && positives < TopK &&
  positives + zeros >= TopK`; treat `-0.0` and NaN explicitly.
- Warp-reserved tickets: reserve a per-warp range, return unused tickets by
  value; do not let a warp index a global counter without a bound.

## Verification

- Lengths `4k-1`, `4k`, `4k+1`; row starts with `base % 16` in {0, 4, 8, 12}.
- Exact cumulative tie (the threshold count equals TopK exactly).
- All-zero row, `-0.0`, NaN, `+Inf`, `-Inf`.
- Canary after the output; run a race checker on the ticket counter.
- Compare top-k values and indices against a sort-based reference; ties may
  legitimately differ in index order, so compare sets when values tie.

## Evidence

- mcoplib `74deb608248c` -> `ffedb5c11a1c`: unaligned float4 load trapped;
  fix introduced the prefix/vector/tail split and the ticket bound.
- mcoplib `39511c53f37e`: top-k bound handling in the bulk commit.
- mcoplib `ee45feb45fa8`: per-row 64-lane top-k optimization.

## Boundary

The pattern avoids misalignment and out-of-bounds tickets. Ties, `-0.0`, NaN
and Inf still need a reference comparison; the optimization is not a
correctness proof.
