---
id: pattern-split-k-accumulation-drift
title: "Split-K accumulation drift: uninitialized or double-counted output"
type: pattern
chips: [c500, c550]
tags: [maca, metax, gemm, split-k, quantization, atomic, gptq, debugging, test]
symptoms:
  - numerical-mismatch
  - precision-loss
candidate_techniques:
  - technique-split-k
  - technique-fine-grained-quantization
related:
  - pattern-silent-wrong-answer
  - pattern-silent-no-launch
  - kernel-dense-gemm
  - kernel-quantization
sources:
  - commit-mcoplib-f03ec0122fa7
  - commit-mcoplib-39511c53f37e
  - commit-mcoplib-f325795aac1e
confidence: source-reported
---

# Split-K accumulation drift: uninitialized or double-counted output

K is split across blocks that accumulate into the same output. An init inside
the accumulating kernel is unordered with respect to the other blocks, so a
partial sum can be wiped after it was added.

## Symptom

- Error grows with K or with `grid.z`; small K passes.
- The same shape gives different results across runs.
- The first output tile is more wrong than the rest (z=0 raced).
- `beta=0` and `beta!=0` calls differ in a way the math does not explain.
- A "silent no-op" branch returns success with stale output.

## Mechanism

Each split block accumulates with `atomicAdd` (or a partial buffer). The
output must be initialized exactly once **before any block accumulates**.
`if (blockIdx.z == 0) out[...] = 0;` inside the accumulating kernel is not an
initialization: a z>0 block can add first, then z=0 wipes the sum (F05,
`f03ec0122fa7`). A second variant zeroes only when a flag is set and otherwise
returns without writing (silent no-op).

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-split-k` | Split the K loop and reduce deterministically |
| `technique-fine-grained-quantization` | Keep the GPTQ zero-point and scale contract explicit |

## Correct patterns

1. Stream-ordered device memset to a float accumulator before the GEMM, then a
   separate copy/reduce kernel (`39511c53f37e` uses
   `cudaMemsetAsync(temp_space, 0, ...)` + `blasMemcpy`).
2. A separate init kernel launched on the same stream before the GEMM.
3. Per-split partial buffers plus a deterministic reduction; never an
   in-place atomic init.

Also state whether accumulation is FP32 and whether the epilogue rounds once
at the end. A split-K path that accumulates in the output dtype drifts with
`grid.z` even when initialization is correct.

## GPTQ specifics

The zero-point convention (`+1` vs `+0`) is a second silent switch: a wrong
convention changes every weight, while a wrong init changes a subset of
outputs. Test them independently.

## Verification

- Compare against a double reference for `size_k` values that change
  `grid.z` (e.g. 128, 512, 4096, 14336).
- Run each shape 10 times and diff the runs; a deterministic single run does
  not prove the race is absent.
- Test `beta=0` with a pre-filled output (must overwrite) and `beta=1` (must
  add).
- Check the no-op branch: does the kernel actually launch and write after the
  temp buffer is allocated?

## Stop condition

One deterministic run at one K is not evidence. The contract must name the
initialization owner, the stream ordering, the accumulator dtype and the
reduction order.
