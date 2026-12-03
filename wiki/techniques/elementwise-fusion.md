---
id: technique-elementwise-fusion
title: Elementwise fusion
type: technique
chips: [c500, c550]
tags: [maca, elementwise-fusion, kernel-fusion, vectorized-loads, memory-bound]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Two or more elementwise ops share the same shape and traversal order."
  - "The fused expression fits in registers."
related: [technique-kernel-fusion, technique-vectorized-loads, pattern-memory-bound]
sources: [doc-metax-kernel-optimization, doc-mcoplib-c500-optimization-guide, repo-mcoplib-readme]
---

# Elementwise fusion

Elementwise fusion combines operations such as add, multiply, activation and
quantization into one pass, eliminating intermediate global stores.

## Pattern

```cpp
for (int i = tid; i < n; i += stride) {
    float x = in0[i] + in1[i];
    float y = x * rsqrtf(x * x + eps);
    out[i] = y * scale;
}
```

Use vector loads and 2-4x thread coarsening; keep the tail scalar.

## Trade-offs

- Fusion reduces memory traffic but can increase register pressure.
- A fused kernel that spills is slower than two simple kernels.
- In-place and residual semantics must be preserved exactly.
- Quantization fusion must match the scale/zero-point contract.

## Evidence

- `doc-metax-kernel-optimization` — elementwise optimization guidance.
- `doc-mcoplib-c500-optimization-guide` — fused elementwise/norm cases.
- `repo-mcoplib-readme` — fused op inventory.

## Related

`technique-kernel-fusion`, `technique-vectorized-loads`, `pattern-memory-bound`.
