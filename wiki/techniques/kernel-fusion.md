---
id: technique-kernel-fusion
title: Kernel fusion
type: technique
chips: [c500, c550]
tags: [maca, kernel-fusion, epilogue-fusion, elementwise-fusion, launch-bound, memory-bound]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Adjacent ops share data and can be expressed in one launch."
  - "The fused kernel still fits the register/shared-memory budget."
related: [technique-epilogue-fusion, technique-elementwise-fusion, pattern-launch-bound, pattern-memory-bound]
sources: [doc-metax-kernel-optimization, doc-mcoplib-c500-optimization-guide, doc-mcoplib-operator-manual]
---

# Kernel fusion

Fusion removes intermediate global-memory traffic and launch overhead by computing
adjacent operations in one kernel. It is not free: the fused kernel may need more
registers, shared memory or synchronization.

## Common forms

- Elementwise chain (add + norm + activation + quantize).
- GEMM + epilogue (bias, activation, scale, store).
- Attention + RoPE / KV-cache write.
- MoE routing + top-k + gather.

```cpp
// fused add + RMSNorm + per-token quant (conceptual)
// one pass over x and residual, one reduction, one quantized store
```

## Check before fusing

1. Does the intermediate actually go to global memory? If it stays in registers,
   fusion saves little.
2. Does the fused kernel exceed the register/shared budget? Check the resource report.
3. Does fusion change numerics (order of reductions, rounding)?
4. Is the operator contract still the same (in-place aliasing, residual update)?

## Evidence

- `doc-metax-kernel-optimization` — fusion and memory-traffic guidance.
- `doc-mcoplib-c500-optimization-guide` — fused operator case studies.
- `doc-mcoplib-operator-manual` — fused operator contracts.

## Related

`technique-epilogue-fusion`, `technique-elementwise-fusion`,
`pattern-launch-bound`, `pattern-memory-bound`.
