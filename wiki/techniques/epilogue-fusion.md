---
id: technique-epilogue-fusion
title: Epilogue fusion and scaled output
type: technique
chips: [c500, c550, c600u]
tags: [maca, epilogue-fusion, kernel-fusion, elementwise-fusion, gemm, moe, quantization, mctlass, mctlass-ex, mma]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The GEMM/epilogue template exposes an output op and a per-thread accumulator fragment"
  - "Bias, scale and zero-point tensors follow the consumer's dtype and shape contract"
related:
  - technique-fine-grained-quantization
  - technique-split-k
  - technique-persistent-kernels
  - technique-vectorized-loads
sources:
  - doc-mcoplib-gemm-tn-configure
  - doc-mcoplib-moe-w4a16
  - repo-mctlass-readme-mx
  - repo-mcflashinfer-readme
  - repo-mcoplib-readme
  - sdk-maca-3-8-2-6
symptoms:
  - register-pressure
  - shared-memory-pressure
  - numerical-mismatch
  - low-throughput
evidence_basis: "Verbatim mcTlass/mcoplib/McFlashInfer epilogue instantiations and the installed mctlassEx contract. No fused-epilogue benchmark was run for this page."
---

# Epilogue fusion and scaled output

## Problem

A GEMM followed by separate bias, activation, scale and quantization kernels
writes the full GEMM output to global memory, reads it back, and launches one
kernel per operation. For a `[tokens, hidden]` output this is an extra
write-plus-read of the largest tensor in the layer, often larger than the GEMM
itself for decode shapes. The epilogue is the natural fusion point: the
accumulator fragment is already in registers, and the output store happens
exactly once. The constraints are dtype and scale-layout contracts, not
arithmetic.

## Mechanism

### Linear combination

mcTlass's `epilogue::thread::LinearCombination` computes

`D = alpha * accumulator + beta * source + uniform`

per output fragment. `beta` and the source tensor implement residual or
accumulate-into-C behavior; `alpha` scales the GEMM result. The epilogue `Count`
is chosen so one operation covers a wide store (usually `128 / sizeof(Output)`),
and the class has variants for ReLU, GELU, SiLU, clamp, bias, residual and
generic elementwise functors. The fused op runs after the last MMA and before
the global store, so no intermediate tensor exists.

### Scaled epilogue

`MacaLinearCombinationScale` extends the linear combination with per-row and
per-column scales, bias and asymmetric zero-point terms. Its `Params` carry
`scale_a` (`[m,1]` or scalar), `scale_b` (`[n,1]` or scalar), `bias [n]`,
`azp_adj [n]` and `azp [m]`; the documented order is
`out = scale_m * (scale_n * (acc - azp_term)) + bias`. The scale-type enum
selects vector (`Av`/`Bv`) versus per-token (`As`/`Bs`) A/B scaling, with
optional bias, asymmetric zero point and per-token zero point. This is the
INT8/W8A8 output path: int32 accumulation is scaled to bf16 before the store.

### Quantized output

A truly quantized epilogue (write FP8/INT8 instead of bf16) requires the kernel
contract to expose a quantized C type and a scale. In this corpus the
mctlassEx `ScaledGEMM` contracts list bf16 C for W8A8/W8A16/W4A16 and blockwise
FP8, while quantized-output fusion is done by separate mcoplib elementwise
kernels (SwiGLU + quant, RMSNorm + quant, cache + quant). Do not assume that a
`BLOCKWISE1D1D` or `BLOCKWISE1D2D` epilogue type means FP8 output; those names
describe scale modes. Verify the C dtype before claiming a quantized GEMM
epilogue.

## MACA implementation

- Base mcTlass: instantiate `LinearCombination<ElementOutput, Count,
  ElementAccumulator, ElementCompute, Scale>` as the `Epilogue` template
  argument of `DefaultGemm`/`DefaultGemmGrouped`. The epilogue writes directly
  to the output iterator; no shared-memory accumulator is required unless the
  chosen policy uses one.
- mcoplib INT8 masked grouped GEMM: `ElementA/ElementB = int8_t`,
  `ElementC = maca_bfloat16`, `ElementAccumulator = int32_t`,
  `ElementCompute = float`, `MacaDefaultMaskedGroupedGemm` with
  `MacaLinearCombinationScale<ElementAccumulator, 4, ElementCompute,
  ElementOutput, scaleType>`, CTA `128x128x256`, warp `64x64x256`, instruction
  `16x16x16`, 4 stages. The file is present but the inventory found no build
  reference; treat it as source-reported/unbuilt.
- McFlashInfer group GEMM: `LinearCombination<DType, 8, float, float>` inside
  `DefaultGemmGrouped`, CTA `128x128x32`, warp `64x64x32`, instruction
  `16x8x16`, 2 or 4 stages. Its high-level `SegmentGEMMWrapper` falls back to
  per-segment `torch.mm` on non-sm90, so the mcTlass epilogue is only reachable
  by calling the registered op directly.
- mctlassEx epilogue enum: `DEFAULT`, `BIAS`, the `{Av,As}x{Bv,Bs}` family with
  `_BIAS`, `_BIAS_AZP`, `_BIAS_AZP_PERTORKEN`, plus `BIAS_PERGROUP`,
  `BLOCKWISE1D1D` and `BLOCKWISE1D2D`. The frontend validates dtype/layout and
  can return `None` for an unsupported combination.
- mcoplib fused elementwise kernels (for example `fused_silu_mul_dq_quant`)
  are epilogue-like in effect: they keep the intermediate in registers and
  write one quantized stream. They are not GEMM epilogues and should be cited
  as elementwise fusion.

## Applicable chips and shapes

| Chip | Evidence | Notes |
|---|---|---|
| C500 | mcTlass epilogue headers; mcoplib INT8 masked grouped config | Config files unbuilt in the snapshot |
| C600U | McFlashInfer group GEMM; C600 fused-quant cases | C600-U numbers only |
| C550 | Family-inherited C500 scale-type contract; no C550 run | Confirm the selected epilogue on a C550 build |

Good fits: GEMM/MoE output with a same-shape bias, activation or scale; decode
GEMM where the output write is a large fraction of traffic; INT8 W8A8 with
per-channel B scales. Poor fits: epilogues that need a cross-tile reduction,
outputs with a different layout requiring a transpose, and cases where the
fused activation raises register pressure enough to lose occupancy.

## Code example

Verbatim excerpt from mcoplib `op/sglang/include/gemm_tn_configure.h:49-54` at
commit `39511c53f37e309128284b5fd0097cbe3ee721de`, showing the selected scale
type and its alternatives:

```cpp
mctlass::epilogue::thread::ScaleType::ScaleBiasKind const scaleType =
        // mctlass::epilogue::thread::ScaleType::ScaleAvBvBias; // pass
        // mctlass::epilogue::thread::ScaleType::ScaleAsBvBias; // pass
        // mctlass::epilogue::thread::ScaleType::ScaleAsBsBias; // pass
        // mctlass::epilogue::thread::ScaleType::ScaleAvBsBias; // pass
        mctlass::epilogue::thread::ScaleType::ScaleAvBv; // pass
```

Verbatim excerpt from the same file `:85-96`, showing the epilogue argument in
the masked grouped GEMM kernel and the device adapter:

```cpp
  mctlass::epilogue::thread::MacaLinearCombinationScale<
      ElementAccumulator,
      4,
      ElementCompute,
      ElementOutput,
      scaleType>,
  mctlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
  4
  >::GemmKernel;

using mctlassGemm = mctlass::gemm::device::MacaMaskedGroupedGemmAdapter<GemmKernel>;
using Gemm = mctlassGemm;
```

## Kernels that use it

- mcTlass Base GEMM/McFlashInfer `DefaultGemmGrouped` with
  `LinearCombination`.
- mcoplib `grouped_gemm_mctlass_int8_cuda.cu` (unbuilt) with
  `MacaLinearCombinationScale`.
- mcoplib `moe_fused_w4a16_cuda.cu` via `mctlassMoeGemm` (unbuilt).
- mctlassEx `ScaledGEMM`, `MaskedGroupedGEMM`, `FusedMoeGEMM` epilogue enums.
- mcoplib fused quant elementwise kernels (SwiGLU/RMSNorm/cache + quant), which
  realize the same "one write, no intermediate" goal outside GEMM.

## Success and failure cases

Successes (source-reported):

- Fusing scale/bias/activation into the epilogue removes one full output
  write-and-read; the C500 guide's fused SiLU+quant case reports the
  intermediate never reaches global memory.
- The C600-U SwiGLU+quant case improved from 101 to 593 GB/s; the gain comes
  from fusion plus a better memory schedule, not from the GEMM epilogue.
- The mcoplib INT8 masked grouped configuration is a real instantiation
  (`128x128x256` CTA, `64x64x256` warp, `16x16x16` instruction) even though its
  `.cu` is not built in this snapshot.

Failures:

- Bias dtype must match C; a float bias with a bf16 C is rejected or
  mis-converted.
- `azp_adj`/`azp` shapes and dtypes are part of the contract: `azp_adj` is an
  int32 row vector, `azp` is int32 `(M,1)`. A per-token zero point is a distinct
  scale type, not a runtime flag.
- An unsupported dtype/layout combination in mctlassEx can silently return
  `None`; check the result and the dtype gates.
- A large epilogue tile raises register pressure and can reduce occupancy;
  `Count=4` on int32 accumulators is a deliberate compromise, not a universal
  width.
- A quantized-output assumption is wrong for the documented ScaledGEMM
  contracts, which output bf16. Writing FP8 from an epilogue requires a kernel
  that explicitly exposes that C type.
- A fused epilogue that needs cross-tile reduction cannot be done in the
  per-thread output op; it needs a separate reduce (see `technique-split-k`).

## Version dependencies

`MacaLinearCombinationScale`, the scale-type enum and the mctlassEx epilogue
enums are tied to the installed SDK/mctlassEx package
(`0.1.1+metax3.8.2.2torch2.10` locally). The public mcTlass snapshot
(`3d125cdd`, branch 2.20.2) contains Base epilogue headers but is not the SDK
copy. McFlashInfer's group GEMM belongs to FlashInfer 0.2.6 at commit
`4d23f89f`, and its high-level fallback means presence is not execution.
C550 is not measured; the C500 epilogue contract is family-inherited.

## Evidence

- `doc-mcoplib-gemm-tn-configure`: `MacaLinearCombinationScale`, scale type,
  CTA/warp/instruction shapes, INT8 masked grouped configuration.
- `doc-mcoplib-moe-w4a16`: `mctlassMoeGemm` W4A16 arguments and the unbuilt
  caveat.
- `repo-mctlass-readme-mx`: Base epilogue headers in the public snapshot.
- `repo-mcflashinfer-readme` (commit `4d23f89f`): group-GEMM call path and the
  `torch.mm` fallback.
- `repo-mcoplib-readme` (commit `39511c53`): pinned source for the verbatim
  header.
- `sdk-maca-3-8-2-6`: installed mctlassEx version used for the enum/contract
  claims.
