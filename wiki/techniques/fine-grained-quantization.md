---
id: technique-fine-grained-quantization
title: Fine-grained quantization and scale layouts
type: technique
chips: [c500, c550, c600u]
tags: [maca, fine-grained-quantization, quantization, dequantization, block-scaling, per-token-quantization, per-channel, per-group, pack-unpack, weight-only-quantization, w8a8, w4a16, int8, fp8, fp4, gemm, moe]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The GEMM or elementwise kernel knows its scale granularity and scale dtype"
  - "Packed weights and scales follow the consumer API contract, not an inferred layout"
related:
  - technique-epilogue-fusion
  - technique-vectorized-loads
  - technique-wave-reduction
  - technique-shared-memory-tiling
sources:
  - doc-mcoplib-c500-optimization-guide
  - doc-mcoplib-c600-optimization-guide
  - doc-mcoplib-moe-w4a16
  - doc-mcoplib-gemm-tn-configure
  - sdk-maca-3-8-2-6
  - repo-mcoplib-readme
symptoms:
  - numerical-mismatch
  - precision-loss
  - low-throughput
  - memory-bound
evidence_basis: "Verbatim mcoplib quant kernels, mctlassEx contracts recorded from the installed package, and vendor guides. No quantization benchmark was run for this page."
---

# Fine-grained quantization and scale layouts

## Problem

A single per-tensor scale is cheap but loses accuracy when token or channel
dynamic ranges differ by orders of magnitude. Fine-grained quantization assigns
a scale per token, per channel, per group or per block, and may use INT8, FP8
or packed 4-bit weights. The arithmetic is simple; the hard part is the
contract: scale granularity, scale dtype, scale memory order, packing factor,
group size and batch restrictions must match the consuming GEMM exactly. A
kernel that computes a mathematically correct scale in the wrong layout
produces plausible but wrong outputs, or a consumer that silently falls back.

## Mechanism

### Granularity

| Scheme | Scale shape | Typical use |
|---|---|---|
| Per-tensor | one scalar | Activation/weight when ranges are uniform |
| Per-token (dynamic) | `(M, 1)` or `(M,)` | Activation quantization in linear/MoE |
| Per-channel | `(1, N)` or `(N,)` | Weight quantization along output channels |
| Per-group | `(N, K/group_size)` | Weight-only W4A16/W8A16, group 32/64/128 |
| Blockwise 1x128 / 128x128 | `(m, k/128)`, `(n, k/128)` | FP8 block-scaled GEMM |

Per-token scales are computed from the row absmax at runtime; per-channel scales
are usually precomputed with the weights; block scales are computed per
`block_m x block_k` tile. The consumer's scale dtype is not free: mctlassEx
W8A8 uses fp32 scales, W8A16/W4A16 use bf16 `b_scales`, and FP8 blockwise uses
fp32 scales.

### Numeric formats

- **INT8 symmetric**: `scale = absmax / 127`, `q = round(x * (127 / absmax))`,
  clamped to `[-127, 127]`. mcoplib uses `__builtin_mxc_rcpf` for the reciprocal
  and stores the dequant scale.
- **FP8 e4m3**: finite range about `[-448, 448]`; the scalar fallback clamps
  explicitly. C600U has a packed 4-wide conversion, C500 does not (see below).
- **FP4/e2m1**: packed two values per byte in the W4A16 container, or a
  dedicated e2m1 cast. In this corpus only TileKernels-Metax contains e2m1
  cast code (`tile_kernels/quant/per_token_cast_kernel.py`, commit
  `0266ab740980de7dc03a828b8259cd73d100c2eb`); that repo is NVIDIA-oriented,
  has no MACA build/CI, and is not evidence of a working MACA FP4 kernel.

### Packing and scale order

- W4A16 packs two 4-bit weights per byte (`pack_factor = 2`); `pack_factor = 1`
  would mean 8-bit. The mctlassEx **MoE** W4A16 gate is
  `K % 32 == 0 && N % 2 == 0`, `pack_factor == 2`, and `group_size >= 32` and a
  power of two; the universal W4A16 gate matches W8A16 below.
- Universal W8A16/W4A16 requires `K % 16 == 0` and `group_size` either `None`
  or `<= 128` and a multiple of 16.
- FP8 blockwise in mctlassEx supports batch size 1 only and currently only 1D A
  scales; `b_scales` may be 1D `(n, k/128)` or 2D `(n/128, k/128)`.
- The mctlassEx Python wrapper forces scales to k-major on arch 80/86 (C500 and
  C600) by transposing them; other arches keep the caller layout. Passing a
  scale with the wrong major order is a silent correctness bug.
- Scale buffers may be packed with data (for example a masked-grouped row with
  four extra scale bytes) or passed separately. Follow the specific frontend;
  do not infer one convention from another.
- Pack/unpack is part of the contract: mcoplib quant kernels write eight int8
  results as one `int64` (or four as a `uint32`), W4A16 stores two nibbles per
  byte and the GEMM unpacks them, and packed UE8M0 scale formats group several
  scales per word. A mismatch in packing order or nibble order is a numerical
  bug that no scale value can fix.

## MACA implementation

- mcoplib's per-token INT8 kernel vector-loads the row, reduces absmax with
  16-lane shuffles, computes `scale = absmax/127` and
  `tmp_scale = 127 * rcpf(absmax)`, then quantizes and stores. The reciprocal
  intrinsic avoids a division in the hot loop.
- The C600-U guide's FP8 path uses
  `__builtin_mxc_cvt_pk4_f32tof8` to convert four floats to four e4m3 bytes in
  one instruction. The gate is `__MACA_ARCH__ >= 1600 && < 1700`; on C500 the
  code falls back to scalar clamp-and-convert. INT8 has no signed packed
  conversion on C600-U, which is why the guide reports int8 at 79% of the fp8
  rate for one cache case.
- Fused quant kernels (SwiGLU + quant, RMSNorm + quant, reshape + cache + quant)
  compute the scale in registers and write one packed output stream, avoiding
  an intermediate bf16 tensor. They are elementwise fusions, not GEMM epilogues.
- mctlassEx `ScaledGEMM`/`MaskedGroupedGEMM`/`FusedMoeGEMM` own the scale
  contract. Unsupported dtype/layout combinations can return `None` or raise a
  generic `TypeError`; validate the return value and the dtype gates rather than
  assuming success.

## Applicable chips and shapes

| Chip | Evidence | Notes |
|---|---|---|
| C500 | mcoplib int8/fp8 kernels; mctlassEx arch 80 scale transpose | FP8 packed convert not available; scalar fallback |
| C600U | `__MACA_ARCH__` 1600 packed fp8; C600 guide cases | C600-U numbers only |
| C550 | Family-inherited C500 quant contracts; FP8 attention/KV restricted; no C550 run | Start from them; verify on C550 |

Good fits: activations with row-varying range (per-token), weights with
channel-varying range (per-channel/group), FP8 GEMM with 128-element K blocks.
Poor fits: tiny K where a 128-wide block has no samples, batch > 1 for the
current FP8 blockwise frontend, and shapes that violate `K % 32`, `N % 2` or
`group_size` gates.

## Code example

Verbatim excerpt from mcoplib `op/int8_quant_kernels.cu:200-211` at commit
`39511c53f37e309128284b5fd0097cbe3ee721de`. It is the scale computation and
quantize loop of a per-token INT8 kernel; declarations and the reduction that
produced `block_absmax_val_maybe` are omitted.

```cpp
  if (tid == 0) {
    block_absmax_val = block_absmax_val_maybe;
    scale[token_idx] = block_absmax_val * 0.0078740157;
  }
  __syncthreads();

  float const tmp_scale = 127.0f *__builtin_mxc_rcpf(block_absmax_val);
  for (int i = tid; i < hidden_size; i += blockDim.x) {
    out[token_idx * hidden_size + i] = float_to_int8_rn(
        static_cast<float>(input[token_idx * hidden_size + i]) * tmp_scale);
  }
```

Verbatim excerpt from mcoplib `op/scale_dynamic_quant.cu:79-85` at the same
commit, showing the arch-gated packed FP8 conversion:

```cpp
#if defined(__MACA_ARCH__) && (__MACA_ARCH__ >= 1600) && (__MACA_ARCH__ < 1700)
    using v4f32 = float __attribute__((ext_vector_type(4)));
    AlignedArrayI4<uint32_t, VEC / 4> packed;
#pragma unroll
    for (int g = 0; g < VEC / 4; ++g) {
      v4f32 a = {v[g * 4 + 0], v[g * 4 + 1], v[g * 4 + 2], v[g * 4 + 3]};
      packed.data[g] = __builtin_mxc_cvt_pk4_f32tof8(a);   // 4x f32 -> 4x e4m3
    }
```

## Kernels that use it

- mcoplib `per_token_quant_int8_pack`, `op/per_token_quant_int8.cu`.
- mcoplib `int8_quant_kernels.cu` (26 kernels, vector and SREG variants).
- mcoplib `moe_swiglu_dq.cu` (SwiGLU + dynamic quantize).
- mcoplib `scale_dynamic_quant.cu` (per-token/scale quantization; FP8 packed
  path on arch 1600).
- mcoplib `op/vllm/cache_kernels.cu` quantized KV write (C600 case J).
- mctlassEx `ScaledGEMM`, `MaskedGroupedGEMM`, `FusedMoeGEMM`,
  `ContinuousGroupedGEMM`; mcoplib's `moe_fused_w4a16_cuda.cu` is a
  `mctlassMoeGemm` consumer but is not built in the pinned snapshot.
- TileKernels-Metax per-token/per-block cast kernels (source-only; not verified
  on MACA).

## Success and failure cases

Successes (source-reported, C600-U unless noted):

- `scale_dynamic_quant` fp8 improved from 974 to 1092 GB/s with dtype-specific
  M scheduling (case K).
- `reshape_and_cache` quantized improved fp8 from 289 to 479 GB/s and reached
  417 GB/s for int8, 79% of the fp8 rate, because there is no signed packed
  convert (case J).
- `moe_swiglu_dynamic_quantize` improved from 101 to 593 GB/s (case D), with
  the quantized write fused into the activation pass.
- mcoplib's per-token INT8 kernels use the reciprocal intrinsic and 16-lane
  reductions, which is the C500-friendly pattern.

Failures:

- FP8 blockwise with batch > 1 or 2D A scales is not supported by the current
  mctlassEx frontend; the call can fail or return an empty result.
- A scale with the wrong major order is silently wrong on C500/C600 because the
  wrapper transposes to k-major; passing the transposed buffer again flips it.
- W4A16 with `pack_factor != 2`, `K % 32 != 0`, `N` odd, or a group size below
  32/not a power of two is rejected or mis-read.
- Per-token scale stored at the wrong offset (separate tensor vs packed tail)
  corrupts the next row.
- An all-zero row divides by zero unless guarded; mcoplib's SwiGLU path sets
  `tmp_scale = 0` for that case.
- An FP4 kernel copied from an NVIDIA source will not build on MACA here; there
  is no verified MACA e2m1 path in the pinned corpus.

## Version dependencies

The local verified stack is MACA 3.8.2.6 with mctlassEx package
`0.1.1+metax3.8.2.2torch2.10`; the installed mctlassEx surface is one
`mctlassEx.h` header over a closed library, so the Python contract is part of
the version surface. The `__MACA_ARCH__ >= 1600` gate makes FP8 packed
conversion C600-U-only. The mcoplib wheel is 0.4.10 while the repo snapshot is
newer, so op availability must be checked per version. C550 is not
characterized.

## Evidence

- `doc-mcoplib-c500-optimization-guide`: per-token INT8 pattern, SREG
  optimization, reciprocal intrinsic; case numbers source-reported.
- `doc-mcoplib-c600-optimization-guide`: C600-U quant cases and the packed FP8
  gate (C600-U only).
- `doc-mcoplib-moe-w4a16`: `mctlassMoeGemm` W4A16 arguments, `pack_factor = 2`,
  `group_size = 64`, and the unbuilt caveat.
- `doc-mcoplib-gemm-tn-configure`: INT8 masked grouped configuration and
  epilogue scale types.
- `sdk-maca-3-8-2-6`: installed mctlassEx version and header manifest.
- `repo-mcoplib-readme` (commit `39511c53`): pinned mcoplib sources for the
  verbatim kernels.
