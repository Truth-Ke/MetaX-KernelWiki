---
id: technique-vectorized-loads
title: Vectorized loads and 128 B transactions
type: technique
chips: [c500, c550, c600u]
tags: [maca, optimization-guide, vectorized-loads, coalescing, thread-coarsening, memory-bound, gemm, quantization]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "C500/C600 wave is 64 threads; a block maps to one AP"
  - "Global addresses are naturally aligned and the L2 line is 128 B"
related:
  - technique-shared-memory-tiling
  - technique-wave-reduction
  - technique-fine-grained-quantization
  - technique-double-buffering
  - technique-ppl-int8-packed-elementwise-patterns
  - technique-data-movement-operator-patterns
sources:
  - doc-metax-kernel-optimization
  - doc-metax-c500-hw-limitations
  - doc-metax-gemm-optimization
  - doc-mcoplib-c500-optimization-guide
  - doc-mcoplib-c600-optimization-guide
  - repo-mcoplib-readme
  - doc-metax-kernelopt-wiki-operator-notes
symptoms:
  - uncoalesced-access
  - memory-bound
  - low-throughput
evidence_basis: "Vendor optimization guides plus verbatim mcoplib kernels; no benchmark was run for this page."
---

# Vectorized loads and 128 B transactions

## Problem

Elementwise, quantization, cache-write and GEMM-load kernels on C500/C600 spend
most of their time issuing global loads and stores. A per-thread 32-bit access
wastes the memory pipe: the hardware can retire roughly 85 threads per cycle, so
a 16 B-per-thread stream produces about `85 * 16 = 1360 B/cycle` of demand
against a practical limit near `1200 B/cycle`. Narrow loads also multiply
instruction count and GVM queue pressure. The fix is to make each thread own a
wider, naturally aligned vector, and to make consecutive threads cover complete
128 B L2 lines.

## Mechanism

### Transaction granularity

- The L2 line and the coalescing target are 128 B. A line is filled by 32
  contiguous 4 B lanes, 16 contiguous 8 B lanes, or 8 contiguous 16 B lanes.
  The `ldg_b64` rule therefore requires 16 contiguous threads and the `ldg_b128`
  rule requires 8; a 16-thread group is the natural alignment unit for 8 B
  streams (`doc-metax-gemm-optimization`).
- The compiler merges adjacent `ldg_b32` instructions into `ldg_b64`, and
  adjacent 64-bit loads into `ldg_b128`. The maximum is `b128`; sub-32-bit loads
  never merge. Stores follow the same rule (`doc-metax-kernel-optimization`).
- When a warp writes only part of a 128 B line, the hardware performs a
  read-modify-write. Full-line, 128 B-aligned stores avoid that penalty
  (`doc-metax-c500-hw-limitations`).

### Vectors on MACA

`float4`/`uint4`/`int4` are 16 B; `half2` and `__nv_bfloat162` are 4 B; a
`uint4` reinterpreted as eight `bf16` values is the common 16 B load. The MACA
C++ programming guide (recorded in the workbench inventory) provides
`__builtin_assume_aligned(ptr, align[, offset])` to carry alignment facts into
codegen. Natural alignment is mandatory: a non-natural 8 B or 16 B access can
read the wrong neighboring word, not merely run slowly.

### Coarsening

Because one 16 B vector per thread only reaches about half of the issue-limited
bandwidth, the guides recommend 2-4x thread coarsening: two to four vectors per
thread, or one vector plus several scalar elements. Beyond that, register
pressure and occupancy usually dominate. mcoplib's C600-U `store_kv` kernel
uses exactly 16 B in and 8 B out per thread: eight `bf16` values load as one
`uint4`, are quantized, and are stored as one packed `int64`.

### Alignment and tails

The robust pattern is host-side probing plus compile-time dispatch:

1. Check pointer alignment and whether the row length is divisible by the
   vector width.
2. Instantiate the widest legal kernel (`16 B`, then `8 B`, then `4 B`).
3. Handle the residual elements with a predicated or scalar tail path; never
   let a 16 B load cross the allocation end.

The mcoplib C500 guide states this as a dispatch rule: probe alignment and
`hidden % VEC`, then dispatch the widest kernel that fits
(`doc-mcoplib-c500-optimization-guide`, "Vectorize at the widest legal width").
A kernel whose contract already requires `head_dim % 8 == 0` may rely on the
caller instead of adding a tail.

## MACA implementation

- Use native vector types rather than local arrays; arrays with dynamic indices
  spill to off-chip private memory.
- Prefer one `uint4`/`float4` load and one wide store per element group.
- Keep the vector count per thread to 2-4. mcoplib's ReLU case regressed from a
  `0.455` ratio to `0.671` when it doubled from one float4 to two per thread,
  because of register pressure (`doc-mcoplib-c500-optimization-guide`, Case C).
- For int8 output, pack four or eight results and issue one `int64`/`uint2`
  store instead of byte stores.

## Applicable chips and shapes

| Chip | Evidence | Notes |
|---|---|---|
| C500 | Guides plus mcoplib kernels | 128 B lines, 64-lane wave; 16 B vectors verified in code shape contracts |
| C600U | C600 guide cases | 128-bit vectorization is also the stated rule; C600-U numbers are separate |
| C550 | C500 vector rules family-inherited; C600-U numbers do not transfer | Start from the C500 128 B/16 B rules; re-measure on C550 |

Good fits: contiguous last dimension with stride 1, row length divisible by the
vector width, and at least 16 B base alignment. Poor fits: gather/scatter rows,
transposed layouts with stride not 1, and very short rows where one thread per
row is already the natural mapping.

## Code example

Verbatim excerpt from mcoplib `op/store_kv.cu:96-114` at commit
`39511c53f37e309128284b5fd0097cbe3ee721de`. It is the inner loop of
`store_kv_cache_kernel_v8`; the surrounding declarations are omitted, so this
is an excerpt, not a standalone kernel.

```cpp
        uint4 rk = *reinterpret_cast<const uint4*>(kp);
        uint4 rv = *reinterpret_cast<const uint4*>(vp);
        const scalar_t* pk = reinterpret_cast<const scalar_t*>(&rk);
        const scalar_t* pv = reinterpret_cast<const scalar_t*>(&rv);

        int8_t ok[N], ov[N];
        #pragma unroll
        for (int j = 0; j < N; j++) {
            ok[j] = float_to_int8_rn(convert_to_float<scalar_t>(pk[j]) * sc_k[j]);
            ov[j] = float_to_int8_rn(convert_to_float<scalar_t>(pv[j]) * sc_v[j]);
        }

        const int64_t cache_pos = cur_cache_len + t;
        int8_t* kd = k_cache + k_dst_hd + cache_pos * k_cache_stride2;
        int8_t* vd = v_cache + v_dst_hd + cache_pos * v_cache_stride2;
        // Packed 8B stores (N=8 int8 = int64).
        *reinterpret_cast<int64_t*>(kd) = *reinterpret_cast<const int64_t*>(ok);
        *reinterpret_cast<int64_t*>(vd) = *reinterpret_cast<const int64_t*>(ov);
```

## Kernels that use it

- mcoplib `store_kv_cache_kernel_v8`, `op/store_kv.cu` (16 B in, 8 B out).
- mcoplib `dynamic_scaled_int8_quant_kernel_*`, `op/int8_quant_kernels.cu`
  (vector template `VT` load plus packed store).
- mcoplib `moe_swiglu_dq.cu` (float4/vector path over hidden elements).
- TileKernels-Metax `tile_kernels/quant/per_token_cast_kernel.py` selects a
  32-byte vector on `target.kind == "maca"`; that file is source-only here and
  has no MACA build/CI, so treat the choice as evidence of intent.
- The C500 `gpuBenchmark` read-only kernel reached 1558 GB/s in the local
  measurement page, which is a useful envelope for a well-vectorized stream.

## Success and failure cases

Successes (all source-reported):

- mcoplib C500 guide: a single 128-bit load beats four 32-bit loads by about 3x
  in `fused_silu_mul_per_group_quant` (L704-707 of the guide).
- `store_kv` v8: 128-bit loads with no shared-memory staging reached 569 GB/s
  (case E) and, after a dispatch rewrite, 940 GB/s (case G) on C600-U. These are
  C600-U numbers, not C500.
- The C500 guide's ReLU case improved from 0.227 ms to 0.105 ms with float4 and
  a full-coverage grid (ratio 0.463), then to 0.103 ms with block 512.

Failures:

- Eight elements per thread (two float4) regressed to a 0.671 ratio because of
  register pressure.
- Compare vector widths separately for the statistics pass and the output
  pass. In BF16 RMSNorm backward on C500, a development sweep found that
  16-byte loads regressed in the three-stream statistics pass, while the
  tiled output pass still worked with that width. The statistics pass used
  8-byte loads after the sweep. Try scalar and narrower vectors before
  attributing a slowdown to bandwidth or register pressure. See the
  [task evidence locator](../../docs/kernelwiki-improvement-plan-2026-12.md).
- A `__ldg` variant failed host compilation in the MACA cu-bridge environment;
  do not assume the CUDA intrinsic exists.
- Misaligned 16 B casts read the wrong words; unaligned tails and vector
  element-count errors are listed as recurring correctness bugs in the
  optimization-pitfalls page.

## Version dependencies

The merge rules (`b32`/`b64`/`b128`), alignment behavior and available vector
types are compiler/SDK properties, not language guarantees. The local verified
environment is MACA 3.8.2.6 with mxcc 1.0.0; C600-U vector widths and FP8 packed
conversions are gated by `__MACA_ARCH__ >= 1600`. Re-check the generated
assembly (`ldg_b128`, access width) after an SDK change.

## Evidence

- `doc-metax-kernel-optimization` (metax wiki `optimize/kernel-optimization.md`):
  coalescing, 16-thread 128 B grouping, compiler merge rules, coarsening.
- `doc-metax-c500-hw-limitations` (metax wiki `arch/hw-limitations.md`):
  85 threads/cycle, 16 B per thread ~50% efficiency, 2-4x coarsening, partial
  write RMW.
- `doc-metax-gemm-optimization`: 128 B L2 line; `ldg_b64`/`ldg_b128` thread
  requirements.
- `doc-mcoplib-c500-optimization-guide`, `doc-mcoplib-c600-optimization-guide`:
  case numbers and vector dispatch; all numbers are source-reported.
- `repo-mcoplib-readme`: pinned commit `39511c53f37e309128284b5fd0097cbe3ee721de`
  for the verbatim kernel.

## Source-repo supplement

Packed int8 elementwise quantization patterns are in `technique-ppl-int8-packed-elementwise-patterns`; index/layout operator specializations and fallbacks are in `technique-data-movement-operator-patterns`.
