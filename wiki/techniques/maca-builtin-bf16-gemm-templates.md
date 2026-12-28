---
id: technique-maca-builtin-bf16-gemm-templates
title: Handwritten MACA BF16 GEMM templates (tmp_cute_ori / tmp_use / 64_64_64)
type: technique
chips: [c500]
tags: [maca, gemm, bf16, mma, builtin, shared-memory, template-programming, optimization-guide]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "You need to audit or adapt a handwritten MACA builtin BF16 GEMM template, not a mcTlass library/API path."
  - "Template constants and output mapping are checked against the actual source file; source comment/code conflicts are resolved in favor of code only after compilation and numeric tests."
related:
  - technique-maca-gemm-shape-patterns
  - technique-maca-async-copy-predicator-and-template-stubs
  - technique-shared-memory-tiling
  - technique-double-buffering
  - api-mctlass-arch-mma
  - api-mctlass-example-dense-gemm
  - template-mctlass-dense-gemm
  - kernel-dense-gemm
sources:
  - doc-gemm-builtin-handwritten-templates
  - doc-maca-vs-a100-mma-notes
evidence_basis: "Static slices of three handwritten MACA templates and helper files in the local read-only workspace; no compile, load, run, numeric correctness, performance, occupancy, register, or spill measurement. Arithmetic examples are source-constant derivations."
---

# Handwritten MACA BF16 GEMM templates (tmp_cute_ori / tmp_use / 64_64_64)

Three handwritten MACA BF16 GEMM templates that are **not** mcTlass library
code or API examples: vLLM warp 128x128x16 (13-argument `wmma_launch`,
`KERNEL_B_TRANSPOSE 0`), unwired 4-stage CuTe-style 128x128x128 (static 64 KiB
shared memory, `KERNEL_B_TRANSPOSE 1`), and testgen 64_64_64 32x32x16
(`ptx.h` synchronous CP_ASYNC stub). All use
`__builtin_mxc_mma_16x16x16bf16`, `__NATIVE_VECTOR__`, and 64-lane waves
(`WARP_SIZE 64`); none includes mcTlass headers.

## Template boundaries and dimensions

| Template | Source files (relative to workspace) | Threads/layout | Shared memory/pipeline | Entry/transpose | Status |
|---|---|---|---|---|---|
| vLLM warp baseline | `vllm_e2e/gemm/skills/gemm-gen-case/scripts/template/inc/tmp_use.cuh` (same as `tmp_warp_ori.cuh`) | 256 threads = 4 warps, 2x2 warps, kTile 128x128x16, kOffset=8, 16x16x16 MMA 4x4 per warp | `sA[2][128][24]` + `sB[2][16][136]`: `2*128*24*2 + 2*16*136*2 = 12288 + 8704 = 20992 B`; double buffer + `__syncthreads` | 13-arg `__global__ wmma_launch(C,A,B,M,N,K,strideA,strideB,strideC,alpha,beta,trans_a,trans_b)`; `KERNEL_B_TRANSPOSE 0`, B native `[N,K]` | included by default in `tmp_test.cu` |
| vLLM CuTe 4-stage | `.../template/inc/tmp_cute_ori.cuh` | 256 threads = 4 waves (64-lane), kTile 128x128x128, kStage=4, kWaveM=2, kWaveN=2 | single static `__shared__ uint8_t smem[65536]` (64 KiB), A/B 32 KiB each, stages by offset | same 13-arg signature; `KERNEL_B_TRANSPOSE 1`, host must transpose B first | unwired by default; only active if injected/replaced into `kernels/<slug>.cuh` |
| testgen 64_64_64 | `gemm_kernel_optimize_assistant/skills/gemm_builtin_testgen/reference/template/64_64_64/inc/{tmp_ori.cuh,tmp_use.cuh}` (identical bytes) | 256 threads = 4 waves, BLOCK_COL_WARPS=2, BLOCK_ROW_WARPS=2; WMMA_M/N/K=16, WMMA_TILE_M=4/TILE_N=2, WARP_TILE=1x1 -> BM=32, BN=32, BK=16, launch OFFSET=8 | `s_a[2][32][16+OFFSET]`, `s_b[2][16][32+OFFSET]`: 4096 B at OFFSET=0; `3072+2560=5632 B` at OFFSET=8 | 6-arg host `wmma_launch(A,B,C,M,N,K)` -> `bf16_gemm_kernel<<<grid,block>>>`; `ptx.h` CP_ASYNC is a synchronous stub | testgen template; `tmp_ori == tmp_use` baseline/start |

## CuTe template constants, shared memory, and stages

`tmp_cute_ori.cuh:30-140` code values (code wins over comments):

| Constant/derived | Value | Derivation |
|---|---|---|
| `T` / `LdgType` / `LdsType` / `ABType` / `AccumType` | `maca_bfloat16`; `__NATIVE_VECTOR__(4,int32_t)` (16 B); `__NATIVE_VECTOR__(2,uint32_t)`; `__NATIVE_VECTOR__(4,float)` | `kLdsNumPerThread=sizeof(LdsType)/sizeof(T)=16/2=8` (comment says 16) |
| `kTileM/N/K` | 128/128/128 | header comment says `128x128x256` and int8, conflicting |
| `kStage` / `kThreadNum` / `kWarpSize` | 4 / 256 / 64 | `kWaveNum=4`, `kWaveM=2`, `kWaveN=2` |
| `kABSize` | 16384 | `kTileK*kTileN` |
| `kLdgSize` / `kLdgSizePerWave` | 4096 B / 1024 B | `16 B * 256` / `/4` |
| `kLdgNum` / `kLdgNumPerStage` / `kLdgNStride` | 8 / 2 / 64 | `16384*2/4096=8`; `8/4=2`; `128/2=64` |
| `kMmaThreadMN` / `kMmaThreadK` | 16 / 4 | `kLdsNumPerK=128/8/4=4` |
| `kLdsRowStride` / `kLdsColStride` | 32 / 32 | `16*2` |
| `kSmemSize` / static array | 65536 B | `(16384+16384)*2`; `smem_A` first 32 KiB, `smem_B` second 32 KiB |

Stage offsets: `kStage=4` adds no array dimension; `LDS_OFS` uses
`stage * kLdsRowStride * kTileK` = `stage*32*128 = stage*4096` bf16 elements =
`stage*8192 B`. A/B stage starts within each 32768 B half are `0, 8192, 16384,
24576 B`; total `smem` remains 65536 B, not 4x64 KiB. This checks start
addresses inside the array, not that every access is in bounds.

K tail/batch: `k_head = (K - 1) % kTileK + 1` (`K=128 -> 128`, `K=129 -> 1`),
`num_tile_k = (K + kTileK - 1) / kTileK`; batch offsets use
`blockIdx.z * strideA/B/C` (A/B typed pointer offset; C strideC at output).
The file ends with only `// batched variant (batch>1)`; batch is **not
implemented**.

`gB` builds a ColumnMajor B view with
`make_tensor(make_gmem_ptr(Bptr_typed), make_shape(N,K), make_stride(K, Int<1>{}))`,
so `KERNEL_B_TRANSPOSE=1` requires the host to transpose B to `[N,K]` row-major.

## Arrive counts, XOR swizzle, and predicated loads

Macros (`tmp_cute_ori.cuh:63-91`):

- `arrive_gvmcnt(count) = __builtin_mxc_arrive(64 + count)`
- `arrive_bsmcnt(count) = __builtin_mxc_arrive(4096 + 128 * count)`
- `ARRIVE_GVM_BSM_BARRIER(g,b)` issues `arrive_gvmcnt(g)`,
  `arrive_bsmcnt(b)`, then `__builtin_mxc_barrier_inst()`.
- `MMA_STAGE_MNKx2(m,n,k,i)`: `accum[m][n] =
  __builtin_mxc_mma_16x16x16bf16(a[m][k][i], b[n][k][i], accum[m][n])`
  (A-first).
- `LDG_BSM_A_TILE_STAGE_I(stage,i)` calls
  `__builtin_mxc_ldg_b128_bsm_predicator(bsm_ldgA + kLdgSize*(stage*kLdgNumPerStage+i),
  Aaddr + a_offs[stage][i], 0, true, true, false, true, row_a[stage][i], M,
  MACA_ICMP_SLT)`; B uses `&gB(b_offs_n[stage][i], ldg_k, tilek)` and
  `(b_offs_n < col_limit), 1, MACA_ICMP_EQ`.

Hand examples: initial `arrive_gvmcnt(2 * kLdgNumPerStage * (kStage - 1))` =
`2*2*3=12` -> `__builtin_mxc_arrive(76)`. Main-loop first group
`ARRIVE_GVM_BSM_BARRIER(2*2*(4-2)=8, 0)` -> `arrive(72)` and `arrive(4096)`.
`bsmcnt=2 -> arrive(4352)`; `bsmcnt=12 -> arrive(5632)`. Macros include a
trailing semicolon in their definition, which can introduce empty statements in
expression contexts.

XOR swizzle (`:193-213`): `lds_mn = tidx % 16`;
`lds_m_base = lds_mn + (wave_id/2)*16`;
`lds_n_base = lds_mn + (wave_id%2)*16`;
`lds_k[i] = ((4*i + (tidx%64)/16) ^ lds_mn) * kLdsNumPerThread` with
`kLdsNumPerThread=8`; `asld[i]=lds_m_base*kTileK+lds_k[i]`,
`bsld[i]=lds_n_base*kTileK+lds_k[i]`. Example rows:

| tidx | wave | lds_mn | (tidx%64)/16 | `lds_k[0..3]` |
|---:|---:|---:|---:|---|
| 0 | 0 | 0 | 0 | 0, 32, 64, 96 |
| 1 | 0 | 1 | 0 | 8, 40, 72, 104 |
| 15 | 0 | 15 | 0 | 120, 88, 56, 24 |
| 16 | 0 | 0 | 1 | 8, 40, 72, 104 |
| 63 | 0 | 15 | 3 | 96, 64, 32, 0 |

Whether the bf16 element index matches the vector load width and whether the
XOR covers all 128 columns needs compile/numeric checks; this is only a formula
recalculation.

Output mapping (`:567-624`): `row_base = row_start + ((tidx%64)/16)*4 +
(wave_id/2)*16`; `col_base = col_start + 4*(tidx%16) + (wave_id%2*64)`;
`rowC[16]` rows are `row_base+{0,1,2,3}`, `+32..35`, `+64..67`, `+96..99`.
For tidx=0 wave0: row_base=0, col_base=0; tidx=63 wave0: row_base=12,
col_base=60; tidx=0 wave1: row_base=0, col_base=64. `accum[4][4]` expands to
`output[16]` and writes
`Cout[rowC[r]*N + col_base + j] = alpha*val[j] + beta*Cout[idx]`; `alpha/beta`
are used inside the template (`1.0/0.0` gives `C=A*B^T` without reading old C).

## 64-lane BF16 fragment mapping, packing, and template idioms

- Types: `WARP_SIZE=64`; `typedef __NATIVE_VECTOR__(4,float) v4f32; typedef
  __NATIVE_VECTOR__(2,uint32_t) v4bf16_as_u32;` (each 16x16x16 bf16 fragment
  is four bf16 = 64 bit = 2x uint32).
- **A (row-major):** `row = lane & 0xf`, `col = (lane >> 4) << 2`; a vector
  `*reinterpret_cast<v4bf16_as_u32*>(&ptr[row*Stride+col])` reads four bf16.
- **B (column-major):** `row = (lane >> 4) << 2`, `col = lane & 0xf`;
  `base = &ptr[row*Stride+col]`; scalar reads `base[0]`, `base[Stride]`,
  `base[2*Stride]`, `base[3*Stride]` copied into `v4bf16_as_u32` (four scalar
  loads, not a vector load).
- **FP32 output:** `row = (lane >> 4) << 2`, `col = lane & 0xf`;
  `base=&ptr[row*stride+col]`; rows are `base[0]`, `base[stride]`,
  `base[2*stride]`, `base[3*stride]`, each guarded by
  `start_m+row+i<M && start_n+col<N`; the vLLM warp version writes
  `alpha*frag[i]+beta*base[i*stride]`.
- Lane mapping examples: lane 0 -> A(0,0), B(0,0), C(0,0); lane 1 ->
  A(1,0), B(0,1), C(0,1); lane 15 -> A(15,0), B(0,15), C(0,15); lane 16 ->
  A(0,4), B(4,0), C(4,0); lane 32 -> A(0,8), B(8,0), C(8,0); lane 63 ->
  A(15,12), B(12,15), C(12,15).
- **MMA operand order:** both warp/64 templates' `my_mma_sync_bf16` /
  `mma_bf16` call `d = __builtin_mxc_mma_16x16x16bf16(a, b, c)` (at the call
  site `(C_frag, A_frag, B_frag, C_frag)`, A-first); `kernel_utils.h:22-23`
  macro `MMA_STAGE_MNK(stage,m,n,k)` calls `(b[stage][n][k],
  a[stage][m][k], accum[m][n])` (B-first). The order conflict is unresolved and
  needs numeric tests (see `api-mctlass-arch-mma`). Do not mix mctlass's
  `Maca*` 64-lane iterators/rowC strided layout with these handwritten mappings.
- **f32x2 -> bf16x2 packing** (`kernel_utils.h:17-20`, same text in both
  copies): `CVT_F32X2_TO_BF16X2(dst,src0,src1)` first applies
  `(src) = (((src >> 16) & 1) + (src) + 0x7fff)`, then `dst =
  __builtin_mxc_byte_perm(src0, src1, 0x03020706)`. Source says this is RNE
  rounding plus byte_perm reordering. Hand check: when low 16 bits are `0x8000`
  (exact half), bit16=0 (even) adds `0x7fff` to `0xffff`, no carry, truncation
  keeps the even value; bit16=1 (odd) adds `0x8000`, carries to the next even
  value. The selector `0x03020706` is consistent across both `kernel_utils.h`
  copies and `maca_vs_a100_mma.md`, but MACA selector-bit to byte-order mapping
  was not verified here.
- **Sync/placeholder macros:** `cp_async_fenc() = asm(";--------------")`;
  `LDS(dst,src,type)`/`STS(dst,src,type)` call it around the cast assignment;
  `arrive_gvmcnt(count)=__builtin_mxc_arrive(64+count)`; CuTe adds
  `arrive_bsmcnt(count)=__builtin_mxc_arrive(4096+128*count)` and
  `ARRIVE_GVM_BSM_BARRIER`. These are source placeholders/encoding idioms, not
  evidence of implemented hardware sync.

## 64_64_64 template and `ptx.h` synchronous stub

- Derived sizes (`64_64_64/inc/tmp_ori.cuh:140-167,295-322`):
  `THREADS_PER_BLOCK=256`, `NUM_WARPS=256/64=4`, `BLOCK_COL_WARPS=2` ->
  `BLOCK_ROW_WARPS=2`; `BM=2*(16*1)=32`, `BN=2*(16*1)=32`, `BK=16`;
  `THREADS_PER_ROW_A=256/32=8` -> `LOAD_VEC_A=16/8=2`;
  `THREADS_PER_ROW_B=256/16=16` -> `LOAD_VEC_B=32/16=2`. Template default
  `OFFSET=0`, but host `wmma_launch` instantiates `<..., WARP_TILE_M=1,
  WARP_TILE_N=1, 8>` -> actual `OFFSET=8`.
- Shared size: `s_a[2][BM][BK+OFFSET]`, `s_b[2][BK][BN+OFFSET]` bf16 2 B:
  OFFSET=0 -> `2*32*16*2*2=4096 B`; OFFSET=8 -> `s_a: 2*32*24*2=3072 B` +
  `s_b: 2*16*40*2=2560 B` = `5632 B`.
- Host entry `void wmma_launch(nv_bfloat16*A, nv_bfloat16*B, float*C,
  int M, int N, int K)`, `grid(div_ceil(N,BN), div_ceil(M,BM))`,
  `block(256)`; different from the vLLM warp template's 13-arg C-first
  signature and not interchangeable.
- `tmp_test.cu` includes `tmp_use.cuh` (same as `tmp_ori`), `common.h`/`ptx.h`,
  and defines `WARP_SIZE 64`; see `technique-maca-async-copy-predicator-and-template-stubs`
  for harness comments.
- `ptx.h:17-32` is a pure C++ simulation patch:
  `#define __cvta_generic_to_shared(ptr) (ptr)`;
  `CP_ASYNC_CG(dst_ptr, src_ptr, Bytes)` casts both to `int4*` and executes
  synchronous `*d = *s` (ignoring `Bytes`); `CP_ASYNC_CA` is an alias;
  `CP_ASYNC_COMMIT_GROUP()`, `CP_ASYNC_WAIT_GROUP(N)`, `CP_ASYNC_WAIT_ALL()`
  are empty; the file also has `LDMATRIX_X1/X2/X4` and `HMMA16816` asm macros,
  but the 64 template main path uses `__builtin_mxc_mma_16x16x16bf16` and the
  stubs above.
- Makefile difference: `64_64_64/Makefile:1-34` uses `MACA_PATH` (default
  source absolute path omitted), `maca_cc=$(MACA_PATH)tools/cu-bridge/bin/cucc`,
  `LIBS=-lcurand -lcublas -lcudart`,
  `CFLAG=-D_MACACC_RTC__ -D__FAST_HALF_CVT__ -O3 -arch=sm_80 -use-dim-intrinsic -mllvm -metaxgpu-new-streg-abi=true --fast-bfloat16-math rz -DUSE_MACA`,
  target `test_maca`; the vLLM template uses `mxcc -x maca` with `-lmcruntime
  -lmcpti -lmcblas`. `run.sh:1-55` defaults `100 1000 0`, selects a device via
  `mx-smi` when `MACA_VISIBLE_DEVICES` is unset (retries every 5 s, no max).
- **Static counterexample:** `load_global_a_safe_bf16` (`:100-114`) loops over
  4 bf16 and `load_global_b_safe_bf16` (`:116-134`) over 8 bf16 (one `int4`
  when 16 B aligned), while derived `LOAD_VEC_A=LOAD_VEC_B=2` with
  `load_smem_a_k=(tid%8)*2` and `load_smem_b_n=(tid%16)*2` causes adjacent
  threads to overlap and write into `OFFSET=8` padding (A thread k=14 writes
  14..17 including padding 16..17; B thread n=30 writes 30..37 including
  padding 32..37). The source does not say whether this relies on padding or
  is a defect; left/right elements can be overwritten by later threads. Do not
  use as a verified reference before compile/numeric tests. The B-first
  `kernel_utils.h` macro also conflicts with A-first template calls.

## Thin-M (`kCaseK=1536`) writeback example

`vllm_e2e/gemm/skills/gemm-writeback/references/example_gate_up_proj_10_decode/inc/tmp_use.cuh`
adapts the expert CuTe thin-matrix kernel to the vLLM harness:

- Constants: `kTileM=kTileN=kTileK=128`, `kCaseK=1536`,
  `kCaseTileKNum=1536/128=12`, `kStage=4`, `kThreadNum=256`, `kWarpSize=64`,
  `kWaveM=2`, `kWaveN=2`, `kABSize=16384`, static 64 KiB `smem`.
- **Clipping:** `MMA_STAGE_MNKx2(m,n,k,i)` uses `if ((m) == 0)` to keep only
  m=0 and writes `accum[n]`; output has only `rowC[4]` (`row_base+0..3`) in
  fp32. It computes only the first 32 rows of a 128-row tile (`M<=32`) and
  hardcodes `kCaseK=1536`; `M>32` misses rows 32..M-1 and `K!=1536` silently
  computes wrong results (source comment).
- **Transpose/layout:** `KERNEL_B_TRANSPOSE 0` (B native `[N,K]`),
  `WMMA_TILE_SIZE 128`, `__launch_bounds__(256)`; `float* Cout` writes
  `accum[0..3][j]` at `rowC[j]*N + col_base`. This differs from original
  `tmp_cute_ori.cuh` (4x4 accumulators, strided `rowC[16]`,
  `KERNEL_B_TRANSPOSE 1`, no launch bounds, full m).
- Source comment says the original wrote bf16 into the harness float slot,
  causing `error_rate ~99.95%` and `precision=False`; the fix changed only the
  output to fp32 and claimed elementwise agreement with mcblas. Not rerun here.

## Source contradictions and failure modes

1. Comments vs code: `tmp_cute_ori.cuh` header says int8 and `128x128x256`,
   code is bf16 and `kTileK=128`; `kLdsNumPerThread` comment says 16, code
   yields 8. Use code values and mark the conflict.
2. Batched variant only a comment at `:627-630`; no implementation.
3. Operand order: `kernel_utils.h` `(b,a,accum)` vs warp/CuTe templates
   `(a,b,accum)`; unresolved, needs numerical test.
4. `LOAD_VEC_A/B=2` vs fixed 4/8-element loader: overlap/padding hazard.
5. `tmp_ori == tmp_use`: expected baseline/same double run under `exec_mode 0`;
   `exec_mode 2` precision is always False; `time_rate =
   wmma_time/cublas_time` can divide by zero when only one side runs.
6. Synchronous stubs: `ptx.h` `CP_ASYNC_CG` is a sync int4 copy ignoring
   `Bytes`, commit/wait are empty; `cp_async_fenc` is an empty asm separator.
7. vLLM warp template B fragment uses four scalar loads, not vector loads.
8. Not mcTlass: none includes mcTlass headers; `rowC`, `Maca*` iterators, and
   mctlass layouts are not interchangeable with these mappings.
9. Boundary cases: predicates cover only some tail conditions; out-of-bounds,
   alignment, K=1/129 etc. were not verified.

## Evidence boundary

Sources are static slices of handwritten templates/scripts/comments from the
local workspace (`sources/evidence/agent4kernel-gemm/manifest.tsv` in
MetaX-Knowledge). No template was compiled, loaded, or run; no numeric
correctness, performance, occupancy, register, or spill result exists. All hand
calculations derive from source constants/formulas; 64 KiB shared memory and
static resource budgets belong to the existing hardware envelope page, not this
card's measurement.
