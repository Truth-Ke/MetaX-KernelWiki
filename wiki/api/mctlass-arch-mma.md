---
id: api-mctlass-arch-mma
title: mcTlass arch MMA and MACA builtins
type: api
api_kind: base-template
api_name: mctlass::arch::MacaMma
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; public 2.20.2 snapshot is lineage evidence only"
chips: [c500, c550]
dtypes: [fp16, bf16, int8, int4, int32, fp8, fp32, tf32]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, arch-mma, mma, matrix-core, arch-tag, api-contract]
confidence: verified
evidence_basis: "Every line of both arch/ trees, platform/platform.h, mctlass.h, mctlass_ex.h, maca_kernel_utils.hpp and maca_fp8_tmp.h was read. The public 2.20.2 arch tree (20 files, 10,342 lines) was read line-by-line; 14/20 files are byte-identical to SDK 2.10.0 and 6 differ. mxcc 1.0.0 (890c70f3aa) preprocessor and compile probes, no kernel run: memory.h and cp_async<16,*> compile clean; simd.h fails to parse; including mma.h fails in public matrix.h. Builtin ABI sizes are from compile-time sizeof probes. C550 applicability remains family-inherited."
reproducibility: snippet
constraints:
  - "ArchTag (Sm50..Sm86) is a CUTLASS-shaped template policy, not a MetaX chip model."
  - "MacaMma defaults Arch_ to Sm80; the Sm80 int8 and float specializations are xcore-1000-only in the SDK. With the default Arch_ they compile and execute nothing on xcore-1500/1501/1600."
  - "All nine MacaMma specializations are TN-only (RowMajor A, ColumnMajor B, ColumnMajor C); other layouts fall back to the scalar generic template."
  - "SDK mma_sm80.h contains four empty Mma specializations and one unconditional assert(0) specialization; matching a specialization is not proof that an instruction executes."
  - "arch::Mma Sm70/Sm75 bodies depend on __CUDACC_VER_MAJOR__; mxcc does not define it, so their NVIDIA PTX text is never emitted and the fallback is assert(0)."
  - "__MACA_ARCH__ values observed in mctlass headers are 1000, 1089, 1500, 1501, 1600 (and the compiler accepts xcore2000 -> 2000). No C550-specific value is observed."
  - "assert(0)-based guards disappear under NDEBUG; several 'disabled' paths then become silent no-ops instead of diagnostics."
  - "Public 2.20.2 is not buildable with mxcc 3.8.2.6 as-is: public matrix.h calls set_slice3x3 at 7828, 7848, 14008 and 14028 while only set_slice_3x3 exists (7150, 8440, 11441, 12862). The SDK matrix.h contains no set_slice3x3 and is clean."
  - "OpMultiplyAddSaturate int8 atoms call the ordinary __builtin_mxc_mma_16x16x16i8, not the _clamp builtin. The saturating tag does not clamp in either tree."
  - "Operand order is contradictory inside the vendor stack: public/SDK Mma 16x16x16 and 16x16x32 sites pass B first, while 16x8 sites, the compiler wmma wrappers and SDK MacaMma pass A first. Header reading cannot decide the correct order; a numerical run is required."
  - "The 16x8x16 half atoms declare Array<half_t,8> for A but pass only to_macahalf4() (four halves) to the builtin. Half of the declared A fragment never reaches the instruction."
  - "16x8x32 int8 OpMultiplyAddSaturate writes D[4..7] and reads temp[4..7] past an Array<int,4> FragmentC and past the builtin's four-int return. The shape is out of bounds in both trees."
related: [api-mctlass-warp-mma, api-mctlass-layout, hw-matrix-compute, lang-mctlass, technique-fine-grained-quantization]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, repo-flashmla-kernel-traits, repo-flashattn-kernel-traits, doc-metax-mxmaca-language-compiler, doc-gemm-builtin-handwritten-templates]
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass arch MMA and MACA builtins

This page is a line-level map of `mctlass/include/mctlass/arch/` in the two trees
that matter: the public snapshot at commit
`3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` (branch 2.20.2) and the installed SDK
`/opt/maca/include/mctlass` (MCTLASS 2.10.0, MACA 3.8.2.6). A line number is
tagged `public` or `SDK`. Files that are byte-identical are marked "both".

Three lowering classes must not be conflated:

1. **MACA-builtin atoms** - the body calls `__builtin_mxc_mma_*` or
   `mxmaca::wmma::mma_sync`. These are the only arch atoms that can reach a
   MetaX matrix instruction.
2. **Scalar C++ atoms** - `mma_sm50.h`, the `#else` fallbacks in `mma_sm60.h`,
   `mma_sm61.h`, and the generic `MacaMma`. Correct but not matrix-core.
3. **Dead NVIDIA PTX text** - `mma_sm70.h`, most of `mma_sm75.h`, most of
   `mma_sm80.h`, all of `mma_sparse_sm80.h`, and the `#if 0` bodies in the
   memory headers. The `asm volatile("mma.sync...")` strings remain, but the
   enclosing macro is never defined under mxcc.

Counts read from the headers: the six `mma_smXX.h` files contain 94 `arch::Mma`
specializations in the SDK (11 sm50 + 4 sm60 + 2 sm61 + 9 sm70 + 19 sm75 + 49
sm80) and 88 in the public tree (the SDK adds 6 sm80 specializations);
`mma.h:136-170` adds the generic 1x1x1 fallback in both trees, so the full
`arch::Mma` total is 95/89. The sm70 count includes the 16x16x4 forwarding
specialization at `mma_sm70.h:631-654`, which inherits the 8x8x4 atom instead of
defining a new body. `SparseMma` has 20; `Wmma` has one live specialization plus
four that are never included; `MacaMma` is SDK-only with 1 generic + 9
specializations.

## Public 2.20.2 build status (compile-verified, no kernel run)

- Including `mctlass/arch/mma.h` fails with mxcc 3.8.2.6 in the public tree. The
  failure is cross-file, not in `arch/`: public `matrix.h` calls the nonexistent
  `set_slice3x3` at `7828, 7848, 14008, 14028`, while only `set_slice_3x3`
  exists (`7150, 8440, 11441, 12862`). SDK `matrix.h` has zero `set_slice3x3`
  calls and uses `set_slice_3x3` at the same sites, so the SDK copy is clean.
- `arch/memory.h` compiles clean, and `cp_async<16, Builtin>`,
  `cp_async<16, Global>`, `cp_async_zfill<16, Builtin>`, `cp_async_fence()` and
  `cp_async_wait<0>()` compile clean.
- `arch/simd.h` fails to parse: `MCTLASS_HOST_DEVICE` expands to
  `__forceinline__ __device__ __host__` before `template`, which mxcc rejects
  with "expected unqualified-id" at `simd.h:50, 61, 72, 89, 106`; line 107 has a
  secondary `Array<T,N>` with undeclared `T`. `simd.h` has no consumer, so the
  defect is latent.
- Consequence: public 2.20.2 headers are not a drop-in replacement for the SDK
  headers on this toolchain. Build against the SDK tree or patch the public
  `matrix.h`; never mix public and SDK line numbers in the same claim.

## Line-level map

### Arch tags and device helpers - `arch/arch.h` (106 lines, both)

| Symbol | Lines (public = SDK) | Role |
|---|---|---|
| `__MXCC__` / `__clang__ && __MACA__` gate | 42 | wraps `LaneId()` and `SmId()` |
| `LaneId()` | 45-51 | returns `__lane_id()` (line 49); the PTX `mov %laneid` is commented out |
| `SmId()` | 54-62 | declares `int ret;` with no assignment and returns it (UB). Public prints at 60; SDK comments the print at 60 |
| `Sm50`..`Sm86` | 67-90 | eight empty tags, each only `kMinComputeCapability` 50/60/61/70/72/75/80/86 |
| `device_breakpoint()` | 93-99 | empty; `#if defined(__MACA_ARCH__)` at 95. Public prints at 97, SDK's print is commented at 97 |

`SmId()` is unusable (uninitialized return); `device_breakpoint()` is a no-op
in the SDK build.

### Operator and OpClass tags - `arch/mma.h` (226 lines, both)

| Tag | Line | Meaning |
|---|---|---|
| `OpMultiplyAdd` | 52 | ordinary multiply-add |
| `OpMultiplyAddSaturate` | 57 | saturating integer accumulate |
| `OpMultiplyAddFastBF16` | 62 | inputs narrowed to BF16 (declared, unused by arch atoms) |
| `OpMultiplyAddFastF16` | 67 | inputs narrowed to F16 (declared, unused) |
| `OpMultiplyAddFastF32` | 73 | 3x/4x TF32 (declared, unused by arch atoms) |
| `OpMultiplyAddComplexFastF32` | 77 | complex 3x/4x TF32 (declared, unused) |
| `OpMultiplyAddComplex` | 82 | complex multiply-add |
| `OpMultiplyAddGaussianComplex` | 87 | Gaussian complex (declared, unused) |
| `OpXorPopc` | 92 | XOR/POPC inner product (binary MMA) |
| `OpClassSimt` | 97 | tag only; no specialization in `arch/` uses it |
| `OpClassTensorOp` | 102 | tag only; consumed by warp/threadblock layers downstream |
| `OpClassWmmaTensorOp` | 106 | tag only; the `Wmma` template does not set it |

The `OpClass*` tags are pure classification tags: `arch/` declares them but no
`Mma`/`SparseMma`/`Wmma` specialization uses them. `OpClassSimt` and
`OpClassTensorOp` are consumed further up (for example
`conv/kernel/default_conv2d_wgrad.h:593` and `default_conv3d_fprop.h:118`).

### Policy templates

| Template | Lines | Tree | Notes |
|---|---|---|---|
| `Mma<Shape,kThreads,ElementA,LayoutA,ElementB,LayoutB,ElementC,LayoutC,Operator>` | `mma.h:111-131` | both | declaration only; an unmatched instantiation is an incomplete type |
| `Mma<GemmShape<1,1,1>,1,...>` | `mma.h:136-170` | both | the only generic fallback; calls `multiply_add<...>` at 166-168 |
| `SPFormatType` | `mma.h:177-181` | both | enum contains only `Thread` |
| `SparseMma<Shape,kThreads,A,LA,B,LB,C,LC,Operator,SPFormat=Thread>` | `mma.h:186-208` | both | 10th parameter selects metadata format; no non-Thread specializations exist |
| `Wmma<Shape,EA,LA,EB,LB,EC,LC,Operator=OpMultiplyAdd>` | `wmma.h:195-205` | both | only `half_t` has a live specialization |
| `MacaMma<EA,LA,EB,LB,EC,LC,Arch=Sm80>` | `maca_mma.h:15-55` | SDK only | 7 parameters, Arch defaults to `Sm80` |

There is no `MmaTensorOp`, `MmaSimt`, `MmaSparse`, `MacaMmaTensorOp` or
`MacaMmaPolicy` symbol in either `arch/` tree. The sparse template is named
`SparseMma`. Warp-level classes live in `gemm/warp/`; see
`api-mctlass-warp-mma`.

### `arch::Mma` atom census

Legend: "scalar" = plain C++ arithmetic; "builtin" = `__builtin_mxc_mma_*`;
"PTX" = `asm volatile("mma.sync...")` inside a macro that is never defined on
MACA; "assert" = `assert(0)` fallback; "empty" = body compiles to nothing.

#### `mma_sm50.h` (432 lines, both identical): 11 scalar 1x1x1x1 atoms

Start lines: 61 (float), 89 (double), 118 (int), 147 (complex<float> x
complex<float>), 188 (complex<float> x float), 227 (float x complex<float>),
266 (complex<double> x complex<double>), 305 (complex<double> x double), 342
(double x complex<double>), 381 (half_t x half_t -> float), 409
(`Quaternion<float>`). All are `MCTLASS_HOST_DEVICE`, all do direct arithmetic
or `multiply_add`; no PTX, no MACA builtin.

#### `mma_sm60.h` (252 lines, both identical): 4 `__hfma2`-opt-in atoms

| Shape / operator | Lines | Builtin lines | Guard |
|---|---|---|---|
| `GemmShape<2,1,1>` half_t, C=half_t | 52-92 | 77-83 (`__half2`, `__hfma2`) | `USE_BUILTIN && __MACA_ARCH__` at 75 |
| `GemmShape<1,2,1>` half_t, C=half_t RowMajor | 98-138 | 123-129 | 121 |
| `GemmShape<2,2,1>` half_t, C=half_t ColumnMajor | 144-193 | 169-181 | 167 |
| `GemmShape<2,2,1>` half_t, C=half_t RowMajor | 199-247 | 224-236 | 222 |

`USE_BUILTIN` is not defined anywhere in the SDK headers; the fast path is
opt-in via a build define. The scalar `#else` loops are the default. Bug in the
last atom: line 231 feeds `C[0]` to both `Dlo` and `Dhi`, so `Dhi` accumulates
the wrong C element (public = SDK).

#### `mma_sm61.h` (144 lines, both identical): 2 atoms, both scalar in practice

| Shape | Lines | Dead PTX | Why dead |
|---|---|---|---|
| `GemmShape<1,1,4>` int8 x int8 -> int | 48-92 | `dp4a.s32.s32` at 77-79 | `#if 0` at 72; the `__MACA_ARCH__` test is commented at 71 |
| `GemmShape<1,1,2>` int16 x int16 -> int | 98-139 | `dp2a.s32.s32` at 127-129 | `#if 0` at 122; arch test commented at 121 |

The live path is a four-iteration (or two-iteration) scalar loop
(`d[0] = c[0]` then `+= a[k]*b[k]`).

#### `mma_sm70.h` (659 lines, both; only print text differs): 8 PTX atoms

| Shape / types | Lines | PTX line | Else |
|---|---|---|---|
| 8x8x4 half_t, C=half_t RowMajor; A/B layout pairs col-col / col-row / row-col / row-row | 70-127, 130-185, 188-243, 246-301 | 114, 173, 231, 289 | print + `assert(0)` at 120/178/236/294 |
| 8x8x4 half_t, C=float RowMajor; same four A/B layout pairs | 310-385, 388-463, 466-541, 544-619 | 354, 432, 510, 588 | print + `assert(0)` at 378/456/534/612 |
| 16x16x4 warp specialization | 631-654 | inherits the 8x8x4 `Mma<...,8,...>` | n/a |

Macros: `MCTLASS_ARCH_MMA_SM70_SUPPORTED` at 46-48 and `_ENABLED` at 50-56.
Both require `__CUDACC_VER_MAJOR__ > 10` (or 10.1+); mxcc does not define that
macro, so the ENABLED branch is unreachable and every atom falls into
`printf`/`assert(0)`. Public prints at the listed lines; SDK has the same lines
commented as `//TLASS_PRINTF(...)`.

#### `mma_sm75.h` (1286 lines, both identical): 1 builtin + 18 dead PTX atoms

Macros: `MCTLASS_ARCH_MMA_SM75_SUPPORTED`/`_ENABLED` at 58-65, again gated on
`__CUDACC_VER_MAJOR__ >= 10.2`, so undefined under mxcc. Lines 67-71 force
`MCTLASS_ARCH_MMA_SM80_ENABLED` whenever `__MACA_ARCH__` is defined. That
second macro is what keeps exactly one sm75 atom alive.

| Atom | Lines | Guard used | Body |
|---|---|---|---|
| 16x8x8 half_t x half_t -> float | 150-213 | `MCTLASS_ARCH_MMA_SM80_ENABLED` at 183 | **live builtin** `__builtin_mxc_mma_16x16x16f16` at 196-204, A/B padded with two zeros, C four floats |
| 16x8x8 half_t x half_t -> half_t | 86-140 | SM75_ENABLED at 122 | PTX `m16n8k8` at 129, else assert 137 |
| 8x8x16 int8/uint8 -> int, 4 combos (`s8s8`, `u8s8`, `s8u8`, `u8u8`) | 223-278, 282-337, 341-397, 400-456 | SM75_ENABLED at 260/319/378/438 | PTX `m8n8k16` at 267/326/385/445, else assert |
| same 4 combos with `OpMultiplyAddSaturate` | 466-521, 525-580, 584-639, 643-698 | 503/562/621/680 | PTX `...satfinite` at 510/569/628/687 |
| 8x8x32 int4/uint4 -> int, 4 combos | 708-762, 766-821, 825-880, 884-939 | 745/803/862/921 | PTX `m8n8k32` at 751/810/869/928 |
| same 4 int4 combos saturating | 949-1004, 1008-1063, 1067-1122, 1126-1181 | 986/1045/1104/1163 | PTX `...satfinite` at 993/1052/1111/1170 |
| 8x8x128 b1 `OpXorPopc` | 1191-1281 | `#if 0 //mcTlass not support int1b_t` at 1229 | dead even inside the file; else assert 1277 |

The 18 PTX atoms compile to `MCTLASS_UNUSED(...)` plus `assert(0)` under mxcc.

#### `mma_sm80.h` (public 2805 lines / SDK 3066 lines): 43 public, 49 SDK atoms

Macros (both): lines 51-59. The CUDACC test is commented out and replaced by
`#if 1`; `SUPPORTED` is always defined, and `ENABLED` plus
`#include "__clang_maca_mma_functions.h"` are defined only when
`__MACA_ARCH__` (55-57).

Body census:

| SDK | Public |
|---|---|
| 18 live builtin atoms | 17 live builtin atoms (all unguarded) |
| 24 `#if 0` -> `assert(0)` | same 24 |
| 2 `#if 0` -> `MCTLASS_NOT_IMPLEMENTED()` | same 2 |
| 1 SDK-only unconditional `assert(0)` | absent |
| 4 SDK-only empty bodies | absent |
| 7 live atoms wrapped in `__MACA_ARCH__ == 1000` | 0 such guards |

Grouped atom map. Each line list is the `struct Mma<` line; the behavior column
gives the call/assert lines.

| Atom family (Shape; A/B/C) | public struct lines | SDK struct lines | Behavior |
|---|---|---|---|
| 16x8x8 bf16/bf16 -> float | 74 | 74 | `#if 0` at 107, `MCTLASS_NOT_IMPLEMENTED` at 128 |
| 16x8x4 tf32/tf32 -> float | 142 | 142 | live tf32 builtin at 196 |
| 16x8x8 tf32/tf32 -> float | 221 | 221 | live tf32 builtin at 264 |
| 16x8x8 float/float -> float | 283 | 283 | live, two 16x16x4f32 calls at 324/326; SDK guard at 323, public unguarded |
| 16x8x16 half_t/half_t -> half_t | 352 | 353 | live f16 builtin at 397 (public) / 398 (SDK) |
| 16x8x16 bf16/bf16 -> float | 423 | 424 | `#if 0` at 461/462, `MCTLASS_NOT_IMPLEMENTED` at 479/480 |
| 16x8x16 half_t/half_t -> float | 489 | 490 | live f16 builtin at 539/540 |
| 16x16x4 float/float -> float | 569 | 570 | live 16x16x4f32 at 610/611; SDK guard at 610, public unguarded |
| 16x16x8 float/float -> float | 629 | 630 | live two 16x16x4f32 at 667/669 vs 668/670; SDK guard at 667, public unguarded |
| 16x16x8 tf32/tf32 -> float | 682 | 683 | live tf32 builtin at 722/723 |
| 8x8x4 double/double -> double | 741 | 742 | live f64 builtin at 783/784; two `__syncthreads()` at 782/785 (public) and 783/786 (SDK); accumulator argument is `{C[0],C[1],D[0],D[1]}` (uninitialized `D`) |
| 16x16x4 double/double -> double | absent | 796 | SDK-only live f64 builtin at 837 |
| 16x8x16 int8/uint8 -> int `OpMultiplyAdd`, 4 combos | 801, 864, 922, 981 | 855, 966, 1024, 1083 | all `#if 0` at 840/902/960/1019 vs 894/1004/1062/1121; assert at 857/915/974/1034 vs 911/1017/1076/1136 |
| 16x16x16 int8 x int4b_t -> int `OpMultiplyAddSaturate` | absent | 918 | SDK-only, unconditional `assert(0)` at 960; template arg says `int4b_t` but `FragmentB` is `Array<int8_t,4>` |
| 16x8x16 int8 combos `OpMultiplyAddSaturate`, 4 | 1047, 1108, 1167, 1226 | 1149, 1212, 1271, 1330 | s8s8 live i8 builtin at 1097/1200 (SDK guard 1199); other three `#if 0` and assert at 1160/1219/1278 vs 1264/1323/1382 |
| 16x8x32 int8 combos `OpMultiplyAdd`, 4 | 1291, 1350, 1409, 1468 | 1395, 1454, 1513, 1572 | all `#if 0`; assert at 1343/1402/1461/1520 vs 1447/1506/1565/1624 |
| 16x8x32 int8 combos `OpMultiplyAddSaturate`, 4 | 1533, 1604, 1663, 1722 | 1637, 1710, 1769, 1828 | s8s8 live two-call i8 builtin at 1583/1589 vs 1688/1694 (SDK guard 1687); it writes `D[4]`..`D[7]` at 1594-1597 vs 1699-1702 although `FragmentC` is `Array<int,4>`; other three `#if 0` and assert at 1656/1715/1774 vs 1762/1821/1880 |
| 16x16x16 int8 -> int `OpMultiplyAddSaturate` | 2440 | 2546 | live i8 builtin at 2484/2590; SDK guard 2589 |
| 16x16x32 int8 -> int `OpMultiplyAddSaturate` | 2502 | 2609 | live two i8 calls at 2546-2547/2653-2654; SDK guard 2652 |
| 16x16x16 half_t/half_t -> half_t and -> float | 2566, 2624 | 2674, 2732 | live f16 builtin at 2600/2662 vs 2708/2770 |
| 16x16x16 bf16/bf16 -> bf16 and -> float | 2688, 2743 | 2796, 2962 | live bf16 builtin at 2722/2781 vs 2830/3000 |
| 16x16x16 maca_bfloat16/maca_bfloat16 -> float | absent | 2851 | SDK-only **empty** `operator()` (body at 2880-2882) |
| 16x16x16 `__half`/`__half` -> float | absent | 2888 | SDK-only **empty** |
| 16x16x16 float_e4m3_t/float_e4m3_t -> float | absent | 2925 | SDK-only **empty** |
| 16x16x16 bfloat16_t x int8_t -> float | absent | 3021 | SDK-only **empty** |
| 16x8x64 int4 combos `OpMultiplyAdd`, 4 | 1787, 1850, 1913, 1976 | 1893, 1956, 2019, 2082 | all `#if 0`; assert at 1843/1906/1969/2032 vs 1949/2012/2075/2138 |
| 16x8x64 int4 combos `OpMultiplyAddSaturate`, 4 | 2046, 2109, 2172, 2235 | 2152, 2215, 2278, 2341 | all `#if 0`; assert at 2102/2165/2228/2291 vs 2208/2271/2334/2397 |
| 16x8x256 b1 `OpMultiplyAdd` / `OpXorPopc` | 2298, 2368 | 2404, 2474 | both `#if 0`; assert at 2355/2426 vs 2461/2532. The `OpMultiplyAdd` body's PTX is `and.popc`, the other is `xor.popc` |

Metadata drift: several saturating instantiations declare
`using Operator = OpMultiplyAdd;` even though the template tag is
`OpMultiplyAddSaturate` (for example public 1558, 1688, 2071, 2197 and SDK
1597, 1662, 1794, 1918). Selection is by the template argument, but downstream
code that reads `Mma::Operator` sees the wrong tag.

#### `mma_sparse_sm80.h` (1646 lines, both identical): 20 atoms, all dead

The whole file is under `#if 0 //mctlass not support sparse mma` at 51, so
`MCTLASS_ARCH_SPARSE_MMA_SM80_ENABLED` is never defined and every atom executes
the file's `#else` branch: `MCTLASS_UNUSED(a..d); assert(0);`.

| Family | Struct lines | Shape / metadata | Dead PTX |
|---|---|---|---|
| half -> half / half -> float / bf16 -> float / tf32 -> float | 74, 156, 245, 319 | 16x8x32, `kMetaSizeInBits` 2 except tf32 4 at 343 | `mma.sp...m16n8k32` at 125/133, 207/216, 285/292, 359/366 |
| int8 16x8x64 `OpMultiplyAdd`, 4 combos | 393, 470, 547, 624 | `kSparse=2`, `kMaxID2=1` | 450, 527, 604, 681 |
| int8 16x8x64 `OpMultiplyAddSaturate`, 4 combos | 707, 784, 861, 938 | `kMaxID2=1` | 764, 841, 918, 995 |
| int4 16x8x128 `OpMultiplyAdd`, 4 combos | 1021, 1098, 1175, 1252 | `FragmentE = uint32_t` (101 etc.) | 1078, 1155, 1232, 1309 |
| int4 16x8x128 `OpMultiplyAddSaturate`, 4 combos | 1335, 1412, 1489, 1566 | `kMaxID2=1` | 1392, 1469, 1546, 1623 |

Each atom has the signature `operator()(FragmentC&, FragmentA const&,
FragmentB const&, FragmentC const&, uint32_t const& E, int id2)`. Inside the
dead branch, `id2 == 0` is the only supported metadata selector for the int8 and
int4 families; `id2 == 1` exists only for the 16x8x32 four. As in sm80, all
saturing specializations declare `using Operator = OpMultiplyAdd;`.

#### Vendored consumer artifacts - FlashMLA `b246af1` and flashattn `8f279843`

The two attention vendors carry a third `arch/` artifact. Public/SDK line
numbers above do not address it; every locator below is a **vendor-tree line**
re-opened at the named pin, and no atom was compiled or run (**source-read**).
The two copies are byte-identical for the files cited unless marked flashattn.

| Fact (source-read) | Vendor locator |
|---|---|
| `mma_sm80.h` gate is `#if 1`; `SM80_ENABLED` and the compiler builtin header are defined only under `__MACA_ARCH__` | `arch/mma_sm80.h:51-59` |
| 16x8x8 and 16x8x16 bf16 atoms are `#if 0` + `MCTLASS_NOT_IMPLEMENTED`, not silent no-ops | `arch/mma_sm80.h:106-128`, `:399-418` |
| f64 8x8x4 atom wraps the builtin in two `__syncthreads()` calls and passes `{C[0],C[1],D[0],D[1]}` as accumulator, reading uninitialized `D` | `arch/mma_sm80.h:553-556` |
| 16x8x32 s8s8 saturating atom writes `D[4]..D[7]` past an `Array<int,4>` FragmentC | `arch/mma_sm80.h:1341-1369` (writes at `:1365-1368`) |
| SM90 file entirely dead: both feature macros `#if 0`; dead asm contains `"=d"(d[1..3])` and a duplicate `A[2]` operand | `arch/mma_sm90.h:50-67`, `:185`, `:250` |
| Sparse file entirely dead (`#if 0 //mctlass not support sparse mma`); all 20 atoms assert | `arch/mma_sparse_sm80.h:50-57` |
| sm75: under MACA defines `SM75_ENABLED` and force-defines `SM80_ENABLED`; the only MACA-native atom is the 16x8x8 half->float `__builtin_mxc_mma_16x16x16f16` with A/B padded by two zeros; other sm75 atoms keep NVIDIA PTX under the enabled macro | `arch/mma_sm75.h:61-70`, `:182-203` |
| sm80 cp.async: `CUDA_CP_ASYNC_ACTIVATED` forced 0 under MACA; `cp_async_nan<16,...>` hits `MCTLASS_NOT_IMPLEMENTED`; fence/wait empty | `arch/memory_sm80.h:44-46`, `:216-219`, `:418-421`, `:429-452` |
| flashattn `mma_sm60.h` drops `USE_BUILTIN` from the MACA guard, making the half2 atoms unconditional; the RowMajor 2x2 atom feeds `C[0]` to both output rows | flashattn `arch/mma_sm60.h:75,121,167,222`, `:230-231` |

Two guard semantics differ from the public/SDK guard table above and must not
be merged into it:

- `MCTLASS_NOT_IMPLEMENTED()` on MACA in the vendor copy is
  `printf(...) + asm(";maca not implemented;\n")`, not `assert(0)`
  (`mctlass.h:80-92`). The "not implemented" paths therefore print and
  continue **if MXCC accepts that asm as a statement**; whether it does is an
  open compile question. NDEBUG does not turn these paths into silent no-ops;
  they are already non-asserting on MACA.
- `MCTLASS_ARCH_MMA_SM70_ENABLED` still requires `__CUDACC_VER_MAJOR__ > 10`
  (`arch/mma_sm70.h:46-56`) and `MCTLASS_ARCH_MMA_SM75_ENABLED` requires
  `__CUDACC_VER_MAJOR__ >= 10.2` (`arch/mma_sm75.h:58-65`), but
  `mma_sm75.h:66-70` force-defines `MCTLASS_ARCH_MMA_SM80_ENABLED` whenever
  `__MACA_ARCH__` is defined. Whether MXCC defines `__CUDACC_VER_MAJOR__` is
  still unestablished, so sm70/sm75 remain PTX-vs-assert open questions in the
  vendors too.

### `MacaMma` census - `arch/maca_mma.h` (377 lines, SDK only)

The public commit has no `maca_mma.h`, no `MacaMma`, and no `maca_memory.h` /
`maca_fp8_tmp.h`. No header inside `/opt/maca/include/mctlass` includes
`arch/maca_mma.h`; the file is a standalone SDK surface that a kernel can
include explicitly. It is not part of the `MacaMmaTensorOp` /
`MacaMmaMultistage` path (those use `arch::Mma`, not `MacaMma`).

| Specialization | SDK lines | Shape | Fragment A / B / C | Gate and effect |
|---|---|---|---|---|
| generic `MacaMma<...>` | 15-55 | `GemmShape<1,1,1>` | `Array<T,1>` each | scalar `multiply_add` at 52-53; `ElementAccumulator = int32_t` even for float types |
| int8 TN, Arch=Sm80 | 60-90 | 16x16x16 | `int32_t` / `int32_t` / `__NATIVE_VECTOR__(4,int32_t)` | `__MACA_ARCH__ == 1000` at 85; `__builtin_mxc_mma_16x16x16i8` at 87; empty on other arch values |
| int8 TN, Arch=Sm86 | 93-123 | 16x16x32 | vec2 i32 / vec2 i32 / vec4 i32 | `1500 || 1600` at 118; `__builtin_mxc_mma_16x16x32i8` at 120; empty otherwise |
| `__half` TN | 128-155 | 16x16x16 | vec2 i32 / vec2 i32 / vec4 f32 | unconditional f16 builtin at 153 |
| `mctlass::half_t` TN | 158-185 | 16x16x16 | vec2 i32 / vec2 i32 / vec4 f32 | unconditional f16 builtin at 183 |
| `float_e4m3_t` TN | 188-240 | 1600: 16x16x32; else 16x16x16 | vec2 i32, or `uint32_t` in the else branch | `#if __MACA_ARCH__ == 1600` at 193: `__builtin_mxc_mma_16x16x32f8` at 214; else `__builtin_mxc_mma_f32_16x16x16f8_e4m3` at 237 (a software function, see below) |
| `maca_bfloat16` TN | 245-272 | 16x16x16 | vec2 i32 / vec2 i32 / vec4 f32 | unconditional bf16 builtin at 270 |
| float TN, Arch=Sm80 | 276-306 | 16x16x4 | `float` / `float` / vec4 f32 | `__MACA_ARCH__ == 1000` at 301; `__builtin_mxc_mma_16x16x4f32` at 303; empty otherwise |
| float TN, generic Arch_ | 311-338 | 16x16x8 | vec2 f32 / vec2 f32 / vec4 f32 | unconditional `__builtin_mxc_mma_16x16x8tf32` at 336 |
| double TN | 343-370 | 16x16x4 | `double` / `double` / vec4 f64 | unconditional `__builtin_mxc_mma_16x16x4f64` at 368 |

Selection consequence: the float and int8 partial specializations that name
`mctlass::arch::Sm80` are more specialized than the generic `Arch_` versions.
With the default `Arch_ = Sm80`, C600-family targets
(`__MACA_ARCH__` 1500/1501/1600) therefore select the xcore-1000-only body and
execute nothing. To reach the TF32 16x16x8 or int8 16x16x32 builtins the caller
must explicitly pass `mctlass::arch::Sm86`.

## Builtin ABI and instruction-shape hazards

Fragment and return sizes from mxcc compile probes (no kernel run):

| Type / expression | Size |
|---|---|
| `Array<half_t,4>` | 8 B |
| `Array<half_t,8>` | 16 B |
| `Array<bfloat16_t,4>` | 8 B |
| `to_macahalf4()` result (`maca_half4`) | 8 B |
| `to_macafloat4()` result (`maca_float4`) | 16 B |
| `__builtin_mxc_mma_16x16x16i8` return (4 int32) | 16 B |
| `__builtin_mxc_mma_16x16x4f64` return (4 doubles) | 32 B |

### Saturating int8 does not saturate

Every `OpMultiplyAddSaturate` int8 body calls the ordinary
`__builtin_mxc_mma_16x16x16i8`, not `__builtin_mxc_mma_16x16x16i8_clamp`:
`public: mma_sm80.h:1097, 1583, 1589, 2484, 2546, 2547`; `SDK: :1200, 1688,
1694, 2590, 2653, 2654`. The compiler's wmma wrapper selects the `_clamp`
builtin inside its `if (satf)` blocks (`cc:2470` onward; `cc:2462` is the
signature): clamp calls at `cc:2477, 2503, 2588-2589, 2630-2631`, with
architecture-gated variants at `cc:2471, 2497, 2584, 2586, 2601, 2603`;
`cc:2605-2606` and `cc:2645-2646` are the non-clamp `else` branch. `cc:` is
the compiler resource header `__clang_maca_mma_functions.h`, not either mcTlass
tree. The
`OpMultiplyAddSaturate` tag therefore selects a wrapping integer MMA.
Present in both trees; the fix is not in the headers.

### 16x8x32 int8 is out of bounds

`FragmentC` is `Array<int,4>` (`public: :1556`), but the two chained calls at
`:1583/:1589` write `D[4]..D[7]` at `:1594-1597` and read `temp[4]..temp[7]`
past a 16-byte return. `SDK` retains the same code at `:1699-1702`, gated to
`__MACA_ARCH__ == 1000`. Prefer the 16x16x16 int8 shape or avoid this atom.

### 16x8x16 half silently truncates A

`FragmentA` is `Array<half_t,8>` (`public: :367`), but the calls pass
`a.to_macahalf4()` (`public: :398, :540`) - an 8-byte view of four halves
(`array.h:101, 433-435`; `array_subbyte.h:494`). `sizeof(Array<half_t,8>) = 16`
versus `sizeof(maca_half4) = 8` (compile-verified), so only four of the eight
declared A halves reach `__builtin_mxc_mma_16x16x16f16`. Truncation is certain;
numerical correctness is unverified. The sm75 live atom has the same pattern in
miniature: `A = {a0,a1,0,0}`, `B = {b0,b1,0,0}` (`public: mma_sm75.h:196-204`).

### f64 8x8x4 is unsafe

`public: mma_sm80.h:774-789`: `__syncthreads()` inside a per-warp atom
(`:782, :785`), accumulator argument `{C[0], C[1], D[0], D[1]}` reads the
uninitialized `D` (`:783-784`), the builtin returns four doubles (32 B) but only
`D[0]/D[1]` are stored (`:786-787`). The compiler reference uses
`{c0, c1, c0, c1}` (`cc:2867-2869`). `SDK` keeps this atom and adds a 16x16x4
f64 atom at `:796-846` (builtin `:837`). Do not use either for an fp64 port.

### bf16 16x16x16 over-reads the accumulator

`public: mma_sm80.h:2688-2739` declares `FragmentC = Array<bfloat16_t,4>`
(8 B), but the call at `:2723` passes `c.to_macafloat4()` (a 16 B view): it
reads 8 bytes past the fragment and reinterprets bf16 bits as floats. The bf16
builtin requires a float4 accumulator, so bf16 accumulation is not expressible
from this header; only the bf16 -> float atom (`:2743-2798`) is type-correct.

### Operand order is contradictory

| Site family | Public | SDK | Order passed |
|---|---|---|---|
| 16x8 half/int8 builtins | `mma_sm80.h:398-399, 540-541, 1097, 1583/1589` | same sites, shifted | A, B |
| 16x16x16 int8 sat | `:2484, :2546-2547` | `:2590, :2653-2654` | B, A |
| 16x16x16 half | `:2601-2602, :2663-2664` | `:2708-2710, :2770` | B, A |
| 16x16x16 bf16 | `:2723, :2782` | `:2830, :3000` | B, A |
| Compiler `mxmaca::wmma` wrappers | - | `cc:2430...2936` | A, B |
| SDK `MacaMma` | - | `maca_mma.h:153, 183, 270` | A, B |
| SDK `Mma` 16x16x16 | - | `:2709, :2771, :2830` | B, A |

`cc:` anchors above refer to the mxcc 1.0.0 force-included
`__clang_maca_mma_functions.h`, not to either mcTlass tree; they are compiler
evidence only.

The 16x8 sites call A first, but the 16x16 sites call B first, and the compiler
wrappers plus SDK `MacaMma` call A first. The builtin interface cannot explain
the split. Treat the correct order as unresolved until a numerical test; do not
"fix" one side in isolation.

Operand-order evidence from handwritten MACA GEMM templates (`64_64_64`,
vLLM warp/CuTe) calls `__builtin_mxc_mma_16x16x16bf16(a, b, accum)` with A
first, while legacy `kernel_utils.h` macros not called by those templates use
B first (see `technique-maca-builtin-bf16-gemm-templates`). This does not
change the conclusion above: the operand order still needs a numerical test,
and neither side should be changed unilaterally.

### Metadata drift

- Public 16x16x16 half->half (struct `:2566`) and bf16->bf16 (struct `:2688`)
  omit `using ArchTag`; their using lists end at `:2591` and `:2713`, while the
  neighbouring atoms at `:2466, :2528, :2650, :2769` declare
  `using ArchTag = arch::Sm80`. `gemm/warp/mma_tensor_op.h:205` reads
  `ArchMmaOperator::ArchTag`, so an instantiation is a compile hazard.
- Several saturating instantiations declare `using Operator = OpMultiplyAdd;`
  even though the template tag is `OpMultiplyAddSaturate` (public `:1558,
  :1688, :2071, :2197`; SDK `:1597, :1662, :1794, :1918`). Selection uses the
  template argument, but downstream readers of `Mma::Operator` see the wrong tag.

### Builtin glossary

All `__builtin_mxc_mma_*` names are compiler builtins. The force-included
wrapper header is
`/opt/maca-3.8.2/mxgpu_llvm/lib/clang/19/include/__clang_maca_mma_functions.h`
(3283 lines), included from `mma_sm80.h:57` and `wmma.h:46`. Two fp8 names are
not compiler builtins:

| Name | Kind | Call sites |
|---|---|---|
| `__builtin_mxc_mma_16x16x16f16` | compiler builtin | sm75:196; sm80:398/540/2708/2770; maca_mma:153/183; maca_fp8_tmp:125/131/134 |
| `__builtin_mxc_mma_16x16x16bf16` | compiler builtin | sm80:2830/3000; maca_mma:270 |
| `__builtin_mxc_mma_16x16x4f32` | compiler builtin | sm80:324/326/611/668/670; maca_mma:303 |
| `__builtin_mxc_mma_16x16x8tf32` | compiler builtin | sm80:196/264/723; maca_mma:336 |
| `__builtin_mxc_mma_16x16x4f64` | compiler builtin | sm80:784/837; maca_mma:368 |
| `__builtin_mxc_mma_16x16x16i8` | compiler builtin | sm80:1200/1688/1694/2590/2653/2654; maca_mma:87 |
| `__builtin_mxc_mma_16x16x32i8` | compiler builtin | maca_mma:120 |
| `__builtin_mxc_mma_16x16x32f8` | compiler builtin | maca_mma:214 (and `mcflashinfer/mma.cuh:228,305`) |
| `__builtin_mxc_mma_f32_16x16x16f8_e4m3` | **software function** in `maca_fp8_tmp.h:120-126` | maca_mma:237; converts fp8x4 to half and calls `16x16x16f16` |
| `__builtin_mxc_mma_f32_16x16x32f8_e4m3` | software function in `maca_fp8_tmp.h:138-146` (two f16 MMAs) | no caller in the SDK headers read here |
| `__builtin_mxc_ldg_b{32,64,96,128}[_predicator]`, `_bsm[_predicator]` | compiler builtins | `maca_memory.h`, `memory_sm80.h` SDK Builtin paths |
| `__builtin_mxc_stg_b{32,64,128}_predicator` | compiler builtins | `maca_memory.h:194/212/230/248/257` |
| `__builtin_mxc_arrive`, `__builtin_mxc_barrier_inst` | compiler builtins | `maca_memory.h:391/396`, `maca_kernel_utils.hpp:6-7` |
| `__builtin_mxc_byte_perm` | compiler builtin | `maca_kernel_utils.hpp:29-56` |

Call-site numbers in this table are SDK 2.10.0 unless prefixed `public`. Public
equivalents for the int8 builtin are `mma_sm80.h:1097, 1583, 1589, 2484,
2546, 2547`; for f16 `:398, 540, 2601, 2663`; for bf16 `:2723, 2782`.

The fp8 16x16x16 "atom" is therefore software: `maca_fp8_tmp.h:95-114`
converts each e4m3 byte to half with an integer denormal-handling routine
(`standard` at 8-48, `fast` at 50-69, `balance` at 71-93; only `standard` is
used by `fp8x*_to_halfx*`), and line 125 performs an f16 MMA. It is not a
hardware fp8 matrix instruction.

### Guard and macro semantics

| Macro / test | Definition site | Effect under mxcc |
|---|---|---|
| `MCTLASS_ARCH_MMA_SM70_SUPPORTED/ENABLED` | `mma_sm70.h:46-56` | requires `__CUDACC_VER_MAJOR__ > 10` or 10.1+; never defined, so all 8 atoms assert |
| `MCTLASS_ARCH_MMA_SM75_SUPPORTED/ENABLED` | `mma_sm75.h:58-65` | requires `__CUDACC_VER_MAJOR__ >= 10.2`; never defined, so 18 atoms assert |
| `MCTLASS_ARCH_MMA_SM80_ENABLED` | `mma_sm80.h:55-57`; also forced at `mma_sm75.h:67-71` | defined whenever `__MACA_ARCH__`; this is the real MACA gate, not a chip check |
| `MCTLASS_ARCH_WMMA_ENABLED` / `_SM70_ENABLED` | `wmma.h:43-47` | both defined whenever `__MACA_ARCH__`; pulls in `__clang_maca_mma_functions.h` |
| `MCTLASS_ARCH_INTEGER_MATRIX_MULTIPLY_ENABLED`, `_WMMA_SM72_ENABLED` | `wmma.h:50-56` | inside `#if 0`; never defined |
| `MCTLASS_SUBBYTE_INTEGER_MATRIX_MULTIPLY_ENABLED`, `_WMMA_SM75_ENABLED` | `wmma.h:58-64` | inside `#if 0`; never defined |
| `MCTLASS_LDMATRIX_ACTIVATED` / `_SUPPORTED` | `memory_sm75.h:82-89` | under mxcc the enclosing `__CUDACC_VER_MAJOR__` test is false, so both macros are **not defined** (not "0"), and `ldsm` is disabled. The tests at `:176/198/246/319/341/363` use `defined()`, so a build that defined both CUDACC and MACA_ARCH would compile the PTX branch despite the value 0 (latent inversion) |
| `MACA_CP_ASYNC_ACTIVATED` | `memory_sm80.h:44-46` | `0` under `__MACA_ARCH__`; every `#if MACA_CP_ASYNC_ACTIVATED` takes the synchronous `#else` |
| `MCTLASS_ENABLE_L2_PREFETCH` | `memory.h:60-67` | requires CUDA 11.4+ and `!(__clang__ && __MACA__)`; 0 under mxcc |
| `MCTLASS_ENABLE_TENSOR_CORE_MMA` | `mctlass.h:154-156` | defaults to 0; no arch header tests it |
| `MCTLASS_NOT_IMPLEMENTED()` | `mctlass.h:55-57,63-65` | `assert(0 && __PRETTY_FUNCTION__)`; compiles out under NDEBUG |
| `MCTLASS_UNUSED(expr)` | `mctlass.h:48` | `do { ; } while (&expr != &expr)`, no evaluation |

Device-side macro probe (mxcc 1.0.0, `mxcc -x maca -maca-device-only
-offload-arch=xcoreNNNN -E`):

| target | `__MACA_ARCH__` |
|---|---|
| xcore1000 | 1000 |
| xcore1089 | 1089 |
| xcore1500 | 1500 |
| xcore1501 | 1501 |
| xcore1600 | 1600 |
| xcore2000 | 2000 |

The same probe shows `__MXCC__`, `__MACA__`, `__clang__` and
`__NATIVE_VECTOR__` defined, and `__CUDACC__`, `__CUDACC_VER_MAJOR__`,
`__MACACC_RTC__` undefined. This is why every `__CUDACC_VER_MAJOR__`-guarded
PTX path is dead code on MACA. Headers themselves contain only the numeric
`__MACA_ARCH__` values 1000 (12 tests), 1089, 1500, 1501 and 1600; no header
mentions `xcore`.

### Memory atoms

| Atom | Public lines | SDK lines | Live behavior |
|---|---|---|---|
| `global_load<AccessType,32/16/8/4/2/1>` | `memory.h:73-110, 112-140, 142-168, 170-195, 197-222, 224-232` | same | PTX `ld.global` bodies are all `#if 0`; the live body is `if (pred_guard) D = *ptr` (scalar dereference) |
| `global_store<AccessType,64/32/16/8/4/2/1>` | `memory.h:251-278, 281-302, 304-322, 324-342, 344-362, 364-382, 384-390` | same | PTX `st.global` bodies `#if 0`; live body is `if (pred_guard) *ptr = D` |
| `shared_load<2/4/8/16>` | `memory.h:401-454` | same, prints commented at 409/421/436/453 | writes nothing; public prints, SDK silent no-op |
| `shared_store<2/4/8/16>` | `memory.h:465-524` | same | writes nothing; the dead 16B asm at 514 even says `ld.shared` instead of `st.shared` |
| `ldsm<RowMajor,1/2/4>`, `ldsm<ColumnMajor,1/2/4>` | `memory_sm75.h:171-189, 193-211, 241-259, 314-332, 336-354, 358-376` | same | `MCTLASS_LDMATRIX_ACTIVATED` is 0: print + `MCTLASS_NOT_IMPLEMENTED()` at 183/186, 205/208, 253/256, 326/329, 348/351, 370/373 |
| `ldsmAtf32`, `ldsmBtf32`, `ldsmi8` | `memory_sm75.h:213-237, 261-306` | same | plain C++ pointer reads. `ldsmAtf32<RowMajor,4>` at 262-271 writes `z,w` uninitialized into the result |
| `shared_load_op<16>/<8>` | `memory_sm75.h:395-421` | same | `uint4 v;`/`uint2 v;` are uninitialized, the asm is commented, and `D = v` (SDK silent garbage; public prints) |
| `cp_async<Size,Always>` | `memory_sm80.h:133-170` | 129-166 | synchronous `*smem = *global` under `#if MACA_CP_ASYNC_ACTIVATED` else |
| `cp_async<Size,Global>` | 379-415 | 399-435 | synchronous copy |
| `cp_async<Size,Builtin>` | 417-454 | 437-504 | public: `_vmov_cp_async` (extern asm at 51-53) at 445; SDK: `__builtin_mxc_ldg_b{32,64,128}_bsm_predicator` at 465/476/487 |
| `cp_async<Size,Builtin,false>` | 456-471 | 506-552 | public: `_vmov_cp_async` at 463; SDK: ldg_bsm builtins at 514/525/536 |
| `cp_async_zfill<Size,Builtin>` | 172-212 | 168-232 | public: `_vmov_cp_async` at 197 with explicit zero fill at 201-205; SDK: ldg_bsm builtins at 193/204/215 (no explicit zero branch) |
| `cp_async_zfill<Size,Always/Global>` | 214-251, 473-509 | 234-271, 554-590 | synchronous copy plus zero fill |
| `cp_async_nan<16,Always/Global>` | 253-291, 511-547 | 273-311, 592-630 | `MCTLASS_NOT_IMPLEMENTED()` at 285/305 and 543/624 under the disabled macro |
| `cp_async_fence()`, `cp_async_wait<N>()`, `cp_async_wait<0>()` | 550-574 | 633-655 | empty under `MACA_CP_ASYNC_ACTIVATED == 0` |

Memory-atom hazards confirmed in the public read:

- `ldsmAtf32<RowMajor,4>` (`public: memory_sm75.h:261-271`) leaves `z` and `w`
  uninitialized; `shared_load_op<16>/<8>` (`:395-421`) copy an uninitialized
  `uint4`/`uint2`; public prints, SDK is silent.
- `cp_async_diag<complex<T>, true>` (`public: memory_sm80.h:361-364`) zeros only
  the real component and leaves the imaginary component untouched, contrary to
  its comment (`complex.h:127-142`). SDK has the same body.
- The public live `cp_async` fallbacks accept arbitrary `SizeInBytes`
  (`:133-170, :379-415, :417-471`); SDK adds `static_assert` 4/8/16 and
  `if constexpr` dispatch (`SDK: :137, :190-224, :462-496, :511-546`) and uses
  `__builtin_mxc_ldg_b{32,64,128}_bsm_predicator` instead of `_vmov_cp_async`.
- `cp_async_fence()`/`cp_async_wait<N>()` are empty under
  `MACA_CP_ASYNC_ACTIVATED == 0` (`:551-574`; SDK `:633-655`). The Builtin path
  may still be asynchronous (public `_vmov_cp_async`, SDK `ldg_bsm`), so
  ordering is caller-managed and unverified in both trees.

`MacaMma`-era memory helpers in `arch/maca_memory.h` (404 lines, SDK only) are
the working MACA equivalents: `maca_global_load<1/2/4/8/12/16>` at 13-170,
`maca_global_store<2/4/8/16/32>` at 177-267, `maca_cp_async_zfill<4/8/12/16>`
at 276-386, `maca_cp_async_wait<N>()` at 389-392
(`__builtin_mxc_arrive(64 + N)`), and `maca_barrier()` at 395-397. There is no
MACA `ldmatrix` replacement and no shared-memory load/store helper in this
header.

## Mechanism

`arch::Mma` and `MacaMma` are per-warp instruction wrappers: `operator()` takes
already-fragmented register arrays and performs one (or two chained) MMA calls.
They do no index arithmetic and no shared-memory addressing; those happen in
the warp/threadblock iterators. Shape/type/arch dispatch is preprocessor
selection or class-template partial specialization. Runtime branching is
limited to predicate guards (`pred_guard`, `id2`) and constant
`platform::is_same` chains; the only `if constexpr` is the SDK
`cp_async<...,Builtin>` size dispatch
(`memory_sm80.h:191-223, 459-499, 508-544`).

`MacaMma` member layout follows the same shape in every specialization:
`Shape`, `ElementA/LayoutA/FragmentA`, `ElementB/LayoutB/FragmentB`,
`ElementC/LayoutC/FragmentC`, `Arch`, `ElementAccumulator`. Fragment sizes:

| Atom group | FragmentA | FragmentB | FragmentC |
|---|---|---|---|
| int8 16x16x16 (Sm80) | `int32_t` | `int32_t` | vec4 int32 |
| int8 16x16x32 (Sm86) | vec2 int32 | vec2 int32 | vec4 int32 |
| f16/bf16 16x16x16 | vec2 int32 | vec2 int32 | vec4 float |
| fp8 16x16x32 (1600) | vec2 int32 | vec2 int32 | vec4 float |
| fp8 16x16x16 (else) | `uint32_t` | `uint32_t` | vec4 float |
| float 16x16x4 (Sm80) | `float` | `float` | vec4 float |
| float/TF32 16x16x8 | vec2 float | vec2 float | vec4 float |
| double 16x16x4 | `double` | `double` | vec4 double |

`ElementC_` is metadata only: each specialization fixes `FragmentC` to a
4-lane native vector (vec4 int32, vec4 float, or vec4 double) and the
half/bf16/fp8 atoms always accumulate in float, regardless of `ElementC_`.
Changing `ElementC_` changes the `ElementC` typedef, not the register layout or
the builtin.

The generic `MacaMma` is a real scalar fallback and is the only complete
template for layouts other than TN: it calls
`multiply_add<Array<A,1>,Array<B,1>,Array<C,1>>`. `ElementAccumulator` is
hardcoded to `int32_t` there, which is inconsistent metadata for float
instantiations.

Live `arch::Mma` builtin data flow (operand order is not uniform):

| Atom | Operand order and accumulator handling |
|---|---|
| sm75 16x8x8 half->float (196-204) | `A={a0,a1,0,0}`, `B={b0,b1,0,0}`, C as 4 floats; output 4 floats |
| sm80 16x8x4 tf32 (196) | `A={A[0],0}`, `B={B[0],0}`, C 4 floats |
| sm80 16x8x8 tf32 (264) | A two floats, B two floats |
| sm80 16x8x8 float (324/326) | two chained `16x16x4f32(a[i],b[i],...)` calls |
| sm80 16x16x4 float (611) | one call with `(B,A)` order |
| sm80 16x16x8 float (668/670) | two chained calls with `(b[i],a[i])` order |
| sm80 16x16x8 tf32 (723) | one call with `(B,A)` order |
| sm80 16x8x16 half_t -> half_t (398) | `a.to_macahalf4()` then `b.to_macahalf4()` |
| sm80 16x8x16 half_t -> float (540) | same, C via `to_macafloat4()` |
| sm80 16x16x16 half_t (2708/2770) | `b.to_macahalf4()` then `a.to_macahalf4()` (B first) |
| sm80 16x16x16 bf16 (2830/3000) | `b.to_macahalf4()` then `a.to_macahalf4()` |
| sm80 8x8x4 double (784) | `(A,B)` with `{C0,C1,D0,D1}` as the accumulator vector |
| sm80 16x16x4 double (837) | `(B,A)` with `{C0..C3}` |
| sm80 int8 16x8x16 sat (1200) | `(A[0],B)` |
| sm80 int8 16x8x32 sat (1688/1694) | `(A[0],B[0])` then `(A[1],B[1])`, result of the first feeds the second |
| sm80 int8 16x16x16 sat (2590) | `(B[0],A[0])` |
| sm80 int8 16x16x32 sat (2653/2654) | `(B[0],A[0])` then `(B[1],A[1])` |
| maca_mma int8/float Sm80 | scalar/one-register operands, single call |

`to_macahalf4()` / `to_macafloat4()` (`array.h:433-440`,
`array_subbyte.h:494-501`) `reinterpret_cast` the start of the Array storage to
`maca_half4` (4 halves, 8 B) / `maca_float4` (4 floats, 16 B); they do not
convert values and do not check the array length. Passing an 8-half `Array` to a 4-half builtin
operand (as some 16x8x16 wrappers do) silently uses only half of the fragment.

Sparse `SparseMma` adds `FragmentE` (`uint32_t`), `kSparse=2`,
`kMetaSizeInBits` (2, or 4 for tf32) and `kMaxID2` (2 for 16x8x32, 1 otherwise)
and an extra `(E,id2)` pair of arguments; it is unreachable on MACA.

`Wmma` is the only other live path. `mma_sm75.h:43` includes
`mctlass/arch/wmma.h` unconditionally, so the WMMA macros are visible before
the `mma_sm75.h:45` test and before the b1 atom at 1230. `wmma.h:43-47` defines
`MCTLASS_ARCH_WMMA_ENABLED` and `_SM70_ENABLED` under `__MACA_ARCH__` and
includes the builtin header; `wmma.h:216-218` then includes `wmma_sm70.h`. The
`half_t` specialization
(`wmma_sm70.h:62-135`) static-asserts the shapes 16x16x16, 8x32x16, 32x8x16,
16x8x16 (85-90), builds `mxmaca::wmma::fragment` types (98-119), and calls
`mxmaca::wmma::mma_sync(D,A,B,C)` at 129. The `MctlassToWmmaDataType` bfloat16
mapping is gated on `__CUDACC_VER_MAJOR__ >= 11` (`wmma.h:96-101`), so it is
not active under mxcc. `wmma_sm72.h` and `wmma_sm75.h` are only included when
the corresponding macros are defined, and those macros are inside `#if 0`
(`wmma.h:50-64`), so their four integer/binary specializations never enter a
translation unit.

## Invariants

- All `MacaMma` specializations require A `RowMajor`, B `ColumnMajor`, C
  `ColumnMajor`. Any other layout gets the scalar generic template (correct,
  scalar throughput).
- `MacaMma`'s `Arch_` is a dispatch parameter, not a build target. Passing
  `Sm86` selects the 16x16x32 int8 body (`1500 || 1600`) and the 16x16x8 TF32
  float body. Leaving the default `Sm80` selects the xcore-1000-only bodies.
- `arch::Mma` sm80 atoms require C `RowMajor` and A `RowMajor`, B
  `ColumnMajor` (TN) for every builtin-bearing specialization.
- `MCTLASS_ARCH_MMA_SM80_ENABLED` means "MACA target", not "SM80-class
  hardware". It is defined for every `__MACA_ARCH__` value.
- A builtin-bearing `arch::Mma` body is only guaranteed to execute when the
  declared `Shape` is one of the table rows above and the target satisfies the
  body's inner guard (none, or `== 1000`).
- `mctlass::bfloat16_t` and `maca_bfloat16` are not interchangeable:
  `arch::Mma` for `mctlass::bfloat16_t` has a live builtin (SDK 2962); the
  `maca_bfloat16` 16x16x16 specialization (SDK 2851) is empty.
- Any code that instantiates `cp_async<S, CacheOperation::Streaming>`,
  `LastUse`, `Volatile`, `WriteBack` or `WriteThrough` has no specialization
  and fails to compile; only `Always`, `Global` and `Builtin` exist.
- The MACA `Builtin` zfill path differs between trees: public has an explicit
  zero branch (`memory_sm80.h:201-205`); SDK has no explicit zero branch and
  relies on the `ldg_bsm` builtin's predicate. Whether that builtin zero-fills
  on a false predicate is unverified.
- `assert(0)` is the only diagnostic on the dead paths. Builds with `NDEBUG`
  turn those paths into silent no-ops.

## Failure modes

| Situation | Exact site | Consequence |
|---|---|---|
| `MacaMma` int8 with default `Arch_=Sm80` on any non-1000 target (xcore1089/1500/1501/1600/2000) | `maca_mma.h:85-88` (`#if == 1000`, no `#else`) | compiles, `d` unchanged |
| `MacaMma` float with default `Arch_=Sm80` on any non-1000 target | `maca_mma.h:301-304` | compiles, `d` unchanged |
| `MacaMma` int8 with `Arch_=Sm86` outside 1500/1600 (xcore1000/1089/1501/2000) | `maca_mma.h:118-121` (gate is `1500 || 1600`, not 1501) | compiles, `d` unchanged |
| `arch::Mma` float 16x8x8 / 16x16x4 / 16x16x8 on non-1000 (SDK) | `mma_sm80.h:323, 610, 667` + builtins | compiles, accumulator unchanged |
| `arch::Mma` int8 saturating atoms on non-1000 (SDK) | `mma_sm80.h:1199, 1687, 2589, 2652` | compiles, accumulator unchanged |
| Same atoms in public | public has no `== 1000` guards; builtins at 324/326, 610, 667/669, 1097, 1583/1589, 2484, 2546/2547 | the builtin is emitted for every `__MACA_ARCH__`; availability outside 1000 is unverified, so this can be a compile error or wrong code |
| SM70 atom | `mma_sm70.h:107-125` etc. | `printf`/`assert(0)`; under NDEBUG, silent no-op |
| SM75 PTX atom | `mma_sm75.h:122-138` etc. | `assert(0)`; under NDEBUG, silent no-op |
| SDK empty specializations | `mma_sm80.h:2851, 2888, 2925, 3021` | matched by type, body empty, no diagnostic |
| `int8 x int4b_t` saturate | `mma_sm80.h:918-962` | unconditional `assert(0)`; `FragmentB`/`LayoutB` typedefs disagree with the template argument (`int8_t` vs `int4b_t`) |
| sm80 16x8x32 s8s8 saturate | `mma_sm80.h:1699-1702` (public 1594-1597) | writes `D[4]`..`D[7]` past an `Array<int,4>` fragment |
| sm80 8x8x4 double | `mma_sm80.h:783-786` (public 782-785) | `__syncthreads()` inside a per-warp atom (barrier divergence/hang if not uniformly executed) and `D[0],D[1]` used as accumulator inputs before being written |
| sm80 16x8x16 half wrappers | `mma_sm80.h:398/540` | an 8-half `FragmentA` is passed through `to_macahalf4()` (4 halves); half the declared fragment is ignored. Correctness unverified |
| sm75 16x8x8 half->float | `mma_sm75.h:196-199` | A/B padded with two zeros; shape arithmetic differs from the declared 16x8x8 |
| `maca_mma.h` included by a kernel | no SDK header includes it | standalone surface; it is not exercised by the Maca GEMM chain |
| `mma_kernel_utils.hpp` on 1500/1501/1600 | `maca_kernel_utils.hpp:12-15,20-23` | `BUILTIN_MMA_16X16X16_I8`/`_16X16X4_F32` expand to literal `0`; `MMA_MNK` (59) then zeroes accumulators |
| `cp_async<...,Builtin>` on MACA | `memory_sm80.h:417-454, 456-471` (public), `437-504, 506-552` (SDK) | SDK uses an async ldg-to-BSM builtin while `cp_async_fence/wait` are empty (`:633-655`); public uses `_vmov_cp_async` with no wait either. Ordering is unverified and caller-managed |
| `shared_load`/`shared_store` | `memory.h:401-524` | SDK: destination untouched and no print; public: prints and leaves destination untouched. Both are broken as load/store |
| `ldsm` | `memory_sm75.h:85-88` | `MCTLASS_LDMATRIX_ACTIVATED 0`; every call asserts (`MCTLASS_NOT_IMPLEMENTED`) |
| `simd.h` included | `simd.h:50, 61, 72, 89, 106` (`MCTLASS_HOST_DEVICE` before `template`), `:107` (`Array<T,N>` with undeclared `T`); `simd_sm60.h:60` (`AArray`), `:71` | compile error; root cause is attribute-before-template. Even if fixed, sm60 ops return uninitialized `d` and sm61 `dot` returns `accum` unchanged. No consumer, so latent |
| Saturating int8 atom | `mma_sm80.h:1097, 1583/1589, 2484, 2546/2547` (public); SDK `:1200, 1688/1694, 2590, 2653/2654` | calls the non-clamping `__builtin_mxc_mma_16x16x16i8`; no saturation occurs |
| bf16 16x16x16 accumulator | public `mma_sm80.h:2723`; SDK `:2830` | `c.to_macafloat4()` over an 8-byte bf16 fragment: 8-byte over-read and bit reinterpretation; bf16 accumulation is not expressible |
| Public build of `arch/mma.h` | public `matrix.h:7828, 7848, 14008, 14028` vs `:7150, :8440, :11441, :12862` | `set_slice3x3` does not exist (only `set_slice_3x3`); public tree does not compile with mxcc 3.8.2.6 as-is. SDK `matrix.h` is clean |
| Missing `ArchTag` | public `mma_sm80.h:2566, 2688` (using lists end `:2591, :2713`); neighbours `:2466, :2528, :2650, :2769` | instantiation through `MmaTensorOp` (`gemm/warp/mma_tensor_op.h:205` reads `ArchMmaOperator::ArchTag`) fails to compile |
| `wmma` for bfloat16 | `wmma.h:96-101` | mapping requires CUDA >= 11, never true under mxcc; the type falls through to `mctlass::bfloat16_t` and the resulting `mxmaca::wmma::fragment` specialization is unverified |

## MACA vs public/CUTLASS boundary

Lineage is NVIDIA CUTLASS headers (the PTX bodies remain), with
MACA edits layered in. Public vs SDK deltas that change behavior:

| File | Public | SDK | Effect |
|---|---|---|---|
| `arch/maca_mma.h`, `maca_memory.h`, `maca_fp8_tmp.h` | absent | present (377, 404, 146 lines) | the entire MacaMma surface is SDK-only |
| `arch/mma_sm80.h` | 2805 lines, 43 specs, 0 `== 1000` guards | 3066 lines, 49 specs, 7 `== 1000` guards | SDK turns 7 builtin sites into silent no-ops outside xcore1000; public emits the builtins everywhere |
| SDK-only sm80 atoms | - | double 16x16x4 (`:796`), int8xint4 sat (`:918`), four empties (`:2851, 2888, 2925, 3021`) | new types/shapes; four of the six do nothing |
| `arch/memory_sm80.h` | 581 lines, `_vmov_cp_async` extern at 51-53, uses at 197/445/463 | 662 lines, declaration removed, ldg_bsm builtins at 193/204/215, 465/476/487, 514/525/536 | different async-copy lowering; SDK zfill loses the explicit zero branch |
| `arch/arch.h` | prints at 60 and 97 | same lines commented (`//TLASS_PRINTF`) | SDK is silent in `SmId`/`device_breakpoint` |
| `arch/memory.h`, `memory_sm75.h`, `mma_sm70.h` | printfs | same lines commented | diagnostics removed, behavior otherwise identical |
| `arch/mma.h`, `mma_sm50.h`, `mma_sm60.h`, `mma_sm61.h`, `mma_sm75.h`, `mma_sparse_sm80.h`, `simd*.h`, `wmma*.h`, `cache_operation.h` | identical byte-for-byte | - | same semantics |
| `platform/platform.h` | 869 lines, identical | 869 lines | `__MACACC_RTC__` only; under mxcc the `std::` branches are active (`is_same` at 458) |
| `mctlass.h` | identical 209 lines | 209 lines | `MCTLASS_NOT_IMPLEMENTED`/`MCTLASS_UNUSED` semantics are the same |

s15 byte identity for the 20 public `arch/` files is 14 identical / 6 differing. The six
are `arch.h`, `memory.h`, `memory_sm75.h`, `memory_sm80.h`, `mma_sm70.h` and
`mma_sm80.h`. In the first four the only difference is active `printf` in public versus
`//TLASS_PRINTF` in SDK; behavior changes only in `memory_sm80.h` (ldg_bsm builtins,
`static_assert` sizes, no explicit zfill branch) and `mma_sm80.h` (six extra SDK
specializations, seven `== 1000` guards). Separately, public `matrix.h` (outside
`arch/`) calls the nonexistent `set_slice3x3`, so a public translation unit that
reaches `matrix.h` does not compile; the SDK `matrix.h` is clean.

Header identity is tracked in `sources/sdk/3.8.2.6/header-manifest.sha256`
(348 of 396 public headers byte-identical, 48 differ, 256 SDK-only files: 254
`.h` + 2 `.hpp`; retained
from the page's existing evidence). The public commit is 2.20.2 while the
installed headers report MCTLASS 2.10.0, so line numbers and the specialization
census must not be mixed across trees.

Downstream selection (outside `arch/`, spot-checked for this page):
`MacaMmaTensorOp::operator()` is empty at
`gemm/warp/maca_mma_tensor_op.h:247-250`; `MacaDefaultMmaTensorOp` selects it
at `gemm/warp/maca_default_mma_tensor_op.h:87-89`; `DefaultMacaMmaCore`
selects that at `gemm/threadblock/maca_default_mma_core.h:160-162`;
`MacaMmaMultistage::operator()` is empty at
`gemm/threadblock/maca_mma_multistage.h:120-123`. These are not `arch::Mma`
atoms and are covered by `api-mctlass-warp-mma` and
`api-mctlass-threadblock-mma`.

## Verbatim anchor

`/opt/maca/include/mctlass/arch/maca_mma.h:85-88` - the matched specialization
that compiles to nothing outside xcore1000:

```cpp
#if defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1000)
        // not supported in 1500
        d = __builtin_mxc_mma_16x16x16i8(a, b, c);
#endif
```

## Evidence locators

- SDK arch: `/opt/maca/include/mctlass/arch/` - `arch.h` (106),
  `cache_operation.h` (68), `memory.h` (536), `memory_sm75.h` (426),
  `memory_sm80.h` (662), `mma.h` (226), `mma_sm50.h` (432), `mma_sm60.h`
  (252), `mma_sm61.h` (144), `mma_sm70.h` (659), `mma_sm75.h` (1286),
  `mma_sm80.h` (3066), `mma_sparse_sm80.h` (1646), `simd.h` (125),
  `simd_sm60.h` (116), `simd_sm61.h` (147), `wmma.h` (230),
  `wmma_sm70.h` (138), `wmma_sm72.h` (210), `wmma_sm75.h` (209),
  `maca_fp8_tmp.h` (146), `maca_memory.h` (404), `maca_mma.h` (377).
- Public arch: `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/arch/`
  - the same set minus the three `maca_*` files (20 files, 10,342 lines);
  `mma_sm80.h` is 2805 lines, `memory_sm80.h` is 581 lines, `mma_sparse_sm80.h`
  is 1646 lines.
- Public build blocker (outside `arch/`):
  `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/matrix.h:7828,
  7848, 14008, 14028` call `set_slice3x3`; definitions are `set_slice_3x3` at
  `:7150, 8440, 11441, 12862`. SDK `matrix.h` uses `set_slice_3x3` at all eight
  sites (`:7150, 7828, 7848, 8440, 11441, 12862, 14008, 14028`) and contains no
  misspelled call.
- Public `simd.h` parse failure anchors: `:50, 61, 72, 89, 106, 107`;
  `simd_sm60.h:60, 71`; `simd_sm61.h` bodies return `accum` unchanged.
- Public `mma_sm80.h` hazards: `:367, 398, 540` (half A truncation);
  `:1556, 1583, 1589, 1594-1597` (int8 16x8x32 OOB); `:774-789`
  (f64); `:2688-2739, 2723` (bf16 over-read); `:2566, 2591, 2688, 2713`
  (missing `ArchTag`); `:1097, 2484, 2546-2547` (non-clamping saturate).
- SDK `platform/platform.h` 869 lines (identical to public), `mctlass.h` 209
  (identical to public), `mctlass_ex.h` 5, `maca_kernel_utils.hpp` 135.
- Key single lines: `mma.h:52-106` (Op tags), `mma.h:111-208` (Mma/SparseMma
  primaries), `mma_sm80.h:51-59` (enable gate), `mma_sm75.h:58-71`
  (SM75/SM80 macros), `mma_sm70.h:46-56` (SM70 macros), `maca_mma.h:15-55`
  (generic), `maca_mma.h:85/118/193/301` (arch gates),
  `memory_sm80.h:44-46` (`MACA_CP_ASYNC_ACTIVATED`),
  `memory_sm75.h:84-88` (`MCTLASS_LDMATRIX_ACTIVATED`),
  `memory.h:60-67` (`MCTLASS_ENABLE_L2_PREFETCH`),
  `wmma.h:43-64` (WMMA enable/disable), `mctlass.h:48/55-57`
  (`MCTLASS_UNUSED`, `MCTLASS_NOT_IMPLEMENTED`).
- Compiler builtin wrapper:
  `/opt/maca-3.8.2/mxgpu_llvm/lib/clang/19/include/__clang_maca_mma_functions.h`
  (3283 lines; included at `mma_sm80.h:57`, `wmma.h:46`).
- Device macro probe: `mxcc` 1.0.0 (890c70f3aa), `-x maca
  -maca-device-only -offload-arch=xcoreNNNN -E`; results in the guard table.
  No GPU kernel was run.
- `sources/sdk/3.8.2.6/header-manifest.sha256` (header identity counts).
- Element types: `numeric_types.h:90-95` includes `integer_subbyte.h`
  (`int4b_t`/`uint4b_t`), `half.h`, `bfloat16.h`, `tfloat32.h`, `float8.h`;
  `maca_bfloat16` is a compiler typedef of `__maca_bfloat16` in
  `/opt/maca/include/common/maca_bfloat16.hpp:2387`.

## Evidence

- `sdk-maca-3-8-2-6` (headers, all line numbers above).
- `repo-mctlass-readme-mx` (lineage).
- `repo-flashmla-kernel-traits`, `repo-flashattn-kernel-traits` (consumer
  atoms).
- `doc-metax-mxmaca-language-compiler` (`__MACA_ARCH__` role).
- Public/SDK split: `maca_mma.h`, `maca_memory.h` and `maca_fp8_tmp.h` are
  SDK-only; `mma_sm80.h` has six extra SDK specializations and seven
  xcore-1000 guards.

## Related

`api-mctlass-warp-mma`, `api-mctlass-layout`, `hw-matrix-compute`,
`technique-fine-grained-quantization`.
