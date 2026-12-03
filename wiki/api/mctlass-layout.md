---
id: api-mctlass-layout
title: mcTlass tensor-op layouts
type: api
api_kind: base-template
api_name: mctlass::layout::TensorOpMultiplicand family
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; public 2.20.2 layout headers are byte-identical; other SDK versions unverified"
chips: [c500, c550]
dtypes: [fp16, bf16, int8, fp8]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, tensorop-layout, layout, swizzling, bank-conflict-avoidance, api-contract]
confidence: verified
evidence_basis: "Read line-by-line: all 9 layout headers and all 25 public / 26 SDK transform headers. All 9 layout headers are byte-identical between public 2.20.2 and SDK 2.10.0 (sha256 equal). The s16 pass additionally read all 20 layout+reduction files (11,788 lines) end-to-end; all 20 are sha256-identical between the trees, so layout locators are public = SDK 2.10.0. Transform trees differ only by the SDK-only maca_predicated_tile_access_iterator.h and whitespace in predicated_tile_access_iterator_params.h. Maca consumer line numbers were verified in the public tree; default_mma_core_sm80.h was checked in both trees and differs (public 11 Maca SmemLayout pairs, SDK 15). C550 values are family-inherited; no C550/C600-specific code exists in these headers."
reproducibility: snippet
constraints:
  - "TensorOp layouts encode both element order and shared-memory swizzle; they are not interchangeable with row/column major."
  - "In the sm75 header, congruous and crosswise share one operator(); the Crosswise template value sets kFactor and hence TileShape (8x8 vs 8x4), not a different formula. Distinct 64b/128b/128x4 swizzles live in the sm70 and sm80 headers."
  - "The layout must match the arch::Mma fragment order and the shared-memory iterator; a mismatched layout usually produces wrong results, not a performance regression."
  - "LDS_TRANS is an xcore1500 path in FlashMLA; do not assume it exists on C500 or C550."
related: [api-mctlass-warp-mma, api-mctlass-threadblock-mma, api-mctlass-arch-mma, api-mctlass-cute-layer, technique-swizzling, technique-shared-memory-tiling]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, repo-flashmla-kernel-traits, repo-flashattn-kernel-traits, repo-flashmla-readme, repo-flashattn-readme, repo-mcflashinfer-readme]
version_sensitive: vs-mctlass-2.20.2-xcore1
aliases: [mctlass-layout, tensorop-layout, maca-tensorop-layout]
code_locators:
  - "/opt/maca/include/mctlass/layout/tensor_op_multiplicand_sm75.h:53-3452 (base + sm75 wrappers + 21 Maca* types)"
  - "/opt/maca/include/mctlass/layout/tensor_op_multiplicand_sm80.h:50-1132 (64b/128b/128x4 types)"
  - "/opt/maca/include/mctlass/layout/tensor_op_multiplicand_sm70.h:65-1039 (9 Volta types)"
  - "include/mctlass/transform/threadblock/regular_tile_access_iterator_tensor_op.h:64-2691 (17 Maca specializations among 23 total)"
  - "include/mctlass/transform/threadblock/regular_tile_access_iterator_tensor_op_sm80.h:65-1524 (12 sm80-layout specializations)"
  - "/opt/maca/include/mctlass/transform/threadblock/maca_predicated_tile_access_iterator.h:40-141 (SDK-only stub)"
failure_modes:
  - "Wrong ldm/stride: layout offsets and iterator stepping disagree; silent wrong answer or out-of-bounds shared-memory access."
  - "Row-major TensorRef paired with a ColumnMajor wrapper (or the reverse): transposed interpretation; silent wrong answer."
  - "MacaTensorOpMultiplicand, MacaTensorOpMultiplicandMultipleLdgCrosswise, MacaTensorOpMultiplicandConflictFreeCrosswise, MacaTensorOpMultiplicandMultipleLdg64Crosswise have no RegularTileAccessIterator specialization: compile error."
  - "No Maca* and no sm80 tensor-op layout has a RegularTileIterator specialization: only RegularTileAccessIterator can consume them (compile error otherwise)."
  - "RegularTileIterator<..., TensorOpMultiplicandRowMajorInterleaved<...>> advances only along the contiguous dimension regardless of AdvanceRank."
  - "RegularTileIterator (pitch-linear header) and RegularTileIterator2dThreadTile Row/Column-major variants expose load/store(Fragment, TensorCoord) overloads that do not compile (a two-int braced list is passed to an int pointer_offset)."
  - "Inverse() is a stub or absent for most tensor-op layouts; calling it either returns a zero coordinate silently or fails to compile."
  - "AffineRank2ColumnMajor::packed() produces row-major strides; PitchLinear::capacity() ignores the contiguous extent."
  - "packed() is not a reliable inverse of operator() across the tree. Block-linear packed() over-strides, AffineRank2ColumnMajor::packed() is row-major, sm80 crosswise wrappers pack the strided extent while their bases pack the contiguous extent, and the Maca CpAsync/MultipleLdg/MultipleLdg64/ConflictFree helpers ignore the extent and pack the compile-time Crosswise value."
  - "The five global tensor layouts (NHWC, NCHW, NCxHWx, CxRSKx, NDHWC) evaluate each stride product in 32-bit int and cast to int64 only afterwards; a span above 2^31 elements overflows before widening despite the LongIndex return type."
  - "Permute layouts define non-const operator() and mutate scratch members, so they cannot be used through const TensorRef::offset and are not safe to share across threads."
---

# mcTlass tensor-op layouts

Global-memory layouts (`RowMajor`, `ColumnMajor`, pitch-linear, NHWC/NCHW) and
shared-memory tensor-op layouts are different objects. The latter permute
elements inside a 128-byte shared-memory cache line; they encode the swizzle
that avoids bank conflicts when a warp reads MMA fragments, and they are not
interchangeable with a row/column-major view of the same buffer.

## Page identity and version locators

This page documents a **symbol family**, not one symbol. `api_name`
`mctlass::layout::TensorOpMultiplicand family` is the stable index key; the
family's declaration anchor is the sm75 base template, while the operative
types are the 21 `Maca*` layouts defined in the same header, the sm75
congruous/crosswise wrappers, and the sm80 64b/128b/128x4 layouts. Do not read
`api_name` as "this page is only the sm75 base template".

| Evidence line | Locator | What it proves |
|---|---|---|
| Installed SDK, MCTLASS 2.10.0 | `/opt/maca/include/mctlass/layout/tensor_op_multiplicand_sm75.h:53-3452`, `..._sm80.h:50-1132`, `..._sm70.h:65-1039` | compiling types and line ranges on this host |
| Public mcTlass 2.20.2 | `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/layout/` (commit `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`) | byte-identical to the SDK for all 9 files (sha256, e.g. sm75 `0dfb3b6b...`) |
| SDK-only transform file | `/opt/maca/include/mctlass/transform/threadblock/maca_predicated_tile_access_iterator.h:40-141` | not present in public 2.20.2 |
| Consumer, public vs SDK | `include/mctlass/gemm/threadblock/default_mma_core_sm80.h` | public has 22 `Maca...` mentions (11 `SmemLayout` pairs); SDK has 30 (15 pairs) |
| Python wheel, mctlassEx 0.1.1 | `/opt/conda/lib/python3.12/site-packages/mctlassEx/` (`*.py`, `*.so`) | the wheel ships no C++ layout headers; layout evidence stays the headers |

Version requests resolve to the SDK, not the wheel: asking for `sdk 3.8.2.6`
returns this page; asking for a missing SDK falls back to the highest lower
version and says so. A wheel version alone does not select a layout page.
Page `confidence: verified` describes the header evidence, not the correctness
or performance of any kernel that uses the layout.

## Layout object model and the element-offset contract

Every layout is a small value type with the same interface (the interface
required by `IdentityTensorLayout<>` in `mctlass/tensor_ref.h`, stated in
`layout/layout.h:31-39`):

- `kRank` (logical rank), `kStrideRank` (rank of the stored stride vector).
- `using Index = int32_t; using LongIndex = int64_t;`
  (`Index` for coordinates and 32-bit strides, `LongIndex` for offsets).
- `using TensorCoord` = `PitchLinearCoord` for pitch-linear/permute-aware
  layouts, `MatrixCoord` for matrix-view wrappers, `Coord<kRank,Index>` for
  vector/affine layouts, `Tensor4DCoord` / `Tensor5DCoord` for NHWC/NCHW/NDHWC.
- `using Stride = Coord<kStrideRank, Index, LongIndex>` (tensor-op and
  pitch-linear layouts) or `Coord<kStrideRank, LongIndex>` (matrix layouts).
- `LongIndex operator()(TensorCoord) const` returning an **element offset**
  (not bytes) relative to the buffer base.
- `packed(extent)` returning the tightly packed instance, `stride()`,
  `capacity(extent)`.
- `inverse(offset)` is optional in practice: several layouts implement it as a
  returning-zero stub or call a base method that does not exist.

**Storage-vs-logical contract.** The logical coordinate space is
`(contiguous, strided)` for pitch-linear layouts and `(row, column)` for the
matrix wrappers; both are the *caller's* logical view. The linear offset is a
position inside the physical shared-memory tile after swizzling. Therefore:

1. A layout instance must be constructed with the stride of the *physical*
   tile (`TensorRef::stride(0)`, i.e. the pitch between physical rows), not
   with the logical extent.
2. Two layouts with identical template arguments but different `stride_`
   produce different physical maps; the stride is part of the layout value.
3. The layout's `operator()` is the only place the swizzle is applied. All
   iterators call it (directly or through `TensorRef::offset`) once, to place
   the first access, and afterwards add precomputed constant increments. This
   is only valid if the buffer was written with the same layout class and the
   same stride; any other swizzle breaks the constant-increment assumption.

All nine layout headers are byte-identical between public 2.20.2 and SDK
2.10.0, so every line number below applies to both trees. Layout headers carry
no architecture guards; the only conditional compilation is
`__MACACC_RTC__` (assert header) in `permute.h:41-45` and `tensor.h:42-46`, and
`__MACA_ARCH__` selecting `fast_divmod` in `TensorNHWC::inverse`
(`tensor.h:153-177`).

## Global-memory and utility layouts

Path prefix: `include/mctlass/layout/`. All offsets are elements.

| Type | Lines | TensorCoord / Stride | Offset and notes |
|---|---|---|---|
| `RowMajor` | `matrix.h:57-146` | `MatrixCoord` / `Coord<1,LongIndex>` | `row*ldm + column`; `packed = extent.column()`; `capacity = rows*ldm` |
| `ColumnMajor` | `matrix.h:149-239` | `MatrixCoord` | `column*ldm + row`; `packed = extent.row()`; `capacity = cols*ldm` |
| `RowMajorInterleaved<I>` | `matrix.h:243-345` | `MatrixCoord` | `(row/I)*ldm + column*I + row%I`; `kInterleave=I` |
| `ColumnMajorInterleaved<I>` | `matrix.h:349-452` | `MatrixCoord` | `(col/I)*ldm + row*I + col%I` |
| `enum class Matrix` | `matrix.h:455-458` | - | `kColumnMajor`, `kRowMajor` runtime tag |
| `ContiguousMatrix` | `matrix.h:462-583` | `MatrixCoord` | runtime switch between row/col major; `inverse()` returns `(0,0)` (TODO stub, `:540-543`) |
| `AffineRankN<Rank>` | `matrix.h:588-726` | `Coord<Rank,Index>` | `dot(coord, stride)`; `packed` computes strides from extent with last stride 1; `inverse()` returns default `TensorCoord()` (`:690-694`) |
| `AffineRank2ColumnMajor` | `matrix.h:730-834` | `MatrixCoord` | `row*stride[0] + col*stride[1]`; single-stride ctor sets `{1,stride}`; `packed()` returns `(extent.column(),1)` - see failure modes |
| `AffineRank2RowMajor` | `matrix.h:838-940` | `MatrixCoord` | same `dot`; single-stride ctor sets `{stride,1}`; `packed()` is row-major |
| `Affine2Layout_Factory<...>` | `matrix.h:950-987` | - | three specializations converting `stride_factor` to affine strides |
| `ColumnMajorBlockLinear<BR,BC>` | `matrix.h:993-1090` | `MatrixCoord` | `row%BR + (col%BC)*BR + (row/BR)*BR*BC + (col/BC)*ldm`; inverse stub `(0,0)` |
| `RowMajorBlockLinear<BR,BC>` | `matrix.h:1094-1190` | `MatrixCoord` | `col%BC + (row%BR)*BC + (col/BC)*BR*BC + (row/BR)*ldm`; inverse stub |
| `GeneralMatrix` | `matrix.h:1194-1328` | `MatrixCoord` / `Coord<2,Index>` | runtime layout id + `ldm` + `interleave`; `v=s/interleave; offset=c*interleave + v*ldm + s%interleave` |
| `LayoutTranspose<RowMajor/ColumnMajor>` | `matrix.h:1332-1346` | - | only these two specializations exist |
| `TensorNHWC` | `tensor.h:64-206` | `Tensor4DCoord` / `Coord<3>` | `c + sw*w + sh*h + sn*n`; `packed = (c, w*c, h*w*c)`; `capacity` asserts extent <= strides (`:199-203`) |
| `TensorNCHW` | `tensor.h:211-286` | `Tensor4DCoord` | `w + sw*h + sh*c + sn*n`; `packed = (w, w*h, h*w*c)` |
| `TensorNCxHWx<I>` | `tensor.h:291-395` | `Tensor4DCoord` | `c_minor + I*w + sw*h + sh*c_major + sn*n`, `c_major=c/I` |
| `TensorCxRSKx<I>` | `tensor.h:400-513` | `Tensor4DCoord` + `PitchLinearCoord` overload | `c_minor + I*n + sw*w + sh*h + sc*c_major`; pitch-linear overload at `:488-494` |
| `TensorNDHWC` | `tensor.h:518-630` | `Tensor5DCoord` / `Coord<4>` | `c + sw*w + sh*h + sd*d + sn*n`; `capacity` asserts (`:622-627`) |
| `PitchLinear` | `pitch_linear.h:50-142` | `PitchLinearCoord` / `Coord<1,LongIndex>` | `contiguous + strided*ldm`; real `inverse = (i%ldm, i/ldm)`; `capacity = extent.strided()*ldm` |
| `PackedVectorLayout` | `vector.h:43-101` | `Coord<1,Index>` / `Coord<1,Index>` | identity, no stride stored, `capacity = size[0]` |
| `NoPermute` | `permute.h:56-94` | `MatrixCoord` | `operator()` always returns 0; fields uninitialized after `(extent,stride)` ctor (`:89`) |
| `Tensor4DPermute0213<D1,D2>` | `permute.h:104-179` | `MatrixCoord` | requires `row%D1==0 && col%D2==0` (asserts); `l+j*D3 + (k+i*D2)*stride_permute`, `stride_permute = stride_init/D2*D1`; fields `row_permute_/col_permute_` are mutated by a non-const `operator()` |
| `Tensor4DPermuteBMM0213<D1>` | `permute.h:183-254` | `MatrixCoord` | reads `blockIdx.z` (`:227`), device-only; `stride_permute = stride_init*D1` |
| `Tensor5DPermute20314<T1,T2,T3>` | `permute.h:258-321` | `MatrixCoord` | implements `permute([2,0,3,1,4])`; `stride_permute = stride_init/T2*T1` |

`layout/layout.h:42-50` includes `matrix.h`, `pitch_linear.h`, `tensor.h`,
`vector.h`, `tensor_op_multiplicand_sm70.h`, and `..._sm75.h` - but **not**
`..._sm80.h` and **not** `permute.h`. Including `mctlass/layout/layout.h`
therefore does not declare the sm80 64b/128b/128x4 types or the
`NoPermute`/`Tensor4DPermute*`/`Tensor5DPermute*` types; both need explicit
includes.

### Global layout numeric contracts (public = SDK)

- The five convolution/global tensor layouts evaluate each stride product in
  32-bit `Index` and cast to `LongIndex` only afterwards:
  `TensorNHWC::operator()` `tensor.h:134-139`, `TensorNCHW` `:262-267`,
  `TensorNCxHWx` `:366-376`, `TensorCxRSKx` `:476-486`, `TensorNDHWC`
  `:590-596`; `capacity()` has the same shape (`:195-205, :281-285, :390-394,
  :508-512, :616-629`). A row/batch span above 2^31 elements overflows before
  widening.
- `TensorNHWC::inverse` has a MACA-only path (`tensor.h:153-165`) that declares
  `int tmp` and therefore selects the 32-bit `fast_divmod(int&, ...)` overload
  (`fast_math.h:230-252`); a `LongIndex` offset above `INT_MAX` is truncated.
  The non-MACA path (`:166-177`) uses 64-bit division and is correct.
- Interleave divisibility: `TensorNCxHWx::packed` sets the batch stride to
  `H*W*C` (`:354-362`) while `operator()` spans `ceil(C/I)*I*W*H` channel
  elements per batch; `TensorCxRSKx::packed` (`:462-472`) and `capacity()`
  (`:508-512`, which floor-divides `C/I`) assume `C % I == 0`. Neither asserts.
- The NHWC/NCxHWx/CxRSKx/NDHWC constructors accept `Coord<...,LongIndex>` and
  `static_cast` each stride down to 32 bits (`:111-118, :342-350, :451-459,
  :564-573`) with no range check. Only `TensorNHWC`/`TensorNDHWC` validate
  extent against stride in `capacity()` (`:199-203, :622-627`); the others do
  not.
- Default-constructed `RowMajor` (`matrix.h:92`), `ColumnMajor` (`:184`) and
  `PitchLinear` (`pitch_linear.h:85`) store `ldm = 0`. Their real `inverse()` is
  a division by `stride_[0]` (`matrix.h:112-115, :204-208`;
  `pitch_linear.h:104-111`), so `inverse(0)` on a default layout divides by zero.
- `AffineRankN<Rank>` rank misuse: the two-`LongIndex` constructor writes
  `stride_[0]` and `stride_[1]` for every Rank (`matrix.h:648-656`), which is
  out of bounds for `AffineRankN<1>`; the `Coord<kRank/2>` constructor leaves
  the final stride defaulted for odd Rank (`:629-646`).
- `pitch_linear.h:43-45` contains an unqualified, self-named alias
  `using PitchLinearCoord = PitchLinearCoord;` (it resolves to the enclosing
  `mctlass::PitchLinearCoord`; a standalone C++14 parse accepts it). Valid but
  fragile-looking next to the qualified `PitchLinearShape` alias.

### packed() is not the inverse of operator()

| Family | packed() behavior | Locators (public = SDK) |
|---|---|---|
| `AffineRank2ColumnMajor` | returns `(extent.column(), 1)`, i.e. row-major linearization under a column-major name; conflicts with the `{1, stride}` ctor and the layout factory | `matrix.h:778-783, :785-789, :958-966` |
| `ColumnMajorBlockLinear` / `RowMajorBlockLinear` | stride is `extent.row()*BR*BC` / `extent.column()*BR*BC`, while `operator()` spans only `ceil(rows/BR)*BR*BC` / `ceil(cols/BC)*BR*BC` per block line; `capacity()` inherits the slack | `matrix.h:1036-1051, :1085-1089, :1137-1152, :1185-1189` |
| sm80 64b-crosswise wrappers | `ColumnMajor` packs `extent.column()`, `RowMajor` packs `extent.row()` (strided extent), while the base packs `extent[0]` (contiguous extent) | base `:379-383`; wrappers `:476-480, :559-563` |
| sm80 128x4-crosswise wrappers | same strided-extent convention; base still packs `extent[0]` | base `:924-928`; wrappers `:1019-1023, :1102-1106` |
| Maca CpAsync / MultipleLdg / MultipleLdg64 / ConflictFree | every Row/Column helper ignores the extent and constructs with the compile-time `Crosswise` | `tensor_op_multiplicand_sm75.h:2119-2124, 2217-2222, 2415-2420, 2513-2518, 2711-2716, 2809-2814, 3319-3324, 3417-3422` |

Consequence: for one sm80 crosswise tile, the base, the ColumnMajor wrapper and
the RowMajor wrapper can produce three different strides. `packed()` describes
one intended dense stage or view convention; do not derive an iterator stride
from one family and use it with another. The Maca helpers' "one dense stage"
reading is the only consistent interpretation, and even that holds only when
the runtime stride the caller passes separately matches the packed value.

## Volta (sm70) tensor-op layouts

Path: `include/mctlass/layout/tensor_op_multiplicand_sm70.h`. Nine types:
three pitch-linear bases and column/row-major wrappers. Each stores one
`Stride` (`Coord<1,Index,LongIndex>`) and `Index=int32_t`,
`LongIndex=int64_t`, `TensorCoord=PitchLinearCoord` or `MatrixCoord`.

| Type | Lines | kAccessSize / kEPA | TileShape / PartitionShape | Formula |
|---|---|---|---|---|
| `VoltaTensorOpMultiplicandCongruous<E>` | `:66-191` | 128 / `128/E` | `<8,4>` / `<8,2>` | `vec_c=c/kEPA, vec_s=s`; tile `(8,4)`; swizzle `permuted_s = vec_c>>1`, `permuted_c = (vec_s%4 ^ permuted_s) | ((vec_c&1)<<2)`; `offset = (tile_c*8+permuted_c)*kEPA + c%kEPA + (tile_s*4+permuted_s)*ldm` (`:147-172`) |
| `ColumnMajorVoltaTensorOpMultiplicandCongruous<E>` | `:197-295` | inherited | inherited | maps `(row,column)->(contiguous,strided)`; `packed(extent.row())` |
| `RowMajorVoltaTensorOpMultiplicandCongruous<E>` | `:299-397` | inherited | inherited | maps `(column,row)`; `packed(extent.column())` |
| `VoltaTensorOpMultiplicandBCongruous<E>` | `:403-528` | 128 / `128/E` | `<8,4>` / `<4,4>` | `permuted_s = vec_c&3`, `permuted_c = (vec_s%4 ^ permuted_s) | (vec_c&4)` (`:483-509`) |
| `ColumnMajor/RowMajorVolta...BCongruous<E>` | `:534-632`, `:636-734` | inherited | inherited | matrix wrappers |
| `VoltaTensorOpMultiplicandCrosswise<E,KBlock>` | `:739-849` | 64 / `64/E` | none; `kKBlock=KBlock` | `vec_s_within = vec_c&7`; `permuted_c = (vec_s & ~0xF) + (vec_s&3)*4 + (((vec_s>>2) ^ ((vec_s&0x10)>>3))&3)`, then `^= (vec_s_within>>1)&3`; `offset = permuted_c*kEPA + c%kEPA + vec_c*(ldm*kEPA)` (`:802-833`) |
| `ColumnMajor/RowMajorVolta...Crosswise<E,KBlock>` | `:854-944`, `:949-1039` | inherited | inherited | matrix wrappers |

The sm70 wrappers implement `inverse()` by calling `layout_.inverse(offset)`
(e.g. `:273-276`), but the three pitch-linear bases define no `inverse`; those
members are ill-formed if instantiated. The same header is included by
`layout.h` unconditionally, so the types are always available but unused by the
public transform iterators except through
`regular_tile_iterator_tensor_op_sm70.h`.

## sm75 tensor-op layouts and swizzle arithmetic

Path: `include/mctlass/layout/tensor_op_multiplicand_sm75.h`. The base
template is `TensorOpMultiplicand<ElementSize, Crosswise>` at `:53-219`:

```cpp
static int const kAccessSize = 128;
static int const kElementSize = ElementSize;
static int const kElementsPerAccess = kAccessSize / kElementSize; // kEPA
static int const kCrosswise = Crosswise;
static int const kTileShapeContiguous = 128 / (kAccessSize / 8);  // == 8
static int const kFactor = kTileShapeContiguous * kElementsPerAccess / kCrosswise;
static_assert(kFactor > 0, "kCrosswise should be no large than one shared memory cache line.");
static int const kTileShapeStride =
    ((kTileShapeContiguous / kFactor) > (32 / kTileShapeContiguous))
        ? (kTileShapeContiguous / kFactor) : (32 / kTileShapeContiguous);
using TileShape = PitchLinearShape<kTileShapeContiguous, kTileShapeStride>;
using PartitionShape = PitchLinearShape<4, 4>;
```

`kFactor` is the number of strided-dimension rows packed into one 128-byte
cache line. `kFactor == 1` yields `TileShape = <8,8>`; `kFactor > 1` yields
`<8,4>`. The same arithmetic appears in `TensorOpMultiplicand64` (`:224-389`),
except that the strided minimum is `64 / kTileShapeContiguous == 8` and
`PartitionShape = <4,8>`.

`operator()(coord)` for both bases (`:151-203`, `:321-373`) is byte-identical
logic:

```cpp
int vec_c = coord.contiguous() / kEPA;
int vec_s = coord.strided() / kFactor;
int tile_c_idx = vec_c / (TileShape::kContiguous / kFactor);
int tile_c_res = vec_c % (TileShape::kContiguous / kFactor)
               + (coord.strided() % kFactor) * (TileShape::kContiguous / kFactor);
int tile_s_res = vec_s % TileShape::kStrided;
int p_c_idx = tile_c_res / 4, p_s_idx = tile_s_res / 4;
int p_c_res = tile_c_res % 4, p_s_res = tile_s_res % 4;
int permuted_vec_c = p_c_res ^ (p_s_res % 4);
int permuted_p_c  = p_c_idx ^ (p_s_idx % 2);
int element_c = (tile_c_idx * 8 + permuted_p_c * 4 + permuted_vec_c) * kEPA
              + (coord.contiguous() % kEPA);
return element_c + vec_s * stride_[0] * kFactor;   // element_strided = vec_s
```

Consequences worth memorizing:

- Physical contiguous advance is amplified by `kFactor`: a logical advance of
  `kCrosswise` contiguous elements moves `kFactor*kCrosswise = 8*kEPA`
  elements, exactly one 128-byte line. The iterator's crosswise stepping below
  relies on this.
- `kFactor` strided rows share a line; the `(coord.strided() % kFactor)` term
  is folded into the contiguous residual before the XOR swizzle.
- The swizzle is two XOR levels: within a partition (`p_s_res % 4`) and
  between partitions (`p_s_idx % 2`).

The named sm75 types are wrappers over these two bases (no arithmetic of their
own):

| Type | Lines | Base | kEPA / kFactor |
|---|---|---|---|
| `TensorOpMultiplicand<E,C>` | `:53-219` | - | `128/E`, `8*(128/E)/C` |
| `TensorOpMultiplicand64<E,C>` | `:224-389` | - | `128/E`, `8*(128/E)/C`, 64-min strided |
| `TensorOpMultiplicandCongruous<E,C>` | `:394-487` | `TensorOpMultiplicand<E,C>` | inherits |
| `TensorOpMultiplicandCongruous<32,C>` (TF32 NT) | `:495-597` | explicit specialization | 128/4; `offset=(c^(2s))*4 + s*ldm + tc*32 + ts*ldm*4 + c%4` |
| `ColumnMajorTensorOpMultiplicandCongruous<E,C>` | `:604-702` | congruous | matrix wrapper |
| `RowMajorTensorOpMultiplicandCongruous<E,C>` | `:709-807` | congruous | matrix wrapper |
| `TensorOpMultiplicandCrosswise<E,C>` | `:814-909` | `TensorOpMultiplicand<E,C>` | exposes `kCrosswise`, `kFactor` |
| `ColumnMajorTensorOpMultiplicandCrosswise<E,C>` | `:915-1009` | crosswise | matrix wrapper |
| `RowMajorTensorOpMultiplicandCrosswise<E,C>` | `:1015-1109` | crosswise | matrix wrapper |
| `TensorOpMultiplicandColumnMajorInterleaved<E,K>` | `:1115-1214` | standalone | `offset = row_id*128 + ((col_id>>4) ^ (row_id&1))<<4`, `rows_per_line=128/K` (`:1183-1195`) |
| `TensorOpMultiplicandRowMajorInterleaved<E,K>` | `:1220-1319` | standalone | same body, `capacity` uses `extent[0]/K` |

The interleaved `operator()` ignores `stride_` and `ElementSize`: the physical
row pitch is a fixed 128 elements (`row_id*128`), while `capacity()` uses
`(extent[1]/K)*stride_[0]` for ColumnMajor (`:1209-1213`) or
`(extent[0]/K)*stride_[0]` for RowMajor (`:1314-1318`). The two agree only when
`stride_[0] == 128`; for fp16 a 128-element row is 256 B, not a 128-byte cache
line, so the physical row is not the cache line the name suggests.

**Congruous vs crosswise in this header.** For a fixed `<E,C>` both named
families are literally the same base template and the same `operator()`; only
the wrapper class identity (used for compile-time dispatch) and the exposed
`kCrosswise` constant differ. A "congruous" layout with `C=64` (fp16) and a
"crosswise" layout with `C=64` are numerically identical. Real formula
differences only appear in the sm70 and sm80 headers.

## sm80 tensor-op layouts and swizzle arithmetic

Path: `include/mctlass/layout/tensor_op_multiplicand_sm80.h`. Twelve types;
all are standalone classes (no base template), all use
`TensorCoord=PitchLinearCoord`, `Stride=Coord<1,Index,LongIndex>`,
`kElementsPerAccess = 1` (the access granularity is encoded in the class, not
in `kEPA`), and `Index=int32_t` / `LongIndex=int64_t`. All physical offsets
are elements; `stride_[0]` is the physical row pitch.

| Type | Lines | kElementSize | Formula |
|---|---|---|---|
| `TensorOpMultiplicandCongruous64b` | `:50-145` | 64 | `tc=c/16, ts=s/4, c%=16, s%=4`; `bank=((((c&1)*4+(c&6)/2)^(s&1))*2 + c/8) ^ ((s&2)*2)`; `row=(c&6)/2`; `offset=tc*16 + bank + (ts*4+row)*ldm` (`:107-124`) |
| `ColumnMajor/RowMajorTensorOpMultiplicandCongruous64b` | `:151-235`, `:241-325` | 64 | matrix wrappers; `inverse()` calls the base stub returning `TensorCoord()` (`:141-144`) |
| `TensorOpMultiplicand64bCrosswise` | `:331-424` | 64 | `tc=c/16, ts=s/16, c%=16, s%=16`; `k_group=c/4, access_s=s/2, row=access_s%4`; `bank = ((k_group&2)<<2) ^ (((s&1)<<3)+((c&3))*2+(access_s/4)) ^ (k_group&1)` (C++ precedence: `+` binds before `^`); `smem_row=k_group*4+row+tc*16`; `offset=smem_row*ldm + ts*16 + bank` (`:388-408`) |
| `ColumnMajor/RowMajorTensorOpMultiplicand64bCrosswise` | `:430-506`, `:512-589` | 64 | matrix wrappers; note `ColumnMajor::packed` uses `extent.column()` and `RowMajor::packed` uses `extent.row()`, i.e. they follow the sm70-crosswise "strided extent" convention, unlike the congruous wrappers |
| `TensorOpMultiplicandCongruous128b` | `:595-689` | 128 | `tc=c/8, ts=s/4, c%=8, s%=4`; `k_index=c/2`; `bank=((c&1)*4) | (s ^ k_index)`; `offset=tc*8 + bank + (ts*4+k_index)*ldm` (`:652-667`); `inverse()` stub |
| `ColumnMajor/RowMajorTensorOpMultiplicandCongruous128b` | `:696-780`, `:786-870` | 128 | matrix wrappers |
| `TensorOpMultiplicandCrosswise128x4` | `:876-966` | 128 | `tc=c/8, ts=s/8, c%=8, s%=8`; `liq=c%4`; `bank=(liq + (s&1)*4) ^ (c&4)`; `k_index=(c&4)+(s/4)*2+((s&2)/2)`; `offset=(tc*8+k_index)*ldm + ts*8 + bank` (`:933-950`) |
| `ColumnMajor/RowMajorTensorOpMultiplicandCrosswise128x4` | `:972-1049`, `:1055-1132` | 128 | matrix wrappers |

The 128x4 wrappers repeat the crosswise packed convention: the base packs
`extent[0]` (contiguous, `:924-928`) while `ColumnMajor` packs `extent.column()`
(`:1019-1023`) and `RowMajor` packs `extent.row()` (`:1102-1106`). The congruous
wrappers instead pack the view's contiguous extent (`:198-202, :288-292,
:743-747, :833-837`). A caller can therefore obtain different strides from the
base, the ColumnMajor wrapper and the RowMajor wrapper for the same tile.

Key structural difference from sm75: here `kElementsPerAccess == 1`, so an
"access" is one logical element and the swizzle is entirely in the class; the
bank equations are hand-written per type. `TensorOpMultiplicandCrosswise128x4`
uses `stride_` on the contiguous 8-element group (`tc*8+k_index`) while
`...Congruous64b/128b` use `stride_` on the strided row (`ts*4+row` /
`ts*4+k_index`). Mixing the two iterator families (which derive `stride_` in
access units) silently transposes the tile.

## The 21 Maca layouts

All 21 live in `include/mctlass/layout/tensor_op_multiplicand_sm75.h`
(lines `1326-3452`; the file name is historical - the consumers are the
sm80-named GEMM cores). Their arithmetic is:

| Family | Types (line range) | Effective base | Arithmetic |
|---|---|---|---|
| Base | `MacaTensorOpMultiplicand<E,C>` `:1326-1441` | none | **plain pitch-linear**: `strided*ldm + contiguous` (`:1423-1425`); the `kFactor/TileShape` constants exist but are unused |
| Congruous | `MacaTensorOpMultiplicandCongruous<E,C>` `:1448-1541`; `MacaColumnMajor...Congruous` `:1548-1646`; `MacaRowMajor...Congruous` `:1653-1751` | `MacaTensorOpMultiplicand` | plain pitch-linear (matrix mapping for the wrappers); "congruous" here means *unswizzled* |
| Crosswise (32-based) | `MacaColumnMajor...Crosswise<E,C>` `:1759-1853`; `MacaRowMajor...Crosswise` `:1859-1953` | `TensorOpMultiplicandCrosswise<E,C>` (sm75, `:814`) | sm75 `TensorOpMultiplicand` swizzle with `kFactor=8*kEPA/C` |
| Crosswise (64-based) | `MacaTensorOpMultiplicandCrosswise<E,C>` `:1961-2056` | `TensorOpMultiplicand64<E,C>` (`:224`) | sm75 `TensorOpMultiplicand64` swizzle, 64-min strided |
| CpAsync crosswise | `MacaRowMajor...CpAsyncCrosswise<E,C>` `:2060-2154`; `MacaColumnMajor...CpAsyncCrosswise` `:2158-2252` | `MacaTensorOpMultiplicandCrosswise` | 64-based swizzle; `packed()` ignores the extent and stores `Crosswise` as the stride (`:2121-2124`, `:2219-2222`) |
| MultipleLdg crosswise | `MacaTensorOpMultiplicandMultipleLdgCrosswise<E,C>` `:2257-2352`; RowMajor `:2356-2450`; ColumnMajor `:2454-2548` | `TensorOpMultiplicand64` / `Maca...MultipleLdgCrosswise` | 64-based swizzle; Row/Column `packed()` store `Crosswise` (`:2419`, `:2517`) |
| ConflictFree crosswise | `MacaTensorOpMultiplicandConflictFreeCrosswise<E,C>` `:2553-2648`; RowMajor `:2652-2746`; ColumnMajor `:2750-2844` | `TensorOpMultiplicand64` / `Maca...ConflictFreeCrosswise` | 64-based swizzle; Row/Column `packed()` store `Crosswise` (`:2715`, `:2813`) |
| Congruous 4x4 permute | `MacaTensorOpMultiplicandCongruous4x4Perm<E,C>` `:2851-2944`; ColumnMajor `:2951-3049`; RowMajor `:3056-3154` | `MacaTensorOpMultiplicand` | plain pitch-linear again; the 4x4 permutation is not in this layout |
| MultipleLdg64 crosswise | `MacaTensorOpMultiplicandMultipleLdg64Crosswise<E,C>` `:3161-3256`; RowMajor `:3260-3354`; ColumnMajor `:3358-3452` | `TensorOpMultiplicand64` / `Maca...MultipleLdg64Crosswise` | numerically identical to MultipleLdgCrosswise; a distinct type only for dispatch |

Critical points:

1. `MacaTensorOpMultiplicand`, `MacaTensorOpMultiplicandCongruous*`, and
   `MacaTensorOpMultiplicandCongruous4x4Perm*` perform **no swizzle**. If a
   kernel reads such shared memory with an MMA fragment iterator that assumes
   a swizzled layout, the addresses differ.
2. `Maca...MultipleLdgCrosswise` and `Maca...MultipleLdg64Crosswise` are
   algebraically the same but are distinct C++ types; `mma_multistage.h`
   selects specializations by exact `std::is_same` on these types.
3. The Row/Column "CpAsync / MultipleLdg / MultipleLdg64 / ConflictFree"
   `packed()` helpers ignore the logical extent and set the stride to the
   compile-time `Crosswise` value (`:2119-2124, :2217-2222, :2415-2420,
   :2513-2518, :2711-2716, :2809-2814, :3319-3324, :3417-3422`). Combined with
   the 64-based base this makes the physical row pitch exactly one 128-byte line
   (`Crosswise*kFactor = 8*kEPA`), which is the intended per-stage dense tile.
   Passing an arbitrary runtime stride to the constructor gives a different map
   than `packed()`.

## Vendored-tree layout copies

Three other vendor copies of `layout/` are in scope for this page (flashattn is
the same snapshot as McFlashInfer). None is the public 2.20.2 or SDK 2.10.0
tree; do not reuse the line numbers above.

### FlashMLA `csrc/mctlass` @ `b246af19`

Root: FlashMLA `csrc/mctlass/include/mctlass/layout/`, nine files, 6,900 lines.
Six of the nine are byte-identical to public `3d125cdd`: `layout.h`,
`pitch_linear.h`, `tensor.h`, `tensor_op_multiplicand_sm70.h`,
`tensor_op_multiplicand_sm80.h`, `vector.h`. `matrix.h` is 1,365 lines
(public 1,351), `permute.h` 827 (public 326), and
`tensor_op_multiplicand_sm75.h` 1,573 (public 3,457); the sm75 copy is a
different, much smaller revision.

| Item | Locators (FlashMLA `b246af19`) | Finding |
|---|---|---|
| Row/column packed contracts | `layout/matrix.h:102-111,204-212,310-320,417-427` | `RowMajor::packed = extent.column()`, offset `row*ldm+col`; `ColumnMajor::packed = extent.row()`, offset `col*ldm+row`; interleaved forms multiply by `I`. Same contracts as public, vendored line map. |
| Affine packed defect | `layout/matrix.h:805-807,904-906,910-912` | `AffineRank2ColumnMajor::packed` returns `(1, extent.row())` (column-major, correct) at `:805-807`; `AffineRank2RowMajor::packed` returns `(1, extent.row())` as well at `:910-912`, i.e. column-major strides under a row-major name, while its single-stride ctor sets `(stride,1)` at `:904-906`. **This is the reverse of the public=SDK defect recorded above**: public `AffineRank2ColumnMajor::packed` returns `(extent.column(),1)` (`mcTlass/include/mctlass/layout/matrix.h:787-789`) and public `AffineRank2RowMajor::packed` returns `(extent.column(),1)` (`:893-895`). The same defect sits in a different class in each tree; never transplant one line map into the other. |
| Inverse stubs | `layout/matrix.h:560-562,710-712,818-820,923-925,1071-1074,1171-1173` | `ContiguousMatrix`, `AffineRankN`, `AffineRank2ColumnMajor/RowMajor`, `ColumnMajorBlockLinear`, `RowMajorBlockLinear` return `(0,0)`/default. `AffineRankN::packed` `:688-699` and `capacity` `:740-743` are correct. |
| sm75 base has no `inverse` | `tensor_op_multiplicand_sm75.h:53-219` (base) vs `:301-304,513-516,618-621,723-726,824-827,925-928,1237-1240,1342-1345,1448-1451,1549-1552` | Every Column/Row adapter and every `Maca*` wrapper forwards `layout_.inverse(offset)` to a base with no such member; ill-formed if instantiated, latent because no consumer calls it. |
| sm80 inverse stubs / missing inverse | `tensor_op_multiplicand_sm80.h:142-144,686-688,213,303,758,848`; none in `:331-424,876-966` | `Congruous64b`/`Congruous128b` return a default `TensorCoord()`; the 64bCrosswise and Crosswise128x4 bases define no inverse at all while their matrix adapters call one. |
| sm75 TF32 NT specialization | `tensor_op_multiplicand_sm75.h:327-430`; kFactor `:89-94`; strided minimum `:100-103` | `TensorOpMultiplicandCongruous<32,Crosswise>` ignores `Crosswise`, fixes `TileShape/PartitionShape` at `<8,4>` `:355-358`, and uses `(c ^ (2*s))*kEPA + ...` `:410-411`. |
| Maca wrappers are rename-only | `tensor_op_multiplicand_sm75.h:1161-1568`; Base aliases `:1185,1290,1396,1497`; forwarding `operator()` `:1231-1233` | The four `Maca{Column,Row}MajorTensorOpMultiplicand{Congruous,Crosswise}` types forward to the sm75 bases, change no arithmetic, and there are no Maca interleaved layouts. This copy has only these four Maca layout wrappers, not the 21-type family documented above. |

### McFlashInfer `3rdparty/mcTlass` @ `4d23f89`

Root: `McFlashInfer/3rdparty/mcTlass/include/mctlass/layout/` at
`4d23f89fab846c48f40dc096a90fcb2b3ea3e006` (vendored CUTLASS-3-era hybrid).
The layout tree differs from public `3d125cdd` in `matrix.h` (1,371 lines),
`permute.h` (829) and `tensor_op_multiplicand_sm75.h` (1,573); do not reuse
public line numbers.

| Item | Locators (McFlashInfer `4d23f89`) | Finding |
|---|---|---|
| 2.x inverse stubs | `layout/matrix.h:561,712,821,927,1077,1177`; `layout/tensor_op_multiplicand_sm80.h:142,686` | `ContiguousMatrix`, `AffineRankN`, `AffineRank2ColumnMajor/RowMajor`, `ColumnMajorBlockLinear`, `RowMajorBlockLinear` carry a TODO and return a default coordinate; `TensorOpMultiplicandCongruous64b/128b` return a default `TensorCoord()`. |
| Permute contract | `layout/permute.h:100-104,321,384,457,518` | `NoPermute::operator()` returns 0 with "not correct but should never be called"; the batch-BMM permute functors read `blockIdx.z` inside the layout, so host-side use is illegal. |
| MACA divmod layout | `layout/tensor.h:153-165` | `TensorNHWC::inverse` is the only MACA-divmod layout: under `__MACA_ARCH__` it uses `find_divisor`/`fast_divmod` with `int` temporaries; the non-MACA path is 64-bit division. |
| CuTe layer | separate `cute/` tree | The general-purpose CuTe layout algebra (`cute/layout.hpp`, `cute/swizzle*.hpp`) is a separate usable layer in the same vendored tree; the installed SDK also ships `/opt/maca/include/cute` (71 headers). Documented on the new `api-mctlass-cute-layer` page and not duplicated here. |

### flashattn `csrc/mctlass` @ `8f27984`

Same vendored snapshot as McFlashInfer `4d23f89` (179/179 slice files
byte-identical) and, apart from comment-only files, the same as FlashMLA
`b246af19` (173/179; the six files differ by comments only). Per-class line
maps: `AffineRank2ColumnMajor::packed` is `:805-807` in FlashMLA and `:807-809`
in flashattn (+2); `AffineRank2RowMajor::packed` is `:910-912` in FlashMLA and
`:913-915` in flashattn (+3).

- `layout/matrix.h:807-809` and `:913-915`: both
  `AffineRank2ColumnMajor::packed` and `AffineRank2RowMajor::packed` return
  `(1, extent.row())`, i.e. both linearize column-major. Public mcTlass 2.20.2
  (`3d125cdd`) returns `(extent.column(),1)` for both
  (`mcTlass/include/mctlass/layout/matrix.h:787-789,893-895`); the ColumnMajor
  change is new as well, and RowMajor now violates its documented contract. No
  in-tree `packed()` call site was found, so this is an API-user-only latent
  bug.
- `layout/matrix.h:42,149-157,251-258`: includes `cute/layout.hpp` and adds
  `to_cute_layout` to `RowMajor` and `ColumnMajor`.
- `layout/layout.h:49-50`: includes only the sm70 and sm75 tensor-op headers,
  not sm80 or `permute.h`.
- `layout/tensor_op_multiplicand_sm75.h:1161,1266,1373,1474`: the four `Maca*`
  types are forwarding wrappers over the standard sm75 bases; no arithmetic
  difference.

Census (sha256, A4a): flashattn vs McFlashInfer 179/179 identical; vs FlashMLA
173/179 (six comment-only); vs public `3d125cdd` 7/179 identical, 144
different, 28 absent.

## Permute layouts: interface and const-contract violation

The permute layouts in `layout/permute.h` are epilogue helpers, not general
`TensorRef` layouts:

- All non-trivial `operator()` bodies are non-const (`:93, :145, :224, :299`)
  and mutate `col_permute_`/`row_permute_` scratch (`:162-163, :243-244,
  :316-317`). `IdentityTensorLayout::operator()` is const (`tensor_ref.h:91`)
  and `TensorRef::offset(...) const` invokes `layout_(coord)` on a const member
  (`tensor_ref.h:316-317`). A `TensorRef<Element, Tensor4DPermute...>` cannot
  call `offset()`; sharing one instance across threads is a device data race.
- They expose no `packed()`, `stride()`, `capacity()` or `Stride` type, only
  `operator()` and `d1()`/`d2()`. They are not drop-in `TensorRef` layouts
  despite living under `layout/`.
- `NoPermute`: the `(extent, stride_init)` constructor ignores `stride_init`
  (`:89`), `operator()` always returns 0 (`:92-93`), and all data members are
  uninitialized after both constructors (`:69-76`).
- `Tensor4DPermute0213`: asserts `row%D1==0` and `column%D2==0`
  (`:148-149`); the comments call the result a byte offset (`:91, :143`) but it
  is an element offset; all index arithmetic is `int` (`:156-165`), so a
  product can exceed `INT_MAX` before conversion.
- `Tensor4DPermuteBMM0213::operator()` reads `blockIdx.z` inside a
  `MCTLASS_HOST_DEVICE` member (`:223-227`); the result depends on launch
  geometry, so host-side use is not meaningful.
- `Tensor5DPermute20314` has no divisibility asserts (`:303-304`); for a
  non-divisible N, `T4` truncates and the decomposition aliases silently.

## Transform iterators: line-level map and how they consume the layout

All paths below are `include/mctlass/transform/...`; public and SDK files are
byte-identical except the two files called out in the public/SDK section.
Line numbers are public (identical in SDK).

### Thread maps and thread-level helpers

| File / symbol | Lines | Role |
|---|---|---|
| `pitch_linear_thread_map.h` `PitchLinearStripminedThreadMap` | `:64-143` | strip-mine pitch-linear; `initial_offset = (tid % ShapeVec::kContiguous)*kEPA, tid/ShapeVec::kContiguous` |
| `...PitchLinearTilePolicyStripminedThreadContiguous` | `:146-172` | contiguous-only strip-mine; `Iterations = <Shape::kContiguous/(Threads*kEPA), Shape::kStrided>` |
| `...PitchLinearTilePolicyStripminedThreadStrided` | `:174-203` | strided-only strip-mine |
| `...PitchLinearWarpRakedThreadMap` | `:212-350` | warp-rake; `Iterations/Delta/WarpArrangement`; special-case `kWarpsContiguous` for `<4,16>` arrangement (`:286-288`) |
| `...PitchLinearStridedWarpRakedThreadMap` | `:358-478` | partitions contiguous first, then strided |
| `...TransposePitchLinearThreadMap` | `:487-585` | swaps iterations/warp arrangement; requires `Iterations::kContiguous == 1` (`:531-532`) |
| `...TransposePitchLinearThreadMapSimt` | `:587-637` | swaps initial offset; requires `kEPA == 1` (`:604`, message says "Simt transpose requires elements per access to be 1") |
| `...PitchLinearWarpStripedThreadMap` | `:645-768` | `kThreads = Threads/2` (`:660`); stripe warps |
| `...PitchLinear2DThreadTileStripminedThreadMap<Shape,Threads,PitchLinearShape<4,4>>` | `:786-870` | only `ThreadTileShape == <4,4>` specialization; `initial_offset = (tid%ShapeVec_c)*4, (tid/ShapeVec_c)*4` |
| `...TransposePitchLinearThreadMap2DThreadTile` | `:872-920` | `static_assert(kElementsPerAccess > 1, ...)` but the message says the opposite (`:891`) |
| `thread/transpose.h` `__byte_perm_maca` | `:42-80` | software `__byte_perm` used when not `(USE_BUILTIN && __MACA_ARCH__)`; selects bytes with shift masks |
| `thread/transpose.h` `Transpose<...,PitchLinearShape<4,4>,int8_t>` | `:90-160` | int8 4x4 transpose over `kElementCount`; `USE_BUILTIN` path `:121-136`, emulation `:137-153` |
| `thread/unary_op.h` `UnaryOp<FragIn,FragOut,Transform>` | `:46-102` | elementwise Identity/Conjugate; `static_assert` on matching `kElements` (`:56`) |
| `threadblock/vector_iterator.h` `VectorIterator` | `:48-140` | wraps `PredicatedVectorAccessIterator`, `load` uses `arch::global_load` with `valid()` (`:106-126`) |
| `warp/vector_fragment_iterator.h` `VectorFragmentIterator` | `:63-74` (primary), `:79-192` (PitchLinear), `:205-274` (RowMajor) | iterates warp fragments of a scale/bias vector; `kRowsPerIteration=8`, `kColumnsPerAccess=8`, `kElementsPerIteration = 8*InstructionShape::kK/32` (`:109-112`); fragment layout `frag_ptr[i*Iterations::kRow + r]` (`:186-187`); closing comment says `namespace conv` at `:280` but the namespace is `transform` |

### Shared-memory tile access iterators (`RegularTileAccessIterator`)

Primary declaration: `threadblock/regular_tile_access_iterator.h:48-52` with
`Alignment = sizeof_bits<Element>*ThreadMap::kElementsPerAccess/8`.

`threadblock/regular_tile_access_iterator_tensor_op.h` - sm75 layouts:

| Layout specialization | Lines | Consumed stride / arithmetic |
|---|---|---|
| `TensorOpMultiplicandCongruous` (pitch) | `:64-227` | `stride_ = ref.stride(0)/Layout::kElementsPerAccess` (`:137`); pointer placed with `ref.offset(thread_offset)` (`:152-153`); `get = pointer_[s&1] + ((s&~1)*Delta::kStrided*stride_ + c*Delta::kContiguous/ThreadMap::kEPA)` in `AccessType` units (`:175-184`); `add_tile_offset = c*Shape::kContiguous + s*Shape::kStrided*stride_*kEPA` (`:222-226`) |
| `ColumnMajorTensorOpMultiplicandCongruous` | `:240-324` | maps to pitch shape `(kRow,kColumn)`, advance rank flipped (`:267-271`) |
| `RowMajorTensorOpMultiplicandCongruous` | `:337-421` | maps `(kColumn,kRow)` |
| `TensorOpMultiplicandCrosswise` | `:434-619` | `static_assert(Delta::kContiguous % kCrosswise == 0)` (`:462`); `sections_=ref.stride(0)/kCrosswise` (`:523`), `sections_per_stage_=Shape::kContiguous/kCrosswise` (`:524`), `stride_=ref.stride(0)*kFactor/kEPA` (`:526`); `get` step `(s&~1)*Delta::kStrided*stride_/kFactor + c*(Delta::kContiguous/kCrosswise)*TileShape::kContiguous` (`:567-572`); `add_tile_offset` uses `sections_per_stage_*stride_*ThreadMap::kEPA/sections_` (`:613-618`) |
| `MacaTensorOpMultiplicandCrosswise` (pitch) | `:632-817` | same arithmetic as the sm75 crosswise specialization (`:721-724`, `:765-770`, `:811-816`) |
| `ColumnMajorTensorOpMultiplicandCrosswise` (sm75) | `:828-914` | maps `(kRow,kColumn)` to sm75 `TensorOpMultiplicandCrosswise` (`:857-861`); `add_tile_offset({row,column})` (`:895-897`) |
| `RowMajorTensorOpMultiplicandCrosswise` (sm75) | `:925-1010` | maps `(kColumn,kRow)` to sm75 `TensorOpMultiplicandCrosswise` (`:953-957`); `add_tile_offset({column,row})` (`:991-993`) |
| `MacaTensorOpMultiplicandCongruous` (pitch) | `:1023-1186` | same as sm75 congruous (`stride_ = ref.stride(0)/kEPA`, `:1096`) |
| `MacaColumnMajor...Congruous` | `:1197-1281` | maps to `MacaTensorOpMultiplicandCongruous` (`:1224-1228`) |
| `MacaRowMajor...Congruous` | `:1294-1378` | maps to `MacaTensorOpMultiplicandCongruous` (`:1321-1325`) |
| `MacaColumnMajor...Crosswise` | `:1391-1475` | underlying sm75 `TensorOpMultiplicandCrosswise` (32-based) (`:1418-1422`); `add_tile_offset({row,column})` (`:1456-1458`) |
| `MacaRowMajor...Crosswise` | `:1488-1571` | underlying sm75 `TensorOpMultiplicandCrosswise` (`:1514-1518`); `add_tile_offset({column,row})` (`:1552-1554`) |
| `MacaRowMajor...CpAsyncCrosswise` | `:1582-1665` | underlying `MacaTensorOpMultiplicandCrosswise` (64-based) (`:1608-1612`); `add_tile_offset = add_pointer_offset(coord.column()*Shape::kRow*Shape::kColumn)` (`:1646-1648`) |
| `MacaColumnMajor...CpAsyncCrosswise` | `:1676-1759` | underlying `MacaTensorOpMultiplicandCrosswise` (`:1702-1706`); `add_tile_offset = add_pointer_offset(coord.row()*Shape::kRow*Shape::kColumn)` (`:1740-1742`) |
| `MacaRowMajor...ConflictFreeCrosswise` | `:1770-1853` | underlying `MacaTensorOpMultiplicandCrosswise` (`:1796-1800`); `add_tile_offset` uses `coord.column()` (`:1834-1836`) |
| `MacaColumnMajor...ConflictFreeCrosswise` | `:1864-1947` | underlying `MacaTensorOpMultiplicandCrosswise` (`:1890-1894`); `add_tile_offset` uses `coord.row()` (`:1928-1930`) |
| `MacaRowMajor...MultipleLdgCrosswise` | `:1958-2041` | underlying `MacaTensorOpMultiplicandCrosswise` (`:1984-1988`); `add_tile_offset` uses `coord.column()` (`:2022-2024`) |
| `MacaColumnMajor...MultipleLdgCrosswise` | `:2052-2135` | underlying `MacaTensorOpMultiplicandCrosswise` (`:2078-2082`); `add_tile_offset` uses `coord.row()` (`:2116-2118`) |
| `MacaTensorOpMultiplicandCongruous4x4Perm` | `:2148-2311` | plain pitch-linear arithmetic (`stride_=ref.stride(0)/kEPA`, `:2221`) |
| `MacaColumnMajor...Congruous4x4Perm` | `:2322-2406` | maps to `MacaTensorOpMultiplicandCongruous4x4Perm` (`:2349-2353`) |
| `MacaRowMajor...Congruous4x4Perm` | `:2419-2503` | maps to the same (`:2446-2450`) |
| `MacaRowMajor...MultipleLdg64Crosswise` | `:2514-2597` | underlying `MacaTensorOpMultiplicandCrosswise` (`:2540-2544`); `add_tile_offset` uses `coord.column()` (`:2578-2580`) |
| `MacaColumnMajor...MultipleLdg64Crosswise` | `:2608-2691` | underlying `MacaTensorOpMultiplicandCrosswise` (`:2634-2638`); `add_tile_offset` uses `coord.row()` (`:2672-2674`) |

Unhandled by this file: `MacaTensorOpMultiplicand` (base),
`MacaTensorOpMultiplicandMultipleLdgCrosswise`,
`MacaTensorOpMultiplicandConflictFreeCrosswise`, and
`MacaTensorOpMultiplicandMultipleLdg64Crosswise` have no specialization, even
though their Row/Column wrappers do.

`threadblock/regular_tile_access_iterator_tensor_op_sm80.h` - sm80 layouts.
Twelve specializations; all require the layout's element size to be provided
by the layout class and the thread map access to be exactly 64 or 128 bits:

| Layout | Lines | Notable checks / arithmetic |
|---|---|---|
| `TensorOpMultiplicandCongruous64b` | `:65-228` | `static_assert(ThreadMap::kThreads/32 > 1)` (`:90`); `Detail::kAccessSizeInBits=64` (`:97`), `kPointerCount=1` (`:105`); `stride_=ref.stride(0)/Layout::kEPA` (`:139`, kEPA=1); `get` `s*Delta::kStrided*stride_ + c*Delta::kContiguous/ThreadMap::kEPA` (`:175-177`); `add_tile_offset` (`:222-227`) |
| `ColumnMajor/RowMajor...Congruous64b` | `:241-322`, `:335-415` | matrix wrappers |
| `TensorOpMultiplicand64bCrosswise` | `:429-603` | `kPointerCount = Iterations::kStrided > 4 ? 2 : 1` (`:470`); `stride_=ref.stride(0)/ThreadMap::kEPA` (`:504`); two byte offsets `byte_offset_[1] = byte_offset_[0] ^ 8` (`:518`); `get` `uniform_offset=(s&3)*stride_ + (s>>3)*16 + stride_*Delta::kContiguous*c` (`:544`); `add_pointer_offset` advances `pointer_ += pointer_offset/ThreadMap::kEPA` (`:534-537`); `add_tile_offset = s*Shape::kStrided + c*Shape::kContiguous*stride_` (`:599-602`) |
| `ColumnMajor/RowMajor...64bCrosswise` | `:616-697`, `:710-790` | matrix wrappers |
| `TensorOpMultiplicandCongruous128b` | `:804-967` | `static_assert(ThreadMap::kThreads/32 > 1)` (`:829`); 128-bit access (`:836`); same `get` shape as 64b congruous (`:910-922`) |
| `ColumnMajor/RowMajor...Congruous128b` | `:980-1061`, `:1074-1155` | matrix wrappers |
| `TensorOpMultiplicandCrosswise128x4` | `:1169-1336` | >=2 warps (`:1194`); 128-bit access (`:1201`); `get`: `offset_c = c*Delta::kContiguous + (s&1)*2`, `offset_s = (s/2)*8`, `access_offset=offset_c*stride_ + offset_s` (`:1282-1285`); `add_tile_offset = c*Shape::kContiguous*stride_ + s*Shape::kStrided*kEPA` (`:1330-1335`) |
| `ColumnMajor/RowMajor...Crosswise128x4` | `:1349-1430`, `:1443-1524` | matrix wrappers |

### Shared-memory tile iterators (`RegularTileIterator`)

Primary declaration: `threadblock/regular_tile_iterator.h:48-56`. This
front-end owns a `TileAccessIterator` and loops over `Iterations`; it is the
type used by the sm75 and earlier GEMM cores.

`threadblock/regular_tile_iterator_tensor_op.h` (8 specializations, **no
sm80 and no Maca**):

| Layout | Lines | Fragment / load-store / advance |
|---|---|---|
| `TensorOpMultiplicandCongruous` | `:57-219` | `Fragment = Array<Element, Iterations::kCount * Layout::kEPA>` (`:103`); `load_with_byte_offset` loops s,c and assigns `AccessType` (`:163-180`); `operator++` = `add_tile_offset({0,1})` (`:136`) |
| `ColumnMajor...Congruous` | `:232-340` | `Fragment = Array<Element, UnderlyingIterator::Fragment::kElements>` |
| `RowMajor...Congruous` | `:353-463` | same |
| `TensorOpMultiplicandCrosswise` | `:476-621` | `operator++` = `add_tile_offset({1,0})` (`:552`); `load_with_pointer_offset` uses `*(get()+pointer_offset)` (`:582`) |
| `ColumnMajor/RowMajor...Crosswise` | `:634-729`, `:742-837` | matrix wrappers |
| `TensorOpMultiplicandRowMajorInterleaved<E,K>` | `:849-985` | `operator++` = `add_pointer_offset(Shape::kCount)` (`:926`); `add_tile_offset` ignores `coord.strided()` and uses `coord.contiguous()*Shape::kCount` (`:942`), regardless of `AdvanceRank` |
| `TensorOpMultiplicandColumnMajorInterleaved<E,K>` | `:998-1099` | maps to `TensorOpMultiplicandRowMajorInterleaved` with `MatrixShape<kColumn,kRow>` and flipped advance rank (`:1027-1033`) |

`threadblock/regular_tile_iterator_tensor_op_sm70.h` (9 Volta
specializations):

- Congruous/BCongruous pitch iterators (`:74-273`, `:547-746`):
  `stride_=ref.stride(0)/Layout::kEPA` (`:148`, `:621`); `operator++` adds
  `kAdvanceRank ? Shape::kStrided*stride_*kEPA : Shape::kContiguous`
  (`:174-179`, `:647-652`); `add_tile_offset` uses the same expression
  (`:193-198`, `:666-671`).
- Column/Row-major wrappers (`:291-402`, `:421-532`, `:764-875`,
  `:894-1005`).
- Crosswise (`:1026-1228`): `line_size = ref.stride(0)*4/Layout::kEPA`
  (`:1099`); `operator++` adds `Shape::kContiguous*line_size` (`:1131`);
  `add_tile_offset = (c*(Shape::kContiguous/kEPA)*line_size +
  s*Shape::kStrided)*kEPA` (`:1146-1150`); `load` selects
  `pointer_[(s&1) ^ (s/2)]` (`:1161`) while `store` selects
  `pointer_[(s&1) ^ ((s>>1)&1)]` (`:1201`) - the two expressions diverge for
  `s >= 4`.
- Column/Row-major crosswise wrappers (`:1246-1340`, `:1358-1453`).

`threadblock/regular_tile_iterator_pitch_linear.h`:

- PitchLinear (`:67-276`): constructor computes
  `increment_strided_ = ref.stride(0)*sizeof_bits<Element>*Delta::kStrided/8`
  and `increment_advance_` from `AdvanceRank` (`:118-132`);
  `load/store_with_pointer_offset` loop s,c with constant stride
  (`:136-200`); `add_pointer_offset` adds a raw byte count **without**
  scaling by `sizeof(Element)` (`:232-235`), while `add_tile_offset` scales
  (`:247-251`); `get()` returns `pointer_` and the iteration-index code is
  dead under `#if 0` (`:260-274`).
- RowMajor (`:288-411`) and ColumnMajor (`:423-545`): wrappers. Their
  `load(Fragment&, TensorCoord const&)` / `store(...)` overloads pass
  `{tile_offset.column(), tile_offset.row()}` into an `int` parameter
  (`:347`, `:365`, `:481`, `:499`) - ill-formed if instantiated.

`threadblock/regular_tile_iterator_pitch_linear_2dthreadtile.h`:

- Primary declaration `:57-65`; PitchLinear specialization `:76-256`:
  constructor `(ref, thread_idx, interleave)` computes
  `offset = t[0]*interleave + t[1]*ref.stride(0)/interleave`
  (`:127-145`), `stride_ = ref.stride(0)/interleave`, byte
  `increment_strided_`; load/store `:148-211`; `add_pointer_offset` raw
  (`:244-246`); `operator++` adds `increment_advance_` (`:230-233`).
- `RowMajorInterleaved<4>` `:268-378` and `ColumnMajorInterleaved<4>`
  `:390-502`: the only interleave values with a specialization; constructors
  pass `interleave=4` (`:308-314`, `:432-438`). The ColumnMajor variant
  declares an unused `PitchLinearThreadMap` alias (`:407-408`). Both expose
  the same ill-formed `load/store(Fragment, TensorCoord)` braced-list calls
  (`:325`, `:343`, `:449`, `:467`).

### Predicated (global-memory) tile iterators

`threadblock/predicated_tile_access_iterator.h` computes the mask; predicate
packing is 4 predicates per byte, 4 bytes per word
(`kPredicatesPerByte=4`, `kPredicatesPerWord=16`, `:91-100`); `valid()`
extracts bit `byte_idx*8 + bit_idx` (`:305-320`). `set_predicates` computes a
residue tile from `(extent[advance] - threadblock_offset[advance]) %
Shape[advance]`, clamping to `Shape` when zero (`:186-211`). `compute_predicates_`
guards `coord < extent` in both dimensions for the residue tile and, in steady
state, only the non-advance dimension (`kAdvanceRank==0` guards `strided`,
otherwise `contiguous`) (`:162-171`).

| Specialization | Lines | Key points |
|---|---|---|
| `PredicatedTileAccessIteratorPredicates` | `:70-321` | `kAccessesPerVector = ThreadMap::kEPA / AccessType::kElements`; `static_assert` divisibility (`:86-89`); `kPredicateWordCount <= 4` (`:104`) |
| PitchLinear | `:335-660` | `Params : PredicatedTileAccessIteratorParams`, constructed from `layout.stride(0)` + `MakePredicatedTileAccessIteratorDesc` (`:372-391`); `Gather` changes the constructor to split `contiguous` and `strided` (`:466-471`) and `get()` indexes `indices_[strided_index]*stride_` (`:554-573`); `add_tile_offset` special-cases the residue tile and `AdvanceRank` (`:501-550`) |
| ColumnMajor | `:671-844` | maps `(row,column)` to pitch-linear; parameters `params_(layout::PitchLinear(layout.stride(0)))` |
| RowMajor | `:855-1028` | maps `(column,row)` |
| `AffineRankN<2>` | `:1039-1331` | stores `Params const &params_` (`:1140`) - dangling if a temporary Params is passed; `get()` returns `pointer_ + iteration_vector_` (`:1246-1248`) |
| `AffineRank2ColumnMajor` | `:1342-1510` | maps to `AffineRankN<2>` with `(stride(0), stride(1))` |
| `AffineRank2RowMajor` | `:1521-1689` | maps to `AffineRankN<2>` with `(stride(1), stride(0))` |
| `ColumnMajorInterleaved<K>` | `:1702-1875` | pitch shape `(kRow*K, kColumn/K)`, offset `row*K`, `column/K`; params from `layout.stride(0)` |
| `RowMajorInterleaved<K>` | `:1887-2061` | pitch shape `(kColumn*K, kRow/K)` |

`threadblock/predicated_tile_iterator.h` wraps that access iterator and adds
the fragment loads/stores. Primary `:133-142`, with
`AccessSize = ThreadMap::kElementsPerAccess`, `Gather=false`.
`AccessType = AlignedArray<Element, AccessSize, AccessSize*sizeof_bits<Element>/8>`
(`:180`). `load_with_byte_offset` issues `arch::global_load<AccessType,...>`
with `address_iterator_.valid()` (`:319-348`); `store_with_byte_offset`
guards with `if (valid()) *access_ptr = frag_ptr[idx]` (`:362-385`);
`operator++` calls `add_tile_offset({0,1})` or `{1,0}` depending on
`kAdvanceRank` (`:276-283`). Specializations: PitchLinear `:153-390`,
ColumnMajor `:401-603`, RowMajor `:614-814`, `AffineRankN<2>` `:825-1057`,
`AffineRank2ColumnMajor` `:1068-1263`, `AffineRank2RowMajor` `:1274-1468`,
`ColumnMajorInterleaved` `:1481-1657`, `RowMajorInterleaved` `:1669-1844`.
The two interleaved specializations expose only
`load_with_pointer_offset`/`store_with_pointer_offset`, not the byte-offset
forms.

`threadblock/predicated_tile_access_iterator_params.h`: descriptor
`PredicatedTileAccessIteratorDesc` `:49-87`, factory
`MakePredicatedTileAccessIteratorDesc` `:92-206`, params `:214-281`.
`initialize` (`:238-260`) computes, in bytes:
`inc_strided = stride * Delta::strided * element_bits/8`,
`inc_advance = advance ? Shape::strided*stride*element_bits/8
                       : Shape::contiguous*element_bits/8`,
`inc_next = inc_advance - (Iterations::strided-1)*Delta::strided*stride*element_bits/8`.
The SDK copy differs only in whitespace/commented-out debug printf (verified
by diff).

### 2D-thread-tile and triangular variants

`threadblock/predicated_tile_access_iterator_2dthreadtile.h`:

- PitchLinear `:77-467`: predicates are per `(c,s,ts)` with
  `kPredicateByteCount` based on
  `Iterations::kCount * ThreadAccessShape::kStrided` (`:109`);
  `get() = pointer_ + (iteration_thread_*params_.stride_ +
  iteration_contiguous_*Delta::kContiguous) * int(sizeof(Element))`
  (`:353-360`); constructor starts at the residue tile
  `(extent[advance]-threadblock_offset[advance]-1)/Shape[advance]`
  (`:257-272`); `Params const params_` is stored by value (`:154-155`);
  `add_pointer_offset` uses `int(sizeof(Element))` (`:309-313`).
- ColumnMajor/RowMajor `:478-646`, `:657-825`: matrix wrappers.

`threadblock/predicated_tile_iterator_2dthreadtile.h`:

- PitchLinear `:150-385`: `AccessType` is a struct with
  `alignas(ThreadMap::kEPA*sizeof_bits<Element>/8)` (`:174-182`); `Transform`
  is `thread::Transpose<Iterations::kCount*ThreadAccessShape::kCount,
  PitchLinearShape<4,4>, Element>` (`:184-186`); load applies the transpose
  (`:346-349`) but store does not; fragment size
  `Iterations::kCount*ThreadAccessShape::kCount` (`:194-195`).
- ColumnMajor/RowMajor `:396-582`, `:593-779`.

`threadblock/predicated_tile_access_iterator_triangular_matrix.h`:

- PitchLinear `:78-509`: `CompareOp = TrMatrixCompareOp<kFillMode,kDiagType>`
  (`:108`); non-full FillMode requires `AccessType::kElements == 1`
  (`:110-112`); `Params` stores `stride_`, `is_row_major_`,
  `access_diagonal_boundary_`, byte increments (`:135-188`); the guard applies
  `compare_op(coord.strided(),coord.contiguous()) | !is_row_major` and the
  transposed comparison (`:264-276`); `kDiagType == kUnit` marks diagonal
  accesses for imaginary-part suppression (`:273-275`,
  `predicates_onDiag_`); `add_tile_offset` recomputes all predicates each call
  (`:365-378`); `get()` adds `iteration_contiguous_*Delta::kContiguous*bytes`
  plus `iteration_vector_` (`:382-386`). The `kSideMode` template parameter is
  never referenced in the body - it is a dead parameter.
- ColumnMajor/RowMajor `:520-697`, `:708-884`.

`threadblock/predicated_tile_iterator_triangular_matrix.h`:

- PitchLinear `:153-384`: `AccessType = AlignedArray<Element, AccessSize,
  AccessSize*sizeof_bits<Element>/8>` (`:182`); load/store use
  `arch::global_load` with `valid()` (`:308-383`).
- ColumnMajor/RowMajor `:395-597`, `:608-810`: their `Params` construct
  `params_(layout::PitchLinear(layout.stride(0)))` (`:466`, `:679`) while the
  pitch-linear `Params` requires `(layout, is_row_major,
  access_diagonal_boundary)` - the one-argument call has no matching
  constructor, so these two `Params` are ill-formed if instantiated.

### Vector and scale/bias iterators

| File / symbol | Lines | Role |
|---|---|---|
| `predicated_vector_access_iterator.h` PitchLinear | `:80-265` | `kEPA=ElementsPerAccess`, `kThreads=32`, `kRowsPerIteration=8`, `kThreadsPerRow=4`, `kIterations = WarpShape::kContiguous/(4*kEPA)` (`:112-119`); thread offset uses only `(thread_id & 3)*kEPA` (`:170-175`); `get` uses `thread_offset_.contiguous() + iteration*4*kEPA` (`:222-228`); `valid` compares to `extent_.contiguous()` (`:260-264`); `advance` consumes the residual once (`:242-249`) |
| `predicated_vector_access_iterator.h` RowMajor | `:271-409` | maps `(column,row)` |
| `regular_scale_bias_vector_access_iterator.h` PitchLinear | `:69-158` | `kEPA=128/sizeof_bits<Element>`, `kThreads=Shape::kContiguous/kEPA` (`:84-85`); `add_tile_offset` multiplies by 2 because scale and bias for a stage are adjacent (`:153-157`) |
| `regular_scale_bias_vector_access_iterator.h` RowMajor | `:169-245` | wrapper |
| `predicated_scale_bias_vector_access_iterator.h` PitchLinear | `:76-238` | includes `conv/threadblock/conv2d_params.h` (`:55`) but does not use it; `kEPA=128/bits`, `kThreads=Shape::kContiguous/kEPA` (`:96-97`); threads `[0,kThreads)` read the scale pointer and `[kThreads,2*kThreads)` the bias pointer (`:139-146`); initial guard from the residue (`:152-158`); `add_tile_offset` resets `guard_ = threadIdx.x < kThreads*2` using the raw builtin, not the `thread_id` argument (`:191`) |
| `predicated_scale_bias_vector_access_iterator.h` RowMajor | `:249-367` | wrapper |
| `predicated_scale_bias_vector_iterator.h` PitchLinear | `:75-223` | warp-level; `Element` template is ignored for storage: `Fragment = Array<__half2, 2*Iterations>` (`:102`), loads `global_load<__half,...>` (`:181-188`) and duplicates `.x` into `.y` (`:206-215`); `thread_offset = threadblock_offset.contiguous() + (thread_id%32)/4` (`:137`); `pointer_offset` argument is ignored (`:165`) |
| `predicated_scale_bias_vector_iterator.h` RowMajor | `:234-327` | wrapper |

## Invariants

1. **Element offset, not bytes.** Every layout's `operator()` returns elements.
   Iterators convert with `sizeof_bits<Element>::value/8` or
   `sizeof(Element)`; mixing the two units misplaces every access.
2. **Layout identity is a compile-time contract.** The iterator specialization
   is selected by the exact layout type. A `TensorRef<Element, Layout>` whose
   `Layout` is not the class used to write the buffer will compile and read
   wrong data.
3. **Stride is physical pitch.** `RegularTileAccessIterator` and
   `RegularTileIterator` derive `stride_` from `ref.stride(0)` (divided by
   `Layout::kElementsPerAccess` or by `ThreadMap::kElementsPerAccess`, and
   multiplied by `kFactor` for crosswise). The constructor also uses
   `ref.offset()` / `layout(coord)` with the same stride, so a wrong
   `TensorRef` stride makes the first access and all subsequent accesses
   disagree.
4. **Access width.** sm75 iterators require
   `sizeof_bits<Element>*ThreadMap::kElementsPerAccess == 128`; the sm80 64b
   types require 64 and the 128b/128x4 types require 128
   (`regular_tile_access_iterator_tensor_op_sm80.h:99-102, 461-466, 836-841,
   1201-1206`). Violation is a compile-time `static_assert`.
5. **AdvanceRank is 0 (contiguous) or 1 (strided)** in every iterator
   (`static_assert` in each specialization). Any other value is a compile
   error.
6. **ThreadMap shape divisibility.** `Delta::kContiguous % kCrosswise == 0`
   for crosswise layouts (`:462`), `Shape::kContiguous % kEPA == 0`, and the
   predicate word count must be <= 4. Violation is a compile-time assert.
7. **Crosswise physical amplification.** A logical contiguous step of
   `kCrosswise` elements maps to `kFactor*kCrosswise = 8*kEPA` physical
   elements (one 128-byte line). Code that assumes unit-stride copies between
   logical and physical offsets is wrong for `kFactor > 1`.
8. **Maca congruous is not swizzled.** `MacaTensorOpMultiplicand`,
   `MacaTensorOpMultiplicandCongruous*`, and `...Congruous4x4Perm*` are plain
   pitch-linear. A warp MMA fragment iterator that assumes a swizzle will read
   the wrong elements.
9. **Packed helpers are not universal.** Several Maca `packed()` helpers
   store the compile-time `Crosswise` instead of an extent-derived stride;
   they describe one dense stage, not an arbitrary tile.
10. **Predicate validity gates memory.** `PredicatedTileIterator::load/store`
    only touch memory when `valid()` is true (load via `arch::global_load`'s
    predicate, store via an explicit `if`). Calling `clear_mask()` before the
    last out-of-bounds dereference is required for a no-op, as documented at
    `predicated_tile_iterator.h:84-85`.
11. **packed() is not the inverse of operator().** The packed value encodes one
    view/stage convention. For one sm80 crosswise tile, the base, ColumnMajor
    and RowMajor wrappers can return three different strides; for the Maca
    wrappers, packed() returns the compile-time `Crosswise`, not the extent.
    Use the same class and the same runtime stride for writing and reading.
12. **Global tensor offsets are 32-bit until after multiplication.** The
    convolution layouts multiply `Index` strides and cast the product to
    `LongIndex`; the return type does not make the arithmetic 64-bit.
13. **Permute layouts are neither const nor thread-safe.** Their `operator()`
    mutates scratch state and cannot be reached through a const `TensorRef`.
14. **A default-constructed matrix/pitch-linear layout cannot be inverted.**
    `ldm = 0` is the constructor default and the real `inverse` divides by it.

## Failure modes

| Wrong input | Effect |
|---|---|
| `ldm`/`TensorRef::stride(0)` not equal to the actual physical pitch | Silent wrong result; can read/write outside the intended shared-memory tile. The layout offset and the iterator's constant step use the same wrong value differently (constructor uses `ref.offset`, stepping uses `stride_`). |
| Crosswise access iterator with `ref.stride(0) < kCrosswise` | `sections_ = ref.stride(0)/kCrosswise` becomes 0 (`regular_tile_access_iterator_tensor_op.h:523`), and `add_tile_offset` divides by `sections_` (`:614-615`): division by zero at runtime. |
| Row-major `TensorRef` with `ColumnMajorTensorOpMultiplicand...` (or reverse) | Transposed interpretation; silent wrong result. Wrappers map `(row,column)` to `(contiguous,strided)` and vice versa, with `packed()` passing the corresponding extent. |
| sm75 `TensorOpMultiplicandCrosswise<E,C>` used with a `C` that is not the K-block used at MMA time | `kFactor` and therefore the swizzle changes; silent wrong result or bank conflicts. |
| sm80 64b layout consumed by an sm80 128b iterator (or vice versa) | The `Detail::kAccessSizeInBits` static assert fires (compile error); if the assert were bypassed the `get()` arithmetic and `AccessType` size would also differ. |
| `MacaTensorOpMultiplicand` (or `...MultipleLdgCrosswise`, `...ConflictFreeCrosswise`, `...MultipleLdg64Crosswise` pitch-linear) used as a `RegularTileAccessIterator` layout | No matching specialization: compile error. |
| Any `Maca*` or sm80 tensor-op layout used as a `RegularTileIterator` layout | No matching specialization: compile error (the sm75/Volta headers only specialize the sm75, Volta, pitch-linear and interleaved types). |
| `RegularTileIterator<..., TensorOpMultiplicandRowMajorInterleaved<E,K>>` with `AdvanceRank == 1` | `operator++` and `add_tile_offset` still advance only the contiguous dimension (`regular_tile_iterator_tensor_op.h:926,942`); the requested strided advance is silently ignored. |
| `AffineRank2ColumnMajor::packed(extent)` | Returns `(extent.column(), 1)`, i.e. row-major strides; a caller relying on `packed()` gets a transposed map (`matrix.h:787-789`). |
| `PitchLinear::capacity(extent)` | Returns `extent.strided()*ldm` and ignores `extent.contiguous()`; if the contiguous extent exceeds `ldm` (aliasing/overlap), capacity underestimates with no assertion (`pitch_linear.h:138-141`). |
| `TensorNHWC`/`TensorNDHWC` extent inconsistent with the stored strides | `capacity()` calls `assert(0)` (`tensor.h:199-203`, `:622-627`); with `NDEBUG` it silently returns `n*stride`. |
| `Tensor4DPermute0213` extent not divisible by `D1`/`D2` | `assert` in debug (`permute.h:148-149`); in release the modular decomposition silently aliases. |
| `Tensor4DPermuteBMM0213` used on host | `operator()` reads `blockIdx.z` (`permute.h:227`); host use is not meaningful. |
| Any `*::inverse()` on a layout with a stub | `ContiguousMatrix`, `AffineRankN`, `AffineRank2ColumnMajor/RowMajor`, `ColumnMajorBlockLinear`, `RowMajorBlockLinear`, `TensorOpMultiplicandCongruous64b/128b` return a zero/default coordinate with no error (`matrix.h:540-543, 690-694, 800-803, 906-909, 1054-1059, 1154-1159`; `tensor_op_multiplicand_sm80.h:141-144, 684-688`). |
| `inverse()` on the sm75 congruous/crosswise wrappers or sm70 wrappers | Calls `layout_.inverse(...)` on a base that has no such member; compile error if instantiated (`tensor_op_multiplicand_sm75.h:468-471, 890-893, 1522-1525`; sm70 `:273-276` etc.). |
| `RegularTileAccessIterator` with `Alignment` not 16-byte-equivalent for the access | The upstream `Alignment` template argument is accepted but unused by the access iterators; misalignment is not diagnosed here. |
| 4x4 `thread::Transpose` with an `Element` other than `int8_t` or a shape other than `<4,4>` | Only the `int8_t`/`<4,4>` specialization exists (`transpose.h:90-160`); other types are compile errors. |
| `PredicatedScaleBiasVectorIterator` with a non-fp16 `Element` | The fragment is hard-typed `Array<__half2,...>` and loads `__half` regardless of `Element_` (`predicated_scale_bias_vector_iterator.h:102, 181-215`); results are type-punned. |
| Passing a temporary `Params` to `PredicatedTileAccessIterator<AffineRankN<2>>` or the triangular access iterator | Those specializations store `Params const &` (`predicated_tile_access_iterator.h:1140`; `predicated_tile_access_iterator_triangular_matrix.h:200`); the reference dangles after the constructor when the temporary dies. |
| `RegularTileIterator` (pitch-linear) and `RegularTileIterator2dThreadTile` Row/Column-major `load(Fragment, TensorCoord)` / `store(Fragment, TensorCoord)` | Passes a two-int braced list to an `int pointer_offset` (`regular_tile_iterator_pitch_linear.h:347,365,481,499`; `..._2dthreadtile.h:325,343,449,467`); ill-formed if instantiated. The `PredicatedTileIterator` Row/Column/Interleaved variants do not define these overloads at all. |
| `PredicatedTileIteratorTriangularMatrix<ColumnMajor/RowMajor>` `Params` | Calls the pitch-linear `Params` with one argument where three are required (`predicated_tile_iterator_triangular_matrix.h:466,679`); ill-formed if instantiated. |
| `RegularTileIterator<PitchLinear>::add_pointer_offset(n)` | Adds `n` bytes, not `n` elements (`regular_tile_iterator_pitch_linear.h:232-235`), contrary to the documented unit; callers must pass byte counts. |
| Volta crosswise `store` with `Iterations::kStrided >= 5` | `load` and `store` compute different pointer indices (`(s&1)^(s/2)` vs `(s&1)^((s>>1)&1)`, `regular_tile_iterator_tensor_op_sm70.h:1161,1201`); load and store disagree, so a store-then-load round trip fails for large strided iteration counts. |
| `PitchLinearWarpStripedThreadMap<Threads>` expecting `Threads` threads | `kThreads = Threads/2` (`pitch_linear_thread_map.h:660`); a block launched with `Threads` live threads has half of them unmapped by the thread map. |
| `MacaPredicatedTileAccessIterator` (SDK) used as an iterator | SDK-only class with only nested `Params` definitions (`:80-90`, `:129-139`); no `get`, `operator++`, `valid`, or `load`. Its consumers `MacaMmaMultistage` only alias `IteratorA/B` and never call those members, so the type is a stub, not a working iterator. |
| Treating `packed()` as the inverse of `operator()` | Several families disagree with their own `operator()` or their base: `AffineRank2ColumnMajor` is row-major (`matrix.h:785-789`), block-linear over-strides (`:1036-1051, :1137-1152`), sm80 crosswise wrappers pack the strided extent while the base packs the contiguous extent (`tensor_op_multiplicand_sm80.h:379-383 vs :476-480, :559-563, :924-928 vs :1019-1023, :1102-1106`), and the Maca helpers pack `Crosswise` (`tensor_op_multiplicand_sm75.h:2119-2124, 2217-2222, 2415-2420, 2513-2518, 2711-2716, 2809-2814, 3319-3324, 3417-3422`) |
| Global tensor span above 2^31 elements | The layout multiplies 32-bit strides before widening (`tensor.h:134-139, 262-267, 366-376, 476-486, 590-596`), so the offset overflows before the `LongIndex` cast |
| `TensorNHWC::inverse` on the MACA path with an offset above `INT_MAX` | `int tmp` selects the 32-bit `fast_divmod` overload (`tensor.h:153-165`; `fast_math.h:230-252`); the offset is truncated. The non-MACA path is 64-bit |
| `TensorNCxHWx`/`TensorCxRSKx` with `C % Interleave != 0` | The batch/outer stride comes from the unpadded extent while `operator()` spans `ceil(C/I)*I` elements (`tensor.h:354-362, 390-394, 462-472, 508-512`); batches alias or capacity under-counts, with no assert |
| Default-constructed `RowMajor`/`ColumnMajor`/`PitchLinear`, then `inverse()` | `ldm` defaults to 0 (`matrix.h:92, 184`; `pitch_linear.h:85`) and the real `inverse` divides by `stride_[0]` (`matrix.h:112-115, 204-208`; `pitch_linear.h:104-111`): division by zero |
| `AffineRankN<1>` built with the two-`LongIndex` constructor | Writes `stride_[1]` out of bounds (`matrix.h:648-656`); the odd-Rank `Coord` constructor leaves the final stride defaulted (`:629-646`) |
| Permute layout used through const `TensorRef::offset` or shared across threads | `operator()` is non-const and mutates scratch (`permute.h:93, 145, 224, 299, 162-163, 243-244, 316-317`); `offset()` is const (`tensor_ref.h:316-317`); concurrent use is a data race |
| Including only `layout/layout.h` and using permute types | `layout.h:42-50` omits `permute.h` (and the sm80 header); explicit includes are required |
| sm75 interleaved layout with `stride_[0] != 128` | `operator()` hard-codes a 128-element physical row (`row_id*128`) while `capacity()` uses `(extent[1]/K)*stride_[0]` or `(extent[0]/K)*stride_[0]` (`tensor_op_multiplicand_sm75.h:1182-1195, 1209-1213, 1287-1300, 1314-1318`) |

Disabled/dead code found while reading: `regular_tile_iterator_pitch_linear.h`
`get()` has an `#if 0` block (`:261-272`); `predicated_tile_access_iterator_params.h`
has a `#if 0` printf (`:78-85`); the triangular access iterator's `kSideMode`
is unused; `predicated_scale_bias_vector_access_iterator.h` includes
`conv2d_params.h` without use; `regular_tile_iterator_pitch_linear_2dthreadtile.h`
declares `PitchLinearThreadMap` without use (`:407-408`); the
`vector_fragment_iterator.h` namespace close comment says `conv` (`:280`);
`PitchLinear2DThreadTile`'s transpose static_assert message contradicts its
condition (`pitch_linear_thread_map.h:891`).

## MACA vs public/CUTLASS boundary

- The layout headers are CUTLASS-derived (NVIDIA BSD-3 copyright, e.g.
  `matrix.h:1-30`), but the MACA fork adds the 21 `Maca*` types
  (`tensor_op_multiplicand_sm75.h:1326-3452`), the `Maca` spelling instead of
  `CUTLASS`/`cutlass` throughout (`mctlass` namespace, `MCTLASS_*` macros), and
  a software `__byte_perm` fallback in `thread/transpose.h:42-80`.
- Public 2.20.2 and SDK 2.10.0 layout headers are **byte-identical**
  (sha256-verified for all nine files), so every formula and line range above
  is common. The s16 slice confirmed this on a wider basis: all 20 layout +
  reduction files (11,788 lines) are sha256-identical, so every locator in this
  section is simultaneously a public 2.20.2 and an SDK 2.10.0 locator. The
  public/SDK boundary is in the consumers and in one transform file:
  - `transform/threadblock/maca_predicated_tile_access_iterator.h` exists only
    in the SDK.
  - `transform/threadblock/predicated_tile_access_iterator_params.h` differs
    only in whitespace and a commented-out debug printf (diff-verified).
  - `gemm/threadblock/default_mma_core_sm80.h` differs: public has 11
    `Maca...SmemLayoutA/B` pairs at `1420, 3131, 3263, 3403, 3537, 3673, 3798,
    3928, 4058, 4190, 4322`; SDK has 15 pairs at `1420, 3131, 3263, 3403,
    3537, 3673, 3798, 3917, 4047, 4171, 4301, 4433, 4559, 4691, 4817`. The
    public file is not a line-shifted subset: after ~3800 both the line numbers
    and the Maca types differ (e.g. public `4190` is
    `MacaColumnMajor...Congruous4x4Perm` + `MacaColumnMajor...MultipleLdgCrosswise`,
    SDK `4171` is `MacaRowMajor...MultipleLdgCrosswise` +
    `MacaColumnMajor...MultipleLdgCrosswise`; public `4322` is the
    Congruous4x4Perm pair, SDK `4301` is the ConflictFree pair).
- Real `Maca*` use sites were verified in the public tree (default_mma_core_sm80.h
  was also read in the SDK; see the difference above). `mma_multistage.h`,
  `mma_tensor_op_tile_iterator.h`, `epilogue_direct_store.h`, and
  `mma_tensor_op_tile_precompute_iterator.h` are byte-different between public
  and SDK, so the line numbers below are public-only; the SDK has the same
  families at its own lines.
  - `gemm/threadblock/default_mma_core_sm80.h`: the pairs above (ConflictFree,
    Congruous, Congruous+Crosswise, CpAsync, MultipleLdg, Congruous4x4Perm,
    MultipleLdg64).
  - `gemm/threadblock/mma_multistage.h`: `enable_if` dispatch on exact
    `SmemIteratorA_::Layout`/`SmemIteratorB_::Layout` Maca types, e.g.
    `:3357-3361` and `:4117-4156`; `CrossOffsetA/B` type tests at `:3389-3394`.
  - `gemm/warp/mma_tensor_op_tile_iterator.h`: many specializations take a
    `Maca*` layout as their `Layout` (e.g. `MacaTensorOpMultiplicandCongruous`
    `:9363/9381`, `MacaColumnMajor...Congruous` `:9764/9783`,
    `MacaRowMajor...Congruous` `:9998/10017`, `MacaColumnMajor...Crosswise`
    `:10663/10684`, `MacaRowMajor...Crosswise` `:10903/10924`,
    `MacaTensorOpMultiplicandCrosswise` `:11146/11166`,
    `MacaRowMajor...CpAsyncCrosswise` `:11548/11569`,
    `MacaColumnMajor...CpAsyncCrosswise` `:11796/11817`,
    `MacaRowMajor...ConflictFreeCrosswise` `:12044/12065`,
    `MacaColumnMajor...ConflictFreeCrosswise` `:12292/12313`,
    `MacaRowMajor...MultipleLdgCrosswise` `:12540/12561`,
    `MacaColumnMajor...MultipleLdgCrosswise` `:12788/12809`,
    `MacaTensorOpMultiplicandCongruous4x4Perm` `:13033/13051`,
    `MacaColumnMajor...Congruous4x4Perm` `:13422/13441`,
    `MacaRowMajor...Congruous4x4Perm` `:13665/13684`).
  - `epilogue/threadblock/epilogue_direct_store.h:549-556, 736` tests exact
    `Maca...Congruous4x4Perm` types to choose the direct-store path.
- `regular_tile_access_iterator_tensor_op.h` has 17 `Maca*` specializations
  (listed above). `regular_tile_iterator_tensor_op.h` has none, and no sm80
  layout specialization: the sm80 64b/128b/128x4 and all `Maca*` layouts are
  consumed through `RegularTileAccessIterator` (the sm80 double/complex GEMM
  cores do exactly this, e.g. `default_mma_core_sm80.h:160,175` and
  `default_multistage_mma_complex_core_sm80.h:168,179` with
  `kAccessSizeInBits = 64` or `128`).
- The SDK's `MacaPredicatedTileAccessIterator` is used as `IteratorA/B` by
  `maca_default_mma.h:150,157`, `maca_default_moe_mma.h:155,162`, and
  `maca_default_contiguous_grouped_mma.h:150,157`; the class body is a stub
  (only nested `Params`), and `MacaMmaMultistage` only aliases its iterator
  parameters without calling them (`maca_mma_multistage.h:41,68`). Header
  reading therefore says: the Maca predicated access-iterator path is
  declared but not implemented; the working Maca GEMM path is the
  `MacaMmaMultistage` family with hardcoded configuration headers.
- Unverified: whether MACA C500/C550 hardware executes an "SM80" pipeline; the
  header names are historical and this page only records the C++ contract.

## C550 / C600 boundary

No file in `layout/` or `transform/` contains a chip or architecture guard
(`C500`, `C550`, `C600`, `xcore`, `__MACA_ARCH__` appears only in
`tensor.h:153` for `fast_divmod` and in `transpose.h:42,121` for
`USE_BUILTIN`). Therefore:

- The layout arithmetic and iterator code above are chip-independent header
  code. C500 and C550 run the same code paths; the existing C550
  family-inheritance statement still holds and no C550-specific layout value is
  measured in these headers.
- C600 (c600u in the wiki vocabulary) is `unverified` for this page: no
  C600-specific layout or iterator path exists in either tree, and the
  installed SDK carries no C600 dispatch in these directories. Any C600 claim
  would need evidence outside these headers.
- The FlashMLA `LDS_TRANS` observation (xcore1500) remains a kernel-level
  finding, not a property of these layout headers; it is not reproduced here.

## Verbatim anchors

`TensorOpMultiplicand<ElementSize,Crosswise>::operator()` at
`/opt/maca/include/mctlass/layout/tensor_op_multiplicand_sm75.h:151-203`
(public byte-identical; first and last lines of the function shown, middle
elided):

```cpp
LongIndex operator()(TensorCoord const &coord) const {
  ...
  int permuted_vec_contiguous_within_partition =
      partition_contiguous_residual ^ (partition_strided_residual % 4);
  int permuted_partition_contiguous_within_tile =
      partition_contiguous_idx ^ (partition_strided_idx % 2);
  ...
  return element_contiguous + element_strided * stride_[0] * kFactor;
}
```

`MacaTensorOpMultiplicand::operator()` at the same header `:1423-1425` - the
Maca "base/congruous" family is plain pitch-linear:

```cpp
LongIndex operator()(TensorCoord const &coord) const {
  return LongIndex(coord.strided()) * LongIndex(stride_[0]) + coord.contiguous();
}
```

`TensorOpMultiplicandCrosswise128x4` at
`tensor_op_multiplicand_sm80.h:876-900` (comment and blank lines elided),
the compact contract example:

```cpp
struct TensorOpMultiplicandCrosswise128x4 {
  static int const kRank = 2;
  static int const kStrideRank = 1;
  using Index = int32_t;
  using LongIndex = int64_t;
  using TensorCoord = PitchLinearCoord;
  using Stride = Coord<kStrideRank, Index, LongIndex>;
  static int const kElementSize = 128;
  static int const kElementsPerAccess = 1;
};
```

`TensorOpMultiplicand64bCrosswise` iterator `get()` at
`transform/threadblock/regular_tile_access_iterator_tensor_op_sm80.h:544`
shows the layout-shaped stepping that is only valid for that exact layout:

```cpp
int uniform_offset = (iteration_strided_ & 0x3) * stride_ + (iteration_strided_ >> 3) * 16 + stride_ * ThreadMap::Delta::kContiguous * iteration_contiguous_;
```

## Code and evidence locators

- `/opt/maca/include/mctlass/layout/layout.h:42-50` - aggregate include; note
  it omits the sm80 header and `permute.h`.
- `packed()` disagreements: `matrix.h:778-789, 958-966, 1036-1051, 1085-1089,
  1137-1152, 1185-1189`; `tensor_op_multiplicand_sm80.h:198-202, 288-292,
  379-383, 476-480, 559-563, 743-747, 833-837, 924-928, 1019-1023, 1102-1106`;
  `tensor_op_multiplicand_sm75.h:2119-2124, 2217-2222, 2415-2420, 2513-2518,
  2711-2716, 2809-2814, 3319-3324, 3417-3422`.
- Global layout numeric contracts: `tensor.h:111-118, 134-139, 149-177,
  195-205, 262-267, 281-285, 342-362, 366-376, 390-394, 451-472, 476-486,
  508-512, 564-573, 590-596, 616-629`; `fast_math.h:230-267`;
  `matrix.h:92, 112-115, 184, 204-208, 629-656`; `pitch_linear.h:43-45, 85,
  104-111`.
- Permute const/interface contract: `permute.h:69-76, 89-93, 145-165, 224-247,
  299-320`; `tensor_ref.h:91, 316-317`.
- sm75 interleaved fixed pitch: `tensor_op_multiplicand_sm75.h:1182-1195,
  1209-1213, 1287-1300, 1314-1318`.
- s16 identity: the 20 files listed in the reduction page's line-level map
  (`layout/` 9 + `reduction/` 11) are sha256-identical between
  `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/` and
  `/opt/maca/include/mctlass/`.
- `/opt/maca/include/mctlass/layout/matrix.h:57-239` (RowMajor/ColumnMajor),
  `:243-452` (interleaved), `:462-726` (runtime/affine), `:993-1190`
  (block-linear), `:1194-1328` (GeneralMatrix).
- `/opt/maca/include/mctlass/layout/tensor.h:64-630` - NHWC/NCHW/NCxHWx/
  CxRSKx/NDHWC.
- `/opt/maca/include/mctlass/layout/pitch_linear.h:50-142` - the only layout
  with a real `inverse`.
- `/opt/maca/include/mctlass/layout/tensor_op_multiplicand_sm70.h:65-1039`.
- `/opt/maca/include/mctlass/layout/tensor_op_multiplicand_sm75.h:53-3452`.
- `/opt/maca/include/mctlass/layout/tensor_op_multiplicand_sm80.h:50-1132`.
- `/opt/maca/include/mctlass/transform/threadblock/regular_tile_access_iterator_tensor_op.h:64-2691`;
  `..._sm80.h:65-1524`; `regular_tile_iterator_tensor_op.h:57-1099`;
  `regular_tile_iterator_tensor_op_sm70.h:74-1453`.
- `/opt/maca/include/mctlass/transform/threadblock/predicated_tile_access_iterator.h:70-2061`;
  `predicated_tile_iterator.h:133-1844`;
  `predicated_tile_access_iterator_params.h:49-281`.
- `/opt/maca/include/mctlass/transform/threadblock/predicated_tile_access_iterator_2dthreadtile.h:77-825`;
  `predicated_tile_iterator_2dthreadtile.h:150-779`;
  `predicated_tile_access_iterator_triangular_matrix.h:78-884`;
  `predicated_tile_iterator_triangular_matrix.h:153-810`.
- `/opt/maca/include/mctlass/transform/threadblock/regular_tile_access_iterator_pitch_linear.h:63-400`;
  `regular_tile_iterator_pitch_linear.h:67-545`;
  `regular_tile_iterator_pitch_linear_2dthreadtile.h:57-502`.
- `/opt/maca/include/mctlass/transform/threadblock/predicated_vector_access_iterator.h:80-409`;
  `predicated_scale_bias_vector_access_iterator.h:76-367`;
  `predicated_scale_bias_vector_iterator.h:75-327`;
  `regular_scale_bias_vector_access_iterator.h:69-245`.
- `/opt/maca/include/mctlass/transform/pitch_linear_thread_map.h:64-920`;
  `transform/warp/vector_fragment_iterator.h:63-274`;
  `transform/threadblock/vector_iterator.h:48-140`;
  `transform/thread/transpose.h:42-160`; `transform/thread/unary_op.h:46-102`.
- SDK-only:
  `/opt/maca/include/mctlass/transform/threadblock/maca_predicated_tile_access_iterator.h:40-141`.
- Consumer line map: `include/mctlass/gemm/threadblock/default_mma_core_sm80.h`
  (public vs SDK lines listed above); `include/mctlass/gemm/warp/mma_tensor_op_tile_iterator.h`
  (Maca specializations listed above); `include/mctlass/gemm/threadblock/mma_multistage.h:3357-3394, 4117-4187`.
- Public snapshot URL:
  `https://github.com/MetaX-MACA/mcTlass/blob/3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d/include/mctlass/layout/tensor_op_multiplicand_sm80.h`

## Evidence

- `sdk-maca-3-8-2-6` (layout and transform headers; primary evidence).
- `repo-mctlass-readme-mx` (same lineage).
- `repo-flashmla-kernel-traits`, `repo-flashattn-kernel-traits` (real swizzle
  choices; kernel-level, not re-read for this revision).

## Related

`api-mctlass-warp-mma`, `api-mctlass-threadblock-mma`,
`technique-swizzling`, `technique-shared-memory-tiling`.
