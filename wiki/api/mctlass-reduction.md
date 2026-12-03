---
id: api-mctlass-reduction
title: mcTlass reduction (TensorReduction, ReduceSplitK, thread/CTA reductions)
type: api
api_kind: base-template
api_name: mctlass::reduction::device::TensorReduction
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; public branch 2.20.2 is the same Base lineage; other SDK versions unverified"
chips: [c500, c550]
dtypes: [fp16, bf16, fp32, int8, bool]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, reduction, template-programming, api-contract, split-k, vectorized-loads, wave-reduction]
confidence: verified
evidence_basis: "Every line of public reduction/ (11 files, 3,519 lines) and SDK reduction/ (12 files, 3,587 lines) was read. Public and SDK reduction files are byte-identical except the SDK-only thread/maca_reduction/maca_reduction.h (68 lines). The s16 pass read all 20 layout+reduction files (11,788 lines) end-to-end and confirmed sha256 identity for every one, so every reduction locator below is simultaneously public 2.20.2 and SDK 2.10.0. All statements are static header analysis; no reduction was compiled or run on C500/C550."
evidence_scope: family-inherited
reproducibility: snippet
constraints:
  - "TensorReduction is fixed to 4-D layouts and reduction_index 0..3; any other index leaves Coord<4> zeroed and the strided planner can loop forever in reshape_pow2(0, ...)."
  - "TensorReduction cases 0/1/2 use the strided kernel (reduced rank at extent[kReducedRank-1]); case 3 uses the contiguous kernel (reduction over the innermost rank)."
  - "VectorLength must divide the innermost extent (strided) or the affine inner count (contiguous); no tail is handled and no check exists."
  - "A device workspace is required whenever the planner splits the inner dimension across CTAs (grid.z > 1). The guard tests workspace_count > 1, so workspace_count == 1 also writes through a null pointer."
  - "ReduceSplitK requires Shape::kColumn divisible by OutputOp::kCount; block_shape() truncates and the kernel does not check the remainder. The operator guard also tests only the first column of each kCount-wide access, so problem_size.column() must be a multiple of kCount as well."
  - "ReduceSplitK writes the final result as OutputOp::ElementOutput and loads partition data as ReductionOp::Element (ElementWorkspace = ReductionOp::Element; FragmentWorkspace = AlignedArray<ElementWorkspace, kCount>). The workspace element type is not OutputOp::ElementBias; the output fragment type must match OutputOp::ElementOutput."
  - "The contiguous TensorReduction Params declares dst_stride[kReducedRank] and reads all kReducedRank entries, while the device entry-point comments still document the array as length kReducedRank-1. Direct callers must supply kReducedRank entries."
  - "ApplySoftmaxFinalReduction's non-grouped path has no grid-stride loop: grid.x must be ceil(M/blockDim.x) or rows are silently left unwritten. Its reciprocal has no zero guard."
  - "DefaultBlockSwizzle's shape checks are asserts only. Under NDEBUG a non-divisible problem size is floor-divided into grid.x and the tail partitions are dropped."
  - "A max reduction must pass a reduction_identity such as -inf; the default ElementCompute() is zero, which is the identity only for plus and square-sum."
  - "The SDK-only maca_reduction kernels and the public kernel::ReduceSplitK are two unrelated split-K reducers; the MACA frontend dispatch path uses maca_reduction, the public device::GemmSplitKParallel path uses kernel::ReduceSplitK."
  - "Vendored consumer copies (FlashMLA b246af1, flashattn 8f279843) gate the reduce.h half2 path on __MACA_ARCH__ alone, not __MACA_ARCH__ && USE_BUILTIN; the eight byte-identical reduction files retain every contract defect above, and the reduction tree is not in either attention consumer's TU closure."
related: [api-mctlass-epilogue, api-mctlass-device-gemm, api-mctlass-default-gemm, lang-mctlass]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx]
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass reduction (TensorReduction, ReduceSplitK, thread/CTA reductions)

This page covers `include/mctlass/reduction/` in both trees:

- public: `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/reduction/`
  at `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` (11 files, 3,519 lines),
- SDK: `/opt/maca/include/mctlass/reduction/` in MACA 3.8.2.6
  (12 files, 3,587 lines; the extra file is
  `thread/maca_reduction/maca_reduction.h`).

There is no `reduction/warp/` directory and no warp-shuffle reduction class.
The tree contains four layers:

1. **thread** - per-thread `Reduce<Op, T>` for `Array<T,N>`/`AlignedArray`,
   mixed-precision `ReduceAdd`, and array helpers (`VectorizeArrayOperation`,
   `ReduceArrayOperation`);
2. **kernel** - CTA-level `TensorReductionAffineContiguous/Strided` (+ final
   kernels), `ApplySoftmaxFinalReduction`, and `ReduceSplitK`;
3. **device** - `TensorReduction` (rank-4 front end), two affine planners, and
   `ReduceSplitK`;
4. **SDK-only** `thread/maca_reduction/maca_reduction.h` - two raw
   `__global__` split-K reduction kernels used by
   `mctlass/frontend_op/mctlass_splitk_parallel_gemm.h:13,510,520`.

No `mctlassEx` kernel and no other SDK header outside the reduction tree
includes `TensorReduction` or the affine device operators. The only shipped
consumer of the reduction tree is split-K reduction:
`gemm/device/gemm_splitk_parallel.h:176` instantiates
`kernel::ReduceSplitK<MatrixShape<4, 32*EpilogueOutputOp::kCount>, ...>`, and
the MACA frontend split-K path calls the `maca_reduction` global kernels
directly.

## Line-level map

| Symbol | path:line | Tree | Role |
|---|---|---|---|
| `thread::Reduce<Op,T>` primary | `reduction/thread/reduce.h:49` | public = SDK | declaration |
| `Reduce<plus<T>, T>` | `reduction/thread/reduce.h:55-62` | public = SDK | scalar add |
| `Reduce<plus<T>, Array<T,N>>` | `reduction/thread/reduce.h:68-84` | public = SDK | loop over N, returns `Array<T,1>` |
| `Reduce<plus<half_t>, Array<half_t,N>>` | `reduction/thread/reduce.h:90-157` | public = SDK | half2 path under `__MACA_ARCH__ && USE_BUILTIN` (`:104-138`), scalar fallback `:141-149` |
| `Reduce<plus<half_t>, AlignedArray<half_t,N>>` | `reduction/thread/reduce.h:164-231` | public = SDK | same, aligned variant (`:178-212`) |
| `ReduceAdd<ElementAccumulator,Element,Count>` | `reduction/thread/reduction_operators.h:58-104` | public = SDK | mixed-precision elementwise add with `NumericArrayConverter` (`:96-102`) |
| `detail::VectorizeArrayOperation` | `reduction/thread/reduction_operators.h:112-131` | public = SDK | elementwise binary op over `Array` |
| `detail::ReduceArrayOperation` | `reduction/thread/reduction_operators.h:136-154` | public = SDK | reduces `Array<Element,N>`; reads `array[0]` and `array[1]` unconditionally |
| `ReduceArrayOperation<logical_and<uint1b_t>,...>` | `reduction/thread/reduction_operators.h:157-177` | public = SDK | bit-packed AND |
| `ReduceArrayOperation<logical_or<uint1b_t>,...>` | `reduction/thread/reduction_operators.h:180-200` | public = SDK | bit-packed OR (parameter type is `logical_and` - see failure modes) |
| `ApplyArrayOperator` / `ReduceArray` | `reduction/thread/reduction_operators.h:207-223` | public = SDK | inference helpers |
| `DefaultBlockSwizzle` | `reduction/threadblock_swizzle.h:39-65` | public = SDK | identity blockIdx, grid = total/OutputTile[2] |
| `device::TensorReduction<...>` | `reduction/device/tensor_reduce.h:56-255` | public = SDK | rank-4 front end |
| `TensorReduction::TensorReduction` | `reduction/device/tensor_reduce.h:97-139` | public = SDK | `reduction_index` 0..3 mapping |
| `TensorReduction::reduce` | `reduction/device/tensor_reduce.h:170-237` | public = SDK | marshals strides, calls strided/contiguous |
| `device::TensorReductionAffineContiguous` | `reduction/device/tensor_reduce_affine_contiguous.h:66-365` | public = SDK | planner + launcher for contiguous reduction |
| `...AffineContiguous::reshape_pow2` | `..._contiguous.h:117-127` | public = SDK | power-of-two CTA split helper |
| `...AffineContiguous` ctor | `..._contiguous.h:142-231` | public = SDK | outer/inner counts, CTA/grid plan |
| `...AffineContiguous::workspace_stride/size` | `..._contiguous.h:239-263` | public = SDK | outer_count bytes, times grid.z |
| `...AffineContiguous::reduce` | `..._contiguous.h:266-350` | public = SDK | launches main + final kernel |
| `device::TensorReductionAffineStrided` | `reduction/device/tensor_reduce_affine_strided.h:66-353` | public = SDK | planner + launcher for strided reduction |
| `...AffineStrided` ctor | `..._strided.h:142-208` | public = SDK | cta_ways = reshape_pow2(extent_c, kThreads*kVectorLength) |
| `...AffineStrided::workspace_stride/size` | `..._strided.h:216-242` | public = SDK | extent[last]*vector bytes; times outer_count*grid.z |
| `...AffineStrided::reduce` | `..._strided.h:245-330` | public = SDK | launches main + final kernel |
| `device::ReduceSplitK<Kernel>` | `reduction/device/reduce_split_k.h:50-217` | public = SDK | typed split-K launcher |
| `ReduceSplitK::Arguments` | `reduction/device/reduce_split_k.h:68-123` | public = SDK | problem, partitions, partition_stride, workspace, dst, src, params |
| `ReduceSplitK::can_implement/get_workspace_size` | `reduction/device/reduce_split_k.h:134-143` | public = SDK | always success / zero workspace |
| `ReduceSplitK::initialize/update/run` | `reduction/device/reduce_split_k.h:146-215` | public = SDK | params handoff and launch |
| `kernel::ReduceSplitK<Shape,OutputOp,ReductionOp,PartitionsPerStage>` | `reduction/kernel/reduce_split_k.h:61-242` | public = SDK | one CTA tile per output tile, accumulates partitions |
| `kernel::ReduceSplitK::Params` | `reduction/kernel/reduce_split_k.h:87-126` | public = SDK | `partition_stride` converted to bytes at `:118` |
| `kernel::ReduceSplitK::grid_shape/block_shape` | `reduction/kernel/reduce_split_k.h:135-147` | public = SDK | grid over problem M/N; block = kN/kCount by kM |
| `kernel::ReduceSplitK::operator()` | `reduction/kernel/reduce_split_k.h:151-241` | public = SDK | batched partition load `:194-210`, source add `:220-225`, output op `:231`, store `:237` |
| `kernel::ApplySoftmaxFinalReduction` | `reduction/kernel/reduce_softmax_final.h:59-261` | public = SDK | per-row max/sum finalization for softmax epilogues |
| `...ApplySoftmaxFinalReduction::Arguments` | `reduction/kernel/reduce_softmax_final.h:72-144` | public = SDK | grouped/non-grouped ctors |
| `...ApplySoftmaxFinalReduction::apply` | `reduction/kernel/reduce_softmax_final.h:183-260` | public = SDK | block_Norm/block_Sum walk `:222-258` |
| `kernel::TensorReductionAffineContiguousParams` | `reduction/kernel/tensor_reduce_affine_contiguous.h:66-151` | public = SDK | FastDivmod, byte strides, counts |
| `kernel::TensorReductionAffineContiguous` | `reduction/kernel/tensor_reduce_affine_contiguous.h:168-467` | public = SDK | main kernel |
| `...Contiguous::compute_inner_coord_and_offset_` | `..._contiguous.h:203-219` | public = SDK | decomposition + stride add |
| `...Contiguous::compute_outer_coord_and_offset_` | `..._contiguous.h:223-242` | public = SDK | destination/source outer offsets |
| `...Contiguous::reduce_indices_` | `..._contiguous.h:246-364` | public = SDK | per-thread vector reduction + CTA tree |
| `...Contiguous::operator()` | `..._contiguous.h:370-466` | public = SDK | grid.z == 1 direct store, else workspace |
| `kernel::TensorReductionAffineContiguousFinal` | `reduction/kernel/tensor_reduce_affine_contiguous.h:483-598` | public = SDK | final reduction over workspace |
| `kernel::TensorReductionAffineStridedParams` | `reduction/kernel/tensor_reduce_affine_strided.h:67-156` | public = SDK | includes `workspace_outer_stride` `:81` |
| `kernel::TensorReductionAffineStrided` | `reduction/kernel/tensor_reduce_affine_strided.h:171-460` | public = SDK | main strided kernel |
| `...Strided::reduce_indices_` | `..._strided.h:249-349` | public = SDK | vector strided loads + optional blockDim.z tree |
| `...Strided::operator()` | `..._strided.h:355-459` | public = SDK | `coord_c` bounds check `:371`, workspace write `:439-444` |
| `kernel::TensorReductionAffineStridedFinal` | `reduction/kernel/tensor_reduce_affine_strided.h:476-633` | public = SDK | final reduction over workspace |
| `maca_reduction::reduce_elementwise_add` | SDK `reduction/thread/maca_reduction/maca_reduction.h:9-27` | SDK only | grid-stride slice sum, `dst[i]` |
| `maca_reduction::reduce_reduction_add` | SDK `reduction/thread/maca_reduction/maca_reduction.h:30-69` | SDK only | one block per dst element, 64-thread shared tree |
| `mctlass::plus<T>` (Add) | `functional.h:59-66` | public = SDK | `lhs += rhs` |
| `mctlass::square<T,Output>` (Square) | `functional.h:96-104` | public = SDK | `Output(lhs)` squared |
| `mctlass::maximum<T>` (Max) | `functional.h:242-248`; float `fmaxf` `:251-257`; `Array` `:777-816` | public = SDK | comparison max |
| `mctlass::minimum<T>` (Min) | `functional.h:259-275` | public = SDK | comparison min |
| `mctlass::fast_max` | `fast_math.h:626-635` | public = SDK | generic compare, float `fmaxf` |
| `mctlass::Max<A,B>` | `fast_math.h:598-601` | public = SDK | compile-time integer max, **not** a reduction functor |

## Contract mismatches found in s16

All locators are `public = SDK 2.10.0` (sha256-identical files).

| Mismatch | Code contract | Comment / caller contract | Consequence |
|---|---|---|---|
| Contiguous `dst_stride` length | `Params` declares `dst_stride[kReducedRank]` and fills/reads all entries (`kernel/tensor_reduce_affine_contiguous.h:77, :134-136`); the final kernel sums all `kReducedRank` (`:525-528`) | both device entry points say "length kReducedRank - 1" (`device/tensor_reduce_affine_contiguous.h:268, :355`) | the in-tree `TensorReduction` fills three entries (`device/tensor_reduce.h:203-210`), so the shipped path is safe; a direct caller following the comment passes two and Params reads index 2 out of bounds |
| `ReduceSplitK` column tail | guard tests only `thread_offset.column() < problem_size.column()` (`kernel/reduce_split_k.h:159-164`) while workspace load, source load and store are `kCount` wide (`:199, :224, :237-240`) | `Shape::kColumn` divisibility is documented; `problem_size.column()` divisibility is not | `problem_size.column() % kCount != 0` overruns the logical row on the last vector (source read and destination write); `can_implement()` returns success unconditionally (`device/reduce_split_k.h:134-137`) |
| `ApplySoftmaxFinalReduction` reciprocal | `inv_sum = 1 / sum_val` has no zero guard (`kernel/reduce_softmax_final.h:251`) | none | all-zero partials or fully underflowed exponentials yield inf/NaN |
| `ApplySoftmaxFinalReduction` grid | non-grouped path assigns one row per thread, `access_offset = bid*bdim`, and returns when past M (`:193-196`); no grid-stride loop | launcher must size grid.x | an undersized grid silently leaves rows unwritten |
| Grouped `Arguments` | grouped ctor initializes `problem_sizes`, `problem_size`, `block_Norm`, `block_Sum` and the two offset pointers but not `batch_stride_Max`/`batch_stride_Sum` (`:127-143`) | fields are unused on the grouped path | a grouped Arguments copy carries indeterminate values |
| `DefaultBlockSwizzle` | shape checks are `assert` only (`threadblock_swizzle.h:49-50, :59`); grid.x is integer-divided (`:52-54`) | requires `OutputTile[0..1]==1`, `SubTile[0..1]==1`, `problem_size % OutputTile[2]==0` | under NDEBUG a non-divisible problem size drops tail partitions; grid.y/z must be 1 because block.x is the only partition index |
| Sub-byte strides | every stride is converted with `* sizeof_bits<T>/8` (`kernel/tensor_reduce_affine_contiguous.h:130-140`, `..._strided.h:138-145`); the contiguous innermost source term becomes zero for 4-bit types (`:218`) | no static_assert excludes sub-byte elements | a 4-bit ElementSource/ElementOutput truncates addresses; shipped `TensorReduction` is used with byte-or-wider types only |
| `device::ReduceSplitK` error handling | `run()` uses `mcGetLastError()` (`device/reduce_split_k.h:180-194`); `initialize()` ignores its workspace and stream parameters (`:146-165`) | affine launchers use `mcPeekAtLastError()` | a sticky error from an earlier launch can be attributed to this launch; the caller's workspace/stream are not applied |

### Planner notes (not correctness failures)

- `reshape_pow2(ext, count)` returns the halving count, not the final count. In
  the contiguous planner `inner_vector_count = 128` yields `cta_threads_x = 2`
  and 200 yields 1 (`device/tensor_reduce_affine_contiguous.h:117-127, :201`).
  The kernel still covers all vectors by striding, so this is a performance
  oddity whose intent is unconfirmed.
- The strided planner derives `threadblock_shape.z` from the innermost
  (contiguous) extent (`device/tensor_reduce_affine_strided.h:169-177`) while the
  kernel uses `threadIdx.z` for the reduced/middle space
  (`kernel/tensor_reduce_affine_strided.h:275`). Coverage is complete because
  `grid.z` is clamped by `inner_count` and threads stride, but the geometry is
  non-obvious.
- `grid_final.y = int(outer_count)` is a 64-to-32 cast with no limit check
  (`device/tensor_reduce_affine_strided.h:206`). The block guarded by the
  comment "This leads to an error" (`:179-185`) tests `threadblock_shape.y`,
  which is always 1: dead code.
- The strided final kernel pads out-of-range workspace batches with the identity
  and still reduces them (`kernel/tensor_reduce_affine_strided.h:547-570`);
  harmless for a true identity, corrupting for a non-neutral value.

## Mechanism

### device::TensorReduction - rank-4 front end

`TensorReduction<ElementOutput, ElementSource, Layout, ReductionOp, VectorLength=1, ElementCompute=ElementOutput>`
is fixed to four dimensions:

```cpp
using ReductionDeviceStridedOperator =
    TensorReductionAffineStrided<4, 3, ElementOutput, ElementSource,
                                 ReductionOp, kVectorLength, ElementCompute>;
using ReductionDeviceContiguousOperator =
    TensorReductionAffineContiguous<4, 3, ElementOutput, ElementSource,
                                    ReductionOp, kVectorLength, ElementCompute>;
```

(`reduction/device/tensor_reduce.h:76-82`). The constructor maps
`reduction_index` to an affine extent order (`:105-131`):

| `reduction_index` | `extent_affine` | Kernel | Actually reduced |
|---|---|---|---|
| 0 | `[extent[1], extent[2], extent[0], extent[3]]` | strided | reduced position 2 = original `extent[0]` (N) |
| 1 | `[extent[0], extent[2], extent[1], extent[3]]` | strided | reduced position 2 = original `extent[1]` (H) |
| 2 | `[extent[0], extent[1], extent[2], extent[3]]` | strided | reduced position 2 = original `extent[2]` (W) |
| 3 | `[extent[0], extent[1], extent[2], extent[3]]` | contiguous | innermost rank = original `extent[3]` (C) |

The mapping is written for `Tensor4DCoord` component order `(n,h,w,c)`.
`reduction_index == 3` selects `TensorReductionAffineContiguous`; indices 0..2
select `TensorReductionAffineStrided` (`:133-138`). `good()`,
`workspace_stride()`, and `workspace_size()` dispatch on the same test
(`:142-167`).

`reduce()` (`:170-237`) marshals at most three strides into local
`int64_t src_stride[3]` / `dst_stride[3]` arrays and passes them to the chosen
operator. The stride assignment is a fixed permutation per index
(`:181-213`); case 3 falls through to `default` after assigning all three, which
is harmless. Note that the strided kernel only reads `dst_stride[0..kReducedRank-2]`
(two entries, `kernel/tensor_reduce_affine_strided.h:139-141`), so the
unassigned `dst_stride[2]` in cases 0 and 1 is never read; the contiguous case
assigns all three.

### Strided planner and kernel

`TensorReductionAffineStrided<Rank, ReducedRank, ...>` treats the reduced rank
as `extent[kReducedRank-1]` and keeps the innermost rank as the vectorized
dimension:

- `outer_count = product(extent[0 .. kReducedRank-2])`
  (`reduction/device/tensor_reduce_affine_strided.h:160-162`),
- `inner_count = product(extent[kReducedRank-1 .. kRank-2])`
  (`:164-166`), i.e. the reduced dim plus any middle dims,
- `cta_ways = reshape_pow2(extent_c, kThreads * kVectorLength)` where
  `extent_c = extent[kRank-1]` (`:169-177`),
- `threadblock_shape = (kThreads/cta_ways, 1, min(cta_ways, 64))`
  (`:177`), `grid.z = max(1, target_threadblock_count / cta_count_y)`
  clamped by `inner_count` (`:188-202`),
- `workspace_count = (cta_count_z > 1 ? cta_count_z : 0)`
  (`:203`); `workspace_stride = extent[kRank-1] * vector bytes`
  (`:216-226`); `workspace_size = workspace_stride * outer_count * grid.z`
  (`:229-242`).

The kernel (`kernel/tensor_reduce_affine_strided.h:171-460`) sets the source
base to `params.source + coord_c` and the destination base to
`destination + coord_c` (or `device_workspace + coord_c`) where
`coord_c = (blockIdx.x*blockDim.x + threadIdx.x)*kVectorLength` (`:357-368`).
`coord_c >= extent[kRank-1]` exits (`:371`). For each outer linear index it
calls `reduce_indices_` (`:249-349`):

- `linear_idx = threadIdx.z + blockIdx.z*blockDim.z` indexes the reduced/middle
  vector space (`:275`);
- loads `AlignedArray<ElementSource, VectorLength>` from
  `src_byte_ptr + src_byte_offset` (`:292-294`), converts with
  `NumericArrayConverter<ElementCompute, ElementSource, VectorLength>`
  (`:254`), and applies the reduction op to a `ComputeFragment`
  (`:310-315`);
- if `blockDim.z > 1`, stores each thread's fragment to shared memory and
  combines the z planes with the first z thread (`:321-346`);
- the block stores `ComputeFragment` to the device workspace at
  `blockIdx.z * workspace_stride + idx_linear * workspace_outer_stride`
  (`:439-444`).

The final kernel (`:476-633`) performs the cross-CTA reduction:
`src_byte_ptr = device_workspace + coord_c` (`:587`), each outer index reads
`workspace_count` fragments spaced by `workspace_stride` (`:529-573`), converts
to `ElementOutput`, and writes `destination + coord_c + dst_byte_offset`
(`:587-621`). The `src_byte_ptr += + params.workspace_stride;` at `:559` is a
unary plus, not a bug.

### Contiguous planner and kernel

`TensorReductionAffineContiguous` keeps the innermost `kInnerRank` ranks and
reduces over them, which vectorizes over the contiguous rank:

- `outer_count = product(extent[0 .. kReducedRank-1])`,
  `inner_count = product(extent[kRank-1-p] for p in [0,kInnerRank))`
  (`reduction/device/tensor_reduce_affine_contiguous.h:156-166`; the kernel
  Params uses the equivalent `extent[kRank-1-p]` at
  `kernel/tensor_reduce_affine_contiguous.h:143-149`),
- if `outer_count > target_threadblock_count` the plan assigns y to outer and
  leaves z = 1; otherwise y = outer_count, then z is split by
  `inner_vector_count / kThreads` (`:180-204`),
- if `inner_vector_count <= kThreads`, `reshape_pow2` shrinks the thread count
  (`:201`), otherwise `workspace_count = cta_count_z` (`:209`),
- `workspace_stride = outer_count * sizeof_bits<ElementCompute>/8` and
  `workspace_size = workspace_stride * grid.z` (`:239-263`).

The main kernel's `reduce_indices_` (`kernel/tensor_reduce_affine_contiguous.h:246-364`)
starts each thread at
`linear_idx = (threadIdx.x + blockDim.x*threadIdx.z +
blockDim.x*blockIdx.z*blockDim.z) * kVectorLength` (`:273`), decomposes that
element index through
`CoordinateDecomposition<kInnerRank>(linear_idx, &params.divmod[kRank-kInnerRank])`
(`:210`) and loads batches of `kBatchSize` vectors (`:282-315`). It converts
with `NumericArrayConverter<ElementCompute, ElementSource, VectorLength>`,
applies `ApplyArrayOperator`, reduces the vector to a scalar, and then performs
a shared-memory tree over `blockDim.x*blockDim.z` (`:321-360`). The CTA writes
either directly to the destination (grid.z == 1) or to
`device_workspace + blockIdx.z*workspace_stride + idx_linear*sizeof(ElementCompute)/8`
(`:378-383`, `:445-451`). The final kernel reduces `workspace_count` fragments
per output (`:533-597`).

`coord_c` in `reduce_indices_` (`:250`) is passed but never used; it is a dead
parameter.

### kernel::ReduceSplitK and device::ReduceSplitK

`kernel::ReduceSplitK<Shape, OutputOp, ReductionOp, PartitionsPerStage=4>`
reduces a row-major workspace of `partitions` slices:

- `kElementsPerAccess = OutputOp::kCount` (`reduction/kernel/reduce_split_k.h:67`);
- `Params` stores `partition_stride` in **bytes**:
  `sizeof(FragmentWorkspace) * partition_stride_ / kElementsPerAccess`
  (`:118`), where `FragmentWorkspace = AlignedArray<ElementWorkspace, kCount>`;
- `block_shape = (Shape::kColumn/kCount, Shape::kRow)`, `grid_shape =
  ceil(problem.row/Shape::kRow) x ceil(problem.column/Shape::kColumn)`
  (`:135-147`);
- each thread accumulates up to four workspace fragments per group, skipping
  `k+i >= partitions` (`:194-210`), loads the source only if
  `output_op.is_source_needed()` (`:220-225`), calls
  `output_op(accumulator, source_frag)` (`:231`), and stores one output
  fragment (`:237-240`).

`device::ReduceSplitK` is a thin owner of `ReductionKernel::Params`:
`can_implement()` always returns success, `get_workspace_size()` always returns
0 (workspace is an `Arguments` member), `initialize()` copies all arguments,
and `run()` launches `Kernel<ReductionKernel>` with
`ReductionKernel::block_shape()` and `grid_shape(problem_size)` using
`mcGetLastError()` (`reduction/device/reduce_split_k.h:134-194`). `update()`
refreshes only the three tensor-ref pointers and the two parameter objects
(`:168-178`); it does not refresh `problem_size`, `partitions`, or
`partition_stride`.

The public split-K GEMM consumer constructs this kernel as
`MatrixShape<4, 32*EpilogueOutputOp::kCount>` and launches it after the main
GEMM (`gemm/device/gemm_splitk_parallel.h:176-180`, `:372-382`), with
`partition_stride = M*N` elements (`:291-293`, `:300-307`).

### Thread-level reduction, Add/Max/Square

`reduction::thread::Reduce` is specialized only for `plus`:

- `Reduce<plus<T>, T>` - scalar add (`reduction/thread/reduce.h:55-62`);
- `Reduce<plus<T>, Array<T,N>>` and
  `Reduce<plus<half_t>, AlignedArray<half_t,N>>` - sum N elements and
  return `Array<T,1>` (`:68-84`, `:90-157`, `:164-231`).

The `Array<half_t,N>` variants have a MACA-only fast path under
`__MACA_ARCH__ && USE_BUILTIN` (`:104-138`, `:178-212`): they reinterpret the
array as `__half2`, accumulate with `__hadd2`, fold low/high halves with
`__hadd`, and add the last element when N is odd. Without those two macros they
use the scalar `plus<half_t>` loop. `N == 1` is handled separately in both
(`:98-101`, `:172-175`).

`ReduceAdd<ElementAccumulator, Element, Count>` is the mixed-precision
elementwise reducer used by split-K:
`FragmentAccumulator = Array<ElementAccumulator, Count>`,
`FragmentElement = Array<Element, Count>`, and
`operator()(accumulator, element)` converts with
`NumericArrayConverter<ElementAccumulator, Element, Count,
PreferredRoundingMode<...>::kRound>` then adds (`reduction/thread/reduction_operators.h:58-104`).

The add/max/square functors are **not** in `reduction/`; they are the generic
`mctlass` functional objects that a caller supplies as `ReductionOp`:

- Add - `mctlass::plus<T>` at `functional.h:59-66`, with `Array` and
  `half_t` specializations at `:595` and `:995`;
- Square - `mctlass::square<T,Output>` at `functional.h:96-104`; also
  `square_difference<T,Output>` at `:151-159`;
- Max - `mctlass::maximum<T>` at `functional.h:242-248`, `maximum<float>`
  using `fmaxf` at `:251-257`, `maximum<Array<T,N>>` at `:777-820`;
- Min - `mctlass::minimum<T>` at `functional.h:259-275`;
- `mctlass::fast_max` / `fast_min` at `fast_math.h:624-635` / `:612-622`;
- `mctlass::Max<A,B>` at `fast_math.h:598-601` is a compile-time integer
  `static const kValue`, not a reduction functor. Do not pass it as
  `ReductionOp`.

There is no `Max`/`Add`/`Square` alias inside `reduction/`, and
`TensorReduction` has no default `ReductionOp`. The default
`reduction_identity = ElementCompute()` is zero, which is correct for plus and
square-sum but wrong for max unless the caller passes `-inf` (or the dtype's
lowest value).

### MACA-only `maca_reduction.h`

`reduce_elementwise_add` (`SDK .../maca_reduction.h:9-27`) is a grid-stride
loop over `dst_size`; for each output it sums `splitk_nums` slices at
`src[i + j*dst_size]` in `EpilogueComputeType`, then casts to
`EpilogueOutputType` (`= EpilogueOutputOp::ElementBias`).

`reduce_reduction_add` (`:30-69`) assigns one block to one output element:
each of 64 threads strides over `splitk_nums` at `src[i*dst_size + bid]`
(`:46-49`), stores to `__shared__ sdata[64]`, then performs seven
`__builtin_mxc_arrive(4096)` steps and the classic
`sdata[tid] += sdata[tid+32/16/8/4/2/1]` tree (`:50-63`), and thread 0 writes
`dst[bid]` (`:65-68`). The frontend chooses this kernel for
`splitk_slice_stride >= 64*4` and small `dst_size < 104*4*16`; otherwise it
uses `reduce_elementwise_add` (`frontend_op/mctlass_splitk_parallel_gemm.h:505-525`).

## Invariants and failure modes

1. **`reduction_index` and zero extents can hang the host.** The constructor
   does not validate `reduction_index` (valid values 0..3). `Coord<4>`'s
   explicit default constructor zero-initializes (`mctlass/coord.h:87-93`), so
   an out-of-range index leaves `extent_affine = {0,0,0,0}`. The strided
   planner then calls `reshape_pow2(0, 256)`, whose loop is
   `for (; count >= ext*2; )` with `ext == 0`: `count` shifts to 0 and the test
   `0 >= 0` remains true forever (`reduction/device/tensor_reduce_affine_strided.h:117-127`;
   same helper at `..._contiguous.h:117-127`). A zero innermost extent
   (`extent[kRank-1]`) reaches that loop for any otherwise valid index. A zero
   outer extent instead divides by zero when the planner computes
   `cta_count_z = max(1, target / cta_count_y)` with `cta_count_y == 0`
   (`..._strided.h:189-202`); the contiguous planner divides by zero at
   `remaining_ctas = target_threadblock_count / cta_count_y`
   (`..._contiguous.h:186-189`).
2. **`VectorLength` divisibility.** The strided kernel loads
   `AlignedArray<Element, VectorLength>` from
   `source + (blockIdx.x*blockDim.x + threadIdx.x)*VectorLength` and only
   checks that the starting element is `< extent[kRank-1]`
   (`kernel/tensor_reduce_affine_strided.h:357-373`). If the innermost extent
   is not a multiple of `VectorLength`, the last vector overruns. The
   contiguous kernel has the same issue for its affine inner count: it checks
   `linear_idx < inner_count` before loading a full vector
   (`kernel/tensor_reduce_affine_contiguous.h:290-292`) and advances by
   `blockDim.z*gridDim.z*blockDim.x*VectorLength` (`:299`), so a non-multiple
   overreads the last vector (and a vector can straddle an inner-rank
   boundary). There is no `can_implement` or assertion for this; alignment of
   the base pointer is also assumed.
3. **Workspace guard.** `TensorReductionAffineContiguous::reduce` returns
   `Status::kErrorWorkspaceNull` only when `workspace_count > 1`
   (`reduction/device/tensor_reduce_affine_contiguous.h:282`); the strided
   version has the same test (`..._strided.h:261`). Both planners set
   `workspace_count = (cta_count_z > 1 ? cta_count_z : 0)`
   (`..._contiguous.h:209`, `..._strided.h:203`), so the device-produced value
   is 0 or at least 2 and the `> 1` test is equivalent to "split across CTAs".
   The real risk is an undersized (but non-null) workspace or a hand-built
   `Params`/launch that sets `grid.z > 1` while passing
   `workspace_count <= 1`; the kernels choose the workspace path from
   `gridDim.z`, not from the guard. `workspace_size()` is the only size
   contract.
4. **Strided `workspace_stride` depends on the innermost extent, not the
   reduced extent.** `workspace_stride = extent[kRank-1] * kVectorLength *
   sizeof_bits<ElementCompute>/8` (`..._strided.h:216-226`) and the kernel
   indexes `blockIdx.z * workspace_stride + idx_linear *
   workspace_outer_stride` (`kernel/tensor_reduce_affine_strided.h:439-440`,
   where `workspace_outer_stride = workspace_stride * workspace_count` at
   `:136`). This matches `workspace_size = workspace_stride * outer_count *
   grid.z` (`..._strided.h:229-242`) only when the caller passes the same
   `outer_count`; changing the extent after construction is not supported.
5. **CTA reduction geometry.** The contiguous `reduce_indices_` halves
   `thread_count = blockDim.x*blockDim.z` until 1 and reads
   `frag_ptr[thread_j + thread_count]`
   (`kernel/tensor_reduce_affine_contiguous.h:334-360`); this is only correct
   when `blockDim.x*blockDim.z` is a power of two. The strided implementation
   uses a serial `for (z = 1; z < blockDim.z; ++z)` combine inside
   `threadIdx.z == 0` rather than a halving tree
   (`kernel/tensor_reduce_affine_strided.h:321-346`), but it requires
   `thread_idx = threadIdx.x + blockDim.x*(threadIdx.y + blockDim.y*threadIdx.z)`
   to stay below the shared fragment capacity `kThreads`
   (`:185-187`, `:324-329`). The device planners make `blockDim.x` and
   `blockDim.z` powers of two and keep `blockDim.x*blockDim.y*blockDim.z <=
   kThreads`, so generated plans satisfy both; hand-built launches must
   preserve the same constraints.
6. **Contiguous CTA reduction writes only from `threadIdx.(x,z) == 0`.**
   `reduce_indices_` ends with `threadblock_workspace[thread_i*thread_count +
   thread_j]` (`kernel/tensor_reduce_affine_contiguous.h:334-340`), and the
   caller stores only when `threadIdx.z == 0 && threadIdx.x == 0`
   (`:411-417`, `:449-451`). Every other thread's partial result is discarded;
   the tree must have combined it first. The tree is correct only if all
   threads participate in both `__syncthreads()` calls, which they do because
   the loop has no early exit.
7. **`ReduceSplitK` shape/typing.** `block_shape()` truncates
   `Shape::kColumn / OutputOp::kCount` (`kernel/reduce_split_k.h:145-147`); if
   `kColumn` is not a multiple of `kCount`, the tail columns are never
   processed and no error is returned. Even when `Shape::kColumn` is a multiple
   of `kCount`, the operator guards only
   `thread_offset.column() < problem_size.column()` (`:159-164`) while the
   workspace load, source load and store are `kCount` wide (`:199, :224,
   :237-240`); a problem_size.column() that is not a multiple of `kCount`
   overruns the logical row on the last vector (source read and destination
   write). `can_implement()` is a constant `Status::kSuccess`
   (`reduction/device/reduce_split_k.h:134-137`) and never checks either
   divisibility. The
   parameters are `ElementWorkspace = ReductionOp::Element`,
   `ElementAccumulator = ReductionOp::ElementAccumulator`,
   `ElementOutput = OutputOp::ElementOutput`, and the source/output pointers
   are `TensorRef<ElementWorkspace/ElementOutput, layout::RowMajor>`
   (`kernel/reduce_split_k.h:70-80`). The workspace element type is
   `ReductionOp::Element`, not `ElementOutput`; allocating it as
   `ElementOutput` misinterprets every workspace byte whenever the two types
   differ. `kElementsPerAccess` is `OutputOp::kCount`, and the same count
   sizes the workspace and output fragments, so an `OutputOp` whose `kCount`
   differs from the intended store width changes both layouts.
8. **`partition_stride` units.** `Arguments.partition_stride` is documented as
   `size_t` and is converted by `Params` to bytes using
   `sizeof(FragmentWorkspace) * partition_stride / kElementsPerAccess`
   (`kernel/reduce_split_k.h:118`). The public consumer passes
   `M*N` elements (`gemm/device/gemm_splitk_parallel.h:291-293`). Passing a
   byte count (the natural reading of "stride") multiplies the address by
   `sizeof(Element)` again and reads out of bounds.
9. **`ReduceSplitK::update` is not a full update.** It resets only
   `workspace`, `destination`, `source`, `output`, and `reduction`
   (`reduction/device/reduce_split_k.h:168-178`); `problem_size`,
   `partitions`, and `partition_stride` remain from `initialize`. Reusing an
   object for a different shape or split count silently launches the old
   geometry. `initialize()` also ignores its workspace and stream parameters
   (`:146-165`), and `run()` uses `mcGetLastError()` (`:180-194`) while the
   affine launchers use `mcPeekAtLastError()`; a sticky error from an earlier
   asynchronous launch can be attributed to this launch.
10. **`reduce_softmax_final` is an epilogue helper, not a general reduction.**
    It expects `block_Norm`/`block_Sum` to hold one value per
    `ThreadblockShape::kN` column and per row, strides `access_n +=
    problem_size.m()` between threadblock columns (`reduction/kernel/reduce_softmax_final.h:233-249`),
    and writes the max and reciprocal sum back into element 0 of each row
    (`:256-257`). For `GroupedProblem == true` the grid.x index is used as a
    group index into `problem_sizes[bid]` without any bound check (`:192`);
    the launcher must size the grid to the group count. Three more traps:
    (i) `inv_sum = 1 / sum_val` has no zero guard (`:251`), so all-zero
    partials or fully underflowed exponentials yield inf/NaN; (ii) the
    non-grouped path gives each thread exactly one row (`m_dim_in_loop = tid +
    bdim`, early return when `access_offset + tid >= M`, `:193-196`) with no
    grid-stride loop, so grid.x must be `ceil(M/blockDim.x)` or rows are left
    unwritten; (iii) the grouped `Arguments` constructor leaves
    `batch_stride_Max`/`batch_stride_Sum` indeterminate (`:127-143`), which are
    unused on that path but are copied with the Arguments.
11. **`ReduceArrayOperation` needs N >= 2 and has a broken OR specialization.**
    The base implementation reads `array[0]` and `array[1]` before the loop
    (`reduction/thread/reduction_operators.h:145`), so `N == 1` is an
    out-of-bounds read. The `logical_and<uint1b_t>` specialization tests
    `item = (item || !bits)` and returns `!item`
    (`:157-177`), which is "all bytes are 0xFF" (padding bits are treated as
    ones). The `logical_or<uint1b_t>` specialization takes
    `logical_and<uint1b_t> const &` instead of `logical_or` and starts
    `bool item = true;` (`:180-200`), so it returns true unconditionally and
    cannot be instantiated through `ReduceArray` (the call passes a
    `logical_or` object).
12. **Half2 fast path aliasing.** `Reduce<plus<half_t>, Array<half_t,N>>`
    reinterprets `Array<half_t,N>` as `Array<half_t,2>` and then as `__half2`
    (`reduction/thread/reduce.h:107-109`, `:181-183`). This assumes the array
    is contiguous and 2-byte aligned and that `N` is even for the half2 loop;
    the odd-N tail is handled separately (`:123-134`, `:197-208`). The
    compiler is not told about the reinterpretation, so strict-aliasing
    optimization is a risk. The branch is compiled only for
    `__MACA_ARCH__ && USE_BUILTIN`; without `USE_BUILTIN` the scalar path is
    used even on MACA.
13. **`maca_reduction::reduce_reduction_add` reads outside `sdata[64]`.**
    The block is launched with 64 threads (`frontend_op/mctlass_splitk_parallel_gemm.h:507-514`),
    but every thread executes `sdata[tid] += sdata[tid + 32]` (`maca_reduction.h:52`).
    Threads 32..63 read `sdata[64..95]`, outside the 64-element shared array.
    The same pattern repeats for offsets 16, 8, 4, 2, and 1 (`:54-62`), so the
    highest tids read further out of bounds at every step; only the `tid < 32`
    subset contributes to the final `sdata[0]`. There is also no
    `__syncthreads()` between the `__builtin_mxc_arrive(4096)` steps, and
    `float sumf = sdata[0];` (`:64`) is unused. Treat this kernel's numeric
    correctness as unverified.
14. **No `Max` functor in the reduction tree.** A caller looking for
    `mctlass::reduction::Max` will not find it. Use `mctlass::maximum<T>` or
    `fast_max` and pass a correct identity; `mctlass::Max<A,B>` is a
    compile-time integer template and will not compile as a `ReductionOp`.
15. **Dead/incomplete parameters.** The `int coord_c` argument of
    `TensorReductionAffineContiguous::reduce_indices_` is unused
    (`kernel/tensor_reduce_affine_contiguous.h:250`). `device::ReduceSplitK`'s
    trailing namespace comment says `kernel` although the namespace is
    `device` (`reduction/device/reduce_split_k.h:221`); the code is still in
    `mctlass::reduction::device`. `reduction/thread/reduction_operators.h:31-33`
    carries a copy-pasted file brief ("Kernel performing a reduction over
    densely packed tensors in global memory") although the file has no kernel
    and no global-memory access; `threadblock_swizzle.h:32` says "Defies
    functors".
16. **`DefaultBlockSwizzle` depends on asserts.** It requires
    `OutputTile[0..1] == 1`, `SubTile[0..1] == 1` and
    `problem_size % OutputTile[2] == 0` (`reduction/threadblock_swizzle.h:49-50,
    :59`). Under NDEBUG all checks compile out, a non-divisible problem size is
    floor-divided into `grid.x` (`:52-54`), and the tail partitions are dropped.
    `grid.y == grid.z == 1` is required because `block.x` is the only partition
    index.
17. **Sub-byte stride conversion truncates.** Strides are converted with
    `* sizeof_bits<T>/8` (`kernel/tensor_reduce_affine_contiguous.h:130-140`,
    `..._strided.h:138-145`); for a 4-bit ElementSource/ElementOutput the byte
    stride truncates, and the contiguous kernel's innermost source term
    `coord[kInnerRank-1]*sizeof_bits<ElementSource>/8` becomes zero (`:218`).
    No static_assert excludes sub-byte types; shipped `TensorReduction` uses
    byte-or-wider elements only.

## MACA versus public / CUTLASS boundary

- **Identical trees.** All 11 public reduction files are byte-identical to
  their SDK counterparts. There is no SDK-specific edit in
  `device/`, `kernel/`, `thread/reduce.h`,
  `thread/reduction_operators.h`, or `threadblock_swizzle.h`.
- **SDK-only MACA file.** `thread/maca_reduction/maca_reduction.h` is absent
  from public. It is the only reduction code that the MACA frontend actually
  launches: `frontend_op/mctlass_splitk_parallel_gemm.h:13` includes it and
  lines `:510` / `:520` call `reduce_reduction_add` / `reduce_elementwise_add`
  after a split-K HGEMM. It uses CuTe's `<cute/tensor.hpp>` at line 3 even
  though no CuTe type is used, and it depends on MACA builtins
  (`__builtin_mxc_arrive`) and `__half2`-era epilogue types
  (`ElementCompute` / `ElementBias`).
- **MACA branch in `thread/reduce.h`.** The half2 path is selected by
  `#if defined(__MACA_ARCH__) && defined(USE_BUILTIN)` (`:104`, `:178`).
  `USE_BUILTIN` is a build-system switch, not a header constant; the public
  header alone does not prove which path a consumer compiles. The only
  in-tree caller of `thread::Reduce` is
  `gemm/thread/mma_sm60.h:887,972` (a SIMT HFMA2 path), not conv or the
  tensor-reduction kernels.
- **Ported but unconsumed.** `TensorReduction`, the affine planners, and
  `device::ReduceSplitK` use MACA API names (`mcStream_t`,
  `mcPeekAtLastError`, `mcGetLastError`, `mcFuncSetAttribute`) and are
  portable in principle, but no SDK file outside `reduction/` includes them.
  The public `gemm_splitk_parallel` consumer uses `kernel::ReduceSplitK`
  directly. A "works on C500" claim for `TensorReduction` would be an
  instantiation claim, not a measured one; none was compiled or run for this
  review.
- **Two split-K reducers, two paths.** Public/CUTLASS-style
  `gemm_splitk_parallel` -> `kernel::ReduceSplitK` (one CTA per output tile,
  `OutputOp` epilogue math). MACA frontend `mctlass_splitk_parallel_gemm` ->
  `maca_reduction` global kernels (elementwise or 64-thread shared tree).
  They are not interchangeable: the workspace layout, dtype handling, and
  epilogue semantics differ.

### Vendored consumer trees (source-read)

FlashMLA `b246af1` and flashattn `8f279843` vendor their own `csrc/mctlass`;
it is a third artifact, not public 2.20.2 and not SDK 3.8.2.6.

- 8 of the 55 audited files are byte-identical across all three artifacts, and
  they are exactly the reduction set: `device/reduce_split_k.h`,
  `device/tensor_reduce.h`, `kernel/reduce_softmax_final.h`,
  `kernel/reduce_split_k.h`, `kernel/tensor_reduce_affine_contiguous.h`,
  `kernel/tensor_reduce_affine_strided.h`,
  `thread/reduction_operators.h`, `threadblock_swizzle.h`. The contract
  defects above (including `update()` staleness at
  `device/reduce_split_k.h:168-178` and the `logical_or` / `array[0..1]`
  issues) therefore re-open in the vendor trees at the same lines.
- `thread/reduce.h` differs: the half2 fast path is gated on
  `#if defined(__MACA_ARCH__)` alone at `:104` and `:178`, not on
  `__MACA_ARCH__ && USE_BUILTIN` as in public/SDK. A vendor build that defines
  `__MACA_ARCH__` therefore compiles the half2 path without the `USE_BUILTIN`
  opt-in; it still assumes even `N`, 2-byte alignment and contiguous storage.
  The same gate drop appears in `transform/thread/transpose.h:42-80,
  121-137` (outside `reduction/`).
- Neither attention build reaches these files: the FlashMLA TU closure reaches
  only 2 of the 55 audited files, and neither is in `reduction/`. Treat the
  vendor reduction surface as latent for FlashMLA and flashattn.

## Verbatim anchors

`reduction/thread/reduction_operators.h:180-200` (public = SDK) - the
`logical_or` specialization takes the `logical_and` parameter type and starts
from `true`:

```cpp
template <int N>
struct ReduceArrayOperation<logical_or<uint1b_t>, uint1b_t, N> {

  using ArrayType = Array<uint1b_t, N>;

  MCTLASS_HOST_DEVICE
  uint1b_t operator()(
    logical_and<uint1b_t> const &reduction_op,
    ArrayType const &array) const {

    uint8_t const *ptr = reinterpret_cast<uint8_t const *>(&array);
    bool item = true;
    ...
      item = (item || bits);
    ...
    return uint1b_t(item);
  }
};
```

SDK-only `reduction/thread/maca_reduction/maca_reduction.h:41-57` - 64-thread
shared tree with `__builtin_mxc_arrive`:

```cpp
    constexpr int kBlockSize = 64;
    __shared__ EpilogueComputeType sdata[kBlockSize];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    EpilogueComputeType sum_i = 0;
    for (int i = tid; i < splitk_nums; i += blockDim.x) {
        sum_i += src[i * dst_size + bid];
    }
    sdata[tid] = sum_i;
    __builtin_mxc_arrive(4096);
    sdata[tid] += sdata[tid + 32];
    __builtin_mxc_arrive(4096);
    sdata[tid] += sdata[tid + 16];
```

## Evidence locators

- Public tree: `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/reduction/`
  (11 files, 3,519 lines); SDK tree:
  `/opt/maca/include/mctlass/reduction/` (12 files, 3,587 lines).
- SDK-only file: `/opt/maca/include/mctlass/reduction/thread/maca_reduction/maca_reduction.h`
  (68 lines), consumed by
  `/opt/maca/include/mctlass/frontend_op/mctlass_splitk_parallel_gemm.h:13,505-525`.
- Public consumer of `kernel::ReduceSplitK`:
  `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/gemm/device/gemm_splitk_parallel.h:176-180,291-293,372-382`.
- s16 contract anchors (public = SDK 2.10.0, sha256-identical):
  `reduction/kernel/tensor_reduce_affine_contiguous.h:77, 134-136, 218,
  525-528`; `reduction/device/tensor_reduce_affine_contiguous.h:268, 355`;
  `reduction/kernel/reduce_split_k.h:154-164, 199, 220-240`;
  `reduction/device/reduce_split_k.h:134-137, 146-165, 180-194`;
  `reduction/kernel/reduce_softmax_final.h:127-143, 185-196, 251`;
  `reduction/threadblock_swizzle.h:46-64`;
  `reduction/thread/reduction_operators.h:31-33, 145, 180-200`.
- Planner-oddity anchors: `reduction/device/tensor_reduce_affine_contiguous.h:117-127,
  201`; `reduction/device/tensor_reduce_affine_strided.h:169-177, 179-185, 206`;
  `reduction/kernel/tensor_reduce_affine_strided.h:547-570`.
- Functors: `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/functional.h:59,96,242,251,259,777`;
  `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/fast_math.h:598,626`.
- `Coord` zero-initialization: `mctlass/coord.h:87-93`.
- Unrelated headers checked for the reduction contract: `mctlass/matrix.h`
  and `mctlass/thread/matrix.h` are not included by any `reduction/` header
  (reduction includes come from the array/tensor/functional/numeric-conversion/
  `device_kernel`/`layout/matrix` families). `thread/matrix.h:65` has
  `using Element = Element_;` with no `Element_` parameter, and `:107` uses
  `__NV_STD_MIN`; it is a dead NVIDIA helper outside this contract.

## Status

Header-verified only. No reduction kernel was instantiated, compiled, or
launched on C500/C550. The hang/divide-by-zero conditions, the `logical_or`
specialization, and the `maca_reduction` out-of-bounds read follow directly
from the quoted source and should be reproduced with a small host/device test
before relying on those paths.
