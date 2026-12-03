---
id: api-mctlass-warp-policy-catalog
title: mcTlass warp MMA policy and conversion catalog
type: api
api_kind: base-template
api_name: "mctlass::gemm::warp::{MmaTensorOpPolicy, MmaSimtPolicy, MmaTensorOp, MmaTensorOpFastF32, MmaComplexTensorOp, MmaGaussianComplexTensorOp, MmaSimt, MmaTensorOpWmma, SparseMmaTensorOp, MmaWithReductionTensorOp, MmaPlanarComplex, MmaTensorOpFragmentIterator, DefaultMma*}"
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; public branch 2.20.2. Of the 17 warp headers re-read for this revision, 14 are byte-identical; the exceptions are layernorm_scale_bias_transform.h (whitespace; printf at :112 commented in SDK), mma_complex_tensor_op_tile_iterator_sm80.h (whitespace; printfs at :941 and :1115 commented in SDK) and mma_tensor_op_tile_precompute_iterator.h (SDK adds ConflictFreeCrosswise<64> and Congruous4x4Perm<64,16>; public 4,959 vs SDK 5,875 content lines; `wc -l` reports 4,958/5,874 because neither file ends with a newline)"
version_sensitive: vs-mctlass-2.20.2-xcore1
chips: [c500, c550]
dtypes: [fp32, tf32, fp16, bf16, fp8-e4m3, fp8-e5m2, int8, int32, bool]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, warp-mma, tensorop-layout, template-programming, api-contract, arch-tag, sdk-header, limitations]
confidence: verified
evidence_basis: "Line-by-line read of the public snapshot 3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d and the installed SDK 3.8.2.6 warp/numeric headers; preprocessor check of mma_with_reduction_tensor_op.h with g++ -E on a stripped copy; mxcc -dM -E macro check. Vendored-tree rows read from FlashMLA csrc/mctlass @ b246af19, flashattn csrc/mctlass @ 8f27984 and McFlashInfer 3rdparty/mcTlass @ 4d23f89. No GPU run."
reproducibility: snippet
constraints:
  - "MmaTensorOp/FastF32/complex/sparse/reduction/Volta fragment math is sized for kThreadCount=32, but mctlass::gemm::warp::WarpSize reports 64; never use one constant to size the other."
  - "Every `arch::Mma`-based DefaultMma* factory passes the literal 32 as the arch thread parameter and `MatrixShape<1,1>` as OpDelta (`DefaultMmaTensorOpWmma` uses `arch::Wmma` instead); the warp tile and the hardware wave are different concepts."
  - "MmaTensorOp::operator() assigns D=C before the mma loop; D and C must alias for in-place accumulation, and the frontHalf/laterHalf methods must be called with the same aliased accumulator."
  - "MmaTensorOp::transform's compiled branch converts B in one piece and A in two halves; the float->fp16/bf16 ConvertAndPack specializations swap element pairs, the same-type specialization does not."
  - "SparseMmaTensorOp and LayernormScaleBiasTransform are runtime traps: their live bodies call assert(0)."
  - "No stochastic rounding path exists in either tree; FloatRoundStyle has seven deterministic modes, and PreferredRoundingMode defaults to round_to_nearest, with tf32/float mapped to round_half_ulp_truncate."
  - "mma_with_reduction_tensor_op.h has unbalanced preprocessor directives; any translation unit that includes it fails preprocessing."
related: [api-mctlass-warp-mma, api-mctlass-arch-mma, api-mctlass-threadblock-mma, api-mctlass-default-gemm, api-mctlass-layout, technique-wave-reduction]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, repo-flashmla-kernel-traits, repo-flashmla-readme, repo-flashattn-readme, repo-mcflashinfer-readme]
---

# mcTlass warp MMA policy and conversion catalog

This page catalogs the warp-level policy structs, warp MMA classes, default-factory
chains, fragment iterators and numeric conversion functors in
`include/mctlass/gemm/warp/`. It is the companion to `api-mctlass-warp-mma`
(which documents `MmaTensorOp` itself) and `api-mctlass-arch-mma` (which owns the
`arch::Mma` instructions).

Tree roots: public = `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/`,
SDK = `/opt/maca/include/`. All paths below are relative to those roots.
Unless a row says `SDK-only` or `differs`, the policy/class headers catalogued
here are byte-identical between the trees. The three warp-header exceptions are
`layernorm_scale_bias_transform.h`, `mma_complex_tensor_op_tile_iterator_sm80.h`
and `mma_tensor_op_tile_precompute_iterator.h`; the per-file details are on
`api-mctlass-warp-mma`.

## Line-level map

### Policies and dispatch

| Symbol | path:line | Tree | Role |
|---|---|---|---|
| `WarpSize<OperatorClass>` | `mctlass/gemm/warp/mma.h:48-52` | public=SDK | Returns `value = 64` for every operator class; the inherited `32` is commented out at `:50`. |
| `MmaTensorOpPolicy<Operator_, OpDelta_>` | `mctlass/gemm/warp/mma_tensor_op_policy.h:50-59` | public=SDK | `Operator` `:56`, `OpDelta` `:57`, `MmaShape = typename Operator::Shape` `:58`; no validation of the operator concept. |
| `MmaSimtPolicy<WarpShape_, LaneLayout_, LaneMmaShape_>` | `mctlass/gemm/warp/mma_simt_policy.h:47-63` | public=SDK | Aliases `:53-56`; `get_lane_layout()` returns `LaneLayout::packed({WarpShape::kRow, WarpShape::kColumn})` `:59-62`. |
| `DefaultMmaTensorOp` primary | `mctlass/gemm/warp/default_mma_tensor_op.h:46-74` | public=SDK | Declaration only; an unsupported type/shape/layout combination is an incomplete type at instantiation. |
| `DefaultMmaTensorOp` generic tensor-op spec | `default_mma_tensor_op.h:107-119` | public=SDK | Builds `Policy = MmaTensorOpPolicy<arch::Mma<InstructionShape_, 32, ElementA, RowMajor, ElementB, ColumnMajor, ElementC, RowMajor, Operator_>, MatrixShape<1,1>>` `:108-113`; `Type = MmaTensorOp<...>` `:116-118`. |
| `DefaultMmaTensorOp` sm80 specializations | `default_mma_tensor_op_sm80.h:67-269` | public=SDK | FastBF16 16x8x8 `:67-92`, FastF16 16x8x8 `:111-136`, float/OpMultiplyAdd `:157-181`, tfloat32 16x16x8 `:200-224`, FastF32 `:245-269`; includes complex tile iterator at `:279`. |
| `DefaultMmaTensorOp` 13-parameter form | `default_mma_tensor_op.h:46-74`, `:107-119` | public=SDK | Appends `PartitionsM=1, PartitionsN=1` (`:66-73`) and forwards them to `MmaTensorOp` (`:116-118`). No `default_mma_tensor_op_sm80.h` specialization names them (all stop at `AccumulatorsInRowMajor`), so a non-default M/N selects the declared-only primary. CUTLASS 2.10/2.11 have 11 parameters. |
| Public 2.20.2 Maca wiring | `default_mma_core_sm80.h:3870-3975` (Smem `:3928-3932`, `DefaultMmaTensorOp` `:3968`); `gemm_universal.h:703-742` | public only | Live Maca cores build Maca Smem layouts and instantiate the public `DefaultMmaTensorOp`; the textual copies inside `#if 0` `:1338-1468`/`:3978-4106` are dead. Public has zero `MacaMmaTensorOp`/`MacaDefaultMmaCore` occurrences; the SDK shim is `MacaDefaultMmaTensorOp` (`SDK:maca_default_mma_tensor_op.h:87-89`) -> `MacaMmaTensorOp` (`SDK:maca_mma_tensor_op.h:190`, empty `operator()` `:247`). |
| `DefaultMmaComplexTensorOp` dispatch constraints | `default_mma_complex_tensor_op.h:102-471` | public=SDK | The `complex<float>` FastBF16 (`:300-340`) and FastF16 (`:364-404`) branches both dispatch to `MmaComplexTensorOp<complex<float>>`, whose transform hard-codes `round_half_ulp_trunc_dntz` (`mma_complex_tensor_op.h:820-821`). That rounding exists only for `tfloat32_t` (`numeric_conversion.h:633`); half/bf16 fall back to the generic `NumericConverter` `static_cast` (`numeric_conversion.h:66-87`). The BF16 16x8x8 arch op is `#if 0` + `MCTLASS_NOT_IMPLEMENTED()` (`arch/mma_sm80.h:107`, `:128`). The Gaussian branch is consistent only with the f64 8x8x4 instruction. |
| `DefaultSparseMmaTensorOp` double-disable | `default_mma_sparse_tensor_op.h:92-157`; `mma_sparse_tensor_op.h:255-330`; `arch/mma_sparse_sm80.h:51` | public=SDK | `arch::SparseMma` support is inside `#if 0 //mctlass not support sparse mma` (`arch/mma_sparse_sm80.h:51`); `SparseMmaTensorOp::operator()`/`transform()` are also `#if 0` with only `assert(0)` (`mma_sparse_tensor_op.h:293`, `:330`). The factory yields a type only. |
| `DefaultMmaComplexTensorOp` | `default_mma_complex_tensor_op.h:49-72` | public=SDK | Six specializations: complex<T>/OpMultiplyAddComplex `:102-141`, Gaussian `:172-211`, complex<float>/OpMultiplyAddComplex `:236-276`, FastBF16 `:300-340`, FastF16 `:364-404`, ComplexFastF32 `:431-471`. |
| `DefaultSparseMmaTensorOp` | `default_mma_sparse_tensor_op.h:46-157` | public=SDK | float/TF32 spec `:92-116`, generic spec `:145-157`; both use `arch::SparseMma<InstructionShape_, 32, ...>`. |
| `DefaultMmaTensorOpWmma` | `default_mma_wmma_tensor_op.h:50-122` | public=SDK | Guarded by `MCTLASS_ARCH_WMMA_ENABLED` `:39`/`:130`; policy is `arch::Wmma<InstructionShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, Operator_>` `:99-109`. |
| `DefaultMmaWithReductionTensorOp` | `default_mma_with_reduction_tensor_op.h:70-82` | public=SDK | Factory for K-reduction GEMM; `Type` at `:79-81` is arity-mismatched (see failure modes). |
| `MacaDefaultMmaTensorOp` | `/opt/maca/include/mctlass/gemm/warp/maca_default_mma_tensor_op.h:17-90` | SDK-only | Same shape as `DefaultMmaTensorOp`, but `Type = MacaMmaTensorOp<...>` `:87-89`; included by `maca_default_mma_core.h:160-163`. |

### Warp MMA classes

| Symbol | path:line | Tree | Role |
|---|---|---|---|
| `MmaTensorOp<Shape_, EA, LA, EB, LB, EC, LC, Policy_, PartitionsK_=1, AccumulatorsInRowMajor=false, PartitionsM_=1, PartitionsN_=1>` | `mma_tensor_op.h:142-737` | public=SDK | Tensor-op warp MMA. `kThreadCount=32` `:220`; `ArchMmaOperator=Policy::Operator` `:199`; `InstructionShape=ArchMmaOperator::Shape` `:211`. |
| `MmaTensorOp::IteratorA/B/C`, fragments | `mma_tensor_op.h:228-259` | public=SDK | `FragmentA = IteratorA::Fragment` `:234`; `TransformedFragmentA = Array<ArchMmaOperator::ElementA, FragmentA::kElements>` `:237-238`; B analog `:247-251`; `FragmentC = IteratorC::Fragment` `:259`; `MmaIterations` is ceil-divided `:262-265`. |
| `MmaTensorOp::operator()` | `mma_tensor_op.h:283-369` | public=SDK | `D=C` `:295`; CUTLASS serpentine is `#if 0` `:302`; compiled `__MACA_ARCH__` serpentine (m outer, n inner, A reused) `:334-365`; `#else assert(0)` `:366-368`. |
| `frontHalfMma` / `frontHalfFrontMma` / `frontHalfLaterMma` / `laterHalfFrontMma` / `laterHalfLaterMma` / `laterHalfMma` | `mma_tensor_op.h:372-681` | public=SDK | Six quadrant/row-half variants; each re-does `D=C` and loops over half of `MmaIterations`. All six are called from `mma_multistage.h` with `accum` as both D and C. |
| `MmaTensorOp::transform` | `mma_tensor_op.h:684-736` | public=SDK | `kRoundA/B = PreferredRoundingMode<ArchElement, Element>::kRound` `:691-696`; CUTLASS split is `#if 0` `:698`; compiled branch `:716-732` converts B whole with `NumericArrayConverter` and A in two halves with `ConvertAndPack`; `#else assert(0)` `:733-735`. |
| `detail::ConvertAndPack<T,S,N,Round>` | `mma_tensor_op.h:68-79` | public=SDK | Generic: delegates to `NumericArrayConverter<T,S,N,Round>`. |
| `ConvertAndPack<T,T,N,Round>` | `mma_tensor_op.h:81-88` | public=SDK | Identity, no reorder. |
| `ConvertAndPack<bfloat16_t,float,N,Round>` | `mma_tensor_op.h:90-109` | public=SDK | Reorders adjacent float pairs (`idx = ((i<<1)&2) or ((i>>1)&1) or (i&~3)`) `:103` before conversion. |
| `ConvertAndPack<half_t,float,N,Round>` | `mma_tensor_op.h:111-130` | public=SDK | Same pair reorder (`:124`). |
| `FastF32<RoundBigA_,RoundSmallA_,RoundBigB_=BigA,RoundSmallB_=SmallA,Precision_=k3xTF32>` | `mma_tensor_op_fast_f32.h:71-92` | public=SDK | Carries the four rounding styles and `TensorFloat32Op` (`k3xTF32`, `k4xTF32`) `:66-69`, `:87-91`. |
| `detail::ConvertAndPackAccurateF32<N,RoundBig,RoundSmall>` | `mma_tensor_op_fast_f32.h:97-142` | public=SDK | Uses `NumericConverterFastF32<RoundBig,RoundSmall>` `:109`; `kBigIndex=0`, `kSmallIndex=1` `:121-122`; writes `dst_big[i]`, `dst_small[i]` `:138-139`. |
| `MmaTensorOpFastF32<...float...>` | `mma_tensor_op_fast_f32.h:197-463` | public=SDK | float-only specialization; `MathOperator=OpMultiplyAddFastF32` `:233`; `kThreadCount=32` `:251`; `MmaFastF32` = big RZ, small half-ulp-truncate, k3xTF32 `:260-266`; transformed fragments are 2x `:286-287`, `:309-310`. The class takes no `FastF32` template parameter, so the fourth `smallA*smallB` MMA at `:372-373` is compile-time unreachable. |
| `MmaTensorOpFastF32::operator()` | `mma_tensor_op_fast_f32.h:350-374` | public=SDK | Runs small*big `:366`, big*small `:368`, big*big `:370`, plus small*small only for `k4xTF32` `:372-373`. |
| `MmaTensorOpFastF32::transform` | `mma_tensor_op_fast_f32.h:427-462` | public=SDK | B whole into `[big,small]` `:445-448`; A in halves into `[A0big,A1big,A0small,A1small]` `:450-458`; `#else assert(0)` `:459-461`. |
| `MmaComplexTensorOp` primary / general spec | `mma_complex_tensor_op.h:232-541` | public=SDK | `complex<RealElementA/B/C>`; `kThreadCount=32` `:343`; iterators hardcode 32 threads and `PartitionsK=1` `:348-357`, `:366-375`; operand static_asserts require one element per instruction `:445-451`; four real mmas per complex product `:455-530`; `transform` is a no-op `:535-540`. |
| `MmaComplexTensorOp<complex<float>>` | `mma_complex_tensor_op.h:552-847` | public=SDK | 1688 TF32 path; static_assert `InstructionShape == GemmShape<16,8,8>` `:735-736`, A operand 4 / B operand 2 `:738-744`; transform uses `round_half_ulp_trunc_dntz` `:820-821` and `UnpackComplexConvertAndPackForMma` with `MatrixShape<2,2>`/`<2,1>` `:823-841`. |
| `detail::UnpackComplexConvertAndPackForMma` | `mma_complex_tensor_op.h:69-227` | public=SDK | A spec `:89-157` (ColumnMajor source, `kLdm = MmaIterations::kRow * MmaOperandShape::kRow` `:122`); B spec `:160-227` (RowMajor source, `kLdm = MmaIterations::kColumn * MmaOperandShape::kColumn` `:193`); conjugation negates only the imaginary slot `:151`, `:222`. |
| `MmaComplexTensorOpFastF32<complex<float>>` | `mma_complex_tensor_op_fast_f32.h:308-655` | public=SDK | 3x/4x TF32 complex; `kThreadCount=32` `:394`; `ComplexFastF32` `:401-407`; 4x transformed fragments `:433-434`, `:459-460`; same 16x8x8 and 4/2 static_asserts `:499-508`; three complex mmas `:547-551`, optional fourth `:553-554`. |
| `detail::UnpackComplexConvertAndPackForMmaFastF32` | `mma_complex_tensor_op_fast_f32.h:69-268` | public=SDK | A spec `:91-178`; B spec `:181-268`; big/small destination blocks offset by `MmaIterations::kRow*2` `:146-147` and `MmaIterations::kColumn*2` `:236-237`. |
| `MmaGaussianComplexTensorOp<complex<T>>` | `mma_gaussian_complex_tensor_op.h:119-358` | public=SDK | Three-part Gauss trick: `(a.r+a.i)*b.r` `:294-309`, `-a.r*(b.r-b.i)` `:312-327`, `a.i*(b.r+b.i)` `:330-345`; `FragmentC` is 3x `:244-246`; `transform` no-op `:350-357`. |
| `MmaSimt<Shape_,...,Policy_,PartitionsK=1,TransformA=kNone,TransformB=kNone>` | `mma_simt.h:58-258` | public=SDK | SIMT fallback; `ArchTag=arch::Sm50` hardcoded `:114`; `ThreadLayoutA/B` strip `*Interleaved<4>` to row/column `:123-135`; `use_dp4a` requires int8 A and B plus interleaved4 A `:137-140`; `InstructionShape=GemmShape<1,1,use_dp4a?4:1>` `:167`. |
| `MmaSimt::operator()` / `transform` | `mma_simt.h:229-257` | public=SDK | `group_idx=0` is an unused parameter `:233`; conjugate transforms `:237-245`; `transform` is a TODO no-op `:252-257`. |
| `MmaTensorOpWmma<...>` | `mma_tensor_op_wmma.h:67-214` | public=SDK | WMMA path; `OperatorClass=arch::OpClassWmmaTensorOp` `:134`; `kThreadCount=64` `:137`; no `transform()` method; `operator()` loops n outer, m inner and calls `wmma(D[m*kColumn+n], A[m], B[n], C[...])` `:204-212`. |
| `SparseMmaTensorOp<...>` | `mma_sparse_tensor_op.h:69-333` | public=SDK | `Base = MmaTensorOp<...>` `:121-123`; sparse metadata `kSparse` `:153`, `kMetaSizeInBits` `:156`, `kMaxID2` `:159`, `ElementE` `:162-164`, `kInterleaved=2` `:171`, `LayoutE=ColumnMajor` `:174`; `operator()` and `transform()` are entirely `#if 0 //mcTlass not support sparse` `:255`, `:303`, leaving `assert(0)` `:293`, `:330`. |
| `MmaWithReductionTensorOp<Shape_,...,Policy_,bool ReduceKForA_,PartitionsK_=1,...>` | `mma_with_reduction_tensor_op.h:67-445` | public=SDK | fp16/bf16-only `:149-155`, 16x8x16-only `:157-159`, column-major-only `:161-162`; `FragmentReduction = Array<ElementC, kReduceKForA ? Shape::kM/8 : Shape::kN/8>` `:206`; reduction updates `:261-307` (B) and `:310-382` (A). |
| `DefaultMmaWithReductionTensorOp::Type` arity shift | `default_mma_with_reduction_tensor_op.h:79-81`; `mma_with_reduction_tensor_op.h:85-90` | public=SDK | The op declares `bool ReduceKForA_` before `int PartitionsK_` and `bool AccumulatorsInRowMajor`, so the factory's `PartitionsK` binds to `ReduceKForA_`, its `AccumulatorsInRowMajor` binds to `PartitionsK_`, and the op's own `AccumulatorsInRowMajor` stays default-false. The header's preprocessor is also unbalanced (see failure modes). |
| `MmaVoltaTensorOp<...>` | `mma_tensor_op_sm70.h:63-274` | public=SDK | "work in progress" `:35`; `ArchTag=arch::Sm70` hardcoded `:113`; `kThreadCount=32` `:131`; `InterleavedTileShape=GemmShape<32,32,4>` `:134`; static_asserts `:136-138`, `:189-192`; unused/uninitialized `reorder_B_` `:205`; no `transform()`. |
| `MmaPlanarComplex<Operator_,TransformA,TransformB>` | `mma_planar_complex.h:55-174` | public=SDK | Wraps a real warp MMA; planar fragments `:79-99`; four real mmas `:162-172`; see failure modes for the uninitialized imaginary fragments. |
| `MmaPlanarComplex` image planes | `mma_planar_complex.h:134-153`; `tile_iterator_planar_complex.h:213-214` | public=SDK | Byte-identical to CUTLASS 2.10/2.11. `operator()` copies `A_in.real`/`B_in.real` but never assigns `.imag` (`:134-153`); the planar tile iterator's 3-arg load writes `frag.real` twice instead of `frag.imag` (`:213-214`). Inherited, not a MetaX regression. |
| `MacaMmaTensorOp<...>` | `/opt/maca/include/mctlass/gemm/warp/maca_mma_tensor_op.h:112-251` | SDK-only | Type-only shim: iterators A/B/C but only `FragmentB`/`FragmentC` `:198-222`; no `FragmentA`/`TransformedFragmentA`; `void operator()()` with an empty body `:246-250`. |
| `detail::MacaConvertAndPack<...>` | `maca_mma_tensor_op.h:38-100` | SDK-only | Copy of `detail::ConvertAndPack` with the same pair reorder; never called by `MacaMmaTensorOp`. |

### Fragment iterator and elementwise transforms

| Symbol | path:line | Tree | Role |
|---|---|---|---|
| `MmaTensorOpFragmentIterator` primary | `mma_tensor_op_fragment_iterator.h:31-48` | public=SDK | Declared for a `Layout_`; only ColumnMajor and RowMajor are specialized. |
| ColumnMajor spec | `mma_tensor_op_fragment_iterator.h:53-268` | public=SDK | `kThreads=32` `:98`; static_asserts `:101-118`; `Fragment=Array<Element,Shape::kCount/32>` `:147`; `ScaleBiasFragment=Array<ElementCompute,InstructionShape::kM*InstructionShape::kK/32>` `:156`; `load` asserts `output_op.is_source_needed()==false` `:216-217`; second overload applies per-column scale/bias `:239-264`. |
| RowMajor spec | `mma_tensor_op_fragment_iterator.h:272-520` | public=SDK | `kThreads=32` `:317`; tile constants 8x16 `:341-344`; `set_index` exists only here `:441-444`; offset arithmetic `:460-465` and `:495-500`; same beta-zero assert `:450-451`, `:483-484`. |
| `LayernormScaleBiasTransform` | `layernorm_scale_bias_transform.h:66-134` | public (SDK differs) | `MmaElements=2`, 2x2 mma geometry `:71-79`; `transform` `:85-115` has the `fma.rn.f16x2` asm behind `#if 0` `:91`; live branch prints (public `:112`) or comments the print (SDK `:112`) then `assert(0)` `:113`. |
| `SoftmaxScaleBiasTransform` | `softmax_scale_bias_transform.h:66-109` | public=SDK | `__half2`-based: `h2exp(x - norm_sum[0]) * norm_sum[1]` `:87-93`; `operator()` applies it per 2-element operand `:96-108`. |
| `ScaleBiasTileIterator` | `scale_bias_tile_iterator.h:65-80` primary; pitch-linear `:91-347`; RowMajor `:358-566` | public=SDK | Only 32-thread specializations. Pitch-linear `load` uses `arch::ldsm<RowMajor,4>` `:280-281`; `operator--` is `assert(0)` `:232-233`. RowMajor delegates to a pitch-linear Base `:403-408`, calls a `Base::add_tile_offset_negative` the Base does not define `:453-458`, and its 3-arg `load_with_byte_offset` uses `.strided()/.contiguous()` on `MatrixCoord` `:543-553`. Consumers are the fused conv/layernorm kernels only. |

### Conversion and rounding

| Symbol | path:line | Tree | Role |
|---|---|---|---|
| `FloatRoundStyle` | `mctlass/numeric_conversion.h:54-62` | public=SDK | `round_indeterminate`, `round_toward_zero`, `round_to_nearest`, `round_toward_infinity`, `round_toward_neg_infinity`, `round_half_ulp_truncate`, `round_half_ulp_trunc_dntz`; no stochastic mode. |
| `NumericConverter<T,S,Round>` | `numeric_conversion.h:66-87` | public=SDK | Generic `static_cast`; used by every generic array conversion. |
| float->int32/int8 MACA/RNE/RZ | `numeric_conversion.h:95-302` | public=SDK | `__MACA_ARCH__` branches use `__float2int_rn/rz` when `USE_BUILTIN` is defined, otherwise `roundf`/`fmod` logic; host branches use `std::nearbyint` plus saturation for int8. |
| `NumericConverter<half_t,float,...>` | `numeric_conversion.h:334-445` | public=SDK | float<-half `:335-354`; half<-float RNE `:357-376`; half<-float RZ `:379-445` (uses `__float2half_rz` under `USE_BUILTIN && __MACA_ARCH__` `:390-391`, else a bit-level truncating path; the comment at `:393` says nearest-even but no round bit is added). |
| `NumericConverter<bfloat16_t,float,...>` | `numeric_conversion.h:453-539` | public=SDK | RNE via `static_cast<bfloat16_t>` `:473-488`; `round_half_ulp_truncate` adds `0x8000` then truncates `:490-518`; RZ truncates `:520-539`. |
| `NumericConverter<tfloat32_t,float,...>` | `numeric_conversion.h:547-671` | public=SDK | RNE bit-level at bit 13 `:567-611`; half-ulp-truncate `:613-628`; `round_half_ulp_trunc_dntz` computes `d = s & 0xff800000; z = d/(1<<11)+s` `:632-653`; RZ masks `0xffffe000` `:655-671`. |
| `NumericConverterFastF32<RoundBig,RoundSmall>` | `numeric_conversion.h:678-714` | public=SDK | Returns `Array<tfloat32_t,2>`; `result[0]=convert_big(source)`, `result[1]=convert_small(source - float(result[0]))` `:694-707`. |
| `NumericArrayConverter<T,S,N,Round,Transform>` | `numeric_conversion.h:756-1048` | public=SDK | Element-wise `:773-795`; same-type fast path `:798-827`; half pair `:833-890`; half N `:895-973`; SDK-only bf16 vector paths under `__MACA_ARCH__` `:978-1050`. |
| int8/int4 packed converters | `numeric_conversion.h:1055-1496` | public=SDK | Guarded by `__MACA_ARCH__ && __CUDACC_VER_MAJOR__ > 10` `:1055-1057`; inside, the int8/int32 packed paths contain `printf` plus an uninitialized `out` `:1105-1107`, `:1230-1232`, and int4 is entirely `#if 0 //mcTlass not support int4b_t` `:1350-1496`. |
| `FastNumericArrayConverter` | `numeric_conversion.h:1503-1649` | public=SDK | Approximate fast paths; float<-int magic constant `:1535`; int8<-float uses `__byte_perm`/`__byte_perm_maca` `:1586-1613`. |
| `PreferredRoundingMode<T,S>` | `numeric_conversion.h:1653-1663` | public=SDK | Default `round_to_nearest` `:1655-1657`; `PreferredRoundingMode<tfloat32_t,float>` is `round_half_ulp_truncate` `:1660-1663`. |
| `NumericArrayConverter<half_t,int8_t,N>` | `/opt/maca/include/mctlass/numeric_conversion.h:1050-1075` | SDK-only | Converts each int8 through `__half(...)`; absent from the public snapshot. |
| `maca_bfloat16` array converters | `/opt/maca/include/mctlass/numeric_conversion.h:1679-1740` | SDK-only | `CVT_F32X2_TO_BF16X2` `:1679-1683`; `__MACA_ARCH__ == 1000` byte-perm path `:1697-1701`; `1500/1600` use `__builtin_mxc_cvt_f32tobf16` `:1707-1710`; N=2 uses `_fast` `:1734`. |
| `functional.h` scalar/array functors | `mctlass/functional.h:50-2248` | public=SDK (SDK adds functors) | `absolute_value_op` `:50-56`, `plus` `:58-65`, `minus` `:67-74`, `multiplies` `:76-83`, `divides` `:187-194`, `negate` `:197-203`, `conjugate` `:313-319`, `conjugate<complex<T>>` `:472-478`, `conjugate<Array<T,N>>` `:480-494`, array `negate` `:873-889`, array `multiply_add` `:891-936`, half_t array `plus` `:994-1093`, half_t array `negate` `:1410-1441`, bfloat16_t array `multiply_add` `:2039-2248`. Scalar `multiply_add` is `C(a)*C(b)+c`, not an FMA (`:275-282`). SDK adds `relu_backward` `:259`, `maca_multiplies` `:2292`, `maca_multiply_add` `:2302`, and `__builtin_mxc_pk_fma_f32` specializations `:2472-3080`. |
| `numeric_types.h` | `mctlass/numeric_types.h:44-94` | public (SDK differs) | `sizeof_bits` `:44-47`, `bin1_t` `:56`, `v4i` `:82` (`using` in SDK, `typedef` in public), includes half/bfloat16/tfloat32 `:90-94`; SDK additionally includes `float8.h` at `:95`. |
| `half_t::convert(float)` | `mctlass/half.h:212-216` | public/SDK (logic same; SDK adds fp8 ctors) | Under `__MACA_ARCH__` returns `half_t(__float2half(flt))`; constructor at `:393-395` calls it. |
| `bfloat16_t::convert(float)` / `bfloat16_t(float)` | `mctlass/bfloat16.h:77-79`, `:246-283` | public (SDK differs at `:156` only) | `convert` uses `__float2bfloat16` on MACA; the explicit constructor implements a software RNE bit path (its `cvt.rn.bf16.f32` asm is `#if 0` `:251-252`). |
| FP8 types and conversions | `/opt/maca/include/mctlass/float8.h` | SDK-only | `MACA_FP8_ENABLED` and `MACA_PTX_FP8_CVT_ENABLED` are both defined inside `#if 0` `:39-46`, so `from_float`/`from_half`/`to_float` use the software satfinite RNE path `:388-440`; `float8_base::convert_float_to_fp8` `:195-298` saturates to `FP8_MAX_FLT` (E4M3 `0x7e`, E5M2 `0x7b`) and maps NaN to `0x7f` `:212-231`. The public snapshot has no `float8.h`. |

## Vendored trees: FlashMLA @ b246af19, flashattn @ 8f27984, McFlashInfer @ 4d23f89

The deep3 A3 pass reports the vendor copies of this directory code-identical
across FlashMLA (`b246af19465084b1a97d4de480c3ea0c1b356e4c`), flashattn
(`8f279843ce18cb5c1c9e695267e28060d0b6273c`) and McFlashInfer over the 80
`gemm/{thread,threadblock,warp}` files: flashattn == McFlashInfer in 80/80, of
which 79/80 are sha256-identical (the one difference,
`warp/mma_tensor_op_tile_iterator.h`, is two author comments), and FlashMLA
differs only by comment deletions in 11 files.
Public 2.20.2 differs in 30 files and lacks `default_ell_mma.h`,
`ell_mma_multistage.h`, `ell_mma_pipelined.h`, `index_remat.h` and
`threadblock_swizzle_streamk.h`. Locators below are
`csrc/mctlass/include/mctlass/gemm/warp/...` in the named tree; they do not
match public 3d125cdd or SDK 3.8.2.6.

| Symbol | Vendor locator | Delta at the pin |
|---|---|---|
| `WarpSize` | flashmla `mma.h:50-51` | 64; the 32 assignment is commented at `:50` |
| `NumThreadsPerWarp` | flashmla `mctlass.h:202-204` | 64; `NumThreadsPerHalfWarp` is 32 |
| `MmaTensorOp` | flashmla `mma_tensor_op.h:215` | `kThreadCount=32`; operator is generic `#if 0` `:297` + MACA serpentine `:330-363` + `assert(0)` `:363`; transform `#if 0` `:382` / MACA `:400-418` |
| `DefaultMmaTensorOp` | flashmla `default_mma_tensor_op.h:101` | `arch::Mma<InstructionShape_, 32, ...>` |
| `DefaultMmaWithReductionTensorOp` | flashmla `default_mma_with_reduction_tensor_op.h:74` | `arch::Mma<..., 32, ...>` while `WarpSize` is 64 |
| `MmaTensorOpFastF32` | flashattn `mma_tensor_op_fast_f32.h` | 471 lines; `kThreadCount=32` `:251`; hard-coded k3xTF32 `:260-266`; ceil-divided `MmaIterations` `:329-332`; k4 branch dead `:372-373`; A two half-fragments vs B one pair `:445-458`; MACA-only bodies `:385-422`, `:433-461`; IteratorB `OpDelta::kRow` `:300` |
| `MmaGaussianComplexTensorOp` | flashattn `mma_gaussian_complex_tensor_op.h` | 643 lines; class heads `:119`, `:384`; `kThreadCount=32` `:178`, `:444`; three-part Gauss math; `transform()` no-op `:351-356`, `:628-632`; reached from `default_mma_complex_tensor_op.h:183-200` |
| `SparseMmaTensorOp` | flashmla `mma_sparse_tensor_op.h` | `operator()`/`transform()` behind `#if 0 //mcTlass not support sparse` `:255`, `:303`; `assert(0)` `:293`, `:330` |
| `MmaWithReductionTensorOp` | flashattn `mma_with_reduction_tensor_op.h` | 453 lines; `kThreadCount=32` `:142`; unbalanced preprocessor: 4 `#if` vs 6 `#endif`, depth -1 at `:382` (final -2), with `#endif` `:307`, `:382`; `#else`/`#endif` `:386`/`:388`; second block `:406-443`; same dead k-reduction chain |
| `MmaPlanarComplex` | flashmla `mma_planar_complex.h:135-152` | never reads `A_in.imag`/`B_in.imag`; self-assignments `:141`, `:152` |
| `tile_iterator_planar_complex` | flashmla `:213-214` | pointer-offset overload writes `frag.real` twice; imag never loaded |
| `LayernormScaleBiasTransform` | flashmla `layernorm_scale_bias_transform.h:90-112` | asm `#if 0` `:91`; live branch prints `:111` and `assert(0)` `:112` |
| `MmaTensorOpFragmentIterator` | flashattn `mma_tensor_op_fragment_iterator.h` | A3 reports no referrer in the tree; asserts when `output_op.is_source_needed()` `:216-217`, `:242-243`, `:450-451`, `:483-484` |
| `MmaSimtTileIterator` | flashmla `mma_simt_tile_iterator.h` | store loops use nonexistent `Iterations::kM/kN` `:263-267`, `:727-731`, `:978-982` |

### McFlashInfer `3rdparty/mcTlass` @ 4d23f89

Third lineage (92-file device+kernel slice: 21 identical / 51 changed / 20 added
vs public+SDK). On the warp side `WarpSize` stays 64 (`gemm/warp/mma.h:49-51`),
but the epilogue thread maps remain 32-lane: `kWarpSize=32` and
`kThreads = WarpCount::kCount * kWarpSize`
(`epilogue/threadblock/default_thread_map_tensor_op.h:74, :88`);
`kBlockThreads = 64 * WarpCount::kCount` with shfl-by-32 redistribution under
`if (__lane_id() < 32)` (`epilogue/threadblock/epilogue.h:181, :436-469`);
`kThreads` is defined at `predicated_tile_iterator.h:93`, and the store guard
`threadIdx.x < kThreads` is at `:456`. Treat the policy target as mixed-warp;
runtime semantics are unverified. Locators:
McFlashInfer `3rdparty/mcTlass` @ `4d23f89`.

## Mechanism

### Two-layer contract

`MmaTensorOpPolicy` only aliases `Operator`, `OpDelta` and `MmaShape`. Every
default factory builds that policy with an `arch::Mma` whose second template
argument is the literal `32` and whose operand instruction layouts are forced to
A row-major / B column-major / C row-major, regardless of the `LayoutA`/`LayoutB`
passed to the factory. Those factory layouts are shared-memory layouts consumed
by the tile iterators, not the instruction layouts.

`MmaTensorOp` then derives `IteratorA` from
`MatrixShape<Shape::kM, Shape::kK>` and `IteratorB` from
`MatrixShape<Shape::kK, Shape::kN>` with the instruction sub-shape and
`Policy::OpDelta::kRow`; `FragmentA`/`FragmentB` are the iterators' fragments and
`FragmentC` comes from `MmaTensorOpAccumulatorTileIterator`. `MmaIterations` is
`ceil(Shape::kM / instruction::kM) x ceil(Shape::kN / instruction::kN)`
(`:262-265`); unlike the complex and WMMA classes there is no static_assert that
the warp tile is an exact multiple.

`operator()` first executes `D = C`, then walks the instruction grid. The CUTLASS
"reuse Rb" order is compiled out (`#if 0` at `:302`); the compiled MACA order is
m outer / n inner with a serpentine `n_serpentine = (m % 2) ? kColumn-1-n : n`
(`:344-365`). The six `frontHalf*`/`laterHalf*` methods repeat the same pattern
over half of the row or column iterations and are designed to be called
sequentially with the accumulator passed as both `D` and `C` (all call sites in
`gemm/threadblock/mma_multistage.h:2597-2637` do this), so that `D=C` is a
self-assignment and each call accumulates into its quadrant.

`transform` is the conversion boundary. Both `kRoundA` and `kRoundB` come from
`PreferredRoundingMode` (`:691-696`), so fp16/bf16 source fragments use
`round_to_nearest` and a float source feeding a `tfloat32_t` instruction uses
`round_half_ulp_truncate`. In the compiled MACA branch, B is converted in one
`NumericArrayConverter<ArchElementB, ElementB, FragmentB::kElements, kRoundB>`
call, while A is split into two equal halves, each converted by
`ConvertAndPack<ArchElementA, ElementA, FragmentA::kElements/2, kRoundA>`
(`:716-732`). For float->fp16 and float->bf16 the `ConvertAndPack`
specializations permute adjacent pairs; the same-type specialization is a pure
copy. That asymmetry is intentional for the 16816 fragment order but means a
same-type bf16/fp16 path performs no reorder at all.

### FastF32

`MmaTensorOpFastF32` is a float-only partial specialization. Its
`TransformedFragmentA/B` are twice the base fragment, split into a big and a small
`tfloat32_t` copy. `transform` builds `dst_B = [B_big, B_small]` and
`dst_A = [A0_big, A1_big, A0_small, A1_small]` (`:445-458`), matching
`AccessTypeFragmentA/B` whose `kBigIndex=0`/`kSmallIndex=1` select the two
halves. `operator()` then issues `small_A*big_B`, `big_A*small_B`,
`big_A*big_B` and, only for `k4xTF32`, `small_A*small_B` (`:366-373`). The
default is `k3xTF32` with big parts rounded toward zero and small parts
half-ulp-truncated (`:260-266`). `MmaComplexTensorOpFastF32` applies the same
three-term decomposition to each of the four real complex products
(`mma_complex_tensor_op_fast_f32.h:547-554`).

### Complex and Gaussian complex

The general `MmaComplexTensorOp<complex<RealElement>>` does not convert
fragments: `TransformedFragmentA/B` are the same types as `FragmentA/B`
(`mma_complex_tensor_op.h:362-363`, `:380-381`) and `transform` is a no-op
(`:535-540`). `operator()` unpacks `A[m].real()/imag()` and `B[n].real()/imag()`
into one-element instruction operands and performs four real mmas per complex
product: real*real, real*imag, imag*imag (sign-adjusted), imag*real
(`:455-530`). This is why the class static_asserts that the arch instruction
operand holds exactly one element (`:445-451`) - a condition met by the 16x8x8
TF32/double instruction, not by the 16x8x16 fp16/bf16 operand (4 or 8 elements).

The `complex<float>` specialization is the usable TF32 path. It requires
`ArchMmaOperator::Shape == GemmShape<16,8,8>`, an A operand of 4 elements and a B
operand of 2 (`:735-744`), and its transform uses
`UnpackComplexConvertAndPackForMma` with `round_half_ulp_trunc_dntz`
(`:820-841`). The unpacker lays the converted real part at `dest[i]` and the
conjugated-or-not imaginary part at `dest[i + MmaIterations::kRow]` for A
(`:150-151`), and at `dest[i + MmaIterations::kColumn]` for B (`:221-222`).

`MmaGaussianComplexTensorOp` trades one multiply for the Gauss identity:
part1 `(a.r+a.i)*b.r`, part2 `-a.r*(b.r-b.i)`, part3 `a.i*(b.r+b.i)`, with the
accumulator fragment three times the real fragment (`:244-246`). Its transform is
also a no-op (`:350-357`).

### SIMT, WMMA, Volta, sparse, reduction, planar

`MmaSimt` delegates the arithmetic to `thread::Mma` built from
`GemmShape<Shape::kM/Policy::WarpShape::kRow, Shape::kN/Policy::WarpShape::kColumn,
Policy::LaneMmaShape::kK>`. Complex conjugates are applied to the input fragments
by `conjugate<FragmentA/B>` before the call (`:237-245`). `transform` is a TODO
that copies the fragments (`:252-257`), so any type change must have been done by
the iterators. `group_idx` is accepted and ignored (`:233`).

`MmaTensorOpWmma` uses WMMA-native fragments directly and therefore has no
`transform()`. It requires `Shape::kM/kN` to be a multiple of the WMMA operator
shape (static_assert `:170-173`), and its thread count is 64 (`:137`), unlike the
32 used by the tensor-op path.

`MmaVoltaTensorOp` iterates a 32x32x4 interleaved tile and a per-instruction mma
grid, with a column-major serpentine that reverses both inner and outer rows on
odd `op_col` (`:240-272`). It has no `transform()` and no MACA guard.

`SparseMmaTensorOp` composes the dense `MmaTensorOp` for B and C, builds a sparse
A iterator over `Shape::kK / kSparse`, and adds `IteratorE` over a ColumnMajor
metadata tile (`:179-219`). Both live methods are behind
`#if 0 //mcTlass not support sparse`, so the class can be named and have its
types inspected, but calling it always hits `assert(0)`.

`MmaWithReductionTensorOp` is a single-instruction-shape (16x8x16) fp16/bf16
column-major tensor op that also accumulates a per-row or per-column sum of the
multiplier operand into `FragmentReduction`. The `kReduceKForA` flag selects
whether A rows (`Shape::kM/8`) or B columns (`Shape::kN/8`) are reduced
(`:206`), and the reduction is updated inside the n loop (`:261-307`,
`:310-382`). The live `#if 1` branches use C++ `float(...)` casts; the inline
PTX `cvt.f32.f16`/bf16 bit tricks below `#else` are compiled out.

`MmaPlanarComplex` is a wrapper around a real warp MMA: it stores real and
imaginary planes in `ArrayPlanarComplex` fragments and calls the real operator
four times (`:162-172`), once per real/imag cross term.

### Fragment iterator

`MmaTensorOpFragmentIterator` re-reads a warp accumulator as the multiplicand
fragment of a following warp MMA. It is a random-access iterator over
`Shape::kCount/kThreads`-element fragments, with
`kIterations = AccumulatorShape::kCount / Shape::kCount` (`:117`, `:336`).
`load` asserts that the output op does not need the source (`assert(0)` when
`is_source_needed()`), clears the destination, and copies either the raw
accumulator access or `output_op(accumulator, scale, bias)` (`:214-264`,
`:448-518`). The `KBlocksColumn_` template parameter and the
`is_residual_tile_`/`kResidualIndex` bookkeeping implement "residual tile first"
K-block ordering (`:132-137`, `:190-196`). The row-major specialization has a
`set_index` method; the column-major one does not.

## Invariants

1. `MmaTensorOpPolicy::Operator` must expose `Shape`, `Operator`, `ArchTag`,
   `ElementA/B/C`, `FragmentA/B/C` and an `operator()` with the arch MMA
   signature. `MmaTensorOp` itself only adds `OperatorClass=OpClassTensorOp`.
2. `Shape_` must equal the warp tile used by the CTA policy; `PartitionsK_`,
   `PartitionsM_`, `PartitionsN_` must match the threadblock partition counts.
   `MmaTensorOp` does not static_assert divisibility; the tile iterators and the
   CTA core do.
3. `MmaTensorOp::operator()` assigns `D=C` first. A single call is safe
   out-of-place in the usual `D = C + A*B` sense, but the six
   `frontHalf*`/`laterHalf*` methods must be called sequentially with `D` and `C`
   aliased; with distinct buffers each call restarts `D` from `C` and silently
   discards earlier partial results.
4. `FragmentA/B` are iterator-defined; `TransformedFragmentA/B` have the same
   element count as `FragmentA/B` in `MmaTensorOp`, twice in
   `MmaTensorOpFastF32`, four times in `MmaComplexTensorOpFastF32`, and
   `FragmentC` is three times the real fragment in
   `MmaGaussianComplexTensorOp`. Code that reinterprets one as the other must use
   the exact chunking in `transform`.
5. A float->fp16/bf16 A fragment is pair-permuted inside each half; B is not.
   Same-type conversion performs no permutation. Mixing an iterator built for
   one convention with a transform built for the other produces wrong results
   with no diagnostic.
6. `MmaComplexTensorOp<complex<float>>` and
   `MmaComplexTensorOpFastF32<complex<float>>` only accept a 16x8x8 arch
   instruction with four A elements and two B elements. Any other instruction
   shape stops compilation at the static_assert.
7. `MmaWithReductionTensorOp` only accepts half_t/bfloat16_t A and B, a
   16x8x16 instruction, and `AccumulatorsInRowMajor == false`.
8. `MmaTensorOpWmma` requires WMMA-enabled compilation and warp shapes that are
   exact multiples of the WMMA shape; it uses 64 threads, not 32.
9. The fragment iterator is only valid for ColumnMajor and RowMajor accumulator
   layouts; any other `Layout_` is an incomplete specialization.
10. `PreferredRoundingMode` is the only rounding selector used by
    `MmaTensorOp::transform`; it maps `tfloat32_t`/float to
    `round_half_ulp_truncate` and every other pair to `round_to_nearest`. There
    is no call-site override in the default factories.
11. The elementwise half functors (`plus`, `minus`, `multiplies`, `negate`,
    `multiply_add`, ...) use `__half2` paths only under
    `USE_BUILTIN && __MACA_ARCH__`; otherwise they run scalar loops. The
    `__half2` intrinsics themselves (`__hadd2`, `__hneg2`, `h2exp`, `__hsub2`,
    `__hmul2`) are declared by the MACA `maca_fp16.h` common header.
12. FP8 conversion is SDK-only and software-emulated. The public snapshot has no
    `float8.h`; in the SDK the FP8 PTX helpers are disabled by `#if 0`, so
    `float_e4m3_t`/`float_e5m2_t` construction always runs the satfinite RNE
    software path.
13. The complex warp classes are single-K-partition: both
    `MmaComplexTensorOp` specializations hardcode `IteratorA/B` to 32 threads
    and `PartitionsK=1` (`mma_complex_tensor_op.h:348-357`, `:366-375`,
    `:640-649`, `:659-668`) and expose no `kPartitionsK`. `MmaSimt` likewise
    exposes no `kThreadCount`/`kPartitionsK`; only `MmaTensorOp`,
    `MmaTensorOpFastF32`, `MmaTensorOpWmma`, `SparseMmaTensorOp` and
    `MmaWithReductionTensorOp` publish `kPartitionsK`.
14. `PartitionsM_` (A) and `PartitionsN_` (B) are passed as the ninth template
    argument of each multiplicand iterator, after `PartitionsK_`
    (`mma_tensor_op.h:228-244`); the iterator template has no tenth parameter.
    Only the Maca 9-argument crosswise class and the precompute-backed wrappers
    pattern-match that argument; every other specialization forces 1, so a
    non-default M/N with an unmatched layout is an incomplete-type compile
    error.
15. The fragment ABI is iterator-defined, not policy-defined.
    `MmaTensorOpPolicy` only aliases `Operator`, `OpDelta` and `MmaShape`
    (`mma_tensor_op_policy.h:50-59`); swapping policies with the same operator
    does not change fragment order or size.
16. Public and SDK locators are not interchangeable for the Maca route:
    `default_mma.h:386-421` is `tfloat32_t` in public and `double` in the SDK,
    and `mma_tensor_op_tile_precompute_iterator.h:3376` is in the +512 SDK-shift
    region, not the +916 region (see `api-mctlass-warp-mma`).

## Failure modes

| Path | Behaviour |
|---|---|
| `mma_with_reduction_tensor_op.h` | Preprocessor-invalid: 4 `#if` vs 6 `#endif`, depth -1 at `:382` (final -2). `#if 1` at `:262` is closed by `:306`; `:307` closes the `#if 0` opened at `:244`; the second block's `#endif` at `:382` and the `#else`/`#endif` at `:386`/`:388` are then unmatched. `g++ -E` on a copy with includes stripped reports `#endif without #if` and `#else without #if`. Any TU including `default_mma_core_with_reduction.h` or `default_gemm_with_k_reduction.h` fails preprocessing, in both trees. |
| `DefaultMmaWithReductionTensorOp::Type` | Arity mismatch: `MmaWithReductionTensorOp<..., Policy, PartitionsK, AccumulatorsInRowMajor>` (`default_mma_with_reduction_tensor_op.h:79-81`) binds the factory's `int PartitionsK` to `bool ReduceKForA_` and its `bool AccumulatorsInRowMajor` to `int PartitionsK_`, leaving the op's `AccumulatorsInRowMajor` at its default. The intended arguments are shifted by one; the header cannot compile anyway. |
| `SparseMmaTensorOp::operator()` / `transform()` | Always `assert(0)`: `#if 0 //mcTlass not support sparse` at `mma_sparse_tensor_op.h:255` and `:303`, with only `assert(0)` in the `#else` (`:293`, `:330`). Constructing the type is fine; calling it aborts. |
| `LayernormScaleBiasTransform::transform` | On MACA the `fma.rn.f16x2` asm is disabled (`#if 0` `layernorm_scale_bias_transform.h:91`); the live branch prints (public `:112`) or skips the print (SDK) and calls `assert(0)` `:113`. Any use of the layernorm mainloop fusion aborts. |
| `MmaPlanarComplex::operator()` | `frag_A.real`/`frag_B.real` are copied but the imaginary arrays are never loaded from `A_in`/`B_in`: the conjugate branch negates the default-constructed `frag_A.imag` (`mma_planar_complex.h:137-139`, `:147-149`), the non-conjugate branch self-assigns it (`:140-142`, `:150-152`). `ArrayPlanarComplex()` (`array_planar_complex.h:71`) does nothing, and `Array`'s explicit default/copy constructors are compiled out (`array.h:352-363`), so the implicitly default-constructed storage is not initialized and results depend on stack garbage. The planar tile iterator's 3-arg load also writes both planes into `frag.real` (`tile_iterator_planar_complex.h:213-214`), so the imag plane is never loaded by that overload. |
| `MmaTensorOpFastF32::operator()` 4x term | The fourth `smallA*smallB` call (`mma_tensor_op_fast_f32.h:372-373`) tests `MmaFastF32::kPrecision`, which the class fixes to `k3xTF32` at `:260-266`. There is no template or factory path to `k4xTF32`; the branch is dead in this class. |
| Complex accumulator load/store asymmetry | The planar complex accumulator loads at `(mma_m*KM*OpDelta + row*kRowsPerTile, mma_n*kN*OpDelta + col)` (`mma_complex_tensor_op_tile_iterator_sm80.h:1032-1039`) and stores at a different map (`:1106-1124`); the Gaussian iterator does the same (`mma_gaussian_complex_tensor_op_tile_iterator_sm80.h:269-271` versus `:342-344`). Loading C and storing D through the same iterator is not a round trip; the warp classes use the `D=C` register path, but nothing enforces that. |
| Complex FastBF16/FastF16 rounding | `MmaComplexTensorOp<complex<float>>::transform` requests `round_half_ulp_trunc_dntz` (`mma_complex_tensor_op.h:820-821`), which exists only for `tfloat32_t` (`numeric_conversion.h:633`); half/bf16 fall back to the generic `static_cast` converter (`numeric_conversion.h:66-87`). The BF16 16x8x8 arch operator is also a `#if 0`/`MCTLASS_NOT_IMPLEMENTED` stub (`arch/mma_sm80.h:107`, `:128`). |
| Public diagnostics in SDK builds | Seven `printf` diagnostics in `mma_tensor_op_tile_iterator.h` are commented out in the SDK (public `:6095`, `:6325`, `:6336`, `:7818`, `:8114`, `:8378`, `:8615`); the complex tile iterator's `:941`/`:1115` prints and the layernorm `:112` print are also comments in the SDK. An unsupported-shape fallback that prints in public continues silently in an SDK build. |
| `MacaMmaTensorOp` | SDK-only shim with no `FragmentA`/`TransformedFragmentA` aliases and `void operator()()` with an empty body (`maca_mma_tensor_op.h:246-250`). It cannot satisfy the warp fragment contract. `MacaDefaultMmaCore` uses it only as a type in `MmaPolicy` (`maca_default_mma_core.h:160-163`); the MACA math in that lineage is emitted at threadblock level (for example `__builtin_mxc_mma_16x16x16bf16` in `maca_mma_multistage_w8a16_tn_16x64x128.h:172`). |
| `MmaVoltaTensorOp` | No `transform()`, an uninitialized `bool reorder_B_` member (`:205`), and `ArchTag=arch::Sm70`; the file is marked work-in-progress (`:35`). Instantiating it on MACA reaches `arch/mma_sm70.h`, whose PTX `mma.sync` asm is guarded by an always-defined `MCTLASS_ARCH_MMA_SM70_ENABLED` (`arch/mma_sm70.h:53`, `:114`). Header-read only; not compiled in this review. |
| `MmaTensorOpWmma` / `DefaultMmaTensorOpWmma` | Entire files are behind `MCTLASS_ARCH_WMMA_ENABLED`. On MACA the macro is defined by `arch/wmma.h:44` under `__MACA_ARCH__` and the arch path uses `mxmaca::wmma`, so this is not an NVIDIA-only dead file, but it was not run or compiled here. |
| `MmaSimt::transform` | No-op TODO (`mma_simt.h:252-257`); it cannot convert types. `group_idx` is dead (`:233`). |
| `MmaComplexTensorOp` general spec | `transform` is a no-op (`:535-540`) and the operand static_assert requires one element per instruction (`:445-451`); `MmaGaussianComplexTensorOp` has the same one-element requirement (`mma_gaussian_complex_tensor_op.h:281-287`). complex<half_t>/complex<bfloat16_t> instantiations therefore stop at the static_assert; only a one-element-per-instruction operator is usable through the general spec, while complex<float> uses the dedicated 16x8x8 specialization. |
| `DefaultMmaTensorOp` unsupported combinations | Primary template is declared at `default_mma_tensor_op.h:74` and never defined; a type/shape/layout/operator combination not matched by the generic or sm80 specializations is an incomplete type. |
| `NumericArrayConverter<int8_t,int,...>` packed paths | Guarded by `__MACA_ARCH__ && __CUDACC_VER_MAJOR__ > 10` (`numeric_conversion.h:1055-1057`). `mxcc -dM -E` does not predefine `__CUDACC_VER_MAJOR__`, so the broken bodies (`printf` plus uninitialized `out` at `:1105-1107`, `:1138-1139`) are normally excluded. If a compatibility build defines the macro, these paths return uninitialized data. |
| `bfloat16_t::convert(int)` | Public tree calls `__1int2bfloat16_rn` (`bfloat16.h:156`), which the MACA common headers do not define; the SDK changed it to `__int2bfloat16_rn`. The call sits behind `USE_BUILTIN && __MACA_ARCH__`; with `USE_BUILTIN` undefined both trees take `convert(float(n))`, so the public typo is latent. |
| FP8 asm | `MACA_FP8_ENABLED` and `MACA_PTX_FP8_CVT_ENABLED` are defined inside `#if 0` in `float8.h:39-46`; all `cvt.rn.satfinite.*` asm and the `__nv_fp8_*` constructors are therefore compiled out, leaving software conversion only. |

## MACA vs public/CUTLASS boundary

- Lineage baseline: 17/17 of the s03 warp files are byte-identical between
  public 2.20.2 and SDK 2.10.0. After normalizing `cutlass` -> `mctlass`,
  10/17 are byte-identical to NVIDIA CUTLASS v2.10.0; only seven carry MetaX
  deltas: `default_mma_tensor_op.h` (adds `PartitionsM/N`),
  `default_mma_tensor_op_sm80.h` (float operands plus an added tf32 spec),
  `mma_simt_tile_iterator.h` (two `#if 0` vector loads flipped to `#if 1`),
  `mma_tensor_op_tile_iterator_sm70.h` (two arch guards),
  `mma_tensor_op_tile_iterator_sm80.h` (lane remaps, new int8/tf32 specs,
  64-thread half wrappers), `mma_tensor_op_tile_iterator_wmma.h` (32->64
  threads, `nvcuda`->`mxmaca`) and `mma_with_reduction_tensor_op.h` (added
  unmatched `#endif`s). Defects in the ten unchanged files are inherited
  upstream, not MetaX regressions.
- The CUTLASS visitation order and the CUTLASS A/B conversion split in
  `MmaTensorOp` are both compiled out (`#if 0` at `mma_tensor_op.h:302` and
  `:698`); only the `__MACA_ARCH__` branches are live. On a non-MACA compiler the
  bodies degrade to `assert(0)`.
- Every `arch::Mma`-based default factory hardcodes `32` as the arch thread
  count and `MatrixShape<1,1>` as `OpDelta`, while `warp::WarpSize` returns `64`
  (`mma.h:51`) for CTA thread-count arithmetic. `DefaultMmaTensorOpWmma` builds
  `arch::Wmma` instead and `MmaTensorOpWmma` uses 64 threads
  (`mma_tensor_op_wmma.h:137`). The 32-lane fragment sizes and the 64-thread
  hardware wave must not be conflated.
- The SDK adds a separate Maca track: `MacaMmaTensorOp` (type-only shim),
  `MacaDefaultMmaTensorOp`, and `MacaDefaultMmaCore`. The classic `DefaultMmaCore`
  path (`default_mma_core_sm80.h`) still selects the public `DefaultMmaTensorOp`
  and therefore the working `MmaTensorOp` MACA branch; the Maca track is used by
  the `maca_default_*` kernels, and `frontend_op` headers include that kernel
  family. Both tracks exist in 3.8.2.6. Which kernels instantiate which is
  covered by `api-mctlass-arch-mma` and `api-mctlass-threadblock-mma`.
  Public 2.20.2 has no `maca_*` file, so its only route is the classic one:
  live Maca cores in `default_mma_core_sm80.h` (e.g. `:3870-3975`, with the
  `DefaultMmaTensorOp` instantiation at `:3968`) build Maca Smem layouts and
  select the public `MmaTensorOp`. The copies inside `#if 0` `:1338-1468` and
  `:3978-4106` are dead.
- The arch operators selected by some warp defaults are not all implemented on
  MACA. `arch::Mma<GemmShape<16,8,8>, 32, bfloat16_t, ...>` is a
  `MCTLASS_NOT_IMPLEMENTED()` stub (`arch/mma_sm80.h:128`), and
  `MCTLASS_NOT_IMPLEMENTED()` expands to `assert(0)` (`mctlass.h:55-65`), so with
  `NDEBUG` the stub writes nothing. The fp16 16x8x8 path is implemented through
  `__builtin_mxc_mma_16x16x16f16` (`arch/mma_sm75.h:196-200`), and the tf32
  16x8x8 path through `__builtin_mxc_mma_16x16x8tf32` (`arch/mma_sm80.h:264`).
  Header-read only; no GPU validation in this review.
- FP8 types and the `maca_bfloat16` array converters are SDK-only. The public
  snapshot's `numeric_types.h` does not include `float8.h`; the SDK's does
  (`numeric_types.h:95`), and SDK `half.h:393-402` adds explicit
  `float_e4m3_t`/`float_e5m2_t` constructors.
- `mma_sm80.h`'s comments inherited from CUTLASS still say "uses TF32
  internally" for the float/`OpMultiplyAdd` specialization
  (`default_mma_tensor_op_sm80.h:140-181`), but that spec passes `float` as the
  arch element type and the MACA arch operator is a native 16x16x4 f32 builtin;
  the warp layer performs no TF32 rounding for that specialization.

## Evidence locators

- Public snapshot root:
  `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/gemm/warp/`
  at `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` (branch 2.20.2).
- SDK root: `/opt/maca/include/mctlass/gemm/warp/` (MCTLASS 2.10.0, MACA 3.8.2.6).
- Byte comparison for this revision: of the 17 warp headers re-read, 14 are
  byte-identical to the SDK. Three differ: `layernorm_scale_bias_transform.h`
  (whitespace; SDK comments the `:112` printf, `assert(0)` at `:113` remains),
  `mma_complex_tensor_op_tile_iterator_sm80.h` (whitespace; SDK comments the
  `:941` and `:1115` printfs) and `mma_tensor_op_tile_precompute_iterator.h`
  (SDK-only 64-bit precompute classes; public 4,959 vs SDK 5,875 content
  lines). The wider s03 warp set is 17/17 identical and 10/17 byte-identical
  to NVIDIA CUTLASS v2.10.0 after renaming; see `api-mctlass-warp-mma` for the
  seven MetaX deltas.
- Reduction preprocessor failure: `mma_with_reduction_tensor_op.h:244`, `:262`,
  `:306-307`, `:311`, `:321`, `:381-382`, `:386-388`; reproduced with
  `g++ -E` on a copy with `#include` lines removed.
- `MacaMmaTensorOp` empty operator: `/opt/maca/.../maca_mma_tensor_op.h:246-250`;
  no `FragmentA` string occurs in the whole file (verified by grep).
- MACA real MMA builtin:
  `/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage/maca_mma_multistage_w8a16_tn_16x64x128.h:172`.
- `MacaDefaultMmaCore` selection: `/opt/maca/include/mctlass/gemm/threadblock/maca_default_mma_core.h:160-163`.
- Uninitialized planar fragments: `mma_planar_complex.h:135-152`,
  `array_planar_complex.h:71`, `array.h:354`.
- `sdk-maca-3-8-2-6` (installed-header manifest and environment),
  `repo-mctlass-readme-mx` (lineage), `repo-flashmla-kernel-traits`
  (64-thread consumer layout).
- Vendored roots: `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/mctlass/include/mctlass/gemm/warp/`
  @ `b246af19`; `/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/mctlass/include/mctlass/gemm/warp/`
  @ `8f27984`; `/mnt2/kezengxiang/inference/kerenl/McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm/warp/`
  @ `4d23f89`.

## Verbatim anchor

`/opt/maca/include/mctlass/gemm/warp/maca_mma_tensor_op.h:245-250`:

```cpp
  /// Performs a warp-level matrix multiply-accumulate operation
  MCTLASS_DEVICE
  void operator()(
  ) const {

  }
```

## Related

`api-mctlass-warp-mma`, `api-mctlass-arch-mma`, `api-mctlass-threadblock-mma`,
`api-mctlass-default-gemm`, `api-mctlass-layout`, `technique-wave-reduction`.
