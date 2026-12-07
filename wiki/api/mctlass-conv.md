---
id: api-mctlass-conv
title: mcTlass convolution (Conv2d / Conv3d implicit GEMM)
type: api
api_kind: base-template
api_name: mctlass::conv::device::ImplicitGemmConvolution
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; public branch 2.20.2 is the same Base lineage; other SDK versions unverified"
chips: [c500, c550]
dtypes: [fp16, bf16, fp32, int8]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, conv, template-programming, api-contract, multistage, async-copy, tensorop-layout, swizzling]
confidence: verified
evidence_basis: "Every line of the public conv/ tree (66 files, 28,724 lines) and the SDK conv/ tree (66 files, 29,352 lines) was read. Public and SDK are byte-identical except kernel/default_conv2d_fprop.h (+119 SDK lines), threadblock/implicit_gemm_multistage.h (+509 SDK lines), and whitespace/comment differences in threadblock/conv2d_params.h and warp/scale_bias_relu_transform.h. All statements are static header analysis; no conv kernel was compiled or run on C500/C550."
evidence_scope: family-inherited
reproducibility: snippet
constraints:
  - "Only NHWC (TensorNHWC/TensorNCxHWx) for 2D and NDHWC (TensorNDHWC) for 3D are implemented; the iterators hard-code those coordinate orders."
  - "The device wrapper is a template over a kernel type; there is no runtime dispatch. An unsupported OperatorClass/IteratorAlgorithm/StrideSupport/Stages combination falls to the primary template and fails to compile."
  - "The alignment guard is not uniform. fprop/dgrad iterators test the dimension they vectorize, but all four wgrad output-gradient (Dy) iterators vectorize along K while testing C, and all four wgrad activation iterators vectorize along flattened RSC/TRSC while testing K. A passing can_implement therefore does not prove the vectorized extent is a multiple of AccessType::kElements; a vector can overhang a row end because predicates test only the start element. conv3d variants test 128/sizeof_bits<Element> instead of AccessType::kElements."
  - "Optimized iterators store filter-position masks in signed int32 (Index) arrays even where they declare a dead Mask = uint64_t alias. can_implement accepts R/S/T == 32, but the valid tap at position 31 sets bit 31 of a signed mask and 1 << 31 is undefined; 31 is the practical limit. Non-mask predicate iterators use uint32_t and static_assert fewer than 32 slots."
  - "split_k_slices > 1 requires SplitKMode kSerial or kParallel. Both device::can_implement() implementations accept kNone with split_k_slices > 1, which launches unsynchronized CTAs writing the same output."
  - "Serial split-K needs a zeroed int workspace of grid.m*grid.n; parallel split-K needs ElementAccumulator*tensor_c_size*grid.k bytes. Passing the wrong size is not detected by can_implement()."
  - "kFixedChannels and kFewChannels iteration counts ignore split_k_slices; kFixedChannels computes positions_per_iteration = threadblock_K/C and divides by it, which is zero when C > threadblock_K. device::can_implement does not reject split-K for these algorithms."
  - "For analytic/optimized fprop/dgrad/wgrad, each split slice is sized ceil(Kdim/split_k_slices) while the iterators step channel tiles by split_k_slices and the kernel starts operand A at threadblock_tile_idx.k()*kK. Slice coverage agrees only when split_k_slices >= ceil(Kdim/kK); otherwise slices overlap and double-count (inferred from header arithmetic, not compile-tested)."
  - "Strided dgrad rejects unity stride, split_k_slices > 1, and dilation > 1 in device::can_implement(); it also static_asserts that the swizzle is one of the three strided-dgrad swizzles. Stride 0/negative is not rejected and reaches FastDivmod(0)."
  - "ThreadblockSwizzle must provide the conv-specific 4-argument get_tiled_shape(Operator, ConvProblemSize, tile, split) for device::can_implement(). GemmIdentityThreadblockSwizzle and the strided-dgrad swizzles do; GemmHorizontalThreadblockSwizzle does not."
  - "device::ImplicitGemmConvolutionFusion::can_implement() checks only IteratorA/B::can_implement() and grid.y/z; it omits the group, output-alignment, split-K and strided-dgrad checks of the base wrapper. Its update() is uninstantiable because it reads args.ref_A_scale/ref_A_bias while the kernel declares ref_scale/ref_bias; initialize(), run() and operator()(args, workspace, stream) remain usable."
  - "ImplicitGemmConvolutionFusion and ImplicitGemmConvolutionWithFusedEpilogue compute gemm_k_iterations with the default analytic/group=None/threadblock_N=0 arguments and hard-code kGroupMode = kNone; their counts are correct only for the shipped analytic/optimized specializations. Fusion-builder epilogues hard-code PartitionsK = 1."
  - "Conv2dProblemSize and Conv3dProblemSize operator== compare wrong fields (W vs H; stride_w vs stride_h; dilation_h twice and dilation_w never) and ignore groups; do not use them for dispatch or caching."
  - "The fused scale+bias+relu conv paths are non-functional: scale_bias_relu_transform.h is wrapped in #if 0 and reaches assert(0); WgradScaleBiasReluTransform's operand is Array<__half2,2>, so it is fp16-only even if the guard were lifted."
related: [api-mctlass-layout, api-mctlass-epilogue, api-mctlass-threadblock-mma, api-mctlass-threadblock-mma, lang-mctlass]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, repo-flashmla-readme, repo-flashattn-readme, repo-mcflashinfer-readme]
version_sensitive: vs-mctlass-2.20.2-xcore1
summary: mcTlass convolution uses implicit GEMM with layout, iterator and architecture constraints. Use this API page for library integration. For standalone FP32 NCHW 3×3 direct convolution, read kernel-stencil-conv.
---

# mcTlass convolution (Conv2d / Conv3d implicit GEMM)

This page covers `include/mctlass/conv/` in both trees:

- public: `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/conv/`
  at `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` (66 files, 28,724 lines),
- SDK: `/opt/maca/include/mctlass/conv/` in MACA 3.8.2.6
  (66 files, 29,352 lines).

The two trees differ in only four files; the substantive SDK-only code is
the int8 stage-2 multistage mainloop and its matching `DefaultConv2dFprop`
specialization (details below). Nothing in `mctlassEx`,
`mctlass/frontend_op`, or the public repository outside `conv/` includes these
headers. The public snapshot has no examples, tests, or build files, so the
entire convolution library is **header-reachable only**: it can be instantiated
by a user, but no shipped MACA consumer was found.

## Operator and problem model

`conv/convolution.h` defines the whole vocabulary:

- `Operator {kFprop, kDgrad, kWgrad}` (`:86-90`),
- `Mode {kCrossCorrelation, kConvolution}` (`:93-96`),
- `IteratorAlgorithm {kAnalytic, kOptimized, kFixedChannels, kFewChannels}`
  (`:99-104`),
- `StrideSupport {kStrided, kUnity}` (`:108-111`),
- `SplitKMode {kNone, kSerial, kParallel}` (`:114-118`),
- `GroupMode {kNone, kSingleGroup, kMultipleGroup, kDepthwise}` (`:121-126`).

The comment block at `convolution.h:39-70` is the authoritative A/B/C mapping:

| Operator | GEMM A | GEMM B | GEMM C |
|---|---|---|---|
| Fprop | Activation | Filter | Output |
| Dgrad | Output gradient (Dy) | Filter | Activation (Dx) |
| Wgrad | Output gradient (Dy) | Activation | Filter |

`Conv2dProblemSize` (`conv/conv2d_problem_size.h:71-322`) stores
`N,H,W,C,P,Q,K,R,S`, padding, stride, dilation, `mode`, `split_k_slices`, and
`groups`. `Conv3dProblemSize` (`conv/conv3d_problem_size.h:59-298`) inherits it
and adds `D,T,Z,pad_d,stride_d,dilation_d`. Three defaults matter:

- the default constructor sets `mode = Mode::kConvolution`
  (`conv2d_problem_size.h:93`; inherited by `Conv3dProblemSize:82-87`),
- the size-based constructors default to `Mode::kConvolution`
  (`conv2d_problem_size.h:97-111`),
- the TensorCoord-based constructors default to
  `Mode::kCrossCorrelation` (`conv2d_problem_size.h:150`, `:171`, `:193`;
  `conv3d_problem_size.h:157`, `:182`).

`Mode` is not cosmetic: every iterator reverses `(r,s)` (and `t`) and flips the
sign of the address increment when `mode == kConvolution`. Mixing the two modes
between problem construction and reference output silently computes a different
convolution.

The free functions map convolution to GEMM:

- `implicit_gemm_problem_size(2D)` at `conv2d_problem_size.h:330-357`:
  fprop `(N*P*Q, K, R*S*C)`, dgrad `(N*H*W, C, R*S*K)`,
  wgrad `(K, R*S*C, N*P*Q)`.
- `implicit_gemm_problem_size(3D)` at `conv3d_problem_size.h:307-334` adds
  `T` and `Z`.
- `implicit_gemm_k_iterations(2D)` at `conv2d_problem_size.h:361-459` and
  `(3D)` at `conv3d_problem_size.h:338-385`.
- `implicit_gemm_tensor_[abc]_extent/size` at `:492-572` (2D) and
  `:392-472` (3D).
- Strided-dgrad helpers `num_gemm_k_filter_r/s/positions`
  (`conv2d_problem_size.h:306-321`), `strided_dgrad_tile_m_per_filter`
  (`:581-594`), and `strided_dgrad_starting_coords` (`:598-616`).

Two problem-size equality operators are buggy and should not be used for
dispatch: `Conv2dProblemSize::operator==` compares `W == conv.H` instead of
`H == conv.H` and compares `dilation_h` twice (`conv2d_problem_size.h:224`,
`:229`); `Conv3dProblemSize::operator==` compares `stride_w == conv.stride_h`
and repeats `dilation_h` (`conv3d_problem_size.h:208-209`). Both also ignore
`groups`, so two problems that differ only by group count compare equal.

`implicit_gemm_k_iterations` has four independent defects:

- `kFixedChannels` computes `positions_per_iteration = threadblock_K / C`
  (`conv2d_problem_size.h:375`) and divides by it (`:378`). When
  `C > threadblock_K` the divisor is zero; the iterator only checks
  `C == AccessType::kElements`
  (`threadblock/conv2d_fprop_activation_tile_access_iterator_fixed_channels.h:311`),
  so a legal fixed-channel problem can reach the divide.
- `kFixedChannels` and `kFewChannels` ignore `split_k_slices` entirely
  (`:373-395`): each slice computes the full contraction count, so split-K is
  not a partition for those algorithms.
- `kSingleGroup` and `kMultipleGroup` share one branch (`:434-456`) whose
  `iterations *= threadblock_N / k_per_group` relies on the device-wrapper
  divisibility checks. The 3-D version has no non-depthwise group branch at
  all: `kSingleGroup`/`kMultipleGroup` fall through and return 0
  (`conv3d_problem_size.h:337-385`). 3-D `kNone` also ignores the
  `IteratorAlgorithm` argument (`:348-367`).
- `kDepthwise` uses the `threadblock_N` argument (`conv2d_problem_size.h:420-433`);
  omitting it (the default is 0) returns 0 iterations.

## Device layer

There are exactly two device wrappers.

`mctlass::conv::device::ImplicitGemmConvolution<Kernel>`
(`conv/device/implicit_gemm_convolution.h:52-323`) is a thin typed launcher:

- `Arguments` is `ImplicitGemmKernel::Arguments`, i.e. problem size, A/B/C/D
  tensor refs, epilogue params, `SplitKMode` (`kernel/implicit_gemm_convolution.h:145-194`);
- `can_implement()` (`:102-196`) asks `Mma::IteratorA/B::can_implement()`,
  checks group constraints, output-alignment (`K` for fprop, `C` for
  dgrad/wgrad), strided-dgrad restrictions, and grid.y/z <= 65535;
- `get_workspace_size()` (`:199-230`) returns
  `sizeof(ElementAccumulator) * tensor_c_size * grid.k` for kParallel, and
  `sizeof(int) * grid.m * grid.n` for kSerial with `split_k_slices > 1`;
  it returns 0 for `kNone` even when `split_k_slices > 1`;
- `initialize()` (`:233-270`) requires non-null workspace whenever
  `split_k_slices > 1`, `mcMemsetAsync`es it, builds `Params`, and raises the
  dynamic shared-memory limit when `sizeof(SharedStorage) >= 64 KiB`;
- `run()` (`:287-302`) launches with `dim3 block(64 * kWarpCount, 1, 1)`.
  The 64 matches `kernel::ImplicitGemmConvolution::kThreadCount = 64 * WarpCount`
  and the kernel's `threadIdx.x / 64` warp split.
- `update()` (`:272-284`) refreshes only `ptr_A/B/C/D`, `output_op` and
  `semaphore`. It never recomputes `grid_tiled_shape`, `gemm_k_iterations`,
  per-channel iterations or the iterator Params, and it does not refresh the
  extra Params fields of the fusion (`ptr_scale`/`ptr_bias`) or fused-epilogue
  (`ptr_Vector`/`ptr_Tensor`/`ldr`/`ldt`) kernels. It is valid only for an
  unchanged problem size and layout on the plain kernel.

`mctlass::conv::device::ImplicitGemmConvolutionFusion<Kernel>`
(`conv/device/implicit_gemm_convolution_fusion.h:52-260`) mirrors it but
launches `32 * kWarpCount` (`:230`) and raises dynamic shared memory at 48 KiB
(`:195`) rather than the base wrapper's 64 KiB
(`device/implicit_gemm_convolution.h:259`).

The fusion wrapper validates far less than the base wrapper.
`can_implement()` (`:104-133`) asks only `Mma::IteratorA/B::can_implement()`
and checks `grid.y/z <= 65535`; it omits the base wrapper's group checks
(`device/implicit_gemm_convolution.h:115-141`), output-alignment checks
(`:143-153`) and strided-dgrad restrictions (`:155-177`). A `groups != 1`
problem therefore returns `kSuccess` and runs with unguarded group semantics.
The wrapper performs no output-alignment check of its own; those constraints
are only whatever `IteratorA/B::can_implement` already enforces, so do not rely
on this wrapper to reject a problem the base wrapper would reject. It also
sizes the grid with the GEMM 3-arg
`get_tiled_shape(implicit_gemm_problem_size(...), tile, split)` (`:120-124`),
not the conv 4-arg overload used by the base wrapper (`base :182-187`).

`update()` is the only uninstantiable member: it reads
`args.ref_A_scale` / `args.ref_A_bias` (`:214-215`), while the fusion kernel's
`Arguments` declares `ref_scale` / `ref_bias`
(`kernel/implicit_gemm_convolution_fusion.h:155-156`). `initialize()`,
`run()`, `operator()(stream)` and `operator()(args, workspace, stream)` remain
usable; the wrapper is not wholly dead, only its `update()` path is.

## Kernel layer

`mctlass::conv::kernel::ImplicitGemmConvolution<Mma, Epilogue, Swizzle, ConvOperator, ConvProblemSize, GroupMode>`
(`kernel/implicit_gemm_convolution.h:68-448`) is the common Fprop/Dgrad/Wgrad
kernel:

- `kThreadCount = 64 * WarpCount::kCount` (`:106`) - MACA wave64 geometry;
- `static_assert` that iterator A and B have the same `kConvDim` (`:114-115`);
- `kWgradCStrideIdx` picks stride index 2 for `TensorNHWC`, else 3 (`:126-127`);
  `kTensorCStrideIdx` (`:130-131`) is **never referenced** anywhere;
- `LayoutC = LayoutA` (`:83`), so the output layout is inferred from the
  activation/output-gradient iterator;
- `Params` (`:197-264`) precomputes `grid_tiled_shape`, the implicit-GEMM
  problem size, `gemm_k_iterations`, and per-channel iterations, and obtains
  the tiled shape through the swizzle's 3-argument `get_tiled_shape`
  (`:257-262`);
- group handling (`:299-308`) offsets iterator A's column by
  `group_idx * (C/groups)` (non-depthwise) or `tile.n * kN` (depthwise);
- the mainloop is `mma(gemm_k_iterations, accumulators, iterator_A, iterator_B, accumulators, gemm_k_iterations_per_channel)`
  (`:350`);
- serial split-K uses `Semaphore` fetch/wait/release
  (`:358-375`, `:408-446`); parallel split-K offsets `iterator_D` by
  `tile.k * implicit_gemm_tensor_c_size` (`:420-423`).

`ImplicitGemmConvolutionFusion` (`kernel/implicit_gemm_convolution_fusion.h:67-455`)
is the fused scale+bias+relu variant. It hard-codes `kThreadCount = 32 * WarpCount`
(`:106`) and `kGroupMode = kNone` (`:122`), uses `threadIdx.x / 32` and `% 32`
(`:342-343`), and calls
`mma(..., iterator_A, iterator_B, iterator_scale_bias, accumulators)` (`:357-358`).
Its `Params` builds the scale/bias iterator from `ref_scale.layout()` and the
bias pointer from `ref_bias` (`:244-246`), then computes the contraction count
with the default-argument call
`implicit_gemm_k_iterations(kConvolutionalOperator, ThreadblockShape::kK, args.problem_size)`
(`:255`) instead of the base kernel's explicit
`(..., kIteratorAlgorithm, kGroupMode, ThreadblockShape::kN)` call
(`kernel/implicit_gemm_convolution.h:244-250`). The count therefore assumes
the analytic/optimized algorithms and no groups. The scale/bias offset is
`k*kK` for fprop and `n*kN` for wgrad (`:332-337`).

`ImplicitGemmConvolutionWithFusedEpilogue`
(`kernel/implicit_gemm_convolution_with_fused_epilogue.h:67-491`) is used by
the broadcast and reduction wrappers. It also assumes 32-lane warps
(`:105`, `:344-345`), hard-codes `kGroupMode = kNone` (`:120`), and uses the
same default-argument contraction count (`:273`). It has no device wrapper of
its own; the only device wrapper available launches 64*WarpCount threads, so a
32-lane fused-epilogue kernel cannot be launched through it consistently
(inferred from the 64-vs-32 launch arithmetic; not run).

`ImplicitGemmConvolutionStridedDgrad`
(`kernel/implicit_gemm_convolution_strided_dgrad.h:67-484`) is the 2D strided
dgrad kernel. It static_asserts that the swizzle is
`StridedDgradHorizontalThreadblockSwizzle`,
`StridedDgradIdentityThreadblockSwizzle<1/4/8>` (`:133-141`), decomposes
`filter_tile_m` by `stride_w` into `start_r/start_s` (`:309-318`), reverses to
`R-1-start_r`/`S-1-start_s` in `Mode::kConvolution`, scales
`gemm_k_iterations` by `num_gemm_k_filter_positions` (`:344-345`), and
constructs both iterators with the strided-dgrad signatures. Tiles with
`start_r >= R` or `start_s >= S` skip the mainloop but still run the epilogue
(`:342`, `:385-469`), matching the swizzle's stride-product M inflation. When
stride > filter and `beta != 0`, Dx must be pre-zeroed because the epilogue
cannot apply beta (`threadblock/threadblock_swizzle.h:76-80`). It uses wave64
(`:338-339`); stride 0/negative is not rejected by `can_implement()` and
reaches `FastDivmod(0)` (`:239-240`).

### Default kernel builders

`kernel/default_conv2d.h` holds the epilogue selector helpers
(`detail::DefaultConvEpilogue` `:75`, Volta specialization `:91`,
`DefaultConvEpilogueWithBroadcastTensorOp` `:121`/`:144`,
`DefaultConvEpilogueWithReductionTensorOp` `:179`/`:200`,
`DefaultConvEpilogueStridedDgrad` `:231`/`:247`).

| Builder | public path:lines | specializations | Notes |
|---|---|---|---|
| `DefaultConv2dFprop` | `kernel/default_conv2d_fprop.h:61-84` | 16 at `:112, :233, :354, :473, :591, :715, :838, :955, :1082, :1205, :1320, :1439, :1558, :1669, :1780, :1892` | tensorop analytic/fixed/few/optimized and interleaved; SIMT analytic/optimized; Stages=2 variants use `ImplicitGemmPipelined` |
| `DefaultConv2dFprop` (SDK only) | SDK `:1985-2100` | 17th, `:2005` | stage=2, `GemmShape<16,16,32>`, `DefaultMacaEpilogueTensorOp`; MACA-specific |
| `DefaultConv2dDgrad` | `kernel/default_conv2d_dgrad.h:57-80` | 16 at `:107, :226, :346, :465, :585, :705, :824, :941, :1063, :1172, :1284, :1391, :1500, :1610, :1722, :1832` | analytic/optimized x unity/strided x tensorop/SIMT x {generic Stages, 2}; strided uses `ImplicitGemmConvolutionStridedDgrad` |
| `DefaultConv2dWgrad` | `kernel/default_conv2d_wgrad.h:57-81` | 8 at `:112, :228, :348, :464, :585, :696, :805, :916` | analytic/optimized x {generic, 2} x {generic OperatorClass, SIMT} |
| `DefaultConv2dWgradFusion` | `kernel/default_conv2d_wgrad_fusion.h:58-79` | 2 at `:109, :226` | scale/bias loop-invariant, `ImplicitGemmWgradFusionMultistage` |
| `DefaultConv2dFpropFusion` | `kernel/default_conv2d_fprop_fusion.h:59-80` | 2 at `:107, :239` | hard-codes `kThreadCount = 32` (`:172`, `:307`) |
| `DefaultConv2dFpropWithBroadcast` | `kernel/default_conv2d_fprop_with_broadcast.h:56-122` | - | replaces the epilogue and returns `ImplicitGemmConvolutionWithFusedEpilogue` |
| `DefaultConv2dFpropWithReduction` | `kernel/default_conv2d_fprop_with_reduction.h:56-122` | - | same, with `EpilogueReductionOp` |
| `DefaultConv2dGroupFprop` | `kernel/default_conv2d_group_fprop.h:61-85` | 1 at `:114` | TensorOp + kAnalytic only |
| `DefaultDepthwiseFprop` | `kernel/default_depthwise_fprop.h:58-81` | 1 at `:108` | OpClassSimt, Stages=2, kAnalytic only |
| `DefaultConv3dFprop` | `kernel/default_conv3d_fprop.h:58-77` | 4 at `:99, :207, :311, :421` | TensorOp analytic/optimized x {2, generic} |
| `DefaultConv3dFpropFusion` | `kernel/default_conv3d_fprop_fusion.h:60-81` | 2 at `:108, :241` | 32-lane fusion |
| `DefaultConv3dDgrad` | `kernel/default_conv3d_dgrad.h:58-77` | 2 at `:99, :208` | only analytic+strided and optimized+unity; its own defaults (`kOptimized + kStrided`, `:75-76`) have no specialization |
| `DefaultConv3dWgrad` | `kernel/default_conv3d_wgrad.h:57-76` | 4 at `:100, :204, :313, :417` | analytic/optimized x {generic, 2} |

Three specialization-coverage traps sit behind the table:

- The 2-D wgrad specializations at `default_conv2d_wgrad.h:112, :228, :348, :464`
  and all four 3-D wgrad specializations (`default_conv3d_wgrad.h:100, :204,
  :313, :417`) take a free `OperatorClass`, not `arch::OpClassTensorOp`
  (verified at `:120, :236, :356, :472` and 3-D `:107, :211, :320, :424`).
  The dedicated SIMT 2-D specializations at `:585, :696, :805, :916` fix
  `OpClassSimt` and declare unused `int AccessTypeA/B`; 3-D wgrad has no
  dedicated SIMT specialization.
- `DefaultConv2dFpropFusion` (`:107, :239`), `DefaultConv2dWgradFusion`
  (`:109, :226`), `DefaultConv3dFprop` (`:99, :207, :311, :421`),
  `DefaultConv3dFpropFusion` (`:108, :241`) and `DefaultConv3dWgrad`
  (`:100, :204, :313, :417`) omit `StrideSupport` from their specialization
  argument lists, so they match only the primary default `kStrided`; passing
  `kUnity` selects the undefined primary even though fprop/wgrad ignore stride.
- `DefaultConv2dGroupFprop` orders `GroupMode` before `IteratorAlgorithm`
  (`default_conv2d_group_fprop.h:78-79`) unlike `DefaultConv2dFprop`, and has
  one TensorOp+kAnalytic specialization; there is no 3-D group builder.
  `DefaultDepthwiseFprop` requires OpClassSimt/Stages=2/kAnalytic
  (`default_depthwise_fprop.h:108-129`).

The SDK-only stage-2 fprop block is not a copy of a public specialization: it
selects `DefaultMmaCore<..., GemmShape<16,16,32>, ..., OpClassTensorOp, 2, ...>`
and `DefaultMacaEpilogueTensorOp`, neither of which appears in the public
`DefaultConv2dFprop` specializations. `DefaultMacaEpilogueTensorOp` itself is
defined only in the SDK (`epilogue/threadblock/default_epilogue_tensor_op.h:406`);
the public tree has no `DefaultMacaEpilogueTensorOp` symbol.

## Threadblock layer

| Component | path:lines | Role |
|---|---|---|
| `ImplicitGemmMultistage` primary | `threadblock/implicit_gemm_multistage.h:57-534` | generic cp.async pipeline, any `Stages` |
| same, SDK-only int8 specialization | SDK `:565-1043` (`:577-582` enable_if; comment block starts `:537`) | MACA stage=2, `Maca*ConflictFreeCrosswise` smem layouts, `__builtin_mxc_*` |
| `ImplicitGemmPipelined` | `threadblock/implicit_gemm_pipelined.h:57-312` | double-buffered smem-store pipeline, static_assert `Stages==2` (`:137`) |
| `MmaFpropFusionBase` | `threadblock/implicit_gemm_fprop_fusion_multistage.h:78-266` | smem shape incl. scale/bias (`:166-168`), constant checks (`:142-147`) |
| `ImplicitGemmFpropFusionMultistage` | same `:272-794` | `cp_async_nan` for A (`:465`, `:558`), `cp_async` for scale/bias (`:485`), relu transform (`:630`, `:656`, `:697`) |
| `MmaWgradFusionBase` | `threadblock/implicit_gemm_wgrad_fusion_multistage.h:84-238` | smem A/B, warp iterator setup |
| `ImplicitGemmWgradFusionMultistage` | same `:245-721` | `kBBufferSize` heuristic (`:335-343`), `cp_async_nan` for B (`:452`, `:531`), scale/bias loaded once before mainloop (`:486-488`) |
| `DepthwiseFpropPipelined` | `threadblock/depthwise_fprop_pipelined.h:92-328` | double-buffered SIMT depthwise; channel/RS counters (`:240-241`, `:257-259`, `:277-280`, `:301-302`) |
| `DepthwiseMmaCoreWithLaneAccessSize` | `threadblock/depthwise_mma_core_with_lane_access_size.h:61-333` | specializations for lane access -1/-1 (`:155`) and SIMT `GemmShape<1,1,1>` (`:196`) |
| `TileIterator` | `threadblock/conv2d_tile_iterator.h:59-184` | wraps an access iterator and does `kAccessesPerVector` loads (`:136-163`) |
| `TileIteratorStridedDgrad` | same `:188-329` | strided-dgrad wrapper; its load loop has no `v` loop (`:286-308`), so it assumes `kAccessesPerVector == 1` |
| `StridedDgradHorizontalThreadblockSwizzle` | `threadblock/threadblock_swizzle.h:87-123` | inflates M tiles per starting filter position |
| `StridedDgradIdentityThreadblockSwizzle<N>` | same `:127-164` | same shape calculation with identity block mapping |

### Multistage copy/compute order

The generic `ImplicitGemmMultistage::operator()`
(`threadblock/implicit_gemm_multistage.h:260-533`) is the reference pipeline:

1. prologue issues `Base::kStages - 1` stages, each with A and B cp.async
   copies, then `cp_async_fence()` (`:282-347`);
2. `accum = src_accum`, `cp_async_wait<kStages-2>()`, `__syncthreads()`
   (`:350-354`);
3. each `warp_mma_k` loads the next warp fragment pair, issues the next
   copy group through `copy_tiles_and_advance()` (`:416-445`), calls
   `warp_mma` (`:463-468`), and on `warp_mma_k+2 == kWarpGemmIterations`
   fences, waits `kStages-2`, advances the global iterators, and wraps the
   shared-memory and warp iterators by `-kStages` (`:477-516`);
4. epilogue drains with `cp_async_fence(); cp_async_wait<0>(); __syncthreads()`
   (`:529-531`).

The tf32x3 / complex-fast-F32 branches use a temporary accumulator
`tmp_accum` and `plus_accum` (`:386-395`, `:447-469`, `:521-526`). All other
math operators accumulate directly into `accum`.

### Mainloop preconditions

Several pipeline preconditions are comments or defaults, not assertions:

- `ImplicitGemmPipelined` and `DepthwiseFpropPipelined` state that the mainloop
  does not support `kWarpGemmIterations == 2`
  (`threadblock/implicit_gemm_pipelined.h:247`,
  `threadblock/depthwise_fprop_pipelined.h:250`) with no `static_assert`.
- `ImplicitGemmMultistage` instantiates `cp_async_wait<kStages-2>`
  (`implicit_gemm_multistage.h:353`, `:482`) with no `Stages >= 2` assertion;
  `Stages == 1` forms a negative immediate.
- `DepthwiseFpropPipelined` requires
  `gemm_k_iterations_per_channel == R*S` for its reset/channel bookkeeping
  (`depthwise_fprop_pipelined.h:257-260`, `:277-280`, `:301-302`, `:323`), but
  the parameter defaults to 0 (`:191`) and nothing enforces the value. The only
  in-tree producer passes R*S (`conv2d_problem_size.h:463-481`).
- `cp_async_nan` exists only for 16-byte accesses and fills
  `OOB_NAN_F16 = 0x7eff` (`arch/memory_sm80.h:106-107`, `:253-290`,
  `:511-545`). The fprop and wgrad fusion mainloops select it for one operand
  (`implicit_gemm_fprop_fusion_multistage.h:465`, `:558`;
  `implicit_gemm_wgrad_fusion_multistage.h:452`, `:531`), so they are
  fp16/16-byte paths even though some templates expose an `Element` parameter.

Depthwise is a separate SIMT stack: `DepthwiseMmaCoreWithLaneAccessSize` has a
`(-1,-1)` forwarding specialization and one SIMT/GemmShape<1,1,1>/Stages=2
specialization (`depthwise_mma_core_with_lane_access_size.h:155-165`,
`:196-333`); omitting the lane sizes leaves the primary default of 0 and an
incomplete type. `MmaDepthwiseSimt` hard-codes `ArchTag = arch::Sm50`
(`warp/mma_depthwise_simt.h:118-121`); its B tile iterator exists only for
`layout::RowMajor`, asserts `LaneMmaShape::kN == 1`
(`warp/mma_depthwise_simt_tile_iterator.h:157`), leaves `warps_n_ = -1` until
the first `add_tile_offset` (`:182`, `:192-194`), and zero-fills when a
thread's k index does not match the channel (`:211-227`).
`DefaultDepthwiseFprop` uses `AlignmentB = 1`
(`kernel/default_depthwise_fprop.h:80`) and literal lane-access sizes
`128, sizeof_bits<ElementB>, 2` (`:132-146`).

The SDK int8 specialization is a different machine (every locator in this
list is SDK 2.10.0; the public tree has only the generic primary template):

- enabled only when `SmemIteratorA::Layout` is
  `layout::MacaRowMajorTensorOpMultiplicandConflictFreeCrosswise<8, Shape::kK>`
  and `SmemIteratorB::Layout` is the matching column-major type
  (SDK `:575-582`), i.e. 8-bit operands with the MACA conflict-free layouts;
- constructor precomputes per-stage shared-memory pointers and bank-conflict
  `cross_offset_A_/B_` and `register_offset_l/r` (`:684-756`);
- global loads use `__builtin_mxc_load_global_async128` into `v4i` register
  buffers (`:826-846`, `:869-890`), then `__builtin_mxc_arrive(64)` and
  explicit register-to-shared stores (`:849-866`, `:893-910`);
- the main loop is guarded by `if constexpr (2 == Base::kWarpGemmIterations)`
  (SDK `:983`). If a selected policy has any other value, the loop body
  performs no MMA and the trailing odd-iteration code uses fragments loaded
  in the prologue, so the result is wrong rather than a compile error;
- synchronization uses `__builtin_mxc_arrive(64)` / `__builtin_mxc_barrier()`
  (`:941`, `:952`, `:967`, `:992`, `:1004`, `:1015`, `:1029`), not
  `cp_async_*`. The literal 64 is the wave width.

`copy_tiles_and_advance_2share_A_` declares
`HalfAccessType = Array<typename IteratorB::Element,
IteratorB::ThreadMap::kElementsPerAccess / 2>` (SDK `:852`) although it writes
operand A. That copy/paste dependency is only correct when A and B have the
same element type and elements-per-access; the paired `_B_` function is the
intended template (`:896`).

## Iterator layer

All 2D/3D access iterators share this contract: they are constructed from a
`Params`, the `ConvProblemSize`, an element pointer, a thread index, and a
`MatrixCoord threadblock_offset`; they expose `set_iteration_index`,
`add_pointer_offset` (element units), `operator++`, `advance` (next GEMM-K
tile), `at`, `valid`, `get`, and a static `can_implement`. Predicates are
computed in the constructor and updated only when the channel/filter tile
changes.

| Iterator | path:line | Algorithm / stride | Key lines |
|---|---|---|---|
| `Conv2dFpropActivationTileAccessIteratorAnalytic` | `threadblock/conv2d_fprop_activation_tile_access_iterator_analytic.h:73` | analytic, strided, GroupMode template | ctor `:137`, `advance` `:198`, `at` `:232`, `valid` `:255`, `can_implement` `:303` |
| `...FixedChannels` | `..._fixed_channels.h:72` | requires `C == AccessType::kElements` (`:311`) | `at` `:206`, `get` `:268`, `valid` `:257` |
| `...FewChannels` | `..._few_channels.h:72` | C divisible by access width | `at` `:203`, `valid` `:259`, `can_implement` `:315` |
| `...Optimized` | `..._optimized.h:72` | signed 32-bit Index masks (dead `Mask=uint64_t`); R/S <= 32 accepted, 31 practical | mask build `:183-228`, `advance` `:292`, `valid` `:347`, `can_implement` `:388` |
| `Conv2dFpropFilterTileAccessIteratorAnalytic` | `threadblock/conv2d_fprop_filter_tile_access_iterator_analytic.h:72` | analytic, GroupMode | `:189` inverted `add_pointer_offset`, `valid` `:240`, `can_implement` `:290` |
| `...FixedChannels` | `..._fixed_channels.h:71` | C == access width | `:165` inverted offset, `at` `:177`, `valid` `:199` |
| `...FewChannels` | `..._few_channels.h:71` | C divisible | `:167` inverted offset, `at` `:179` |
| `...Optimized` | `..._optimized.h:72` | 32-bit predicates | `advance` `:217`, `valid` `:246`, `can_implement` `:286` |
| `Conv2dDgradOutputGradientTileAccessIteratorAnalytic<kStrided>` | `threadblock/conv2d_dgrad_output_gradient_tile_access_iterator_analytic.h:82` | strided, start_r/start_s | ctor `:151`, `at` `:267`, `valid` `:289` |
| `...<kUnity>` | same `:357` | stride 1x1 only (`:584`) | `at` `:511`, `valid` `:535` |
| `Conv2dDgradOutputGradientTileAccessIteratorOptimized<kStrided>` | `..._optimized.h:86` | masks, R/S <= 32 | `advance` `:325`, `#if 1` `:339`, dead PTX `:357-369`, `valid` `:410` |
| `...<kUnity>` | same `:475` | stride 1x1 only | `advance` `:700`, `valid` `:755` |
| `Conv2dDgradFilterTileAccessIteratorAnalytic<kStrided>` | `threadblock/conv2d_dgrad_filter_tile_access_iterator_analytic.h:83` | filter strided by stride_h/w | `advance` `:191`, `valid` `:227` |
| `...<kUnity>` | same `:291` | unity | `advance` `:394`, `valid` `:426` |
| `Conv2dDgradFilterTileAccessIteratorOptimized<kStrided>` | `..._optimized.h:84` | masks + reset_bytes | `advance` `:252`, `#if 1` `:266`, dead PTX `:272-286` |
| `...<kUnity>` | same `:375` | unity | `advance` `:529`, `valid` `:560` |
| `Conv2dWgradOutputGradientTileAccessIteratorAnalytic` | `threadblock/conv2d_wgrad_output_gradient_tile_access_iterator_analytic.h:70` | K x NPQ | `at` `:181`, `valid` `:199` |
| `...Optimized` | `..._optimized.h:69` | fast divmod predicates | ctor `:119`, `advance` `:195`, `get` `:259` |
| `Conv2dWgradActivationTileAccessIteratorAnalytic` | `threadblock/conv2d_wgrad_activation_tile_access_iterator_analytic.h:70` | NPQ x RSC | `at` `:188`, `valid` `:225`, no `c < C` check |
| `...Optimized` | `..._optimized.h:69` | precomputed r/s offsets | ctor `:125`, `at` `:208`, `valid` `:261` |
| `Conv3dFpropActivationTileAccessIteratorAnalytic` | `threadblock/conv3d_fprop_activation_tile_access_iterator_analytic.h:70` | NDHWC analytic | `advance` `:180`, `valid` `:229` |
| `...Optimized` | `..._optimized.h:71` | three signed 32-bit Index masks (dead `Mask=uint64_t`); T/R/S <= 32 accepted, 31 practical | masks `:187-239`, `advance` `:373`, `valid` `:420` |
| `Conv3dFpropFilterTileAccessIteratorAnalytic` | `threadblock/conv3d_fprop_filter_tile_access_iterator_analytic.h:69` | analytic | `:158` inverted offset, `valid` `:197` |
| `...Optimized` | `..._optimized.h:71` | 32-bit predicate | `advance` `:204`, `valid` `:226` |
| `Conv3dDgradOutputGradientTileAccessIteratorAnalytic` | `threadblock/conv3d_dgrad_output_gradient_tile_access_iterator_analytic.h:78` | strided via `% stride` | `unscaled_at_` `:162`, `at` `:265`, `valid` `:280` |
| `...Optimized` | `..._optimized.h:71` | unity only, `static_assert` `:74` | `clear_mask_` `#if 0` `:305`, `valid` `:426` |
| `Conv3dDgradFilterTileAccessIteratorAnalytic` | `threadblock/conv3d_dgrad_filter_tile_access_iterator_analytic.h:68` | analytic | `at` `:204`, `valid` `:214` |
| `...Optimized` | `..._optimized.h:71` | predicates | `advance` `:208`, `valid` `:236` |
| `Conv3dWgradOutputGradientTileAccessIteratorAnalytic` | `threadblock/conv3d_wgrad_output_gradient_tile_access_iterator_analytic.h:68` | K x NZPQ | `at` `:190`, `valid` `:209` |
| `...Optimized` | `..._optimized.h:69` | manual `fast_divmod` | `at_` `:219`, `valid_` `:244`, `advance` `:200` |
| `Conv3dWgradActivationTileAccessIteratorAnalytic` | `threadblock/conv3d_wgrad_activation_tile_access_iterator_analytic.h:68` | TRSC split | `at` `:201`, `valid` `:231` |
| `...Optimized` | `..._optimized.h:69` | precomputed t/r/s | ctor `:156-195`, `at` `:233`, `valid` `:261` |

### Predicate storage and limits

Predicate storage is 32-bit and signed. The mask-packing optimized iterators
declare `using Mask = uint64_t`, but the actual arrays are
`Index` (`int32_t`) masks (`layout/tensor.h:73`):
`conv2d_fprop_activation_tile_access_iterator_optimized.h:93, :128`;
`conv2d_dgrad_output_gradient_tile_access_iterator_optimized.h:117, :154`;
`conv3d_fprop_activation_tile_access_iterator_optimized.h:92, :123`;
`conv3d_dgrad_output_gradient_tile_access_iterator_optimized.h:96, :127`.
`can_implement` accepts `R/S == 32` (2-D fprop `:409`; 2-D dgrad `:456`,
`:808`; 3-D fprop `:465`; 3-D dgrad `:475`) and `T == 32` for conv3d, but a
valid tap at position 31 sets bit 31 of a signed mask, and `1 << 31` is
undefined for a signed left shift. Treat 31, not 32, as the safe limit.

The non-mask predicate iterators use `uint32_t` and bound the slot count with
`static_assert`: fprop filter `conv2d_fprop_filter_tile_access_iterator_optimized.h:154-155`,
dgrad filter `conv2d_dgrad_filter_tile_access_iterator_optimized.h:175-177`,
and the same check in their conv3d analogues. The wgrad Dy optimized
iterators (2-D and 3-D) have no such assert (`conv2d_wgrad_output_gradient_tile_access_iterator_optimized.h:112, :138-157`;
`conv3d_wgrad_output_gradient_tile_access_iterator_optimized.h:128, :155-171`),
so a thread map with 32 or more predicate slots would shift out of range.

### Scale/bias iterator contracts

The conv fusion scale/bias iterators are a distinct family from the transform
page's pair and are fp16-shaped:

- `PredicatedScaleBiasVectorAccessIterator` (CTA-wide, fprop fusion):
  128-bit accesses, `kElementsPerAccess = 128/sizeof_bits<Element>`,
  `kThreads = ThreadblockShape::kContiguous/kElementsPerAccess`
  (`threadblock/predicated_scale_bias_vector_access_iterator.h:94-97`). Its
  `Params` is empty (`:99`), `set_iteration_index` and `operator++` are no-ops
  (`:228`, `:250-252`), and `valid()` under `#if 1` uses raw `threadIdx.x`
  (`:279-280`), so the type is not a valid host-device function. `advance()`
  counts R*S stages and then moves one channel block (`:256-263`), matching the
  channel-block-outer K order of the analytic/optimized fprop iterators. With
  `kContiguous < 8` and half, `kThreads` becomes 0 and no thread loads.
- `PredicatedScaleBiasVectorIterator` (warp-level, wgrad fusion): hard-codes
  `__half2` and `__half` (`:97`, `:100`), `(thread_id%32)/4` (`:147`), and a
  `filter_c_[]` array that the constructor leaves uninitialized until the
  first `add_tile_offset` (`:174-182`). Pitch-linear `add_tile_offset` reads
  only `tile_offset.contiguous()` (`:172`), so the wgrad mainloop's
  `add_tile_offset({0, warp_idx_n_})`
  (`threadblock/implicit_gemm_wgrad_fusion_multistage.h:487`) is a no-op under
  `layout::PitchLinear` and applies the per-warp N slice only through the
  RowMajor wrapper's coordinate swap
  (`predicated_scale_bias_vector_iterator.h:355-357`). Its
  `load_with_pointer_offset` ignores the offset and uses a hard-coded true
  predicate (`:186-237`).

The fprop fusion mainloop copies scale/bias once per stage under the comment
"One iteration is enough" (`threadblock/implicit_gemm_fprop_fusion_multistage.h:474-487`),
which assumes exactly one thread-map access per thread per stage.

### 3-D iterator contracts

All conv3d iterators hard-code `layout::TensorNDHWC`
(`conv3d_fprop_activation_tile_access_iterator_analytic.h:79`,
`conv3d_fprop_filter_tile_access_iterator_analytic.h:78`,
`conv3d_dgrad_filter_tile_access_iterator_analytic.h:77`,
`conv3d_dgrad_output_gradient_tile_access_iterator_analytic.h:91`) and set
`kAccessesPerVector = 1` (`:90`, `:89`, `:88`, `:102` respectively). No
interleaved 3-D layout is supported.

Strided dgrad is asymmetric between 2-D and 3-D. The 3-D analytic Dy iterator
defines only the `kStrided` specialization
(`conv3d_dgrad_output_gradient_tile_access_iterator_analytic.h:62-83`), so an
instantiation with `kUnity` is an incomplete type rather than a fallback; it
implements stride handling by modulo predicates on unscaled coordinates
(`:162-183`, `:265-275`, `:280-294`). The 3-D optimized filter iterator exposes
a `StrideSupport_` parameter (`conv3d_dgrad_filter_tile_access_iterator_optimized.h:65-71`)
but never branches on it (`:208-232`), so instantiating it with `kStrided`
would silently run unity stepping; only the builder's default `kUnity` and the
optimized Dy iterator's `static_assert(StrideSupport_ == kUnity)`
(`conv3d_dgrad_output_gradient_tile_access_iterator_optimized.h:74-75`) keep
that combination out of the tree. Correctness of the 3-D strided-dgrad path
therefore rests on the Dy analytic modulo predicates over a filter iterator
that enumerates every tap. There is no 3-D strided-dgrad kernel or optimizer.

### Few/fixed-channel address arithmetic

The few- and fixed-channel iterators bypass `layout(coord)` and compute
`n*stride_n + h*stride_h + w*stride_w + c` themselves:
`conv2d_fprop_activation_tile_access_iterator_few_channels.h:278-282`,
`conv2d_fprop_activation_tile_access_iterator_fixed_channels.h:272-276`,
`conv2d_fprop_filter_tile_access_iterator_few_channels.h:225-229`,
`conv2d_fprop_filter_tile_access_iterator_fixed_channels.h:212-215`, using the packed
NHWC/KRSC strides from `Conv2dFewChannelsParams`
(`threadblock/conv2d_params.h:114-116`). This matches packed `TensorNHWC` /
`TensorCxRSKx` but not the interleaved `TensorNCxHWx` / `TensorCxRSKx`
operator(), which adds an interleave term and a c-major stride
(`layout/tensor.h:340-347`, `:466-478`). Their `can_implement` nevertheless
accepts `TensorNCxHWx<32/64>` / `TensorCxRSKx<32/64>`
(`conv2d_fprop_activation_tile_access_iterator_few_channels.h:338-348`;
`conv2d_fprop_activation_tile_access_iterator_fixed_channels.h:331-341`;
filter analogues), so an interleaved
instantiation is type-legal and addresses the wrong elements. In-tree
interleaved builders use the analytic/optimized iterators.

### getParams asymmetry

`static Params getParams(...)` exists only on A-side iterators (fprop
activation and dgrad/wgrad output gradient:
`conv2d_fprop_activation_tile_access_iterator_analytic.h:178`,
`conv2d_fprop_activation_tile_access_iterator_optimized.h:234`,
`conv2d_wgrad_output_gradient_tile_access_iterator_analytic.h:150`); filter
and wgrad-activation iterators omit it. This is latent because the kernel
constructs `IteratorB::Params` directly from `(problem_size, layout)`
(`kernel/implicit_gemm_convolution.h:234`); only
`TileIterator::getParams` (`threadblock/conv2d_tile_iterator.h:102-105`)
would fail to compile if used with a B-side iterator.

Layout assumptions are concrete:

- A packed `layout::TensorNHWC` has stride vector `[C, W*C, H*W*C]`; its
  `operator()` applies `stride[0]*w + stride[1]*h + stride[2]*n`
  (`layout/tensor.h:64-206`). Packed `TensorNDHWC` is the 5-D analogue
  `[C, W*C, H*W*C, D*H*W*C]` (`layout/tensor.h:518-630`).
- Packed `TensorNCxHWx<Interleave>` stores
  `[Interleave*w, Interleave*w*h, h*w*c]`
  and interleaves `c % Interleave` in the innermost position
  (`layout/tensor.h:292-395`); `TensorCxRSKx<Interleave>` does the same for
  filters (`:401-513`). The interleaved `DefaultConv2dFprop` specializations
  use the shared-memory thread map as the global iterator thread map because
  the interleaved convolution layout is congruent to the crosswise GEMM layout
  (`kernel/default_conv2d_fprop.h:746-773`, `:986-1016`, `:1235-1255`).
- The wgrad output-gradient parameter objects linearize `npq`/`nzpq` as
  `index * stride[0]` (`conv2d_params.h:803-810`, `conv3d_params.h:411-418`),
  which is only valid for a densely packed NHWC/NDHWC tensor. A padded
  W/H/D stride silently reads the wrong element.

## Invariants and failure modes

1. **Layout / rank.** `static_assert(Mma::IteratorA::kConvDim ==
   Mma::IteratorB::kConvDim)` (`kernel/implicit_gemm_convolution.h:114-115`).
   A `Conv2dProblemSize` with NDHWC iterators, or vice versa, is a compile
   error. There is no runtime layout check because layouts are template types.
2. **Alignment guard inversion.** fprop/dgrad `can_implement` checks the
   dimension the iterator vectorizes, but the four wgrad Dy iterators
   vectorize along K while testing C
   (`conv2d_wgrad_output_gradient_tile_access_iterator_analytic.h:246`,
   `..._optimized.h:296`;
   `conv3d_wgrad_output_gradient_tile_access_iterator_analytic.h:251`,
   `..._optimized.h:294`), and the four wgrad activation iterators vectorize
   along flattened RSC/TRSC while testing K
   (`conv2d_wgrad_activation_tile_access_iterator_analytic.h:271`,
   `..._optimized.h:307`;
   `conv3d_wgrad_activation_tile_access_iterator_analytic.h:273`,
   `..._optimized.h:303`). With a non-multiple vectorized extent and a
   multiple checked extent, an access vector runs past the logical row end;
   predicates test only the start element. conv3d most checks use
   `128/sizeof_bits<Element>` rather than `AccessType::kElements`
   (`conv3d_fprop_activation_tile_access_iterator_analytic.h:275-279`). A
   mismatch returns `Status::kErrorInvalidProblem` only if the caller invokes
   `can_implement`; the kernel does not re-check.
3. **Filter-size masks.** `kOptimized` 2-D fprop/dgrad reject `R > 32 ||
   S > 32` (`..._optimized.h:409-410`; `..._dgrad..._optimized.h:456-458`);
   conv3d optimized rejects `T/R/S > 32`. The masks are signed `int32_t`, so
   position 31 is signed-shift UB and 31 is the practical limit (see
   "Predicate storage and limits"). Analytic iterators have no limit, but they
   advance one `(t,r,s)` filter position per call, so a K tile costs
   `R*S*T` calls to `advance()` before the channel offset moves.
4. **Split-K correctness.** `device::can_implement()` does not reject
   `split_k_mode == kNone` with `split_k_slices > 1`. `initialize()` still
   requires a non-null workspace and memsets 0 bytes, then the kernel ignores
   the semaphore because `split_k_mode` is `kNone`, so all k-slices race on
   the same output. Correct use requires kSerial (semaphore) or kParallel
   (per-slice workspace). Independently, `kFixedChannels` and `kFewChannels`
   ignore `split_k_slices` in their iteration counts
   (`conv2d_problem_size.h:373-395`), and `kFixedChannels` divides by
   `threadblock_K/C`, which is zero when `C > threadblock_K` (`:375-378`).
   For analytic/optimized algorithms, slices are sized
   `ceil(Kdim/split_k_slices)` (`:401-412`) while the kernel starts operand A
   at `threadblock_tile_idx.k()*kK` (`kernel/implicit_gemm_convolution.h:298`)
   and iterators step channel tiles by `split_k_slices`
   (`threadblock/conv2d_params.h:280`, `:368`, `:431`, `:504`, `:574`, `:631`,
   `:687`, `:755`); coverage agrees only when
   `split_k_slices >= ceil(Kdim/kK)`, otherwise slices overlap and
   double-count. This last point is inferred from header arithmetic and was
   not compile-tested.
5. **Serial split-K semaphore.** `Semaphore` is constructed even when no
   split-K is requested (`kernel/implicit_gemm_convolution.h:361`), i.e.
   `params.semaphore + block_idx` with a null pointer; no dereference occurs
   unless split-K is active, but the pointer arithmetic itself is outside the
   C++ object model. `Semaphore::wait/release` bodies are gated on
   `__MXCC__`/`__MACA__`/`__MACACC_RTC__` (`mctlass/semaphore.h:94-120`), so in
   a non-MACA compile they are no-ops and serial split-K has no
   synchronization at all.
6. **Strided dgrad.** Device `can_implement` rejects `stride == 1x1`,
   `split_k_slices > 1`, and `dilation > 1`
   (`device/implicit_gemm_convolution.h:164-177`) but not stride 0/negative,
   which reaches `FastDivmod(0)` in the kernel
   (`kernel/implicit_gemm_convolution_strided_dgrad.h:239-240`). The kernel is
   2D only: its swizzle overload accepts `Conv2dProblemSize` only
   (`threadblock/threadblock_swizzle.h:98-117`). Tiles with `start_r >= R` or
   `start_s >= S` skip the mainloop but still run the epilogue
   (`kernel/implicit_gemm_convolution_strided_dgrad.h:342`, `:385-469`);
   when stride > filter and `beta != 0`, Dx must be pre-zeroed because the
   epilogue cannot apply beta (`threadblock/threadblock_swizzle.h:76-80`).
   `DefaultConv3dDgrad` never selects the strided-dgrad kernel.
7. **Group mode.** Device `can_implement` requires `K % groups == 0`,
   `C % groups == 0`, `split_k_slices == 1`; kSingleGroup requires
   `k_per_group % kN == 0`, kMultipleGroup requires `kN % k_per_group == 0`
   (`device/implicit_gemm_convolution.h:115-141`). It does **not** check the
   `kDepthwise` precondition documented at `convolution.h:125`
   (`C == K == groups`). `DefaultConv2dFpropFilterTileAccessIteratorAnalytic`
   hard-codes `channels_per_group_ = 1` for kDepthwise
   (`conv2d_fprop_filter_tile_access_iterator_analytic.h:157-160`), while the
   activation iterator uses `C/groups`, so a depthwise problem with
   `C != groups` silently reads the wrong channels. At the iteration-count
   level, 3-D `implicit_gemm_k_iterations` returns 0 for
   `kSingleGroup`/`kMultipleGroup` (`conv3d_problem_size.h:337-385`), and
   `kDepthwise` returns 0 if `threadblock_N` is omitted
   (`conv2d_problem_size.h:420-433`).
8. **Warp geometry.** The base and strided-dgrad kernels and the base device
   wrapper use 64 threads/warp (`kThreadCount = 64*WarpCount`,
   `block(64*kWarpCount)`, `threadIdx.x/64`). The fusion kernel,
   `ImplicitGemmConvolutionWithFusedEpilogue`, and `DefaultConv2d/3dFpropFusion`
   still use 32 (`kThreadCount = 32*WarpCount`, `threadIdx.x/32`). A 32-lane
   kernel launched by a 32-thread block is internally consistent, but the only
   device wrapper for the fused epilogue kernels is
   `device::ImplicitGemmConvolution`, which launches 64*WarpCount threads
   (`device/implicit_gemm_convolution.h:293`). There is no device wrapper that
   launches `ImplicitGemmConvolutionWithFusedEpilogue` at 32*WarpCount.
9. **Dead fused scale+bias+relu.** `FpropScaleBiasReluTransform::transform`
   and `WgradScaleBiasReluTransform::transform` are guarded by `#if 0`
   (`warp/scale_bias_relu_transform.h:86`, `:149`) and the live `#else` branch
   executes `assert(0)` (`:109`, `:206`). Consequently
   `DefaultConv2dFpropFusion`, `DefaultConv3dFpropFusion`,
   `DefaultConv2dWgradFusion`, `ImplicitGemmFpropFusionMultistage`, and
   `ImplicitGemmWgradFusionMultistage` are compile-only: any executed
   `elementwise_transform` aborts. `WgradScaleBiasReluTransform`'s operand is
   `Array<__half2, MmaScaleBiasPair>` (`:143`), so it is fp16-only even if the
   guard were lifted, and the fusion mainloops' `cp_async_nan` is a 16-byte
   fp16 fill (`arch/memory_sm80.h:106-107`, `:253-290`, `:511-545`). The
   public and SDK copies differ only in whether the diagnostic `printf` is
   present; the `assert(0)` is live in both.
10. **Dead parameters / constants.**
    `ImplicitGemmConvolution::kTensorCStrideIdx` (`:130-131`) and the same
    constant in the fusion/strided/with-fused kernels are never read.
    `Conv2dAnalyticParams` ignores its `problem_size` argument
    (`threadblock/conv2d_params.h:77`); the 3-D analogue does the same
    (`threadblock/conv3d_params.h:78`). `TRACE_CONV_PARAMS_INITIALIZERS_ENABLED`
    is 0 (`conv2d_params.h:38`), so `TRACE_CONV_INITIALIZERS` expands to `{}`
    and no parameter trace is produced; even when enabled, the trace is
    compiled out for `__MACA_ARCH__` (`:174`). In the conv3d optimized dgrad
    and activation iterators the predicate-clearing `asm` block is `#if 0`
    (`conv3d_dgrad_output_gradient_tile_access_iterator_optimized.h:305`,
    `conv3d_fprop_activation_tile_access_iterator_optimized.h:301`); the live
    branch is plain assignment.
11. **Inverted pointer arithmetic.** The four 2D fprop filter iterators
    implement `add_pointer_offset` as
    `pointer_ += pointer_offset * 8 / sizeof_bits<Element>::value`
    (`conv2d_fprop_filter_tile_access_iterator_analytic.h:189`,
    `_fixed_channels.h:165`, `_few_channels.h:167`) and the conv3d analytic
    filter iterator does the same (`conv3d_fprop_filter_tile_access_iterator_analytic.h:158`).
    The documented unit is an element, so this is the inverse of the correct
    `* sizeof_bits/8`. No conv kernel or mainloop calls these particular
    `add_pointer_offset` methods (only the epilogue's `OutputTileIterator` is
    offset in `kernel/implicit_gemm_convolution.h:421`), so the bug is latent,
    but any external caller that uses the documented unit gets a wrong
    address.
12. **Fusion wrapper validation gap.** `device::ImplicitGemmConvolutionFusion::can_implement()`
    (`device/implicit_gemm_convolution_fusion.h:104-133`) checks only
    IteratorA/B and grid.y/z; it omits the base wrapper's group, alignment and
    strided-dgrad checks (`device/implicit_gemm_convolution.h:115-177`). It
    also uses the GEMM 3-arg `get_tiled_shape` (`:120-124`) instead of the conv
    4-arg overload, and raises dynamic smem at 48 KiB (`:195`) versus 64 KiB
    (`device/implicit_gemm_convolution.h:259`). `groups != 1` therefore
    returns `kSuccess` from the fusion wrapper and runs with unguarded group
    semantics; the wrapper itself performs no output-alignment or
    strided-dgrad check, so those constraints are only whatever
    `IteratorA/B::can_implement` enforces. Its `update()` is uninstantiable
    (`args.ref_A_scale`/`ref_A_bias` at `:214-215` versus
    `ref_scale`/`ref_bias` in `kernel/implicit_gemm_convolution_fusion.h:155-156`);
    `initialize()`, `run()` and `operator()(args, workspace, stream)` remain
    usable.
13. **Fusion iteration-count defaulting.** `ImplicitGemmConvolutionFusion::Params`
    (`kernel/implicit_gemm_convolution_fusion.h:255`) and
    `ImplicitGemmConvolutionWithFusedEpilogue::Params`
    (`kernel/implicit_gemm_convolution_with_fused_epilogue.h:273`) call
    `implicit_gemm_k_iterations(op, kK, problem)` with the default
    analytic/group=None/threadblock_N=0 arguments, unlike the base kernel's
    full call (`kernel/implicit_gemm_convolution.h:244-250`). Both hard-code
    `kGroupMode = kNone` (`fusion.h:122`, `with_fused_epilogue.h:120`), and
    all fusion-builder epilogues hard-code `PartitionsK = 1`
    (`default_conv2d_fprop_fusion.h:199-205`,
    `default_conv2d_wgrad_fusion.h:185-191`,
    `default_conv3d_fprop_fusion.h:200-206`). The counts match only the
    shipped analytic/optimized specializations.
14. **Equality and size arithmetic.** Do not use `Conv2dProblemSize::operator==`
    or `Conv3dProblemSize::operator==` for cache/dispatch keys: both compare
    wrong fields and ignore `groups` (see the problem-model section).
    `activation_size`, `filter_size`, `output_size` and
    `implicit_gemm_problem_size` multiply `int` operands before widening to
    `int64_t` (2-D `:262-279`, `:329-357`; 3-D `:257-275`, `:306-334`), so
    large problems overflow. `Conv2dProblemSize::filter_size()` divides by
    `groups` (`:271`) but `Conv3dProblemSize::filter_size()` does not
    (`conv3d_problem_size.h:267`); output sizes use truncating division and
    are not positivity-checked (`conv2d_problem_size.h:182-183`;
    `conv3d_problem_size.h:197`).
15. **Zero/oversized shapes.** No constructor validates `N,H,W,C,K,R,S,P,Q`
    or `groups != 0`. `implicit_gemm_k_iterations` divides by
    `split_k_slices` and `groups`; a zero value divides by zero on the host.
    A zero `P*Q` makes the `FastDivmod` divisors zero in the optimized
    iterators.
16. **Specialization coverage.** `DefaultConv3dDgrad` defaults to
    `kOptimized + kStrided` (`kernel/default_conv3d_dgrad.h:75-76`) but only
    defines `kAnalytic + kStrided` (`:116-117`) and `kOptimized + kUnity`
    (`:225-226`); kOptimized+kStrided and kAnalytic+kUnity are absent, as are
    all 2-stage and SIMT 3-D dgrad builders. The 2-D wgrad specializations at
    `default_conv2d_wgrad.h:112`, `:228`, `:348`, `:464` and all four 3-D
    wgrad specializations take a free `OperatorClass` (verified at `:120`,
    `:236`, `:356`, `:472`; 3-D `default_conv3d_wgrad.h:107`, `:211`, `:320`,
    `:424`), not `OpClassTensorOp`. Several fusion/fprop/wgrad builders omit
    `StrideSupport` from the specialization arguments and therefore match only
    `kStrided` (see "Default kernel builders").

## MACA versus public / CUTLASS boundary

- **Inherited CUTLASS 2.10 structure.** All class names, the
  Fprop/Dgrad/Wgrad implicit-GEMM formulation, `DefaultConv2d*` builders,
  iterator algorithm split, `ThreadblockSwizzle` hierarchy, and all NVIDIA
  copyright headers are inherited. The public tree is not a newer algorithm;
  it is the same 2.10.0 Base lineage with `MCTLASS`/`mctlass` renames.
- **MACA edits already in the public tree.** `kThreadCount = 64 * WarpCount`
  and `threadIdx.x / 64` in the base and strided-dgrad kernels; `Semaphore`
  wait/release bodies gated on MACA macros; `TraceIteratorParams` disabled
  under `__MACA_ARCH__`; `mcStream_t`/`mcGetLastError`/`mcFuncSetAttribute`
  API names in the device layer.
- **SDK-only MACA work.** (a) The int8 stage-2
  `ImplicitGemmMultistage` specialization that uses
  `MacaRowMajorTensorOpMultiplicandConflictFreeCrosswise<8, kK>` /
  `MacaColumnMajorTensorOpMultiplicandConflictFreeCrosswise<8, kK>`,
  `__builtin_mxc_load_global_async128`, `__builtin_mxc_arrive(64)`, and
  `frontHalfMma`/`laterHalfMma`; the class declaration is at SDK `:565`,
  closing at SDK `:1042` (comment block starts SDK `:537`), and the enable_if
  is at SDK `:577-582`. (b) the matching `DefaultConv2dFprop` stage=2 kernel
  using `DefaultMacaEpilogueTensorOp`, at SDK
  `kernel/default_conv2d_fprop.h:1985-2100` (declaration `:2005`,
  `DefaultMmaCore` `:2029-2032`, epilogue `:2085-2091`). Both are absent from
  the public snapshot; the public tree has no `DefaultMacaEpilogueTensorOp`
  symbol at all (grep over public `include/` is empty). The SDK
  `DefaultMmaCore` specializations at
  `gemm/threadblock/default_mma_core_sm80.h:1420`, `:4047`, `:4301` select
  those MACA shared-memory layouts, so the conv specialization matches only
  when the selected core uses the 8-bit MACA crosswise layout.
- **Still NVIDIA-shaped / unusable on MACA.** The fused scale+bias+relu and
  fused-epilogue paths use 32-lane warp geometry, `__half2`-typed scale/bias
  iterators (`threadblock/predicated_scale_bias_vector_iterator.h:100`), a
  hard-coded `thread_id % 32` (`:147`), and inline PTX in dead `#else` blocks.
  `MmaDepthwiseSimt` hard-codes `ArchTag = arch::Sm50`
  (`warp/mma_depthwise_simt.h:121`), and depthwise is SIMT-only. Treat these
  as NVIDIA-legacy code that happens to compile, not as MACA features.
- **No production consumer.** `mctlassEx` and `mctlass/frontend_op` contain no
  conv include or call site. The public repo has no examples/tests. Every
  "works on C500" claim for this page would be an instantiation claim, not a
  measured one; none was compiled or run for this review.

## Vendored-tree conv copies

### FlashMLA `csrc/mctlass` @ `b246af19`

Different tree from both the public 2.20.2 and SDK 2.10.0 copies documented
above: every locator in the table below is FlashMLA
`csrc/mctlass/include/mctlass/conv/...` at
`b246af19465084b1a97d4de480c3ea0c1b356e4c`; do not reuse them for public/SDK.
Dormant vendor code at the pin: no non-vendor header includes `mctlass/conv/*`.
Header-derived; no compile or run.

| Finding | Locators (FlashMLA `b246af19`) | Detail |
|---|---|---|
| Fprop A/B per-group K extent disagrees | `threadblock/conv2d_fprop_filter_tile_access_iterator_analytic.h:162,212,214`; `threadblock/conv2d_fprop_activation_tile_access_iterator_analytic.h:160,216,218` | The filter computes `crs_per_group_ = S*R*ceil(channels_per_group/Shape::kRow)`; the activation iterator uses `Shape::kColumn`. For a non-square threadblock shape the two iterators wrap `crs_cnt_` at different per-group K extents, so the A and B iterators of one GEMM disagree. Source-level contract mismatch; whether an in-tree builder instantiates a non-square fprop shape is unverified. |
| Strided tile iterator drops the vector loop | `threadblock/conv2d_tile_iterator.h:146-160` vs `:291-307` | The generic wrapper loads one `AccessType` per `v < kAccessesPerVector` and advances the access iterator; the strided specialization has no `v` loop and writes only `frag_ptr[c + s*Iterations::kContiguous]`, so with `kAccessesPerVector > 1` the remaining fragment slots stay cleared. |
| Depthwise fp16 fast path is CUDA-only | `thread/depthwise_mma.h:120-135` | The `__half2`/`__hfma2` path is gated on `__CUDA_ARCH__ >= 600`; there is no `__MACA_ARCH__` branch, so MACA takes the scalar fallback. |
| Scale/bias access iterator admits 2x lanes | `threadblock/predicated_scale_bias_vector_access_iterator.h:279-281` | Under `#if 1`, `valid()` is `threadIdx.x < kThreads * 2`; the dead `#else 0` branch holds the inline PTX. This is the file's only 64-lane acknowledgement. |
| Fused scale/bias/relu remnants | `warp/scale_bias_relu_transform.h:85-86,107-108,147-148,203-204`; `:142` | `//#if defined(__MACA_ARCH__)` followed by `#if 0`; the live `#else` prints and `assert(0)`. `WgradScaleBiasReluTransform`'s operand is `Array<__half2, MmaScaleBiasPair>` `:142`. Confirms the public-tree reachability conclusion at this pin. |
| cp_async_nan feeds | `threadblock/implicit_gemm_fprop_fusion_multistage.h:465-466,558-559`; `threadblock/implicit_gemm_wgrad_fusion_multistage.h:452-453,531-532` | The fprop A and wgrad B fusion streams still request NaN fill, so the fusion mainloops remain tied to the 16-byte fp16 path already documented. |
| Launch-width split | `kernel/implicit_gemm_convolution.h:106`; `device/implicit_gemm_convolution.h:290`; `kernel/implicit_gemm_convolution_fusion.h:106`; `kernel/implicit_gemm_convolution_with_fused_epilogue.h:105` | Plain kernel `64*WarpCount`; plain device wrapper `block(64*kWarpCount)`; both fused kernels `32*WarpCount`. The public-tree 64-vs-32 split is unchanged at this pin. |
| Fusion/direct launch vs 64-lane indexing | `kernel/implicit_gemm_convolution_fusion.h:106,342-343`; `device/implicit_gemm_convolution_fusion.h:230`; `kernel/direct_convolution.h:262,425-426`; `device/direct_convolution.h:221` | Fusion and direct-conv kernels define/launch `32*WarpCount` but index `canonical_warp_idx()` (`threadIdx.x / 64`) and `threadIdx.x % 64`; the plain conv is 64-wide (`kernel/implicit_gemm_convolution.h:106`; `device/implicit_gemm_convolution.h:290`). At face value only half the declared physical warps launch while each 64-lane wave covers two logical 32-lane warps; runtime effect unverified. |
| Filter iterator byte scaling inverted | `threadblock/conv2d_fprop_filter_tile_access_iterator_analytic.h:189`; `threadblock/conv2d_fprop_filter_tile_access_iterator_few_channels.h:167` vs `threadblock/conv2d_fprop_filter_tile_access_iterator_optimized.h:215` | Analytic/few-channels do `pointer_offset * 8 / sizeof_bits<Element>` (inverse of the documented element unit); optimized does `* sizeof_bits / 8`. Inherited from public CUTLASS 2.10/2.11 and latent because the conv kernel only calls `add_pointer_offset` on `iterator_D` (`kernel/implicit_gemm_convolution.h:421`). |

### McFlashInfer `3rdparty/mcTlass` @ `4d23f89`

Locators: `McFlashInfer/3rdparty/mcTlass/include/mctlass/conv/...` at
`4d23f89fab846c48f40dc096a90fcb2b3ea3e006`; flashattn `8f27984` is
byte-identical for these files.

- `thread/depthwise_mma.h` (325 lines) is vendor-only (absent public/SDK) and is
  wired in by `warp/mma_depthwise_simt.h:46,269-278`. Its
  `DepthwiseDirectConvElementwiseInnerProduct` partial specialization omits the
  sixth `Enable` parameter (`thread/depthwise_mma.h:263-269`), so only
  `Enable=bool` matches, while the warp class passes `dp4a_type`
  (`warp/mma_depthwise_simt.h:261-278`), which is `int8_t` for interleaved int8
  layouts; xcore1000 probe: instantiation with `Enable=int8_t` is an undefined
  template.
- The half `__hfma2` body is gated on `__CUDA_ARCH__ >= 600`
  (`thread/depthwise_mma.h:120`), which mxcc does not define (probe), so MACA
  always takes the scalar loop `:131-134` (silent performance fallback).
- Production relevance is inferred: no McFlashInfer/flashattn/FlashMLA consumer
  uses depthwise conv. In flashattn, no non-vendor file includes
  `mctlass/conv/*`, `mctlass/epilogue/*` or `mctlass/gemm/*`; the non-vendor
  `mctlass` includes that do exist are type utilities (e.g.
  `csrc/flash_attn/flash_api/flash_api.h:16` `mctlass/numeric_types.h`;
  `csrc/flash_attn/flash_kernel/bwd_kernel/flash_bwd_preprocess_kernel.h:9-11`
  `mctlass.h`/`array.h`/`numeric_types.h`), and
  `csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h:10` is the only
  non-vendor include of `mctlass/layout/layout.h`.

## Verbatim anchor

`warp/scale_bias_relu_transform.h:85-110` (public; the SDK has the same
`#if 0` and a commented-out `printf` before `assert(0)` at `:109`):

```cpp
//#if defined(__MACA_ARCH__)
#if 0
    uint32_t *ptr_activations = reinterpret_cast<uint32_t *>(&activations);
    uint32_t const *ptr_scale_bias = reinterpret_cast<uint32_t const *>(&scale_bias);
    ...
#else
    // TODO: write emulation code
    printf("scale_bias_relu_transform.h L108 this function cannot working correctly now.\n");
    assert(0);
#endif
```

The SDK-only MACA gate (SDK `threadblock/implicit_gemm_multistage.h:577-582`):

```cpp
    typename std::enable_if<
    (std::is_same<typename SmemIteratorA_::Layout,
        typename layout::MacaRowMajorTensorOpMultiplicandConflictFreeCrosswise<
          sizeof_bits<int8_t>::value, Shape_::kK>>::value &&
      std::is_same<typename SmemIteratorB_::Layout,
        typename layout::MacaColumnMajorTensorOpMultiplicandConflictFreeCrosswise<
          sizeof_bits<int8_t>::value, Shape_::kK>>::value),
    bool>::type
```

## Evidence locators

- Public tree: `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/conv/`
  (66 files, 28,724 lines).
- SDK tree: `/opt/maca/include/mctlass/conv/` (66 files, 29,352 lines;
  MCTLASS 2.10.0 in MACA 3.8.2.6 per `/opt/maca/include/mctlass/version.h:4-6`).
- Delta audit: the 40 `conv/threadblock/` files are 16,071 public lines, of
  which 38 are byte-identical to SDK 2.10.0, one differs only in
  whitespace/comments (`threadblock/conv2d_params.h`), and one is substantive
  (`threadblock/implicit_gemm_multistage.h`, 542 public versus 1,051 SDK
  lines). The other 26 `conv/` files (`conv2d_problem_size.h`,
  `conv3d_problem_size.h`, `convolution.h`, and the `device/`, `kernel/` and
  `warp/` subdirectories) are 12,653 public lines, of which 24
  are byte-identical, one differs only in whitespace plus the `printf` bodies
  in `warp/scale_bias_relu_transform.h`, and one is substantive
  (`kernel/default_conv2d_fprop.h`, 1,989 public versus 2,108 SDK lines). The
  total +628 SDK lines are exactly +509 (multistage) and +119 (fprop).
- Only substantive SDK deltas: SDK
  `kernel/default_conv2d_fprop.h:1985-2100` and SDK
  `threadblock/implicit_gemm_multistage.h:565-1043` (comment block at `:537`);
  the other two diffs are whitespace/comment-only (`threadblock/conv2d_params.h`,
  `warp/scale_bias_relu_transform.h`). Every other locator on this page is a
  public-2.20.2 path at `3d125cdd`; locators prefixed SDK are SDK-only.
- MACA shared-memory layout selection:
  `/opt/maca/include/mctlass/gemm/threadblock/default_mma_core_sm80.h:1420-1424`,
  `:4047-4051`, `:4301-4305`; MACA epilogue:
  `/opt/maca/include/mctlass/epilogue/threadblock/default_epilogue_tensor_op.h:406`.
- Semaphore guards: `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass/semaphore.h:74-120`.
- Unrelated headers checked for the conv contract: `mctlass/matrix.h` and
  `mctlass/thread/matrix.h` are not included by any `conv/` header
  (`grep '#include "mctlass/matrix.h"' conv` is empty; the matrix-named
  includes in `conv/` are `mctlass/layout/matrix.h`, `mctlass/matrix_shape.h`,
  and `mctlass/matrix_coord.h`). `thread/matrix.h:65`
  contains `using Element = Element_;` with no `Element_` parameter and
  `:107` uses `__NV_STD_MIN`; it is a dead, uninstantiable helper, not part of
  the conv contract. Public and SDK `matrix.h` differ only in
  `set_slice3x3` vs `set_slice_3x3` at `:7828`, `:7848`, `:14008`, `:14028`.

## Status

Header-verified only. No conv kernel was instantiated, compiled, or launched
on C500/C550. All "dead" and "non-functional" statements follow from
`#if 0`, `assert(0)`, absent templates, or mismatched template parameter names
in the headers, and should be confirmed by a compile if a caller needs a
particular path. The split-K slice-coverage conclusion is an inference from
header arithmetic (slice sizing versus `k*Shape::kK` iterator offsets); a
compile/run with `split_k_slices = 2` and a channel count both above and below
`threadblock_K` would settle it.
