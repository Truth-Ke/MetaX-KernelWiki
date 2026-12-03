<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By API

MCTlass Base and MCTlassEx API records. Prefer MCTlassEx before writing a new kernel.

## base-template

- [`api-mctlass-arch-mma`](../wiki/api/mctlass-arch-mma.md) — mctlass::arch::MacaMma (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-authoring-guide`](../wiki/api/mctlass-authoring-guide.md) — mcTlass operator authoring (Base templates, Maca* device wrappers, mctlassEx frontend) (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-conv`](../wiki/api/mctlass-conv.md) — mctlass::conv::device::ImplicitGemmConvolution (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-cute-layer`](../wiki/api/mctlass-cute-layer.md) — cute (CUTLASS-3 CuTe layer shipped with MACA) (sdk: 3.8.2.6; chips: c500)
- [`api-mctlass-default-gemm`](../wiki/api/mctlass-default-gemm.md) — mctlass::gemm::kernel::DefaultGemm (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-device-gemm`](../wiki/api/mctlass-device-gemm.md) — mctlass::gemm::device::Gemm (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-epilogue`](../wiki/api/mctlass-epilogue.md) — mctlass::epilogue::thread::LinearCombination (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-example-dense-gemm`](../wiki/api/mctlass-example-dense-gemm.md) — mctlass::gemm::device::MacaGemmGrouped (problem_count=1 dense use) (sdk: 3.8.2.6; chips: c500)
- [`api-mctlass-gemm-kernel-catalog`](../wiki/api/mctlass-gemm-kernel-catalog.md) — mctlass::gemm::kernel (Gemm, GemmUniversal, GemmGrouped, RankK/2K, Symm, Trmm, Gemv, SparseGemm, and SDK-only Maca* kernels) (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-layout`](../wiki/api/mctlass-layout.md) — mctlass::layout::TensorOpMultiplicand family (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-multistage`](../wiki/api/mctlass-multistage.md) — mctlass::gemm::threadblock::MmaMultistage + CacheOperation::Builtin (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-public-core`](../wiki/api/mctlass-public-core.md) — mctlass core utilities: Matrix, Array/SubbyteReference, TensorRef/TensorView, scalar numerics, conversion, functional, platform (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-public-transform`](../wiki/api/mctlass-public-transform.md) — mctlass::transform::threadblock tile/vector iterators and pitch-linear thread maps (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-reduction`](../wiki/api/mctlass-reduction.md) — mctlass::reduction::device::TensorReduction (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-threadblock-catalog`](../wiki/api/mctlass-threadblock-catalog.md) — mctlass::gemm::threadblock (class catalog) (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-threadblock-mma`](../wiki/api/mctlass-threadblock-mma.md) — mctlass::gemm::threadblock::MmaMultistage (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-warp-mma`](../wiki/api/mctlass-warp-mma.md) — mctlass::gemm::warp::MmaTensorOp (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-warp-policy-catalog`](../wiki/api/mctlass-warp-policy-catalog.md) — mctlass::gemm::warp::{MmaTensorOpPolicy, MmaSimtPolicy, MmaTensorOp, MmaTensorOpFastF32, MmaComplexTensorOp, MmaGaussianComplexTensorOp, MmaSimt, MmaTensorOpWmma, SparseMmaTensorOp, MmaWithReductionTensorOp, MmaPlanarComplex, MmaTensorOpFragmentIterator, DefaultMma*} (sdk: 3.8.2.6; chips: c500, c550)

## ex-api

- [`api-mctlass-ex-contiguous-grouped-gemm`](../wiki/api/mctlass-ex-contiguous-grouped-gemm.md) — mctlassContiguousGroupedGemm / MacaContiguousGemmGroupedAdapter / ContinuousGroupedGEMM (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-ex-fused-moe`](../wiki/api/mctlass-ex-fused-moe.md) — mctlassMoeGemm / FusedMoeGEMM (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-ex-linear-combination-scale`](../wiki/api/mctlass-ex-linear-combination-scale.md) — mctlass::epilogue::thread::MacaLinearCombinationScale (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-ex-masked-grouped-gemm`](../wiki/api/mctlass-ex-masked-grouped-gemm.md) — MacaDefaultMaskedGroupedGemm / MacaMaskedGroupedGemmAdapter / MaskedGroupedGEMM (sdk: 3.8.2.6; chips: c500, c550)

## python-api

- [`api-mctlass-ex-hc-prenorm-gemm`](../wiki/api/mctlass-ex-hc-prenorm-gemm.md) — mctlassEx.HcPrenormGEMM (sdk: 3.8.2.6; chips: c500, c550)
- [`api-mctlass-ex-scaled-gemm`](../wiki/api/mctlass-ex-scaled-gemm.md) — mctlassEx.ScaledGEMM (sdk: 3.8.2.6; chips: c500, c550)
