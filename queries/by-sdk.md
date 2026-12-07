<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By SDK

Pages whose recorded SDK range includes this version. `sdk_versions` means observed or documented, not necessarily verified on hardware.

## SDK 3.8.2.6

- [`api-mctlass-arch-mma`](../wiki/api/mctlass-arch-mma.md) — mcTlass arch MMA and MACA builtins
- [`api-mctlass-authoring-guide`](../wiki/api/mctlass-authoring-guide.md) — mcTlass operator authoring guide
- [`api-mctlass-conv`](../wiki/api/mctlass-conv.md) — mcTlass convolution (Conv2d / Conv3d implicit GEMM)
- [`api-mctlass-cute-layer`](../wiki/api/mctlass-cute-layer.md) — mcTlass vendored CuTe layer
- [`api-mctlass-default-gemm`](../wiki/api/mctlass-default-gemm.md) — mcTlass DefaultGemm selection
- [`api-mctlass-device-gemm`](../wiki/api/mctlass-device-gemm.md) — mcTlass device GEMM
- [`api-mctlass-epilogue`](../wiki/api/mctlass-epilogue.md) — mcTlass epilogue
- [`api-mctlass-ex-contiguous-grouped-gemm`](../wiki/api/mctlass-ex-contiguous-grouped-gemm.md) — MCTlassEx contiguous grouped GEMM
- [`api-mctlass-ex-fused-moe`](../wiki/api/mctlass-ex-fused-moe.md) — MCTlassEx fused MoE GEMM
- [`api-mctlass-ex-hc-prenorm-gemm`](../wiki/api/mctlass-ex-hc-prenorm-gemm.md) — MCTlassEx HC prenorm GEMM
- [`api-mctlass-ex-linear-combination-scale`](../wiki/api/mctlass-ex-linear-combination-scale.md) — MacaLinearCombinationScale epilogue
- [`api-mctlass-ex-masked-grouped-gemm`](../wiki/api/mctlass-ex-masked-grouped-gemm.md) — MCTlassEx masked grouped GEMM
- [`api-mctlass-ex-scaled-gemm`](../wiki/api/mctlass-ex-scaled-gemm.md) — MCTlassEx ScaledGEMM
- [`api-mctlass-example-dense-gemm`](../wiki/api/mctlass-example-dense-gemm.md) — mcTlass dense GEMM example (C500, FP16/BF16)
- [`api-mctlass-gemm-kernel-catalog`](../wiki/api/mctlass-gemm-kernel-catalog.md) — mcTlass GEMM kernel-class catalog
- [`api-mctlass-layout`](../wiki/api/mctlass-layout.md) — mcTlass tensor-op layouts
- [`api-mctlass-multistage`](../wiki/api/mctlass-multistage.md) — mcTlass multistage and MACA async copy
- [`api-mctlass-public-core`](../wiki/api/mctlass-public-core.md) — mcTlass public core utilities
- [`api-mctlass-public-transform`](../wiki/api/mctlass-public-transform.md) — mcTlass transform iterators and thread maps
- [`api-mctlass-reduction`](../wiki/api/mctlass-reduction.md) — mcTlass reduction (TensorReduction, ReduceSplitK, thread/CTA reductions)
- [`api-mctlass-threadblock-catalog`](../wiki/api/mctlass-threadblock-catalog.md) — mcTlass threadblock operator catalog
- [`api-mctlass-threadblock-mma`](../wiki/api/mctlass-threadblock-mma.md) — mcTlass threadblock MMA mainloop
- [`api-mctlass-warp-mma`](../wiki/api/mctlass-warp-mma.md) — mcTlass warp MMA
- [`api-mctlass-warp-policy-catalog`](../wiki/api/mctlass-warp-policy-catalog.md) — mcTlass warp MMA policy and conversion catalog
- [`exp-c500-dense-bf16-tflops`](../sources/experiments/exp-c500-dense-bf16-tflops.md) — C500 observed dense BF16 and FP16 GEMM throughput
- [`exp-c500-device-query`](../sources/experiments/exp-c500-device-query.md) — C500 runtime device query (2026-11-30)
- [`exp-c500-device-selection`](../sources/experiments/exp-c500-device-selection.md) — C500 mc runtime device selection and logical renumbering (2026-12-04)
- [`exp-c500-gpubenchmark-matmul`](../sources/experiments/exp-c500-gpubenchmark-matmul.md) — C500 gpuBenchmark FP32 matmul measurement
- [`exp-c500-gpubenchmark-memory`](../sources/experiments/exp-c500-gpubenchmark-memory.md) — C500 gpuBenchmark memory measurements
- [`exp-c500-mcoplib-mla-offset`](../sources/experiments/exp-c500-mcoplib-mla-offset.md) — C500 fused MLA absorb 32-bit address overflow
- [`exp-c500-mcoplib-rms-norm`](../sources/experiments/exp-c500-mcoplib-rms-norm.md) — C500 mcoplib RMSNorm correctness and bandwidth lab (installed wheel)
- [`exp-c500-mctlass-base-gemm-mismatch`](../sources/experiments/exp-c500-mctlass-base-gemm-mismatch.md) — C500 mcTlass Base device::Gemm negative lab
- [`exp-c500-mctriton-vector-add-matmul`](../sources/experiments/exp-c500-mctriton-vector-add-matmul.md) — C500 mcTriton vector add and FP16 matmul
- [`exp-c500-tilelang-bf16-gemm`](../sources/experiments/exp-c500-tilelang-bf16-gemm.md) — C500 TileLang BF16 GEMM (installed 0.1.9+maca)
- [`exp-c500-tileops-scan-segments`](../sources/experiments/exp-c500-tileops-scan-segments.md) — C500 TileOPs segmented cumsum/cumprod regression
- [`sdk-maca-3-8-2-6`](../sources/sdk/3.8.2.6/environment.md) — MACA SDK 3.8.2.6 environment and MCTlass header manifest

## Version claims

- `vs-flashattn-2.25.2-branch` — MetaX-MACA/flashattn branch 2.25.2 (repository) versus installed flash_attn 2.6.3+metax3.8.2.2torch2.10
- `vs-mcoplib-0.4.10-runtime` — Runtime mcoplib 0.4.10 (built for MACA 3.8.0.25, min 3.7.0) versus repository snapshot tags up to 0.4.16
- `vs-mctlass-2.20.2-xcore1` — Installed SDK MCTLASS headers 2.10.0 on MACA 3.8.2.6 / C500 (xcore1000); C550 family-inherited from C500 (same XCORE 1.0, no C550 host). Public repo branch 2.20.2 is the same 2.10.0 Base lineage, not a newer SDK: 348/396 headers byte-identical to the SDK, 48 differ, 0 public headers missing (396 headers, no version.h/frontend_op)
- `vs-mctlassex-0.1.1` — mctlassEx 0.1.1+metax3.8.2.2torch2.10 on MACA 3.8.2.6 / C500; other SDK/package versions are separate evidence lines
- `vs-mxcc-1.0.0-target` — mxcc 1.0.0 (MACA 3.8.2) reports compute capability 8.0 for C500
- `vs-tilelang-0.1.9-maca` — TileLang 0.1.9+maca on torch 2.10.0+metax3.8.2.2
