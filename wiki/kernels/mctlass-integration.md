---
id: kernel-mctlass-integration
title: mcTlass consumer integration and reachability
type: kernel
chips: [c500, c550]
tags: [mctlass, mctlass-base, mctlass-ex, grouped-gemm, scaled-gemm, moe, flash-attention, flash-mla, quantization, contiguous-grouped-gemm, w4a16, w8a8, api-contract, kernel-selection, build, template-programming, xcore-1000, xcore-1500, maca, metax]
confidence: source-reported
reproducibility: snippet
kernel_types: [gemm, grouped-gemm]
languages: [mctlass-cpp, python, cuda-cpp, tilelang]
dtypes: [fp16, bf16, int8, int4, fp8-e4m3, uint8, fp32]
related: [kernel-dense-gemm, kernel-grouped-gemm, kernel-moe, kernel-quantization, kernel-flash-attention, kernel-flashmla, api-mctlass-authoring-guide, api-mctlass-ex-scaled-gemm, api-mctlass-ex-fused-moe, api-mctlass-ex-contiguous-grouped-gemm, api-mctlass-gemm-kernel-catalog, lang-mctlass, lang-tilelang-maca]
sources: [repo-mctlass-readme-mx, repo-mcoplib-readme, repo-vllm-metax-python-api-ops, repo-flashattn-readme, repo-flashmla-readme, repo-mcflashinfer-readme, repo-tilelang-metax-maca-backend, repo-flashattn-kernel-traits, repo-flashmla-kernel-traits, repo-sglang-mctlass, sdk-maca-3-8-2-6, commit-mcoplib-f325795aac1e, doc-mcoplib-moe-w4a16, doc-mcoplib-gemm-tn-configure]
variants:
  - variant_id: integration-mcoplib-contiguous-int8
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu
    code_sha256: 75e005ed7391e0dfe05d3957272dc555bad62d43331fba9ee8075a1064e23622
    backend: maca
    language: mctlass-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [int8, bf16]
      shape_constraints:
        - "A int8 row-major [sum(M_i),K]; per-expert B int8 column-major [N,K]; C bf16 row-major; contiguous grouped segments"
        - "seg_indptr[E+1] with [0]=0, weight_indices[E], m_num_tiles_indptr[E+1]; m_num_tiles_indptr computed with the same block_size_m"
        - "runtime selector (M/batchsize <=16 / <=32 / <=64&&K<4096 / else) -> 16/32/64/128x128x256; frontend template Stages=4, AlignmentA=16, AlignmentB=16, but the pipeline depth is not always 4 (i8 TN 128x128x128 group Mma hardcodes 2 stages; W8A16 entry passes 1); K%256 kernel contract"
      evidence_scope: "source read at 39511c53; pybind module and target removed, never built in this snapshot"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test"
      notes: "Source-only: f325795 removed the sgl_grouped_gemm_mctlass_int8 extension target. The launcher discards the returned Status."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none for this path"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Do not select until a build log and a numeric test exist."
  - variant_id: integration-mcoplib-moe-w4a16
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu
    code_sha256: 69a24e34845b97019bbdab42f0f60a07d30b0cb072942197d91bbd02dcc24cd3
    backend: maca
    language: mctlass-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [bf16, int4, uint8]
      shape_constraints:
        - "A bf16 row-major (T,K); B uint8-packed 4-bit column-major (E,N,K/2); C bf16 row-major; pack_factor=2"
        - "selector: K%32==0, N%2==0, group_size>=32 and power of two; mcoplib hardcodes group_size=64"
        - "mctlassMoeGemm, float accumulation on the W4A16 path (`MacaLinearCombinationMoe<float,2,...>`; the class typedef int32_t is not used by run_w4a16), AlignmentA=32, AlignmentB=128, one stage; TNT only; tiles 16x128x128 or 128x128x128"
      evidence_scope: "source read at 39511c53; extension target removed, never built in this snapshot"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test"
      notes: "Source-only: f325795 removed the sgl_moe_fused_w4a16 extension target. Launch uses assert(kSuccess), compiled out under NDEBUG."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none for the fused launch; a C500 CSV row times only the kernel-M query"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Do not select until a build log and a numeric test exist."
  - variant_id: integration-mcflashinfer-group-gemm
    repository: mcflashinfer
    source_commit: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
    code_path: include/flashinfer/gemm/group_gemm.cuh
    code_sha256: 3ab8849983bdac23e98cf6546d24fec3954b9ecf01d7705b279657be00149993
    backend: maca
    language: mctlass-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "fp16 or bf16 via DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FP16; TNT; Sm80 arch tag"
        - "DefaultGemmGrouped with threadblock 128x128x32, warp 64x64x32, instruction 16x8x16; stages 4 if smem/SM >= 147968 bytes else 2"
        - "device-only grouped arguments: all_problems is a GemmCoord* device array, threadblock_count=4, C and D alias y"
      evidence_scope: "source read at 4d23f89; the JIT include closure does not resolve (8 missing mctlass/util/* headers), so this is source-instantiated only, not a compiled kernel"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test"
      notes: "Not compilable at this pin and unreached: the op is registered but SegmentGEMMWrapper dispatches only sm90 or an sm80 torch.mm loop on cc 8.x; 8 mctlass/util includes are absent from the vendored bundle."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Do not present as a working grouped-GEMM backend; the include closure fails before launch."
correctness_status: unverified
benchmark_status: unmeasured
hardware_validation: unverified
evidence_basis: "Deep-pass-2 consumer slices c01, c02a, c02b, c03-c04, c05, c06, c07, c08, c09 read line by line at the pinned SHAs; the editor re-opened every locator cited here. The vendored-lineage counts were re-opened by a direct 546-path sha256 comparison at the pinned trees (deep3 E9); the C1 498/38/6/4 split is labelled source-reported. No consumer kernel was built or run in this audit; tilelang probe results are mxcc device-only compile probes. The dense example is the only runtime lab for the Base/public syntax."
---
# mcTlass consumer integration and reachability

This page answers one question: **which pinned MetaX repositories actually reach
an mcTlass API, through which call site, and does that path build?** A
repository is a *consumer* when its build puts an mcTlass header tree on the
include path **and** reachable code calls a symbol or instantiates a template
from it. Two tiers matter: an **operator consumer** reaches an mcTlass
GEMM/Ex surface; a **type-layer consumer** uses only scalar types,
`Array`/`NumericArrayConverter`, `fast_math` or CuTe atoms. Shipping a vendored
tree, including a header that is never used, or mentioning mcTlass in a comment
is not consumption.

Three artifacts are routinely conflated and must not be:

- the installed SDK (`/opt/maca/include/mctlass`, MCTLASS 2.10.0 in MACA 3.8.2.6),
- the public header tree pinned as branch 2.20.2 at `3d125cdd` (its README
  declares "MCTLASS 2.10 - August 2022"; there is no `version.h`),
- each consumer's vendored bundle (FlashMLA, flashattn, McFlashInfer), which is
  neither of the above; see [Vendored-tree lineage](#vendored-tree-lineage).

## Reachability map

| Repository (pinned commit) | Verdict | mcTlass surface actually reached | Reachable call site | Build status | Evidence |
|---|---|---|---|---|---|
| FlashMLA `b246af19465084b1a97d4de480c3ea0c1b356e4c` | **type-layer consumer** (no mcTlass operator/GEMM) | `mctlass::half_t`/`bfloat16_t`, `mctlass::ceil_div`, `Array`/`NumericArrayConverter` via `CONVERT_TENSOR_TYPE`, CuTe `MACA_16x16x16/32` atoms | `csrc/flash_kernel/kernel_traits.h:11-33`; `csrc/flash_api/flash_api.cpp:79,88`; `csrc/utils/utils.h:237-251` | Vendored `-I csrc/mctlass/include` wins (`setup.py:428-436`); no `mctlass::gemm`, `arch` or `frontend_op` | c01; locators re-opened |
| flashattn `8f279843ce18cb5c1c9e695267e28060d0b6273c` | **type-layer consumer** (no mcTlass operator/GEMM) | `mctlass::half_t`/`bfloat16_t`, `NumericArrayConverter`/`Array`, `fast_tanh`, bundled MACA MMA/copy atoms | `csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h:9-47`; `csrc/flash_attn/utils/utils.h:496-500,1917` | Vendored include first (`CMakeLists.txt:152`; `setup.py:221`); 284 xcore1000 + 158 xcore1500 generated TUs checked in; no `device::Gemm`/`GemmGrouped` | c02a, c02b, c03-c04 |
| McFlashInfer `4d23f89fab846c48f40dc096a90fcb2b3ea3e006` | **consumer, source-instantiated; not compilable at this pin** | Base `DefaultGemmGrouped` -> `device::GemmGrouped` | `include/flashinfer/gemm/group_gemm.cuh:62-86`; initialize/run `:95,:101` | JIT `-isystem` closure; 8 `mctlass/util/*` includes missing; op registered but cc 8.x never dispatches to it | c01, c05 |
| mcoplib `39511c53f37e309128284b5fd0097cbe3ee721de` | **consumer, unbuilt at HEAD** | Ex `mctlassContiguousGroupedGemm`, Ex `mctlassMoeGemm`, Base `MacaDefaultMaskedGroupedGemm` config | `op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu:33-43`; `op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu:26-35`; `op/sglang/include/gemm_tn_configure.h:68-95` (zero includers) | Both extension targets removed by `f325795`; historical targets at `04c43a8` lacked `$MACA_PATH/include` and `mctlassEx` | c06 |
| vLLM-MetaX `02de88f4cbfa8904c411b3835b37b363afebe405` | **consumer, runtime** | Python wheel `mctlassEx.ScaledGEMM` and `mctlassEx.FusedMoeGEMM`; SDK C++ `mctlassGemmScale` is conditionally built but bypassed by the plugin registry | wheel import `_python_api_ops.py:21-32`; ScaledGEMM `:342-400,953-1006`; MoE `:469-540`; dispatch `fused_moe.py:986-1104`; C++ `scaled_mm_c2x.cu:52-54` | Wheel pin `0.1.1+metax3.10.1.3torch2.13`; `ImportError` suppressed (no fail-fast); env switch `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE` default 1; C++ build requires non-empty `SCALED_MM_2X_ARCHS` (MACA build unverified) | c07 |
| tilelang-metax `d0232872e3c748f99ef81cd64200a5bcdb55955a` | **not-a-consumer** | None reachable; `gemm_sp.h` mctlass sparse chain is behind a never-set flag, `gemm.h` is never emitted | dense/sparse `T.gemm` emits `__builtin_mxc_mma_*` (`codegen_maca.cc:2744-2822`) | Preamble never includes `gemm.h`; `gemm_sp.h` gate `enable_sparse_gemm_{false}` (`codegen_maca.h:149`, `codegen_maca.cc:741-743`) | c08; mxcc probes |
| SGLang `5e6ce8f91a491df888b9fe07d4339f534c1bfd5e` | **operator consumer, runtime mctlassEx** | `ScaledGEMM`, `FusedMoeGEMM`, `MaskedGroupedGEMM`, `ContinuousGroupedGEMM`, `mctlassExHandleWrapper` W8A8/masked paths | `python/sglang/kernels/aot/python/sgl_kernel/cutlass_mm.py:38-63`; `kernels/ops/moe/fused_moe_triton_kernels.py:57-62,978`; `kernels/ops/moe/ep_moe_kernels.py:30,3041-3097`; `srt/layers/moe/moe_runner/deep_gemm.py:403-441,496-616` | Source-read only; no SGLang run in this audit | c3; 13 files / 14,319 lines read |

Repo scan result: `TileOPs-Metax`, `TileKernels-Metax`, `mcTriton-3.0`,
`mcTriton-3.6`, `gpuBenchmark`, `maca-samples` and `kda` contain **zero**
case-insensitive `mctlass` references in tracked files. `op_optimization` has
one documentation mention only. Duplicate working copies under
`/mnt2/kezengxiang/new` and `/2026` contain no `mctlass` reference and are not
separate consumers.

## Consumer call sites

### mcoplib (source-only at HEAD)

| Artifact | Instantiated surface | Locator | Build reality |
|---|---|---|---|
| contiguous INT8 grouped GEMM | `mctlassContiguousGroupedGemm<int8_t,RowMajor,int8_t,ColumnMajor,maca_bfloat16,RowMajor,float,Sm80,ScaleAvBv>` | `grouped_gemm_mctlass_int8_cuda.cu:33-43`; launch `:78`; pybind `grouped_gemm_mctlass_int8.cpp:4-10` | target removed by `f325795`; `.cu` is 80 lines, not 97 |
| W4A16 fused MoE | `mctlassMoeGemm<maca_bfloat16,RowMajor,uint8_t,ColumnMajor,maca_bfloat16,RowMajor,float,Sm80>` | `moe_fused_w4a16_cuda.cu:26-35,67-76`; launch `:114` | same removal; `assert(kSuccess)` at `:115` is NDEBUG-elided |
| masked INT8 config | `MacaDefaultMaskedGroupedGemm<...>::GemmKernel` + adapter, `MacaLinearCombinationScale<int32_t,4,float,bf16,ScaleAvBv>` | `gemm_tn_configure.h:68-95` | zero includers; never compiled from this tree |

Historical build: at `04c43a8`, `setup.py:632-636` registered
`mcoplib.sgl_moe_fused_w4a16` and `mcoplib.sgl_grouped_gemm_mctlass_int8`, and
`CMakeLists.txt:608-666` defined both under `BUILD_SGLANG_SUBMODULE`. Unlike
`sgl_kernel` (`CMakeLists.txt:565,569`), neither target added
`$MACA_PATH/include` or linked `mctlassEx`. At HEAD `grep mctlass` over
`setup.py`/`CMakeLists.txt` is empty; `setup.py:838-841` registers only
`sgl_kernel` and `sgl_grouped_gemm_cuda`. Importing either removed module
fails. The historical targets may therefore never have compiled even before
removal.

Contract traps recorded by the audit: `get_blocksize_m` returns `-1` on an
unsupported pair and pybind passes it through; `can_implement` is never called
and the device one is a `kSuccess` stub; the launcher discards the returned
`Status`; the frontend rewrites `lda/ldb/ldc/ldd` to `K,K,N,N`, so caller
strides are ignored.

### vLLM-MetaX (runtime through the wheel)

Two surfaces must not be merged:

1. **Python wheel** `mctlassEx`. The only import site is
   `_python_api_ops.py:21-32` under `contextlib.suppress(ImportError)`. A
   missing wheel imports cleanly, registers custom ops whose fakes return `c`
   for MoE (ScaledGEMM/FP8-block fakes return `torch.empty`),
   and fails at first real call on an `assert`. Pin:
   `mctlassEx==0.1.1+metax3.10.1.3torch2.13` with
   `torch==2.13.0+metax3.10.1.3` (`requirements/maca_private.txt:25,9`). This
   is a different evidence line from the 3.8.2.6 SDK lab on the API pages; do
   not transfer verified 3.8.2.6 behaviours to it.
2. **C++ SDK headers**. `scaled_mm_c2x.cu:52-54` instantiates
   `mctlassGemmScale<...,Sm80,...>` and is built when `SCALED_MM_2X_ARCHS` is
   non-empty (`CMakeLists.txt:348-371`), exposed as
   `_C.cutlass_scaled_mm[_azp]` (`torch_bindings.cpp:127-141`). The plugin
   registry path calls the wheel instead, so this build is not exercised by
   serving.

Call-site detail lives on the API pages: `api-mctlass-ex-scaled-gemm` (W8A8
TNT, AZP, FP8 blockwise; consumer N%16 assert only on the AZP entry) and
`api-mctlass-ex-fused-moe` (W8A8/W4A8/FP8/W4A16/MXFP4/BF16 reachability,
kernel-M query). Code hashes for the consumer files at this pin:
`_python_api_ops.py` `440da3d7...`, `fused_moe.py` `95e2c479...`.

Dispatch gates that change reachability: the env switch defaults to 1
(`envs.py:65-68`); W4A8 with env=0 raises instead of falling back
(`fused_moe.py:922-926`); MXFP4 has **no** env gate (`fused_moe.py:1062-1076`)
and is reachable only where `supports_fp8()` holds (`triton_moe.py:160-168`);
W4A16 requires env + bf16 + a block shape (`triton_moe.py:907-914`).

### McFlashInfer (source-instantiated, not compilable)

`group_gemm.cuh:62-86` instantiates the Base grouped API with
`GemmShape<128,128,32>` / `<64,64,32>` / `<16,8,16>`, stages 4 or 2 from a
147968-byte smem threshold (`:39-46`), and calls
`initialize(args,nullptr,stream)` / `run(stream)` (`:95,:101`). Two independent
reasons it is not a working path: the vendored bundle lacks the eight
`mctlass/util/*` headers that `cutlass_utils.cuh:36-43` includes (no `util/`
and no `tools/` directory), and the registered op is never selected on cc 8.x.

### SGLang (runtime mctlassEx consumer)

`MetaX-MACA/sglang` at `5e6ce8f9` is the second runtime consumer after
vLLM-Metax. It calls the Python package directly:

- W8A8: `cutlass_mm.py` rejects non-BF16 output (`:9-12`); 2-D uses
  `mctlassExHandleWrapper().mctlass_w8a8_scaled_mm_azp` with an explicit
  stream (`:38-52`); 3-D with bias loops per group because the batch GEMM
  shares one bias (`:54-63`).
- Fused MoE: `fused_moe_triton_kernels.py` imports `FusedMoeGEMM` when
  `ENABLE_MCTLASS_FUSED_MOE_PYTHON_API` is 1 (`:57-62`). The
  `mctlass_output_supported` guard at `:855-867` (bias None, contiguous C)
  is computed and never read; the INT8 W8A8 branch at `:978-983` is gated
  only by the env flag, passes bias `None`, and makes the output contiguous
  with `C.view(-1, C.size(-1)).contiguous()` (`:981`), so a C that cannot be
  viewed raises before the GEMM. The
  call contract is 17 positional arguments
  `(M,N,K,E,EM,top_k,A,B,C1,A_scale,B_scale,None,topk_weights,sorted_ids,expert_ids,num_tokens_post_padded,mul_routed_weight)`
  plus `filter_expert`; FP8 adds `use_fp8` and blockwise scale-layout kwargs,
  and transposes the scales (`:983-1019`); INT4 W4A8 passes `B.view(quint4x2)`
  (`:1020-1041`); INT4 W4A16 hardcodes `group_size=32` even though only
  `block_shape[1] > 0` is asserted (`:1042-1049`).
- Grouped: `ep_moe_kernels.py` imports `MaskedGroupedGEMM` and
  `ContinuousGroupedGEMM` (`:30`); `ENABLE_MACA_SGLANG_GROUPED_GEMM_MCTLASS_INT8`
  defaults to 1 (`:33-35`). The int4-W4A8 and int8 branches both call
  `ContinuousGroupedGEMM.get_blocksize_m` then `compute_m_num_tiles_indptr`
  then the 10-argument call (`:3041-3073`, `:3083-3097`); the Triton path is the
  fallback.
- DeepGEMM wrapper: `entrypoint.py` selects `mctlassEx` when importable
  (`:56-59`); its direct clamp 7-arg `mctlass_masked_group_gemm` call
  (`:168-187`) and SBO `MaskedGroupedGEMM` call (`:194-213`) are reached only
  from a runner that is never dispatched at this pin, so they are dead
  branches. The live masked W4A8 path is `moe_runner/deep_gemm.py:496-616`
  (dispatched from `:403-441`), MACA-only. The clamp branch does not forward
  the `clamp_limit` value, only selects the wrapper; the value is otherwise
  unused.

Source-read only; no SGLang serving run was made here. All 13
mcTlass-referencing SGLang files (14,319 lines) were read at pin `5e6ce8f9`;
see `sources/repos/sglang/README.md:17-19`.

## Build and reachability notes

- **Vendored include roots beat the SDK.** FlashMLA adds
  `csrc/mctlass/include` (`setup.py:428-436`), flashattn adds it first
  (`CMakeLists.txt:152`, `setup.py:221`), and McFlashInfer adds
  `data/cutlass/include` + `data/cutlass/tools/util/include`
  (`flashinfer/jit/env.py:48-49`). None of them reads
  `/opt/maca/include/mctlass` for these TUs.
- **McFlashInfer include closure is broken.** The 8 missing `mctlass/util/*`
  paths resolve only if an external CUTLASS supplies `tools/util/include`; the
  vendored tree has no `tools/` directory. This is the only hard build-wiring
  defect found in the consumer set.
- **`flash::gemm*` is not mcTlass.** FlashMLA/flashattn implement their own
  `flash::gemm`, `gemm_rs` and copy helpers; only the type/CuTe layer comes
  from the bundle.
- **tilelang's dead headers cannot bind codegen types.** `gemm.h`'s only trait
  is `DispatchInstruction<half_t,half_t,float>` where `cute::half_t` is
  `mctlass::half_t`, while codegen's `half_t` is `__half` (`common.h:59`); an
  mxcc device-only probe fails on undefined
  `cute::DispatchInstruction<__half,__half,float>` (`gemm.h:81`). `gemm_sp.h`
  expects `mctlass::half_t` and a 32-lane warp, while TileLang emits `__half`
  and 64-lane warps.

## Vendored-tree lineage

The c09 drift audit sha256'd and line-counted every file in the public tree,
the installed SDK and all three vendor trees; deep3 C1/F2/F3/F4a/I2a2
re-opened the vendor pins and the slice censuses. None of these trees is
interchangeable.

| Tree | Content provenance | File set | vs public `3d125cdd` | Version identity |
|---|---|---|---|---|
| Public mcTlass (branch 2.20.2) | `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` | 396 `include/mctlass` headers + README/LICENSE/.gitignore; no `cute/` | reference | `README_MX.md:1-3` says "MCTLASS 2.10 - August 2022"; no `version.h`; CUTLASS-2.10-era plus Maca specializations |
| Installed SDK MACA 3.8.2.6 | `/opt/maca/include/mctlass` (MCTLASS 2.10.0); `cute/` at `/opt/maca/include/cute` | 396 shared mctlass paths + 256 SDK-only files (`util/` 54, `frontend_op/`, `library/`, `maca_*`); 71 cute headers | 395 shared mctlass headers with each vendor; byte-identical mctlass: 80 FlashMLA / 86 flashattn / 86 McFlashInfer; cute identical: 60/71, 62/71, 62/71 | `version.h`: `MCTLASS_MAJOR 2`, `MCTLASS_MINOR 10` (2.10.0) |
| V1 FlashMLA `csrc/mctlass` | content added by `d4d889`; repo HEAD `b246af19` (merge of `82c9f1b`, which adds only `LICENSE.txt` among mctlass paths) | 548 files at HEAD: 546 headers (475 mctlass + 71 cute) + LICENSE/.gitignore | 80/546 headers identical (81 files incl .gitignore at HEAD); 316 changed (315 hdr + LICENSE); 151 added; 2 removed | no README, no `version.h`; 262/475 headers 2017-2023 and 178 still 2017-2022; only its LICENSE.txt carries the MetaX 2026 line |
| V2 flashattn `csrc/mctlass` | root `3251083` adds the 546 headers; `b04811c` modifies 17 of them; repo HEAD `8f27984` merges it | 546: 475 mctlass + 71 cute | 88/546 headers identical; 307 changed hdr; 151 added; 4 removed | same header years; no LICENSE.txt, so no MetaX line |
| V3 McFlashInfer `3rdparty/mcTlass` | `4d23f89` root | 547: 475 mctlass + 71 cute + .gitignore | 88/546 headers identical (89 files incl .gitignore); 307 changed hdr; 151 added; 3 removed | same header years; no LICENSE.txt; trimmed CuTe SM80 subset |

- **Measured census at the pinned HEADs (verified by direct 546-path sha256
  comparison):** 504 headers are identical across V1/V2/V3. Pairwise deltas:
  V1-V2 38, V1-V3 42, V2-V3 9; in category terms, 38 differ in both V2 and
  V3 from V1, 0 only in V2, 4 only in V3. This is the authoritative count.
- **C1 vendor-add census, source-reported only:** 498 of 546 identical across
  all three, 38 with V2=V3 but different from V1, 6 only in V2, and 4
  pairwise-distinct (all three differ). A direct comparison at the pinned
  trees gives a different split (504 identical / 38 differing in both V2 and
  V3 from V1 / 0 only in V2 / 4 only in V3); the pinned V2 includes
  `b04811c`, so the vendor-add and pinned categories must not be mixed. C1
  named four all-three files; at the pins `cute/arch/util.hpp` and
  `mctlass/arch/memory_sm75.h` are V2=V3, while
  `mma_tensor_op_tile_iterator.h` and `numeric_conversion.h` differ pairwise
  in all three.
- **Added set is identical in all three vendors: 151 files (71 cute + 80
  mctlass).** It is the structural source of nearly all additions: full CuTe
  tree, `cute/arch/mma_sm90*.hpp`, `mctlass/arch/barrier.h`,
  `mctlass/arch/mma_sm90.h`, `mctlass/pipeline/sm90_pipeline.hpp`,
  `mctlass/float8.h`, `gemm/collective/*`, `epilogue/collective/*`,
  `gemm_universal.hpp`, `gemm/dispatch_policy.hpp`. The SDK also ships a
  71-header `cute/` layer, so "vendor-only" is true relative to public, not
  relative to the SDK.
- **Removed in all three:** `README_MX.md` and
  `gemm/warp/mma_tensor_op_tile_precompute_iterator.h`; flashattn also drops
  `.gitignore` and `LICENSE.txt`, McFlashInfer also drops `LICENSE.txt`.
- **Changed:** 210/200/199 substantive paths, 105/106/107
  copyright-year/whitespace boilerplate paths, 1/1/1 whitespace-only
  (FlashMLA/flashattn/McFlashInfer). The vendors are newer than public on the
  upstream axis (CuTe, SM90 TMA, warp-specialized/pingpong collectives,
  pipeline/barrier, float8; 262/475 headers moved to a 2023 end year while 178
  remain 2017-2022) but are **not supersets**:
  public's MACA Base specialization layer is absent (`mma_multistage.h`
  6121 -> 745 lines; `functional.h` 2380 -> 533; `arch/mma_sm80.h`
  2805 -> 2339; `mma_tensor_op_tile_iterator.h` 14407 -> 10135), and public
  keeps MACA-only interop the vendors drop (`__maca_bfloat16`,
  `__NATIVE_VECTOR__(4,int) v4i`, `__MXCC__` guards).
- **Vendor-vendor:** the 151-file addition set is identical, but the copies
  are not: V1-V2 38 files differ (small line changes), V1-V3 42, V2-V3 9.
  McFlashInfer's CuTe SM80 subset is trimmed/older
  (`cute/arch/mma_sm80.hpp` 2714 -> 2473, `atom/mma_traits_sm80.hpp`
  604 -> 484, `swizzle.hpp` 527 -> 499).
- **`set_slice_3x3` spelling:** in `matrix.h`, FlashMLA and flashattn each
  carry 8 correct occurrences (4 definitions + 4 calls) and zero
  `set_slice3x3`; McFlashInfer and public keep 4 definitions plus 4 broken
  `set_slice3x3` calls (`matrix.h:7828,7848,14008,14028`). Tree-wide the
  counts are 9 correct for FlashMLA/flashattn and 5 correct + 4 broken for
  McFlashInfer/public: `quaternion.h:329` carries the fifth correct call.
  SDK 3.8.2.6 has 9 correct. Public's rotation/reflection path therefore
  does not parse if instantiated, and McFlashInfer retains the same defect.
- **Slice-level drift (sha256, denominators are slice sizes, not the
  546-header tree):** F2 (92 `gemm/device`+`gemm/kernel` files) 19 identical
  / 53 differ / 20 absent vs public; F3 (80 `gemm/thread`+`threadblock`+
  `warp` files) 69/80 identical to flashattn (11 comment-only) and 40/35/5
  vs public; F4a (179 `epilogue`+`conv`+`layout` files) 173/6/0 vs flashattn
  and 7/144/28 vs public; I2a2 (44 McFlashInfer `gemm/thread`+`epilogue`
  files) 4/27/13 vs public (same counts vs the SDK), while flashattn is
  44/44 identical and FlashMLA 42/44.
- **Include wiring and closure:** FlashMLA `setup.py:435` (closure 75 = 47
  mctlass + 28 cute, fully resolvable); flashattn `CMakeLists.txt:152` and
  `setup.py:221` (closure 75, resolvable); McFlashInfer packages
  `3rdparty/mcTlass` as `flashinfer.data.cutlass` (`pyproject.toml:60`),
  symlinks it (`custom_backend.py:35`), and adds both include roots
  (`flashinfer/jit/env.py:48-49`). McFlashInfer's closure is 282 (212 mctlass
  + 70 cute), but the tree has no `tools/` directory and eight uncommented
  `mctlass/util/*` includes are absent; `group_array_problem_shape.hpp` is
  commented out.
- **Rule:** consumer locators are repo-relative to the consumer pin. Never
  paste public 2.20.2 or SDK 3.8.2.6 line numbers into a vendor-consumer claim,
  and do not treat a vendor copy as either tree.

## Correctness and performance

- Every consumer row is `correctness: unverified`, `performance: unmeasured`.
  The deep pass performed no consumer build and no kernel launch.
- FlashMLA/flashattn conclusions are header-derived. McFlashInfer's compile
  failure is inferred from the header inventory plus an `mxcc -E` probe, not a
  full translation-unit build. TileLang results are mxcc 1.0.0 device-only
  probes.
- No consumer path on this page is runtime-verified. The wiki's runtime labs
  cover the dense example (Base, `api-mctlass-example-dense-gemm`) and the
  C500 W8A8 ScaledGEMM wrapper (`api-mctlass-ex-scaled-gemm`); neither
  exercises the consumer integrations above.

## Call-site shapes

```cpp
// mcoplib contiguous INT8 grouped GEMM (source-only; target removed)
using Op = mctlassContiguousGroupedGemm<int8_t, mctlass::layout::RowMajor,
    int8_t, mctlass::layout::ColumnMajor, maca_bfloat16,
    mctlass::layout::RowMajor, float, mctlass::arch::Sm80,
    mctlass::epilogue::thread::ScaleType::ScaleAvBv>;
// arguments: kGroupedContiguous + {scale_a, scale_b} + {A,B,C,seg_indptr,
// weight_indices,m_num_tiles_indptr,...}; launch mctlass_op(arguments,NULL,stream)
```

```python
# vLLM-MetaX wheel facade (only import site is _python_api_ops.py:21-32)
from mctlassEx import ScaledGEMM, FusedMoeGEMM   # under contextlib.suppress(ImportError)
```

```cpp
// McFlashInfer Base grouped GEMM (source-instantiated; include closure broken)
using GemmKernel = typename mctlass::gemm::kernel::DefaultGemmGrouped<
    DType, mctlass::layout::RowMajor, mctlass::ComplexTransform::kNone, 8,
    DType, WEIGHT_LAYOUT, mctlass::ComplexTransform::kNone, 8,
    DType, mctlass::layout::RowMajor, float, mctlass::arch::OpClassTensorOp,
    mctlass::arch::Sm80, mctlass::gemm::GemmShape<128,128,32>,
    mctlass::gemm::GemmShape<64,64,32>, mctlass::gemm::GemmShape<16,8,16>,
    Epilogue, Swizzle, NUM_STAGES>::GemmKernel;
```

## Evidence locators

| Claim | Locator (tree) | Status |
|---|---|---|
| FlashMLA type/CuTe-only surface | `csrc/flash_kernel/kernel_traits.h:11-33`; `csrc/flash_api/flash_api.cpp:79,88`; `csrc/utils/utils.h:237-251` (FlashMLA `b246af1`) | verified by reading |
| FlashMLA vendored include wins | `setup.py:428-436` (FlashMLA `b246af1`) | verified |
| flashattn type/CuTe surface | `csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h:9-47`; `csrc/flash_attn/utils/utils.h:496-500,1917` (flashattn `8f27984`) | verified |
| flashattn vendored include | `CMakeLists.txt:152`; `setup.py:209-222` (flashattn `8f27984`) | verified |
| McFlashInfer Base grouped instantiation | `include/flashinfer/gemm/group_gemm.cuh:62-86,95,101` (McFlashInfer `4d23f89`) | verified |
| McFlashInfer missing util includes | `include/flashinfer/cutlass_utils.cuh:36-43`; tree has no `mctlass/util/` or `tools/` (McFlashInfer `4d23f89`) | verified + `mxcc -E` probe |
| mcoplib contiguous INT8 surface | `op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu:16-43,67-79` (mcoplib `39511c53`) | verified |
| mcoplib W4A16 surface | `op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu:16-35,90-115` (mcoplib `39511c53`) | verified |
| mcoplib target removal | `f325795`; historical `04c43a8:setup.py:632-636`, `CMakeLists.txt:608-666`; HEAD `setup.py:838-841` has no mctlass | verified from git history |
| vLLM wheel import/pin | `_python_api_ops.py:21-32`; `requirements/maca_private.txt:25,9` (vLLM-MetaX `02de88f4`) | verified |
| vLLM ScaledGEMM call chain | `_python_api_ops.py:342-400,953-1006`; `registry/linear_kernels/int8.py:27-73` (vLLM-MetaX `02de88f4`) | verified |
| vLLM FusedMoe dispatch gates | `fused_moe.py:922-926,986-1104,1268-1292`; `triton_moe.py:907-914,160-168` (vLLM-MetaX `02de88f4`) | verified |
| tilelang emits builtins, not mcTlass | `src/maca/codegen/codegen_maca.cc:2744-2822`; `codegen_maca.h:149`; `gemm_sp.h:4,174-183` (tilelang-metax `d0232872`) | verified + mxcc probes |
| Vendored-tree drift counts | c09 audit over public `3d125cdd`, SDK 3.8.2.6, and the three vendor roots | verified by sha256/line-count |

## Open items

- vLLM-MetaX is registered `variant_source: false` in `data/repos.yaml`
  (consumer evidence only), so its two call sites are recorded in the table
  above rather than as kernel variants. A registry change would be needed to
  promote them. For the same reason, `query.py --repo tilelang-metax` does not
  return this page (tilelang is a negative row, not a variant); query by page
  id or text instead.
- The consumer wheel `0.1.1+metax3.10.1.3torch2.13` has no lab: AZP, FP16
  output and W4A8 int8xquint4x2 reachability are unverified on it.
- mcoplib's historical mctlass targets may never have compiled; no build log
  exists in the snapshot.
- c09 leaves the large rewrites (`mma_tensor_op_tile_iterator.h`,
  `functional.h`, `array.h`, `numeric_conversion.h`, etc.) diffed and sized but
  not read line by line; no claim here depends on their unread hunks.
