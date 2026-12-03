---
id: kernel-grouped-gemm
title: Grouped GEMM and masked grouped GEMM on MACA
type: kernel
chips: [c500, c550]
tags:
  - maca
  - metax
  - grouped-gemm
  - gemm
  - masked-grouped-gemm
  - contiguous-grouped-gemm
  - persistent-kernels
  - mctlass
  - mctlass-base
  - mctlass-ex
  - template-programming
  - kernel-selection
  - shared-memory-tiling
  - tile-scheduling
  - wave-mapping
  - benchmark-suite
  - test
confidence: source-reported
reproducibility: snippet
kernel_types: [grouped-gemm, gemm, masked-grouped-gemm, contiguous-grouped-gemm]
languages: [mctlass-cpp, tilelang, cuda-cpp]
dtypes: [fp16, bf16, int8, fp32]
related: [kernel-moe, kernel-quantization, kernel-paged-attention, kernel-dense-gemm, kernel-mctlass-integration, api-mctlass-ex-contiguous-grouped-gemm, api-mctlass-ex-masked-grouped-gemm, api-mctlass-ex-fused-moe]
sources:
  - doc-mcoplib-gemm-tn-configure
  - doc-mcoplib-moe-w4a16
  - doc-mcoplib-code-structure
  - repo-mctlass-readme-mx
  - repo-tileops-readme
  - repo-mcflashinfer-readme
  - repo-sglang-mctlass
  - sdk-maca-3-8-2-6
  - exp-c500-device-query
  - commit-mcoplib-f325795aac1e
  - repo-vllm-metax-python-api-ops
  - repo-vllm-metax-fused-moe-utils
  - repo-vllm-metax-release-notes
version_sensitive: vs-mctlass-2.20.2-xcore1
contracts:
  - contract_id: grouped-gemm-contiguous
    operator: grouped-gemm
    operator_aliases: [group_gemm, grouped_gemm, contiguous-grouped-gemm]
    semantics: "C[offset_i:offset_i+M_i, :] = A[offset_i:offset_i+M_i, :] * B_i; groups packed along M"
    variants:
      - grouped-mcoplib-mctlass-int8
      - grouped-mctlass-device
      - grouped-tileops-general
      - grouped-mcflashinfer-segment
    match:
      grouping: contiguous
      layout: [NT, NN, TN, TT]
      dtype: [fp16, bf16, int8]
    fields:
      A: "packed rows [sum(M_i), K]; the segment table is seg_indptr/batch_sizes"
      B: "per-group panel; layout depends on the entry (N,K or K,N)"
      C: "packed rows [sum(M_i), N]; overwritten per group"
      segment_table: "seg_indptr, weight_indices, batch_sizes or batch_offsets"
    pending: [segment_table_dtype, group_count, empty_group_policy, alignment]
    boundary: "Contiguous group packing only. Masked grouped GEMM is a different contract (fixed tile plus mask); use masked-grouped-gemm."
    evidence: [doc-mcoplib-gemm-tn-configure, doc-mcoplib-moe-w4a16, repo-tileops-readme]
  - contract_id: masked-grouped-gemm
    operator: masked-grouped-gemm
    operator_aliases: [masked_grouped_gemm, moe-masked-gemm]
    semantics: "fixed MxNxK GEMM per group tile; a mask disables inactive groups or rows, and disabled rows are not accumulated"
    variants: [grouped-mcoplib-tn-config]
    match:
      grouping: masked
      layout: row-major
      dtype: [int8, bf16]
      mask: required
    fields:
      mask: "per-row or per-group mask; inactive rows are not accumulated"
      gemm_shapes: "fixed [M,N,K] rather than a ragged segment table"
      scales: "MacaLinearCombinationScale / ScaleAvBv in the mcoplib template; Python MaskedGroupedGEMM has its own A/B scale rules"
    pending: [mask_dtype, mask_layout, group_count, empty_group_policy, alignment]
    boundary: "Masked or fixed-shape grouped GEMM only. The mcoplib template configuration is unbuilt at HEAD; the SDK Python MaskedGroupedGEMM is a separate API page. Do not substitute a contiguous grouped kernel without checking the mask semantics."
    evidence: [doc-mcoplib-gemm-tn-configure, sdk-maca-3-8-2-6, repo-vllm-metax-release-notes]
variants:
  - variant_id: grouped-mcoplib-mctlass-int8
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
        - "A int8 row-major [M,K]; per-group B int8 column-major [N,K]; C bf16 row-major [M,N]"
        - "contiguous grouped layout: seg_indptr, weight_indices, m_num_tiles_indptr, scale_a, scale_b"
        - "The .cu fixes no CTA: the SDK frontend selects tile-M at run time (M/batch <=16, <=32, <=64 && K<4096, else 128); it passes the template argument Stages=4, AlignmentA=16, AlignmentB=16, but the pipeline depth is not always 4 (the i8 TN 128x128x128 group Mma hardcodes 2 stages; the W8A16 entry passes 1); the i8 kernels assume K%256"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test"
      notes: "The file and its pybind module are present, but commit f325795 removed the sgl_grouped_gemm_mctlass_int8 target from CMakeLists.txt and setup.py. This is source-only code."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "NOT built by CMake per inventory. Do not treat as a working implementation until a build log and test exist."
  - variant_id: grouped-mcoplib-tn-config
    repository: mcoplib
    source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
    code_path: op/sglang/include/gemm_tn_configure.h
    code_sha256: a4d6c04f19307ee525fbb7cd48216ee0d0c4e0d6b6dd6bb6b0ecc41233ee342e
    backend: maca
    language: mctlass-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [int8, bf16]
      shape_constraints:
        - "MacaDefaultMaskedGroupedGemm with MacaMaskedGroupedGemmAdapter and MacaLinearCombinationScale"
        - "ScaleBiasKind ScaleAvBv; ElementAccumulator int32; C bf16"
        - "CTA 128x128x256, warp 64x64x256, instruction 16x16x16"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "header-only configuration; no test"
      notes: "This is the masked-grouped INT8 configuration, not the contiguous-grouped .cu above. The header has zero includers at HEAD and no build target."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Reference configuration only; one real tile choice, not a universal optimum."
  - variant_id: grouped-mctlass-device
    repository: mctlass
    source_commit: 3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d
    code_path: include/mctlass/gemm/device/gemm_grouped.h
    code_sha256: 35e7e6e0844f6e5201100ba196e70c7e9b2309ce4d788d604d9697d7d2a8e53e
    backend: maca
    language: mctlass-cpp
    applicability:
      chips: [unknown]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "GemmGrouped<GemmKernel_> over BaseGrouped; per-group ProblemSize and Arguments"
        - "header-only template; the caller supplies layouts, MMA policy, epilogue, and host problem arrays"
        - "the public snapshot has no cute/ tree and no MACA_16x16 MMA atoms"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "none"
      notes: "No tests, examples, CMake, or benchmark in the public mcTlass snapshot."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Use for template structure/history only; the SDK headers are the compile-time truth."
  - variant_id: grouped-tileops-general
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/gemm/grouped/general.py
    code_sha256: 9ed8dd6a4ad0997e06d59de6bbd4df7afc4561d01802a4108316729bca845a4f
    backend: hybrid
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "four layouts: NT/NN/TN/TT via trans_a/trans_b"
        - "a [M,K] or [M,N]; b [G,K,N], [G,N,K], [M,K], or [K,M]; batch_sizes/batch_offsets"
        - "M,G,N,K > 0; output [M,N] or [G,N,K]"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_grouped_gemm.py
        - tests/kernels/test_grouped_gemm_template.py
      tolerance: "workloads/numerics.py defaults: fp16 rtol=atol=1e-3, bf16 1.6e-2"
      notes: "Manifest GroupedGEMMFwdOp at src/tileops/manifest/spec/gemm.yaml:189; tests read, not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_grouped_gemm.py"
    selection:
      status: supported
      preferred_for: []
      supersedes: []
      notes: "The MACA branch uses _MACA_DEFAULT_CONFIGS (block_m 64/128, block_n 128/256, block_k 32/64, stages 1/2, threads 128)."
  - variant_id: grouped-tileops-persistent
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/gemm/grouped/persistent.py
    code_sha256: 3cff66435051e4f91a03d243d6f13a6e425866e4678bbd75190d5cd6403d0119
    backend: cuda
    language: tilelang
    applicability:
      chips: [unknown]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "NT/NN/TN/TT on the SM90 GEMM template (M_GROUPED_TIGHT_PSUM or K_GROUPED_CONTIGUOUS)"
        - "supported_archs = [90]; extents must be multiples of 8"
        - "not available on C500 (arch 80)"
    correctness:
      status: partial
      test_sources:
        - tests/ops/test_grouped_gemm.py
        - tests/kernels/test_grouped_gemm_template.py
      tolerance: "shared dtype table; tests target the SM90 template, not MACA"
      notes: "Tests exist but this kernel refuses on arch 80; no MACA correctness evidence."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "benchmarks/ops/bench_grouped_gemm.py"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "NVIDIA SM90 path. Do not select it for C500/C550."
  - variant_id: grouped-tileops-persistent-maca
    repository: tileops-metax
    source_commit: 916221870e092fff9c2219ef7d15f2e52299e141
    code_path: src/tileops/_kernels/gemm/grouped/grouped_gemm_persistent_maca.py
    code_sha256: ba6e3841408a329a315e1aef25d34454229d682a974a9ff6cab2034c42511802
    backend: maca
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "atomic tile claim + predicated Pipelined; no Hopper 2-WG/3-WG warp specialization"
        - "MACA smem-safe path; generic grouped defaults block_m 64/block_n 256/block_k 64/stages 1"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no wired test"
      notes: "Not exported by src/tileops/_kernels/gemm/grouped/__init__.py; no Op, test, or benchmark references it."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Real MetaX code but orphaned in this snapshot. Only use by direct import with an external harness."
  - variant_id: grouped-mcflashinfer-segment
    repository: mcflashinfer
    source_commit: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
    code_path: include/flashinfer/gemm/group_gemm.cuh
    code_sha256: 3ab8849983bdac23e98cf6546d24fec3954b9ecf01d7705b279657be00149993
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "CutlassSegmentGEMM -> CutlassSegmentGEMMRun; mctlass::gemm::device::GemmGrouped / DefaultGemmGrouped"
        - "mctlass::arch::Sm80 template tag; segment/lora style batches"
        - "high-level SegmentGEMMWrapper falls back to torch.mm on non-SM90"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "none"
      notes: "No group-GEMM test in the fork. The README warns the high-level wrapper falls back to torch.mm on non-sm90, so the vendored mctlass path is not proof of execution."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Only inside a McFlashInfer stack; verify that the mctlass kernel actually runs rather than the fallback."
correctness_status: partial
benchmark_status: unmeasured
hardware_validation: source-reported
performance_claims: []
---

# Grouped GEMM and masked grouped GEMM on MACA

## Operator Contract

Grouped GEMM computes one matrix product per group:

```text
C[offset_i : offset_i + M_i, :] = A[offset_i : offset_i + M_i, :] * B_i
```

Two packing conventions appear in this corpus:

- **Contiguous group**: all groups' rows are packed along M, with
  `seg_indptr`/`batch_sizes` describing the boundaries. B is per-group.
- **Masked group**: a fixed maximum M tile carries a per-row/per-group mask;
  masked rows are not accumulated into the output. This is used for
  MoE-style variable token counts.

Layouts are usually described by the A/B transpose pair: NT (`A` row-major,
`B` transposed), NN, TN, TT. The mcoplib INT8 path uses A row-major, B
column-major, C bf16 row-major, with int32 accumulation and float scales.

| Entry | Shapes | Dtypes | Notes |
|---|---|---|---|
| mcoplib `grouped_gemm_mctlass_kernel_int8` | A `[M,K]`, B per group `[N,K]`, C `[M,N]`; `batch_size`, `m`, `n`, `k`, `seg_indptr`, `weight_indices`, `m_num_tiles_indptr`, `scale_a`, `scale_b` | A/B int8, C bf16, accum int32 | contiguous grouped; **unbuilt** |
| mcoplib `gemm_tn_configure.h` | `MacaDefaultMaskedGroupedGemm` with adapter | A/B int8, C bf16 | masked grouped + `MacaLinearCombinationScale`; **unbuilt** |
| mcTlass `GemmGrouped<GemmKernel_>` | per-group `ProblemSize` and `Arguments` | template-dependent (fp16/bf16/fp32) | header-only, no tests |
| TileOPs `GroupedGEMMFwdOp` | A `[M,K]` or `[M,N]`, B `[G,K,N]`/`[G,N,K]`/..., `batch_sizes`, `batch_offsets` | fp16, bf16 | NT/NN/TN/TT; MACA defaults |
| McFlashInfer `CutlassSegmentGEMM` | segment/lora batches via `GemmGrouped` | fp16, bf16 | Sm80 tag; high-level fallback to torch.mm on non-SM90 |

## Implementations (cross-repo)

- **mcoplib INT8 mctlass** (`op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu`,
  `op/sglang/include/gemm_tn_configure.h`): two related but distinct paths.
  The `.cu` builds `mctlassContiguousGroupedGemm` with
  `GemmUniversalMode::kGroupedContiguous`; the header builds
  `MacaDefaultMaskedGroupedGemm` through
  `MacaMaskedGroupedGemmAdapter` with `MacaLinearCombinationScale` and
  `ScaleAvBv`. The `.cu` includes `mctlass/mctlass_ex.h`; the header includes
  `mctlass/mctlass.h`, `mctlass/gemm/...` and the individual Base/`Maca*`
  epilogue headers, but not `mctlass_ex.h`. At HEAD the header has
  **zero includers**, and commit `f325795` removed both
  `sgl_moe_fused_w4a16` and `sgl_grouped_gemm_mctlass_int8` targets from
  `CMakeLists.txt` and `setup.py`; the files are tracked but dead.
- **mcTlass public snapshot** (`include/mctlass/gemm/device/gemm_grouped.h`):
  the Base `GemmGrouped` device adapter over `DefaultGemmGrouped`. It is
  header-only and the standalone snapshot lacks the `cute/` tree and the
  `MACA_16x16...` atoms used by the attention kernels.
- **TileOPs-Metax** (`src/tileops/_kernels/gemm/grouped/`): three paths.
  `general.py` is the spec-driven `GroupedGEMMKernel` with a real `is_maca()`
  configuration. `persistent.py` is the SM90 TMA template
  (`supported_archs = [90]`). `grouped_gemm_persistent_maca.py` is an orphaned
  MACA atomic-tile-claim kernel not exported by the package.
- **McFlashInfer** (`include/flashinfer/gemm/group_gemm.cuh`): SegmentGEMM over
  `mctlass::gemm::device::GemmGrouped` with `mctlass::arch::Sm80`. The fork's
  high-level `SegmentGEMMWrapper` falls back to `torch.mm` on non-SM90, so the
  presence of this header does not prove the mctlass kernel is used on MACA.
- **mctlassEx (SDK)**: the installed package is `mctlassEx 0.1.1`
  (`sdk-maca-3-8-2-6`), and `op/sglang/include/gemm_tn_configure.h` uses its
  `Maca*` APIs. The public `MetaX-MACA/mcTlass` repository is not the SDK
  copy; use the SDK header manifest for compile-time truth.

## Variants

| Variant | Repository | Commit | Path | Correctness | Selection |
|---|---|---|---|---|---|
| `grouped-mcoplib-mctlass-int8` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu` | unverified | experimental |
| `grouped-mcoplib-tn-config` | mcoplib | `39511c53f37e309128284b5fd0097cbe3ee721de` | `op/sglang/include/gemm_tn_configure.h` | unverified | experimental |
| `grouped-mctlass-device` | mctlass | `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` | `include/mctlass/gemm/device/gemm_grouped.h` | unverified | experimental |
| `grouped-tileops-general` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/gemm/grouped/general.py` | partial | supported |
| `grouped-tileops-persistent` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/gemm/grouped/persistent.py` | partial | experimental |
| `grouped-tileops-persistent-maca` | tileops-metax | `916221870e092fff9c2219ef7d15f2e52299e141` | `src/tileops/_kernels/gemm/grouped/grouped_gemm_persistent_maca.py` | unverified | experimental |
| `grouped-mcflashinfer-segment` | mcflashinfer | `4d23f89fab846c48f40dc096a90fcb2b3ea3e006` | `include/flashinfer/gemm/group_gemm.cuh` | unverified | experimental |

Commit URLs:
`https://github.com/MetaX-MACA/mcoplib/commit/39511c53f37e309128284b5fd0097cbe3ee721de`,
`https://github.com/MetaX-MACA/mcTlass/commit/3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`,
`https://github.com/MetaX-MACA/TileOPs-Metax/commit/916221870e092fff9c2219ef7d15f2e52299e141`,
`https://github.com/MetaX-MACA/McFlashInfer/commit/4d23f89fab846c48f40dc096a90fcb2b3ea3e006`.

## mcTlass consumer instantiations (grouped / masked)

Audit of grouped and masked consumers across the pinned repository commits.
"Instantiation" means a C++ template instantiation of an mcTlass API, a call
into the mctlassEx Python API that selects a prebuilt template inside the
wheel, or a call into deep_gemm whose default backend is `mctlassEx`. The API
records are `api-mctlass-ex-fused-moe`,
`api-mctlass-ex-contiguous-grouped-gemm`,
`api-mctlass-ex-masked-grouped-gemm` and `api-mctlass-default-gemm`.
Template-level consumers are covered first; the live SGLang wheel consumer
at `5e6ce8f9` follows.

### vLLM-MetaX FusedMoeGEMM family

Every direct vLLM MoE path that selects mcTlass reaches one Python object,
`mctlassEx.FusedMoeGEMM` (`mctlassEx/FusedMoeGEMM.py:5-88`), through the
custom-op wrapper layer in
`vllm_metax/model_executor/layers/quantization/_python_api_ops.py`. The
dispatch below is from the Triton-shaped functional path
`vllm_metax/model_executor/layers/fused_moe/fused_moe.py`; the modular expert
path in `vllm_metax/model_executor/layers/fused_moe/experts/triton_moe.py`
reaches the same wrappers for W4A16 (`triton_moe.py:941-956`, `:1003-1018`).

| Route | vLLM dispatch (file:line) | Wrapper -> custom op | FusedMoeGEMM configuration | Dtype / layout contract |
|---|---|---|---|---|
| W8A8 INT8 MoE | `fused_moe.py:986-1002` | `_python_api_ops.py:1054-1086` -> `mctlassEx_fused_moe_gemm` `:469-508` -> `mctlass_fuse_moe_gemm_basic` (`FusedMoeGEMM.py:84`) | no scale kwargs; `filter_expert` passed through; `mul_routed_weight` | A int8 `[T,K]`; B int8 `[E,N,K]`; C bf16; per-token a_scales and per-channel b_scales |
| W4A8 per-channel | `fused_moe.py:1003-1022` | `_python_api_ops.py:1120-1160` -> `mctlassEx_fused_moe_w4a8_gemm_per_channel` `:36-77` | no `is_blockwise`; `b_bias` supported; B viewed as `torch.quint4x2` (`:1149`) | A int8; B packed uint4 `[E,N,K/2]`; b_scales per-channel; C bf16 |
| W4A8 groupwise | `fused_moe.py:1023-1044` | `_python_api_ops.py:745-791` -> `mctlassEx_fused_moe_w4a8_gemm` `:572-616`, or `_group32` `:659-705` | `is_blockwise=True, group_size=block_shape[1]`; the group-32 variant adds `is_scale_a_1d=True, is_scale_b_1d=True` (`:699-703`) | A int8; B quint4x2; per-group b_scales; C bf16 |
| FP8 W8A8 blockwise | `fused_moe.py:1045-1061` | `_python_api_ops.py:912-945` -> `mctlassEx_fused_moe_w8a8_fp8` `:824-877` | `use_fp8=True`; with `block_shape`: `is_blockwise=True, group_size=block_shape[1], is_scale_a_1d=True, is_scale_b_1d=False, scale_a_layout="m-major", scale_b_layout="n-major"` (`:843-857`); scales are transposed `a_scales.T.contiguous()` and `b_scales.transpose(1,2).contiguous()` (`:848-849`) | A/B fp8_e4m3; C bf16; block FP32 or UE8M0 scales |
| MXFP4 W4A16 | `fused_moe.py:1062-1076` | `_python_api_ops.py:1432-1471` -> `mctlassEx_fused_moe_mxfp4_w4a16_gemm` `:1306-1370` | `use_fp8=True, is_blockwise=True, group_size=32, is_scale_a_1d=True, is_scale_b_1d=True, scale_b_layout="n-major", is_scale_ue8m0=True, is_b_e2m1fp4x2=True` (`:1360-1368`) | A bf16; B packed FP4 `[E,N,K/2]`; b_scales must be `[E,K/32,N]` n-major contiguous (`:1335-1341`); C bf16 |
| BF16 MoE | `fused_moe.py:1077-1105` | `_python_api_ops.py:1166-1205` -> `mctlassEx_fused_moe_bf16_gemm` `:261-302` | no quant kwargs; optional scale_a/scale_b/bias | A/B/C bf16; `A_scale is None and B_scale is None` (`fused_moe.py:1081-1082`) |
| W4A16 groupwise | `fused_moe.py:1274-1293`; `triton_moe.py:907-956`, `:1003-1018` | `_python_api_ops.py:1233-1274` -> `mctlassEx_fused_moe_w4a16_gemm` `:157-203` | `is_blockwise=True, group_size, zp_b`; no bias | A bf16 only (MC3-9935), B quint4x2, b_scales per-group, C bf16 |

Mechanism and invariants:

- `FusedMoeGEMM.__call__` accepts only three dtype triples: int8/int8/bf16,
  bf16/bf16/bf16 and quint4x2/bf16/bf16
  (`FusedMoeGEMM.py:81-83`). Every other combination falls through the
  `if` with no `else` and returns `None`: the output buffer is never written.
- `_update_config` defaults `mul_weight=False`, `is_blockwise=False`,
  `zp_b=None` (`FusedMoeGEMM.py:11-19`). In blockwise mode a missing
  `group_size` executes `raise "group_size must be configured in blockwise
  mode."` (`FusedMoeGEMM.py:42-46`, `:73-78`), raising a `TypeError`, not a
  validated error.
- `filter_expert=True` permits `-1` expert IDs in processed blocks;
  `filter_expert=False` requires non-negative IDs or the kernel can trap.
  vLLM only clears it when `expert_map is None`
  (`triton_moe.py:438-445`, `:647-653`; contract in
  `_python_api_ops.py:4-11`).
- Kernel-M selection is a separate call per route
  (`vllm_metax/model_executor/layers/fused_moe/utils.py:104-210`; routes at
  `:111`, `:120`, `:129`, `:148`, `:164`, `:180`, `:202`). Both GEMM stages
  are forced to the returned `BLOCK_SIZE_M` (`:115-116`, `:144-145`,
  `:158-159`, `:176-177`, `:190-191`, `:215-216`). A selection/execution
  mismatch changes the blocked layout, not just performance.
- `get_kernel_m` and the execution call both re-run selection inside the
  wheel (`FusedMoeGEMM.py:38-48`); the number must be positive, which vLLM
  asserts at every route.

Build and reachability:

- These calls are not compiled from the repo. They need the mctlassEx wheel
  pinned at `mctlassEx==0.1.1+metax3.10.1.3torch2.13`
  (`requirements/maca_private.txt:25`), and every route is behind
  `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE`, default `1`
  (`vllm_metax/envs.py:18`, `:66-67`). With the flag off, W4A8 raises
  `NotImplementedError` because the Triton fallback cannot read packed W4A8
  weights (`fused_moe.py:922-925`).
- The MXFP4 route is additionally forced on: `MiniMaxM3Mxfp4MoEMethod`
  rejects a disabled MCTLASS flag (`registry/quant_config/minimax_m3_mxfp4.py:47-51`).
- Release notes corroborate only feature presence, not shapes: 0.24.0 adds
  mctlass FP8, mctlassEx W4A16 (BF16) and fused MoE W4A8
  (`docs/release/0.24.0/en.md:11`); 0.26.0 fixes mctlass FP8 and fused MoE
  scale loading (`docs/release/0.26.0/en.md:12`); 0.27.0 fixes mctlass FP8 and
  skips invalid experts (`docs/release/0.27.0/en.md:13`); 0.29.0 adds
  `filter_expert` to the MCTlass MoE GEMM path
  (`docs/release/0.29.0/en.md:14`, `:50`).

### vLLM-MetaX masked INT8/W4A8 via deep_gemm

- `vllm_metax/model_executor/layers/fused_moe/experts/batched_w4a8_deep_gemm_moe.py:104-153`
  calls `m_grouped_gemm_int8_int4_bf16_nt_masked(..., backend="mctlassEx")`
  twice (`:119-126`, `:146-153`) for the DeepEP low-latency W4A8 experts. The
  packing helpers are in
  `vllm_metax/model_executor/layers/fused_moe/masked_int8_moe.py:3-8`,
  `:357-361`; the path is gated by `VLLM_METAX_MASKED_INT8_MOE` (default 1,
  `vllm_metax/envs.py:27`, `:111-112`) and the native activation variant by
  `VLLM_METAX_NATIVE_MASKED_ACT` (default 0, `:29`, `:121-122`).
- The mcTlass API underneath is the mctlassEx handle call
  `mctlassExHandleWrapper.mctlass_masked_group_gemm(A, B, C, None, scale_b,
  mask, stream)` (installed deep_gemm `int8_gemm.py:63-88`), i.e. the
  `mctlass_masked_group_gemm` route documented on
  `api-mctlass-ex-masked-grouped-gemm`, not the `MaskedGroupedGEMM` class.
  A and B scales travel either as explicit tensors or packed in the last four
  bytes of each row (`A_packed`/`B_packed` semantics); the mctlassEx class
  wrapper implements that convention (`MaskedGroupedGEMM.py:56-138`).
- Build status: source-only evidence in this tree. The pinned requirement is
  `deep_gemm==0.5.0+maca0.0.0.0torch2.13`
  (`requirements/maca_private.txt:38`); the wheel installed in this container
  is `deep_gemm 0.2.0+maca0.4.10.4` and does not export the
  `m_grouped_gemm_int8_int4_bf16_nt_masked` symbol, so the call cannot be
  exercised here. Mark reachability unverified.
- `MaskedGroupedGEMM` itself has no direct caller in vLLM-MetaX at HEAD; the
  class is used by deep_gemm's FP4 masked path, not by this INT8/W4A8 path.

### mcoplib SGLang group paths

| Consumer | Call site | mcTlass API instantiated | Tree | Template arguments | Built at HEAD |
|---|---|---|---|---|---|
| mcoplib INT8 contiguous grouped | `op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu:33-43` (alias), `:45-50` (block-size query), `:52-79` (launch); pybind `grouped_gemm_mctlass_int8.cpp:4-10` | `mctlassContiguousGroupedGemm`; launch `operator()(Arguments, nullptr, stream)` at `:78`; mode `kGroupedContiguous` (`:71-76`) | SDK | `ElementA=int8_t RowMajor`, `ElementB=int8_t ColumnMajor`, `ElementC=maca_bfloat16 RowMajor`, `ElementCompute=float`, `ArchTag=Sm80`, `FuseScale=ScaleAvBv`; `lda=ldb=k`, `ldc=ldd=n`; epilogue `{scale_a, scale_b}`; tables `seg_indptr, weight_indices, m_num_tiles_indptr` | No. Commit `f325795` removed the `sgl_grouped_gemm_mctlass_int8` target from `CMakeLists.txt`/`setup.py`; no target at `39511c53` |
| mcoplib W4A16 fused MoE | `op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu:26-35`, `:67-76` (aliases), `:96-112` (arguments), `:114-115` (launch); pybind `moe_fused_w4a16.cpp:4-11` | `mctlassMoeGemm`; launch `operator()(Arguments, nullptr, stream)` at `:114-115`; mode `kGemm` with `BatchedGemmCoord(valid_tokens,N,K,experts)` | SDK | `ElementA=maca_bfloat16 RowMajor`, `ElementB=uint8_t ColumnMajor`, `ElementC=maca_bfloat16 RowMajor`, `ElementCompute=float`, `ArchTag=Sm80`; `moeParams{token_ids, expert_ids, num_tokens_post_padded, EM, topk, mul_routed_weight, pack_factor=2, group_size=64, scale_b, zp_b}`; optional `gemm_kernel_mnk` block-size query (`:14-48`) | No. Same removal; `sgl_moe_fused_w4a16` is source-only |
| mcoplib masked INT8 grouped header | `op/sglang/include/gemm_tn_configure.h:68-93` (kernel), `:95` (adapter) | `MacaDefaultMaskedGroupedGemm<...>::GemmKernel` wrapped by `MacaMaskedGroupedGemmAdapter` (`mctlass/gemm/device/maca_masked_grouped_gemm_adapter.h:22`) | SDK | `int8_t/RowMajor/kNone/16`; `int8_t/ColumnMajor/kNone/16`; `maca_bfloat16/RowMajor`; accumulator `int32_t`; `OpClassTensorOp, Sm80`; CTA `128x128x256`, warp `64x64x256`, instruction `16x16x16`; epilogue `MacaLinearCombinationScale<int32_t, 4, float, maca_bfloat16, ScaleAvBv>`; swizzle `GemmBatchedIdentityThreadblockSwizzle`; frontend template `Stages=4` | No. The header has zero includers at HEAD and no build target; `mctlass_ex.h` is SDK-only (absent from public `3d125cdd`) |

Deep2 c06 re-read at `39511c53` (variant sha256 matches; the `.cu` is 80
lines, not 97):

- The `.cu` fixes no tile. `gemm_i8_tnt_kernel_selector` (SDK 3.8.2.6
  `frontend_op/mctlass_contiguous_grouped_gemm.h:265-278`) picks
  16x128x256, 32x128x256, 64x128x256 (K<4096) or 128x128x256 from
  M/batch size at run time; `get_blocksize_m` returns `-1` on an unsupported
  pair and pybind passes it through (`:330-353`).
- The frontend rewrites LDA/LDB/LDC/LDD to K/K/N/N, so caller strides are
  ignored. `can_implement` is never called and the launcher discards the
  `Status` from `mctlass_op(arguments, NULL, stream)`
  (`grouped_gemm_mctlass_int8_cuda.cu:71-78`); the real gates are
  `is_gemm_supported` and the selector.
- Epilogue `{scale_a, scale_b}` with the nullptr-bias default; `ScaleAvBv`
  (enum 11) applies fp32 per-row A and per-column B scales. There is no
  bias or azp path.

Mechanism and failure modes for the mcoplib rows:

- The contiguous entry computes `get_blocksize_m(batch_size, m, n, k)` through
  a `mctlassContiguousGroupedGemm` instance
  (`grouped_gemm_mctlass_int8_cuda.cu:45-50`); the result is the tile-M used to
  build `m_num_tiles_indptr`. Passing a stale `m_num_tiles_indptr` silently
  changes which tiles are visited.
- The masked header fixes `ScaleAvBv`, so only A/B epilogue scales are applied;
  there is no bias, azp or zero-point path in this configuration. The adapter
  sets `kInternalTranspose = is_same<LayoutC, RowMajor>`
  (`maca_masked_grouped_gemm_adapter.h:27-28`), while the masked kernel default
  sets it true for `LayoutC = ColumnMajor`
  (`maca_default_gemm_masked_grouped.h:167`). The two flags disagree; treat
  row-major C as the configuration the consumer intends and do not infer a
  column-major masked variant from the template.
- Both `.cu` files include `mctlass/mctlass_ex.h`, which is an SDK-only
  forwarding header (5 lines: gemm_scale, moe_gemm, contiguous_grouped_gemm).
  Public mcTlass `3d125cdd` has no `frontend_op/` directory.
- The missing build target is the primary failure mode: importing
  `mcoplib.sgl_grouped_gemm_mctlass_int8` or `mcoplib.sgl_moe_fused_w4a16`
  fails at HEAD even though the sources and pybind declarations exist.

### McFlashInfer segment GEMM

- `McFlashInfer/include/flashinfer/gemm/group_gemm.cuh:48-111` instantiates
  `mctlass::gemm::kernel::DefaultGemmGrouped<...>::GemmKernel` and
  `mctlass::gemm::device::GemmGrouped<GemmKernel>` with:
  `DType/RowMajor/kNone/8`, `DType/WEIGHT_LAYOUT/kNone/8`,
  `DType/RowMajor`, accumulator `float`, `OpClassTensorOp`, `Sm80`,
  `GemmShape<128,128,32>`, `GemmShape<64,64,32>`, `GemmShape<16,8,16>`,
  `LinearCombination<DType,8,float,float>` with params `(1.0, 1.0)`,
  `GemmBatchedIdentityThreadblockSwizzle`, and `NUM_STAGES` 4 when
  shared-memory-per-SM is at least 147968 bytes, otherwise 2
  (`:39-46`, `:60-82`). `WEIGHT_LAYOUT` is `ColumnMajor` or `RowMajor` chosen
  at runtime by `weight_column_major` (`:30-37`).
- Include surface: `cutlass_utils.cuh:21-43` mixes CUTLASS-3.x-style headers
  (`gemm/collective/collective_builder.hpp`, `gemm/kernel/gemm_universal.hpp`,
  `gemm/dispatch_policy.hpp`, `gemm/device/gemm_universal_adapter.hpp`) that exist
  only in the CuTe-era vendored bundle with the CUTLASS-2.x
  `DefaultGemmGrouped`/`device::GemmGrouped` API that is shared with the SDK;
  `gemm/group_array_problem_shape.hpp` is commented out and absent from all
  trees.
- `DType` is FP16 or BF16 only: `csrc/group_gemm.cu:23-41` dispatches through
  `DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FP16`, so FP32/int8 trigger
  `TORCH_CHECK(false)`. `threadblock_count` is hard-coded to 4 (`:89`).
- The tree is the vendored mcTlass at `3rdparty/mcTlass`, not the SDK and not
  public 2.20.2: `custom_backend.py:35` links `3rdparty/mcTlass` as `cutlass`,
  and the JIT include path is `flashinfer/data/cutlass/include`
  (`flashinfer/jit/env.py:48-49`). The vendor is a CuTe-era bundle (547 files:
  475 mctlass + 71 cute + .gitignore, the same 151-file addition set as FlashMLA
  and flashattn) with no README/`version.h`; only 86 of the 396 mctlass
  headers shared with the SDK are byte-identical (85 of the 395 public-shared
  headers plus `float8.h`).
  `DefaultGemmGrouped` exists there; the `frontend_op` APIs do not.
- Build status at HEAD: the source is part of `gen_gemm_module`
  (`flashinfer/gemm.py:42-51`) and has a JIT spec with
  `--offload-arch=xcore1000,xcore1500` (`flashinfer/jit/core.py:58-63`), but
  its include closure is unsatisfied. `cutlass_utils.cuh:21-43` pulls 21
  mctlass headers, including eight `mctlass/util/*` headers
  (`command_line`, `distribution`, `host_tensor`, `packed_stride`,
  `reference/device/gemm`, `tensor_compare`, `tensor_fill`,
  `tensor_view_io`) that do not exist in the vendored tree (no
  `include/mctlass/util/`). The JIT path also adds
  `data/cutlass/tools/util/include` (`flashinfer/jit/env.py:48-49`), but the
  vendored tree has no `tools/` directory. An `mxcc -E` probe fails on
  `mctlass/util/host_tensor.h`, so the pinned tree cannot compile
  `group_gemm.cu` from the repo alone.
  Reached at HEAD: no. `determine_gemm_backend` returns `sm90` only for
  compute-capability major 9 and `sm80` otherwise
  (`flashinfer/utils.py:261-266`); the `sm80` branch is a Python loop of
  `torch.mm` (`flashinfer/gemm.py:574-589`). A C500/C600 reports major 8, so
  even a fixed build would bypass the mcTlass kernel.
- Dead/error paths: `using GemmIdentityThreadblockSwizzle` is unused
  (`group_gemm.cuh:54`); `CUTLASS_CHECK` expands to `cutlass::Status` and
  `cutlassGetStatusString` (`cutlass_utils.cuh:80-88`) although the vendored
  tree has only `mctlassGetStatusString`; `<sstream>` and
  `FLASHINFER_ERROR` must come from the includer.
- `GroupScheduleMode::kDeviceOnly` is the default, so the null-workspace
  `initialize(args, nullptr, stream)` is valid and `all_problems` is a
  device `GemmCoord*`; C and D both alias `y`, and the workspace arguments
  are unused (`group_gemm.cuh:48-52,87-95`).
- The `sm90` branch is NVIDIA-only (`sm90a_nvcc_flags`, `flashinfer/jit/core.py:72`);
  it is not a MACA path.

### SGLang grouped/masked mctlassEx consumers

`MetaX-MACA/sglang` at `5e6ce8f9` is a live Python consumer of the grouped
and masked Ex classes (source-read; no SGLang run here). Locators are
relative to its `python/sglang/` tree.

- **Contiguous grouped.** `kernels/ops/moe/ep_moe_kernels.py:3041-3073`
  runs `ContinuousGroupedGEMM` for W4A8 (`use_int4_w4a8`, no env gate): it
  calls `get_blocksize_m`, `compute_m_num_tiles_indptr`, then the
  10-argument call. The INT8 branch at `:3083-3097` does the same behind
  `ENABLE_MACA_SGLANG_GROUPED_GEMM_MCTLASS_INT8` (`:33-35`); otherwise the
  Triton grouped kernel is the fallback.
- **Masked grouped.** `srt/layers/moe/moe_runner/deep_gemm.py:496-616` is
  the live masked W4A8 path (`MaskedGroupedGEMM`, `A_packed=True`, gate/up
  and down calls), dispatched from `:403-441` when `use_int4_w4a8` and the
  masked expert layout are selected.
- **Dead direct branches.** `srt/layers/deep_gemm_wrapper/entrypoint.py:168-213`
  contains a clamp 7-argument `mctlass_masked_group_gemm` call and a
  `MaskedGroupedGEMM` single-batch-overlap call, but they are reached only
  from a runner that is never dispatched at this pin; use the `deep_gemm.py`
  path above as the live evidence.
- The FusedMoeGEMM surface (`fused_moe_triton_kernels.py`) is a separate
  Python-API consumer documented on `api-mctlass-ex-fused-moe` and
  `kernel-mctlass-integration`, not a `ContinuousGroupedGEMM` /
  `MaskedGroupedGEMM` call.

### Grouped non-consumers and boundary

- FlashMLA and flashattn instantiate no mcTlass grouped or masked API. The
  53 attention files read for deep pass 2 (26 bwd/shared + 27 fwd/split at
  `8f279843`) contain zero `GemmGrouped`, `DefaultGemmGrouped`,
  `GemmUniversalMode::kGroupedContiguous`, `MacaDefaultMaskedGroupedGemm`
  or `mctlassEx.*Grouped*` reference; their only mcTlass surface is the
  type/cute layer listed on `kernel-dense-gemm`. Their vendored bundles are
  CuTe-era copies, not public 2.20.2 or SDK 3.8.2.6, and they are not
  identical to each other (FlashMLA is the fullest; McFlashInfer's CuTe SM80
  subset is trimmed).
- The vLLM Python rows expose no ArchTag, tile shape or epilogue template
  argument; those live inside the wheel. The mcoplib template arguments above
  must not be attributed to the wheel's `FusedMoeGEMM`.
- `mctlassMoeGemm`, `mctlassContiguousGroupedGemm`,
  `MacaDefaultMaskedGroupedGemm` and `MacaMaskedGroupedGemmAdapter` are
  SDK-only names. The public 2.20.2 snapshot exposes the Base
  `DefaultGemmGrouped` / `GemmGrouped` only, which is what McFlashInfer uses.
- `mctlassMoeGemm`'s `epilogueParams` carries `scale_a`, `scale_b` and
  `moe_weights`; `moeParams` carries the routing tables and quantization
  parameters. The mcoplib W4A16 configuration fixes `pack_factor=2` and
  `group_size=64`; a different packing silently produces the wrong product.

### Verbatim anchor

`op/sglang/csrc/moe/grouped_gemm_mctlass_int8_cuda.cu:33-43` at
`39511c53f37e309128284b5fd0097cbe3ee721de`:

```cpp
using mctlassContiguousGroupedGemmOp = mctlassContiguousGroupedGemm<
    ElementA,
    LayoutA,
    ElementB,
    LayoutB,
    ElementC,
    LayoutC,
    ElementCompute,
    ArchTag,
    scale_type
>;
```

Nine explicit template arguments; the runtime mode and tables are in
`Arguments` at `:71-76`, not in the type.

### Grouped evidence locators

- vLLM direct MoE: `fused_moe.py:986-1105`, `:1274-1293`;
  `triton_moe.py:907-1018`; `_python_api_ops.py:36-77`, `:157-203`,
  `:261-302`, `:469-508`, `:572-616`, `:659-705`, `:745-791`, `:824-877`,
  `:912-945`, `:1054-1086`, `:1120-1160`, `:1166-1205`, `:1233-1274`,
  `:1306-1370`, `:1432-1471`; kernel-M override
  `fused_moe/utils.py:104-210`.
- vLLM masked: `batched_w4a8_deep_gemm_moe.py:104-153`;
  `masked_int8_moe.py:3-8`, `:357-361`; envs `vllm_metax/envs.py:27-29`,
  `:111-122`.
- Wheel: `mctlassEx/FusedMoeGEMM.py:7-87`; `ScaledGEMM.py:182-236`;
  `MaskedGroupedGEMM.py:56-138`; pin `requirements/maca_private.txt:25`,
  `:38`.
- deep_gemm mask route: installed `deep_gemm/int8_gemm.py:63-88`;
  `deep_gemm/hyperconnection.py:485-545`.
- mcoplib: `grouped_gemm_mctlass_int8_cuda.cu:33-79`;
  `moe_fused_w4a16_cuda.cu:26-115`; `gemm_tn_configure.h:68-95`;
  target removal commit `f325795aac1ee71cd51111b065f6dd175246961d`.
- McFlashInfer: `group_gemm.cuh:30-111`; `csrc/group_gemm.cu:23-41`;
  `flashinfer/gemm.py:42-51`, `:536-594`; `flashinfer/utils.py:261-266`;
  `flashinfer/jit/core.py:58-63`.
- Source records: `repo-vllm-metax-python-api-ops`,
  `repo-vllm-metax-fused-moe-utils`, `repo-vllm-metax-release-notes`,
  `repo-mcflashinfer-readme`, `sdk-maca-3-8-2-6`,
  `doc-mcoplib-gemm-tn-configure`, `doc-mcoplib-moe-w4a16`.

## MACA Implementation

The mcoplib INT8 configuration is the most concrete MACA artifact:

```cpp
// op/sglang/include/gemm_tn_configure.h @ 39511c53
using GemmKernel = typename mctlass::gemm::kernel::MacaDefaultMaskedGroupedGemm<
  ElementA, RowMajor, mctlass::ComplexTransform::kNone, 16,
  ElementB, ColumnMajor, mctlass::ComplexTransform::kNone, 16,
  ElementOutput, RowMajor, ElementAccumulator,
  mctlass::arch::OpClassTensorOp, mctlass::arch::Sm80,
  ShapeMMAThreadBlock,   // 128x128x256
  ShapeMMAWarp,          // 64x64x256
  ShapeMMAOp,            // 16x16x16
  mctlass::epilogue::thread::MacaLinearCombinationScale<
      ElementAccumulator, 4, ElementCompute, ElementOutput, scaleType>,
  mctlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
  4
>::GemmKernel;
using mctlassGemm =
    mctlass::gemm::device::MacaMaskedGroupedGemmAdapter<GemmKernel>;
```

The `.cu` companion uses a different composition,
`mctlassContiguousGroupedGemm<...>` with
`mctlass::gemm::GemmUniversalMode::kGroupedContiguous` and the
`{scale_a, scale_b}` epilogue arguments. The `.cu` includes
`mctlass/mctlass_ex.h`, while the header includes the individual mctlass Base
and `Maca*` headers rather than `mctlass_ex.h`; both files are absent from the
CMake targets.

TileOPs' MACA branch is configuration-driven:

```python
# src/tileops/_kernels/gemm/grouped/general.py @ 91622187
_MACA_DEFAULT_CONFIGS = {
    (False, True): {"block_m": 64, "block_n": 256, "block_k": 64,
                    "num_stages": 1, "threads": 128},
    (False, False): {"block_m": 128, "block_n": 128, "block_k": 32,
                     "num_stages": 2, "threads": 128},
    (True, False): {"block_m": 32, "block_n": 128, "block_k": 128,
                    "num_stages": 1, "threads": 128},
    (True, True): {"block_m": 64, "block_n": 256, "block_k": 64,
                   "num_stages": 1, "threads": 128},
}
```

The TileOPs persistent kernel (`supported_archs = [90]`) uses TMA and the
SM90 GEMM template; it is not a MACA path. The orphaned
`grouped_gemm_persistent_maca.py` takes a different approach: atomic tile claim
plus a predicated Pipelined body, avoiding Hopper 2-WG/3-WG warp specialization
and staying within the MACA shared-memory budget.

McFlashInfer's group GEMM goes through `mctlass::gemm::device::GemmGrouped`
with `DefaultGemmGrouped` and `mctlass::arch::Sm80`. The fork's
`SegmentGEMMWrapper` calls `torch.mm` on non-SM90, which is the path a C500
would take unless the wrapper is bypassed.

## Optimization Techniques

- **Persistent tile claim**: the MACA persistent kernel claims output tiles
  atomically, so a CTA processes multiple groups without a host-side schedule.
- **Grouped tiling**: TileOPs keeps `batch_sizes`/`batch_offsets` as tight
  metadata and reconstructs group ends inside the kernel; the four layouts
  share the same template.
- **Masked-M**: masked grouped GEMM computes a fixed M tile and predicates
  stores/accumulation, avoiding a variable-M launch per expert.
- **Scale epilogue**: `MacaLinearCombinationScale` applies per-A/per-B scales
  in the epilogue (`ScaleAvBv`), removing a separate dequant/scale pass.
- **Layout specialization**: NT/NN/TN/TT are separate compile-time paths, so
  the K-loop and shared-memory layouts are static.
- **Shared-memory staging**: 128x128 or 64x256 CTA tiles with 32-128 K tiles
  and 1-2 stages; MACA defaults reduce stages relative to the SM90 template.
- **Wave mapping**: the reference config uses 128x128x256 CTA / 64x64x256 warp
  / 16x16x16 instruction; these are one real choice, not a universal optimum.

## Hardware Applicability

**C500.** The mcoplib INT8 configuration and the TileOPs MACA defaults target
C500. The device reports arch 80 (MACA compatibility number), which is why
TileOPs `supported_archs` lists 80. The MACA persistent file explicitly avoids
Hopper-only warp specialization and uses a 64 KiB-smem-safe path.

**C550.** The mcoplib docs claim C500/C550 for the INT8 masked grouped config.
No C550 host was available, and there is no C550-specific branch.

**C600/C600U.** No grouped-GEMM variant on this page has C600U-specific code
or a C600U benchmark. Do not infer C600U support from the generic CMake
offload targets.

**ArchTag warning.** `mctlass::arch::Sm80` is a CUTLASS-style template tag,
not a MetaX chip. The wiki must not map `Sm80` to C500 or `Sm90` to C600.

## Correctness

- **mcoplib INT8 grouped/masked**: **no tests**. The inventory found no
  `grouped_gemm_mctlass_int8` or `moe_fused_w4a16` test, and no CMake target
  builds either module. This is the key correctness gap on the page.
  Deep2 c06: no file under `unit_test/` mentions mctlass;
  `unit_test/fused_moe_search/test_fuse_experts_0110.py` is a vLLM-MetaX
  `fused_experts_impl` benchmark (`:227`) that reports only times/TFLOPS
  (`:293-325`), has no allclose/assert, and disables
  `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE` for int8_w8a8 (`:510-512`).
- **mcTlass public snapshot**: no tests, examples, CMake, or benchmarks. It is
  a header-only template library.
- **TileOPs `GroupedGEMMFwdOp`**: `tests/ops/test_grouped_gemm.py` and
  `tests/kernels/test_grouped_gemm_template.py` exist. The tests use the
  shared dtype tolerance table (fp16 1e-3, bf16 1.6e-2). They were not run
  here.
- **TileOPs persistent (SM90)**: same test files, but the kernel refuses on
  arch 80; there is no MACA correctness evidence.
- **TileOPs MACA persistent**: no Op class, test, or benchmark imports it.
- **McFlashInfer SegmentGEMM**: no group-GEMM test; the README's fallback
  warning means execution may not reach mctlass at all.

No correctness test was executed on this wiki host.

## Performance

No benchmark was run. The only macrobenchmark input is TileOPs
`benchmarks/ops/bench_grouped_gemm.py`, which builds cases from the manifest
`workloads` rows and reports against the algorithmic roofline. The mcoplib
INT8 files have no benchmark config. The mctlass public snapshot has no
benchmark.

The C600-U optimization guide contains store/reshape/SwiGLU case studies, not
grouped-GEMM numbers. Do not borrow those figures for this page.

## Variant Selection

1. **TileLang, spec-driven grouped GEMM on C500 with tests**:
   `grouped-tileops-general` is the only variant with a real MACA
   configuration and in-repo tests. Use it as the default candidate, subject
   to running the tests.
2. **INT8 W8A8 masked/contiguous grouped GEMM using mctlassEx**:
   `grouped-mcoplib-mctlass-int8` or `grouped-mcoplib-tn-config`, but only
   after proving the build. At present both are experimental and unbuilt.
3. **Header-level template composition or history**:
   `grouped-mctlass-device`; not a runtime implementation.
4. **SM90 NVIDIA targets**: `grouped-tileops-persistent`; explicitly not for
   C500/C550.
5. **McFlashInfer stack**: `grouped-mcflashinfer-segment`, after confirming the
   wrapper does not fall back to `torch.mm`.

No variant is preferred: no grouped-GEMM variant has both a passing
correctness run and a benchmark run.

## Known Issues

- **The two mcoplib mctlass files are NOT built by CMake.** Commit `f325795`
  ("update the newest mcoplib code") removed the
  `sgl_grouped_gemm_mctlass_int8` and `sgl_moe_fused_w4a16` targets from
  `CMakeLists.txt` and `setup.py`. `gemm_tn_configure.h` has zero includers at
  HEAD. Both are `source-only`; selection is experimental and correctness is
  unverified.
- **Deep2 build history (mcoplib).** At `04c43a8`, `setup.py:632-636`
  registered both modules and `CMakeLists.txt:608-666` defined both targets
  inside `if(BUILD_SGLANG_SUBMODULE)` with `COMPILE_FLAGS
  ${MCOPLIB_GPU_FLAGS}`, `ARCHITECTURES ${VLLM_GPU_ARCHES}`, include dirs
  `op/sglang/{include,csrc}`, and `--use_fast_math --expt-relaxed-constexpr
  --expt-extended-lambda -U__MACA_NO_HALF_OPERATORS__`. Unlike `sgl_kernel`
  (`:565,:569`), neither target added `$MACA_PATH/include` or linked
  `mctlassEx`. At HEAD neither build file contains "mctlass".
- **Masked vs contiguous confusion**: `gemm_tn_configure.h` is masked grouped;
  the `.cu` uses contiguous grouped. They are not the same kernel.
- **`MMA` in TileOPs names is not MACA**: `MoEGroupedGEMMMMAKernel`,
  `GEMMW4A16MMAKernel`, `MLADecodeMMAKernel`, etc. are NVIDIA sm80/86/89
  matrix-multiply paths. `MACA` is a different token.
- **The public mcTlass repo is not the SDK.** It has 396 headers and no CuTe;
  the SDK has 653 mctlass+mctlassEx headers. `mctlassEx` APIs such as
  `MacaMaskedGroupedGemmAdapter` come from the SDK.
- **TileOPs persistent is SM90-only** (`supported_archs = [90]`) and refuses
  on the C500 arch number.
- **The TileOPs MACA persistent file is orphaned**: not exported, not tested,
  not benchmarked.
- **McFlashInfer's high-level SegmentGEMM falls back to torch.mm on non-SM90**;
  the mctlass header's presence is not evidence that the kernel ran.
- **No benchmark or stored performance result** exists for any variant here.

## Sources

- `doc-mcoplib-gemm-tn-configure` — masked grouped INT8 configuration,
  CTA/warp/instruction shapes, unbuilt caveat.
- `doc-mcoplib-moe-w4a16` — companion mctlassEx W4A16 path and the same
  unbuilt caveat.
- `doc-mcoplib-code-structure` — mcoplib replaces CUTLASS with
  `$MACA_PATH/include` and includes `mctlass/mctlass_ex.h`.
- `repo-mctlass-readme-mx` — public snapshot scope, 396 headers, no tests or
  examples, README version stale.
- `repo-tileops-readme` — manifest model, 13 MACA files with only 3 wired,
  and `is_maca()` strategy.
- `repo-mcflashinfer-readme` — SegmentGEMM fallback and unwired tests.
- `sdk-maca-3-8-2-6` — mctlassEx 0.1.1 package and 653-header SDK manifest.
- `exp-c500-device-query` — C500 arch 80 compatibility number and properties.
  Together with `sdk-maca-3-8-2-6` and `repo-mctlass-readme-mx` it backs
  `vs-mctlass-2.20.2-xcore1`: the public branch is a 2.10.0 source snapshot,
  not a newer SDK.
- `commit-mcoplib-f325795aac1e` — removed the two mctlass extension targets
  from `CMakeLists.txt`/`setup.py`; direct evidence for the unbuilt status.
