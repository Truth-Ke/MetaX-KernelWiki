---
id: api-mctlass-authoring-guide
title: mcTlass operator authoring guide
type: api
api_kind: base-template
api_name: "mcTlass operator authoring (Base templates, Maca* device wrappers, mctlassEx frontend)"
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; mctlassEx 0.1.1+metax3.8.2.2torch2.10 wheel; other SDK versions unverified"
chips: [c500, c550]
dtypes: [bf16, fp16, int8, int4, fp8-e4m3, fp32]
languages: [mctlass-cpp, python]
tags: [mctlass, mctlass-base, mctlass-ex, template-programming, kernel-selection, api-contract, multistage, tensorop-layout, arch-tag, compile-artifact, operator-manual]
confidence: verified
evidence_basis: "Authoring rules are derived from a full read of the installed SDK 3.8.2.6 Maca* device/kernel/threadblock/epilogue headers, frontend_op config headers, the mctlassEx Python wrappers, and the demangled symbol table of /opt/maca/lib/libmctlassEx.so. Vendored-tree subsection read from FlashMLA csrc/mctlass @ b246af19, flashattn csrc/mctlass @ 8f27984 and McFlashInfer 3rdparty/mcTlass @ 4d23f89; reachability checked by include search. The dedicated dense example page records the one compile probe; this page makes no independent runtime claim."
reproducibility: snippet
constraints:
  - "ArchTag must be mctlass::arch::Sm80: DefaultMacaGemm is specialized only for (arch::OpClassTensorOp, arch::Sm80); any other tag hits the declared-but-undefined primary and fails to compile."
  - "The dense Maca* path is packing-only: A is M*K row-major, B is (N,K) row-major (logical KxN column-major), C is M*N row-major, batch stride is fixed; lda/ldb/ldc/ldd, stride_a..d and batch_stride_* are ignored by the hand-written kernels."
  - "A threadblock shape selects a hand-written MacaMmaMultistage/MacaEpilogueNormalDirectStore specialization; if none matches, the primary templates compile and their empty operator() runs. can_implement and run still return Status::kSuccess."
  - "Dense BF16/FP16 has no MacaMmaMultistage specialization in the installed headers; use the grouped device wrapper with one problem (or the MoE wrapper), not device::MacaGemmUniversal with bf16."
  - "device::MacaGemmUniversal is a type carrier: its kernel::MacaGemmUniversal holds the tensor-op Epilogue (epilogue::threadblock::Epilogue), whose call signature does not match the MACA kernel. Rebuild the kernel with DefaultMacaEpilogueDirectStoreAdapter before launching through MacaGemmUniversalAdapter."
  - "Stages, ThreadblockSwizzle and IsGroupWiseQuant do not change the shipped dense/grouped kernels: the specializations hard-code their own stage count, and the MACA run() derives its own grid."
  - "Every Maca* device wrapper returns workspace size 0; there is no split-K workspace and no split-K implementation on these paths. batch_count is a batch dimension."
  - "C550 claims are family-inherited from C500 (same XCORE 1.0); no C550 compile or run exists."
related: [api-mctlass-device-gemm, api-mctlass-default-gemm, api-mctlass-threadblock-catalog, api-mctlass-threadblock-mma, api-mctlass-warp-mma, api-mctlass-arch-mma, api-mctlass-multistage, api-mctlass-epilogue, api-mctlass-layout, api-mctlass-example-dense-gemm, api-mctlass-ex-scaled-gemm, api-mctlass-ex-contiguous-grouped-gemm, lang-mctlass, lang-mxcc, migration-cutlass-to-mctlass, kernel-dense-gemm, kernel-grouped-gemm, kernel-quantization, technique-swizzling, technique-shared-memory-tiling, technique-register-budgeting, technique-epilogue-fusion, technique-split-k, technique-persistent-kernels, technique-grouped-gemm-persistent, technique-dispatch-cost-model, technique-wave-filling-tiles, technique-software-pipeline, technique-vectorized-loads, technique-occupancy-tuning, technique-mctlass-optimization-map, pattern-silent-wrong-answer, pattern-silent-no-launch]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, repo-flashmla-readme, repo-flashattn-readme, repo-mcflashinfer-readme, exp-c500-mctlass-base-gemm-mismatch, doc-mcoplib-code-structure, repo-vllm-metax-python-api-ops]
version_sensitive: vs-mctlass-2.20.2-xcore1
aliases: [mctlass-authoring, mctlass-operator-guide]
---

# mcTlass operator authoring guide

> **Verdict.** On the installed SDK there are exactly three working shapes of
> mcTlass operator authoring: (1) call `mctlassEx` from Python when your contract
> is already one of its six ops; (2) write a C++ dense GEMM for INT8/W8A16/W4A16
> through `device::MacaGemmUniversalAdapter` with a `MacaGemmUniversal`-built
> `Mma`; (3) write a C++ BF16/FP16 GEMM through `device::MacaGemmGrouped` used
> with a single problem (a one-group dense GEMM). The public CUTLASS-shaped
> `device::Gemm` path compiles but computes nothing, and a generic
> `device::MacaGemmUniversal` instantiation fails at the epilogue call site.
> Every rule below is header- or symbol-derived unless marked otherwise.

This page is the operating manual. The catalogs (`api-mctlass-default-gemm`,
`api-mctlass-threadblock-catalog`, `api-mctlass-gemm-kernel-catalog`,
`api-mctlass-epilogue`, `api-mctlass-layout`) describe what each template does;
this page says what to instantiate, what to write on the host, how to build it,
and which knobs are dead.

## 1. Decision tree

```text
Need a GEMM?
├─ Python caller, contract matches an existing op
│    ├─ dense quantized/scaled (W8A8, W8A16, W4A16, FP8 blockwise)
│    │     → mctlassEx.ScaledGEMM            (api-mctlass-ex-scaled-gemm)
│    ├─ contiguous grouped / MoE / masked grouped / prenorm
│    │     → mctlassEx.{ContinuousGroupedGEMM, FusedMoeGEMM,
│    │                  MaskedGroupedGEMM, HcPrenormGEMM}
│    └─ anything else (plain BF16 dense, new dtype, new epilogue)
│          → no Python entry point; unsupported dtype pairs return None.
│            Go to C++.
└─ C++ kernel
     ├─ dense INT8 (W8A8), W8A16, W4A16
     │     → MacaGemmUniversal (type carrier) + adapter swap
     │       + MacaGemmUniversalAdapter        ← §4.A, §4.B
     ├─ dense BF16 / FP16
     │     → device::MacaGemmGrouped with problem_count = 1 (one group)
     │       + MacaGroupMmaMultistage          ← §4.C
     │       (no dense BF16 MacaMmaMultistage exists in this SDK)
     ├─ true multi-group / contiguous grouped
     │     → MacaGemmGrouped / frontend_op GemmGroupConfig
     ├─ MoE with top-k routing
     │     → MacaGemmMoe / FusedMoeGEMM
     ├─ new tile shape, new dtype, new epilogue math
     │     → copy a maca_mma_multistage_* and its epilogue sibling,
     │       add a partial specialization, select it from a new config struct
     └─ never: device::Gemm / DefaultGemm / MacaMmaTensorOp
               (their warp operator is an empty function body)
```

Why the branches differ:

| Choice | What actually executes | Evidence |
|---|---|---|
| `mctlassEx` Python | Prebuilt `libmctlassEx.so` executors; dtype/layout dispatch inside the C++ frontend | `ScaledGEMM.py:182-236`; `frontend_op/mctlass_gemm_scale.h` |
| `device::MacaGemmUniversalAdapter<Kernel>` | `kernel::MacaGemmUniversal<Mma, MacaEpilogueNormalDirectStore, Swizzle>` | `frontend_op/gemm_config.h:74-106` |
| `device::MacaGemmGrouped<...>` | `kernel::MacaGemmGrouped<MacaGroupMmaMultistage, MacaGroupGemmEpilogueDirectStore, ...>` | `frontend_op/gemm_group_config.h:150-168`; `frontend_op/mctlass_splitk_parallel_gemm.h:584-610` |
| `device::Gemm` / `DefaultGemm` | SDK selection routes through `MacaDefaultMmaTensorOp` to `MacaMmaTensorOp::operator()`, which is `{}`; public 2.20.2 has no `MacaMmaTensorOp` and its `DefaultMmaTensorOp` is live | `gemm/warp/maca_mma_tensor_op.h:247-250` (SDK) |
| `kernel::MacaGemm` | No `operator()` at all; type carrier only | `gemm/kernel/maca_gemm.h:22-106` |

`api-mctlass-example-dense-gemm` is the dedicated worked example for the
one-group BF16 path (created in parallel with this page); use it for the full
file and its recorded compile probe. This page is the reference that explains
why that path is the one that compiles.

## 2. Where the types come from: the dense chain

Dense (`MacaGemmUniversal`) type chain, top to bottom. All paths SDK.

```text
frontend_op/gemm_config.h:52        gemmConfig<...>::mctlassGemm
  :74-93   device::MacaGemmUniversal<...>
             :109-136  kernel::MacaDefaultGemmUniversal<...>::GemmKernel
               :179-205  kernel::DefaultMacaGemm<...>::GemmKernel
                 :175-179  threadblock::DefaultMacaMma<...>::ThreadblockMma
                   :142-145  threadblock::DefaultMacaMmaCore<...>::MmaPolicy
                     :162-164  threadblock::MacaMmaMultistage<...>   ← the compute
                 :184-196  epilogue::threadblock::DefaultEpilogueTensorOp<...>::Epilogue
                   (carrier only; not callable by the MACA kernel)
             :208-212  kernel::MacaGemmUniversal<Mma, Epilogue, Swizzle>
  :96-98    epilogue::threadblock::DefaultMacaEpilogueDirectStoreAdapter<
              GemmBase::GemmKernel::Epilogue, Arch>::Epilogue
  :101-106  kernel::MacaGemmUniversal<Mma, MacaEpilogueNormalDirectStore, Swizzle>
            device::MacaGemmUniversalAdapter<Kernel>
```

Two facts fall out of this chain:

1. **`device::MacaGemmUniversal` cannot be run directly.** `DefaultMacaGemm`
   builds `epilogue::threadblock::Epilogue`, and `kernel::MacaGemmUniversal::operator()`
   calls the epilogue as `epilogue(output_op, ptr_C, M, N, output, smem_data, tid, bidx, bidy, bidz)`
   (`gemm/kernel/maca_gemm_universal.h:478-491`). The public `Epilogue` has a
   different constructor/arity. The example agent's compile probe of the raw
   device class failed on exactly this mismatch (recorded on
   `api-mctlass-example-dense-gemm`). The fix is the adapter swap in
   `gemm_config.h:96-106`, which is why authoring goes through
   `MacaGemmUniversalAdapter`.
2. **The compute is a hand-written threadblock specialization.** It is selected
   by `(BlockShape, IteratorA::Layout, IteratorB::Layout, IteratorA::Element,
   IteratorB::Element)`; the generic `MacaMmaMultistage` body is empty
   (`gemm/threadblock/maca_mma_multistage.h:119-123`).

The grouped chain is the same idea with different names:

```text
frontend_op/gemm_group_config.h:150   device::MacaGemmGrouped<...>
  kernel/maca_default_gemm_grouped.h:205-209  kernel::MacaGemmGrouped<Mma, Epilogue, Swizzle, Mode, Transposed>
    kernel/maca_default_group_gemm.h:173-177  threadblock::MacaGroupMmaMultistage<...>
    kernel/maca_default_group_gemm.h:182-185  MacaGroupGemmEpilogueDirectStore<...>
```

`MacaGemmGrouped` needs no adapter: the device class forwards straight to
`MacaGemmGroupedBase<kernel::MacaGemmGrouped<...>::GemmKernel>`
(`gemm/device/maca_gemm_grouped.h:91-138`).

## 3. Template-parameter walkthrough

Parameter order below is the `device::MacaGemmUniversal` /
`device::MacaGemmGrouped` order; `frontend_op/gemm_config.h:16-51` and
`gemm_config.h:109-146` reproduce it with comments.

| Parameter | Allowed value on this SDK | What it really controls | Wrong value |
|---|---|---|---|
| `ElementA`, `ElementB`, `ElementC` | dense: `int8_t`, `bfloat16_t` (A bf16 only in W8A16/W4A16); grouped: `bfloat16_t`/`half_t` | Selects the specialization; must equal the pointer element type | No matching spec → empty primary |
| `LayoutA` | `layout::RowMajor` | Iterator type trait; kernels assume packed M×K | ColumnMajor dense → no spec; use the ColumnMajor device facade |
| `LayoutB` | `layout::ColumnMajor` (TN) or `layout::RowMajor` (TT) | Selects TN vs TT kernel family | Mismatch with storage gives wrong numbers |
| `LayoutC` | `layout::RowMajor` | Kernel epilogue writes row-major C | ColumnMajor → `static_assert` in `DefaultMacaGemm` (`maca_default_gemm.h:170-172`) |
| `ElementAccumulator` | `int32_t` for INT8; `float` for BF16/W8A16/W4A16 | Type metadata and epilogue compute type | Mismatch changes epilogue math |
| `OperatorClass` | `arch::OpClassTensorOp` | Only specialization of `DefaultMacaGemm` | `OpClassSimt` → incomplete type |
| `ArchTag` | `arch::Sm80` | Only specialization of `DefaultMacaGemm` and `DefaultGroupGemm` (`maca_default_gemm.h:164-168`, `maca_default_group_gemm.h:162-166`) | `Sm86`/`Sm70` → incomplete type; kernel hard-codes `Sm80` anyway |
| `ThreadblockShape` | dense INT8: see table below; dense W8A16/W4A16: `16x64x128`; grouped BF16: `128x128x128` | Selects the hand-written mainloop and epilogue | Anything else → empty primary, silent no-op |
| `WarpShape` | must give 4 waves × 64 threads on most specializations (see pairs below) | `WarpCount` → `kThreadCount` = 64 × M/128 × N/128; also `MmaPolicy` | Wrong warp shape can still match the spec but launch the wrong block size |
| `InstructionShape` | `16x16x16` | `arch::Mma` atom; `MacaDefaultMmaCore` needs `WarpShape::kK % 16 == 0` and ≥ 2 iterations | `16x8x16` etc. changes tile-iterator types; not used by the shipped instantiations |
| `EpilogueOutputOp` | dense: `epilogue::thread::MacaLinearCombinationScale<Acc, Count, Compute, Bias, Kind>`; grouped: `epilogue::thread::LinearCombination<Out, Count, Acc, Compute>` | Output math; dense epilogue specializations read `OutputOp::ElementBias`, `is_a_pertensor`, `if_bias` | Public `LinearCombination` in a dense spec → compile error on missing fields |
| `ThreadblockSwizzle` | `gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle` | **Dead** on MACA: stored as a type; `run()` computes its own grid | No effect |
| `Stages` (int) | match the frontend: 4 for i8 128x128x256, 2 for the rest | **Dead** in the shipped kernels: each specialization declares its own `kStages`/`kStage` (e.g. `kStage = 4` at `maca_mma_multistage_i8_tn_128x128x256.h:108`) | No effect on pipeline depth |
| `AlignmentA/B` | 16/16 (i8, w8a16/w4a16); 4/4 (grouped bf16, as in `mctlass_splitk_parallel_gemm.h:591-592`) | Dense: builds `Array<Element, Alignment>` and feeds `can_implement` alignment checks; hand-written kernels use fixed 128-bit loads | Misaligned K/N slips past `can_implement` only if you lower it |
| `IsGroupWiseQuant` | `false` (per-channel) / `true` (group-wise) | Forwarded into the mixed-dtype kernel's `QuantScaleParams` path; **not forwarded** by `MacaGemmGrouped` (`maca_gemm_grouped.h:92-111` omits it) | Grouped: no effect |
| `Operator_` | default `OpMultiplyAdd` / `OpMultiplyAddSaturate` | Type metadata; not used for arithmetic in the hand-written kernels | No effect |
| `Gather/Scatter/Permute/KernelType` | defaults | **Dead**: never forwarded into a MACA specialization | No effect |
| workspace | always `0` | `MacaGemmUniversalBase::get_workspace_size` returns 0 (`maca_gemm_universal_base.h:131-138`); grouped likewise (`maca_gemm_grouped_base.h:140`) | Non-null workspace is ignored |

### Implemented dense INT8 shapes (the whole set)

From the 20 files under
`gemm/threadblock/maca_mma_multistage/`, selected by
`BlockShape::kM/N/K` + iterator layouts + elements
(`std::enable_if` in each file, e.g.
`maca_mma_multistage_i8_tn_128x128x256.h:66-72`):

| Family | Threadblock shapes (M×N×K) | Canonical warp shape |
|---|---|---|
| INT8 TN (A row-major, B col-major) | 128x128x128, 128x128x256, 64x128x256 (two warp variants 32x64 and 64x32), 64x96x256, 64x64x256, 32x128x256, 32x96x256, 32x64x256, 32x32x256, 16x128x256, 16x96x256, 16x64x256, 16x32x256 | 64x64x128 / 64x64x256 / 64x32x256 / 32x64x256 / 32x32x256 / 16x32x256 / 16x64x64 / 16x96x256 / 8x96x256 / 4x64x256 / … (see symbols below) |
| INT8 TT (A and B row-major) | 32x64x128, 32x128x128, 32x512x128, 128x256x128 | 16x64x128 / 8x128x128 / 32x128x128 / 128x64x128 |
| W8A16 (bf16 A, int8 B) TN | 16x64x128 only | 4x64x128 |
| W4A16 (bf16 A, uint4b B) TN | 16x64x128 only | 4x64x128 |

There is **no dense FP16/BF16 file** in `maca_mma_multistage/`. BF16/FP16 exists
only in `maca_group_mma_multistage/` (128x128x128 NN/NT/TN/TT, bf16 NT
128x256x64, bf16 TT 256x256x64, plus fp32/tf32/i8) and in
`maca_moe_mma_multistage/` (bf16 TN 128x128x64).

The warp shapes actually present in the shipped `libmctlassEx.so` (parsed from
the demangled symbol table, 2026-12-03) include, per threadblock shape:
128x128x128→64x64x128, 128x128x256→64x64x256, 128x256x128→128x64x128,
64x128x256→32x64x256 and 64x32x256, 32x128x256→32x32x256,
16x64x128→4x64x128, 16x64x256→16x64x64 or 4x64x256, 16x32x256→4x32x256.
These are a safe reference, but the binary also contains shapes absent from the
installed headers (e.g. 128x32x256, 192x256x256, 256x256x256, 16x16x256) and its
`MacaMmaMultistage` symbols use an `(ElementA, LayoutA, ElementB, LayoutB, …)`
parameter list rather than the header's `(IteratorA, IteratorB, …)`. The shipped
`.so` was therefore built from a different header revision than
`/opt/maca/include/mctlass`; do not treat `nm` output as compilable source
truth. Which revision is authoritative for the `.so` is **unverified**.

## 4. Instantiation skeletons

All three are SDK-only (`#include <mctlass/...>` from `/opt/maca/include`),
`-std=c++17`. Names are fully qualified so they can be dropped into a config
struct or a `main()`.

### 4.A Dense INT8 W8A8, 128x128x256 TN (the shipped frontend branch)

Mirrors `frontend_op/mctlass_gemm_scale.h:1820-1858`.

```cpp
#include <mctlass/gemm/device/maca_gemm_universal.h>
#include <mctlass/gemm/device/maca_gemm_universal_adapter.h>
#include <mctlass/gemm/kernel/maca_gemm_universal.h>
#include <mctlass/epilogue/threadblock/maca_default_epilogue_direct_store.h>
#include <mctlass/epilogue/thread/maca_linear_combination_scale.h>

namespace mt = mctlass;

using ElementA = int8_t;                 // A: (M,K) packed row-major
using ElementB = int8_t;                 // B: (N,K) packed row-major == logical (K,N) col-major
using ElementC = mt::bfloat16_t;         // C/D: (M,N) packed row-major
using ElementAccumulator = int32_t;      // INT8 accumulates in int32
using ArchTag = mt::arch::Sm80;          // the only compilable tag

using ThreadblockShape = mt::gemm::GemmShape<128, 128, 256>;
using WarpShape        = mt::gemm::GemmShape<64, 64, 256>;
using InstructionShape = mt::gemm::GemmShape<16, 16, 16>;

// 11 = ScaleAvBv: A scale per row (M,1), B scale per column (1,N).
// 111 adds bias[n]; 1100..1111 add azp / azp-pertoken. -1 = no scaling.
using EpilogueOp = mt::epilogue::thread::MacaLinearCombinationScale<
    ElementAccumulator, 4, float, ElementC,
    mt::epilogue::thread::ScaleType::ScaleAvBv>;

using Swizzle = mt::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle;

// 1) Type carrier: builds Mma + the (unusable) public Epilogue.
using Carrier = mt::gemm::device::MacaGemmUniversal<
    ElementA, mt::layout::RowMajor,
    ElementB, mt::layout::ColumnMajor,
    ElementC, mt::layout::RowMajor,
    ElementAccumulator,
    mt::arch::OpClassTensorOp, ArchTag,
    ThreadblockShape, WarpShape, InstructionShape,
    EpilogueOp, Swizzle,
    /*Stages=*/4, /*AlignmentA=*/16, /*AlignmentB=*/16,
    /*IsGroupWiseQuant=*/false>;

// 2) Replace the epilogue with the MACA direct-store epilogue.
using DirectStoreEpilogue =
    typename mt::epilogue::threadblock::DefaultMacaEpilogueDirectStoreAdapter<
        typename Carrier::GemmKernel::Epilogue, ArchTag>::Epilogue;

// 3) Rebuild the kernel around Mma + DirectStoreEpilogue.
using GemmKernel = mt::gemm::kernel::MacaGemmUniversal<
    typename Carrier::GemmKernel::Mma, DirectStoreEpilogue, Swizzle>;

// 4) Host-facing device class.
using Gemm = mt::gemm::device::MacaGemmUniversalAdapter<GemmKernel>;

// Compile-time probe: the primary MacaMmaMultistage has kSmemSize == 0.
static_assert(GemmKernel::Mma::kSmemSize > 0,
              "no MacaMmaMultistage specialization matched: this instantiation is a no-op");
```

### 4.B Dense W8A16, 16x64x128 TN

Mirrors `frontend_op/mctlass_gemm_scale.h:873-914`. Same carrier/adapter swap;
the only changes are the element types, the mixed-dtype element pair, and the
`QuantScaleParams` argument.

```cpp
using ElementA = mt::bfloat16_t;         // (M,K) row-major
using ElementB = int8_t;                 // (N,K) row-major, per-channel/group-wise scales
using ElementC = mt::bfloat16_t;
using ElementAccumulator = float;        // bf16 x int8 accumulates in float
using ArchTag = mt::arch::Sm80;

using ThreadblockShape = mt::gemm::GemmShape<16, 64, 128>;
using WarpShape        = mt::gemm::GemmShape<4, 64, 128>;
using InstructionShape = mt::gemm::GemmShape<16, 16, 16>;

using EpilogueOp = mt::epilogue::thread::MacaLinearCombinationScale<
    float, 4, float, ElementC,
    mt::epilogue::thread::ScaleType::ScaleAvBv>;   // bias -> ScaleOnlyBias 122

using Swizzle = mt::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle;

using Carrier = mt::gemm::device::MacaGemmUniversal<
    ElementA, mt::layout::RowMajor,
    ElementB, mt::layout::ColumnMajor,
    ElementC, mt::layout::RowMajor,
    ElementAccumulator,
    mt::arch::OpClassTensorOp, ArchTag,
    ThreadblockShape, WarpShape, InstructionShape,
    EpilogueOp, Swizzle,
    /*Stages=*/2, /*AlignmentA=*/16, /*AlignmentB=*/16,
    /*IsGroupWiseQuant=*/true>;   // false = per-channel, true = group-wise

using DirectStoreEpilogue =
    typename mt::epilogue::threadblock::DefaultMacaEpilogueDirectStoreAdapter<
        typename Carrier::GemmKernel::Epilogue, ArchTag>::Epilogue;
using GemmKernel = mt::gemm::kernel::MacaGemmUniversal<
    typename Carrier::GemmKernel::Mma, DirectStoreEpilogue, Swizzle>;
using Gemm = mt::gemm::device::MacaGemmUniversalAdapter<GemmKernel>;
```

For 4 bit, `ElementB = mt::uint4b_t` and `pack_factor = 2` in the scale params;
the threadblock/epilogue specializations are the same 16x64x128 files.

### 4.C Dense BF16 as a one-group grouped GEMM (the path that compiles)

This is the SDK's own dense-BF16 strategy: `frontend_op/mctlass_splitk_parallel_gemm.h:534-610`
builds `GemmGroupConfig` and passes `problem_count = 1`, `threadblock_count = 1`,
one-element pointer arrays and a single host problem size. The example agent
compiled this shape for `xcore1000` and ran it on C500;
`api-mctlass-example-dense-gemm` records the compile probe and the FP16/BF16
numeric results.

```cpp
#include <mctlass/gemm/device/maca_gemm_grouped.h>
#include <mctlass/epilogue/threadblock/maca_group_epilogue_direct_store/maca_group_epilogue_direct_store_kernel.h>
#include <mctlass/epilogue/thread/linear_combination.h>
#include <mctlass/util/device_memory.h>

using ElementA = mt::bfloat16_t;         // (M,K) row-major
using ElementB = mt::bfloat16_t;         // (N,K) row-major; TN storage (logical KxN col-major)
using ElementC = mt::bfloat16_t;         // (M,N) row-major; D is the store target
using ElementAccumulator = float;
using ArchTag = mt::arch::Sm80;

using ThreadblockShape = mt::gemm::GemmShape<128, 128, 128>;
using WarpShape        = mt::gemm::GemmShape<64, 64, 128>;
using InstructionShape = mt::gemm::GemmShape<16, 16, 16>;

// Grouped path uses the CUTLASS-shaped LinearCombination, not MacaLinearCombinationScale:
// MacaGroupGemmEpilogueDirectStore takes its output type from OutputOp::ElementOutput.
using EpilogueOp = mt::epilogue::thread::LinearCombination<
    ElementC, /*Count=*/8, float, float>;

using Gemm = mt::gemm::device::MacaGemmGrouped<
    ElementA, mt::layout::RowMajor,
    ElementB, mt::layout::ColumnMajor,
    ElementC, mt::layout::RowMajor,
    ElementAccumulator,
    mt::arch::OpClassTensorOp, ArchTag,
    ThreadblockShape, WarpShape, InstructionShape,
    EpilogueOp,
    mt::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    /*Stages=*/2, /*AlignmentA=*/4, /*AlignmentB=*/4>;

// NOTE: do not use Mma::kSmemSize as a probe here. No grouped per-shape file
// declares a class-scope kSmemSize (nine use a local constexpr inside
// operator()), so Mma::kSmemSize is always 0 on this path and cannot
// distinguish the empty primary. Use the sentinel-D check.
// The compile probe for this path is recorded on api-mctlass-example-dense-gemm.
```

Note `Gemm::GemmKernel` on `MacaGemmGrouped` is `BaseKernel` (the grouped
kernel), while on `MacaGemmUniversalAdapter` it is the kernel type itself; both
expose `Mma::kSmemSize`.

## 5. End-to-end host skeleton

The examples below use the dense adapter; the grouped path is identical except
that `Arguments` takes pointer arrays (see §4.C) and the grid comes from
`MacaGemmGroupedBase::initialize`, not `threadblock_count`.

```cpp
#include <mctlass/mctlass.h>

// 1) Describe the problem. M,N,K are the *logical* GEMM dims.
mt::gemm::GemmCoord problem(M, N, K);

// 2) Fill Arguments. Constructor with lda/ldb/ldc/ldd (int64) sets stride_* = make_Coord(ld).
//    For A row-major lda=K, B column-major ldb=K, C row-major ldc=N.
Gemm::Arguments args(
    mt::gemm::GemmUniversalMode::kGemm,
    problem,
    /*batch_count=*/1,
    typename EpilogueOp::Params{scale_a, scale_b, bias, azp_adj, azp},  // 5-arg; shorter ctors exist
    A_ptr, B_ptr, C_ptr, D_ptr,
    /*batch_stride_A=*/0, 0, 0, 0,
    /*lda=*/K, /*ldb=*/K, /*ldc=*/N, /*ldd=*/N);

// 3) Pre-flight. NOTE: this checks alignment only (see §8).
mt::Status st = Gemm::can_implement(args);
if (st != mt::Status::kSuccess) { /* report mt::mctlassGetStatusString(st) */ }

// 4) Workspace query. Every Maca* wrapper returns 0; caller owns the buffer anyway.
size_t ws_bytes = Gemm::get_workspace_size(args);   // 0 today
void *workspace = nullptr;
if (ws_bytes) { mcMalloc(&workspace, ws_bytes); }

// 5) Initialize once (builds Params), then run as many times as needed.
Gemm gemm_op;
st = gemm_op.initialize(args, workspace, /*stream=*/stream);
if (st != mt::Status::kSuccess) { /* kErrorWorkspaceNull / kErrorInternal */ }
st = gemm_op.run(stream);
if (st != mt::Status::kSuccess) { /* kErrorInternal: launch failed */ }

// 6) One-shot form (initialize + run). Accepts the stream.
st = gemm_op(args, workspace, stream);

// 7) Reuse with new pointers only. update() refreshes ptr_A/B/C/D, output_op,
//    scale_params and batch strides; it does NOT refresh problem_size or ld.
//    Re-call initialize() when shapes change.
st = gemm_op.update(args, workspace);
```

Stream and error handling rules:

- `mcStream_t` is the MACA stream handle (`mc_runtime_types.h`, included by
  `mctlass/mctlass.h:40-41`). Pass the same stream to `initialize` and `run`, or
  use the one-shot `operator()(args, workspace, stream)`, which forwards it.
- `run()` checks `mcGetLastError()` after the launch and returns
  `kErrorInternal` (`maca_gemm_universal_base.h:389-401`). The grouped base does
  **not** check (`maca_gemm_grouped_base.h:331-360`, error block commented out).
- `Status` is `mctlass::Status` (`mctlass/mctlass.h:88-101`); format it with
  `mctlassGetStatusString`.
- `initialize` requires a non-null workspace only when `get_workspace_size() != 0`
  (never on MACA); it zero-fills only for `kGemm` mode and only if bytes > 0.

### The `Status::kSuccess` no-op caveat

A successful return says *the launch happened*, not *the math happened*. Three
independent layers can make an instantiation a no-op while every status stays
green:

1. `kernel::MacaGemmUniversal::can_implement` checks only
   `problem_size.{k,m,n} % kAlignment*` (`maca_gemm_universal.h:379-430`); it
   never inspects dtype, tile shape or whether a specialization exists.
2. If no `MacaMmaMultistage`/`MacaEpilogueNormalDirectStore` specialization
   matches, the primary templates are used. Their `operator()` bodies are empty
   (`maca_mma_multistage.h:119-123`, `maca_epilogue_direct_store_base.h:67-77`),
   so the kernel launches, computes nothing, stores nothing, and `run()` returns
   `kSuccess`. With an unsupported MMA shape but a supported epilogue shape, the
   epilogue stores uninitialized accumulator registers instead — garbage rather
   than a stale C.
3. `MacaGemmGrouped` adds two more: `can_implement` returns `kSuccess`
   unconditionally (`kernel/maca_gemm_grouped.h:300-306`), and
   `MacaGemmGroupedBase::update` is a no-op returning `kSuccess`
   (`maca_gemm_grouped_base.h:328`).

Use the `static_assert(...::kSmemSize > 0)` probes in §4 and a numeric check
(§7) rather than trusting `can_implement`.

## 6. Build and run

### Compile

mcTlass Base is header-only; only the Ex frontend needs a library.

```bash
# C++ (Base) kernel; no -lmctlass exists or is needed.
mxcc -x maca --maca-path=/opt/maca \
     -std=c++17 \
     -I/opt/maca/include \
     --offload-arch=xcore1000 \
     my_gemm.cu -o my_gemm
```

- `-I/opt/maca/include` is the include root that resolves `<mctlass/...>` and
  `<cute/tensor.hpp>` (`maca_kernel_utils.hpp` includes CuTe).
- `--offload-arch=xcore1000` is the C500 device image; `xcore1500` exists for
  newer targets. Do not pass `-arch=sm_80` for the device image; that is a
  CUDA-compatibility axis (`lang-mxcc`, `hw-compiler-targets`).
- `-std=c++17` is required by the Ex frontend and by `if constexpr` in the
  MACA kernels.
- Ex frontend C++: add `#include <mctlass_ex.h>` and link `-lmctlassEx` from
  `/opt/maca/lib` (or `lib64`).
- The exact command above was not executed while writing this page (no builds
  run); the compile probe recorded on `api-mctlass-example-dense-gemm` used
  `xcore1000` with these flags. Treat the flag set as the documented recipe and
  the probe as the compile evidence.

### Find the built specialization

```bash
# What the shipped library contains (640 matching defined symbols; 512 distinct
# kernel-type signatures in this SDK, parsed 2026-12-03):
nm -C --defined-only /opt/maca/lib/libmctlassEx.so \
  | grep 'gemm::kernel::MacaGemmUniversal<' | sort -u

# What your own binary instantiated:
nm -C ./my_gemm | grep 'MacaMmaMultistage<'
```

Runtime logging inside the Ex frontend: set `MCTLASS_LOG_ENABLE=ON`; the C++
frontend prints
`MCTLASS_EX_LOG: kernel=<name>, layoutC=<...>, fuse_type=..., M=..., N=..., K=..., batch=...`
(`frontend_op/mctlass_gemm_scale.h:759-855`, gate at `:865-870`). Whether the
Python `mctlassEx.ScaledGEMM` path reaches this print (the `.so` is the same
frontend) is **unverified**.

Static identification is more reliable than `nm` for the dense INT8/W8A16/W4A16
path: add the `static_assert(...::kSmemSize > 0)` from §4.A/§4.B. The primary
`MacaMmaMultistage` inherits `kSmemSize = 0` from `MacaMmaBase`
(`maca_mma_base.h:90`), while all 20 dense `maca_mma_multistage_*` files define
a non-zero `kSmemSize` (e.g. `maca_mma_multistage_i8_tn_128x128x256.h:131`). If
the assert fires, the dense configuration has no implementation. This probe does
**not** transfer to the grouped path: no `maca_group_mma_multistage_*` file
declares a class-scope `kSmemSize`. Nine files use a local
`constexpr`/`static constexpr` inside `operator()` (e.g.
`maca_group_mma_multistage_i8_tn_128x128x128.h:197`), so `Mma::kSmemSize` is
always the base `0` there and a zero value is not diagnostic; use the sentinel-D
check.

### Smoke test against torch

Two complementary checks; the first is the one that catches the silent no-op.

1. **Standalone numeric check (C++).** Allocate with the MACA runtime, fill A/B
   on the host, run once, copy C/D back, and compare on the host:

   ```cpp
   void *dA=nullptr, *dB=nullptr, *dC=nullptr;
   mcMalloc(&dA, M*K*sizeof(ElementA));
   mcMalloc(&dB, N*K*sizeof(ElementB));   // B stored (N,K)
   mcMalloc(&dC, M*N*sizeof(ElementC));
   mcMemcpy(dA, hostA.data(), M*K*sizeof(ElementA), mcMemcpyHostToDevice);
   mcMemcpy(dB, hostB.data(), N*K*sizeof(ElementB), mcMemcpyHostToDevice);
   // ... build args with dA/dB/dC, run, then:
   mcMemcpy(hostC.data(), dC, M*N*sizeof(ElementC), mcMemcpyDeviceToHost);
   mcDeviceSynchronize();
   // compare hostC against a host reference; require max_abs and rmse thresholds.
   ```

   (`mcMalloc`/`mcMemcpy`/`mcFree` usage is the same as
   `frontend_op/mctlass_splitk_parallel_gemm.h:549-571`; `mcDeviceSynchronize`
   is the CUB-used runtime call, `cub/detail/device_synchronize.cuh:43`.)
   Initialize the output buffer to a sentinel (e.g. 0xFF) before the launch: an
   unchanged buffer is the signature of the empty-epilogue no-op.

2. **Torch cross-check (Python, Ex path).** Build A/B/C with torch, run
   `mctlassEx.ScaledGEMM`, compare against `(A.float()*sa) @ (B.float()*sb)`,
   and freeze `max_abs`/RMSE thresholds before the run. The B layout/scale-axis
   pairing is easy to get wrong; see `api-mctlass-ex-scaled-gemm` for the
   header-derived contract.

For a custom C++ kernel, the honest torch check requires a binding
(`torch.utils.cpp_extension` or a small pybind module) so the same tensors feed
both sides; without a binding, check the C++ binary against a host reference and
use the Ex path for the torch-side contract. A binding-based recipe for this SDK
is not recorded in the wiki; treat it as **unverified**.

## 7. Optimization map

Knobs that exist, what they reach, and the technique page to read before
touching them. "Dead" means the value is accepted and ignored by the shipped
path.

| Goal | Knob | Reachable? | Read |
|---|---|---|---|
| Tile shape / arithmetic intensity | `ThreadblockShape` | Yes — but only the shapes listed in §3 compile into compute | `technique-shared-memory-tiling`, `technique-wave-filling-tiles` |
| Occupancy / register budget | `WarpShape` (sets `kThreadCount`), `__launch_bounds__` in a new specialization | Warp shape only within the fixed wave count; no per-kernel launch-bounds knob | `technique-occupancy-tuning`, `technique-register-budgeting` |
| Vectorization | `AlignmentA/B` → `Array<Element,N>` and the `K % alignment` check | Partly: the hand-written kernels use fixed 128-bit `LdgType`; changing alignment does not widen loads | `technique-vectorized-loads` |
| Swizzle (LDS bank conflicts) | Shared-memory layout inside each `maca_mma_multistage_*` file | Only by editing/adding a specialization | `technique-swizzling` |
| Multistage / pipeline depth | `Stages` template arg | **Dead**: specializations hard-code `kStage`/`kStages` | `technique-software-pipeline`, `technique-async-copy-maca`, `api-mctlass-multistage` |
| Shared-memory sizing | `MacaMmaBase::SharedStorage`, per-specialization `kSmemSize` | Fixed per specialization; the kernel allocates `__shared__ int8_t smem_data[kSmemSize]` (`kernel/maca_gemm_universal.h:464`) | `technique-shared-memory-tiling` |
| Epilogue fusion (bias, scale, azp) | `EpilogueOutputOp` + `ScaleType::ScaleBiasKind` | Yes — the value is encoded in the template; pick 0/1/10/11/(1xx)/(11xx) | `technique-epilogue-fusion`, `api-mctlass-epilogue` |
| Split-K | `GemmUniversalMode`, `batch_count` | **Not implemented**: grid_z = batch_count, no semaphore/reduction; workspace 0 | `technique-split-k` |
| Persistent / grouped scheduling | Threadblock count, grouped `same_m`/`same_n` | Grouped only; dense launches one block per tile | `technique-persistent-kernels`, `technique-grouped-gemm-persistent` |
| Dispatch / kernel choice | A selector function over M,N,K, alignment, batch | Yes — this is the main lever for shape-dependent performance | `technique-dispatch-cost-model`, `technique-wave-filling-tiles` |
| Block-M swizzle for i8 TN 128x128 | Automatic `kApNum = 104` grid reshaping in `run()` | Fixed heuristic inside `MacaGemmUniversalBase::run` (`:328-377`) | `technique-load-balancing` |
| Tail handling | Inside each specialization (`row_limit`/`col_limit`) | Cannot be tuned from the template | `technique-tail-effect` |

The single most important performance fact: **the shipped dense kernels are
hard-written for one tile shape each.** Changing `ThreadblockShape` selects a
different pre-written kernel (or the empty primary); there is no generic
"tile-size sweep" in this library. Kernel selection is therefore a dispatch
problem, and the SDK's own answer is the cost-model selector in
`frontend_op/mctlass_gemm_scale.h:83-120` (a `gemmKernel` enum of concrete tile
choices) plus the `M/N/K + alignment + 104-AP` heuristic functions around it.
Copy that structure for a new operator.

## 8. Correctness and debug checklist

Run these in order; each one explains a different silent failure.

1. **Did the specialization match?** Dense path:
   `static_assert(...::kSmemSize > 0)` (§4.A/§4.B). If it fails, no shape in §3
   matches and the kernel will do nothing. The grouped path has no equivalent
   header-level marker; verify it by the output sentinel in step 6.
2. **Is the layout contract exact?** A `(M,K)` row-major, B `(N,K)` row-major
   (TN; logical `(K,N)` column-major), C `(M,N)` row-major, all tightly packed.
   Strides and batch strides are ignored: the i8 kernel builds
   `Tensor tA = make_tensor(..., make_shape(M,K), make_stride(K,1))` and
   `tB = make_shape(N,K), make_stride(K,1)`, and offsets batches by `M*K` and
   `N*K` (`maca_mma_multistage_i8_tn_128x128x256.h:202-209`). The epilogue
   offsets C by `batch*M*N` and assumes row stride N
   (`maca_epilogue_direct_store_i8_tn_128x128x256.h:232`).
3. **Alignment.** INT8/W8A16 require `K % 16 == 0` (Alignment 16);
   `can_implement` checks `problem_size.k() % kAlignmentA` for row-major A and
   `k() % kAlignmentB` for column-major B (`maca_gemm_universal.h:388-421`).
   With A RowMajor, B ColumnMajor, C RowMajor the N check is via `kAlignmentC`,
   which is 1 for the direct-store iterator (`direct_store_epilogue_iterator.h:79`),
   so N is not gated there even though the lab notes recommend N % 16.
4. **`batch_count` semantics.** On the MACA path it is the batch dimension
   (grid z), not split-K: `run()` sets `grid_z = params_.batch_count`
   (`maca_gemm_universal_base.h:322-326`) and the kernel uses `bidz` as the batch
   index. The 128x128 special case remaps z into `batch × M-block`
   (`kernel/maca_gemm_universal.h:450-455`).
5. **C/D aliasing.** Dense `kernel::MacaGemmUniversal` writes `ptr_C` only and
   never dereferences `ptr_D` (`:440-491`); pass `D = C` (or a valid C). The
   grouped kernel and its epilogue read C and **store to D**
   (`maca_group_epilogue_direct_store_fp16_and_bf16_tn_128x128x128.h:127-128`,
   store at `:173`); there D must be the real output.
6. **Output sentinel.** Pre-fill C/D with a pattern. Unchanged → empty epilogue
   or wrong shapes; partially updated → tail/limit bug.
7. **Grid sanity.** Dense `run()` builds `(ceil(m/kTileM), ceil(n/kTileN),
   batch)` and then applies an i8 128x128 block-M heuristic; `params_.grid_tiled_shape`
   and `ThreadblockSwizzle` are not used. `get_grid_shape(args)` returns the
   swizzle-based grid and therefore disagrees with the launch grid
   (`maca_gemm_universal_base.h:141-158` vs `:324-327`). Do not size anything
   from `get_grid_shape`.
8. **Grouped specifics.** `host_problem_sizes` must be non-null:
   `initialize` dereferences `host_problem_sizes[0]` (`maca_gemm_grouped_base.h:286-294`).
   `problem_sizes` must be a device pointer. `threadblock_count` is stored but
   the MACA `run()` grid is derived from `host_problem_sizes[0]` and
   `same_m`/`same_n`, so the value is advisory.
9. **Confirm with torch** using the lab thresholds; a wrong B layout is the most
   common "wrong numbers but plausible magnitude" cause.

## 9. Known empty / no-op specializations

| Symbol | Locator (SDK) | Behavior |
|---|---|---|
| `MacaMmaTensorOp::operator()` | `gemm/warp/maca_mma_tensor_op.h:247-250` | Empty, zero-argument body. Reached in the SDK through the `MacaDefaultMmaTensorOp` shim, so SDK `device::Gemm` computes nothing. Public 2.20.2 has no `MacaMmaTensorOp`; it uses `DefaultMmaTensorOp` with Maca layouts. Recorded as a negative lab in `exp-c500-mctlass-base-gemm-mismatch`. |
| `MacaMmaMultistage` primary | `gemm/threadblock/maca_mma_multistage.h:119-123` | Empty `operator()(Aptr,Bptr,M,N,K,output,smem,...)`; `MacaSpecialTag` hard-coded `false` at `:79`. |
| `MacaEpilogueNormalDirectStore` primary | `epilogue/threadblock/maca_epilogue_direct_store/maca_epilogue_direct_store_base.h:38-79` | Empty 10-argument `operator()` at `:67-77`; no store. |
| `MacaGroupMmaMultistage` primary | `gemm/threadblock/maca_group_mma_multistage.h:118-121` | Empty 12-argument `operator()`; `MacaSpecialTag` hard-coded `false` at `:77`. |
| `MacaGroupGemmEpilogueDirectStore` primary | `epilogue/threadblock/maca_group_epilogue_direct_store/maca_group_epilogue_direct_store_base.h:76-92` | Empty `operator()`; no store. |
| `kernel::MacaGemm` | `gemm/kernel/maca_gemm.h:28-106` | Declares `Params`/`SharedStorage` only; **no `operator()`**, so it cannot be a launched kernel. It is the type carrier inside `DefaultMacaGemm`, `DefaultGroupGemm`, `DefaultMoeGemm`, `MacaDefaultMaskedGemm`, `MacaDefaultContiguousGroupedGemm`. |
| `MacaGemmGroupedBase::group_tile_count` / `precompute` | `gemm/device/maca_gemm_grouped_base.h:82-86`, `:102-104` | Return `1` and `kSuccess`; scheduling helpers are stubs. |
| `MacaGemmGroupedBase::update` | `gemm/device/maca_gemm_grouped_base.h:328` | No-op `kSuccess`; pointer refresh does not happen. |
| `MacaGemmGroupedBase::run` | `gemm/device/maca_gemm_grouped_base.h:331-360` | Launches with no `mcGetLastError` check (error block commented). |
| `MacaMmaBase::kSmemSize` | `gemm/threadblock/maca_mma_base.h:90` | `0` in the base. All 20 dense `maca_mma_multistage_*` specializations override it with a non-zero value, so a dense `static_assert(Mma::kSmemSize > 0)` detects the empty primary. No grouped `maca_group_mma_multistage_*` file declares a class-scope `kSmemSize` (nine use a local `constexpr` inside `operator()`), so `Mma::kSmemSize` is always 0 there and the probe is dense-only. |
| `MacaPredicatedTileAccessIterator` | `transform/threadblock/maca_predicated_tile_access_iterator.h:35-147` | Type carrier only: `Element`, `Layout`, `AccessType`, and a `Params` that takes a `Layout`; no iterator logic. The kernels read `::Element`/`::Layout`/`AccessType::kElements` and address memory with CuTe. |
| `MacaMmaMultistage` symbol/header skew | `libmctlassEx.so` vs installed headers | Symbols encode `(ElementA,LayoutA,ElementB,LayoutB,Stages,IsGroupWiseQuant,Arch,Enable)`; headers declare `(IteratorA,IteratorB,ElementC,LayoutC,Policy,Stages,IsGroupWiseQuant,MacaSpecialTag,Enable)`. Different header revision; **unverified** which one produced the `.so`. |

## 10. Adding a new specialization

The installed library has no generic JIT and no runtime tile sweep: a new
`(shape, layout pair, element pair)` is a new header pair plus a new
`enable_if`. The recipe below is header-derived; it was not compiled in this
pass, so treat it as a checklist, not a tested patch.

1. **Copy the nearest mainloop.** Dense:
   `gemm/threadblock/maca_mma_multistage/maca_mma_multistage_i8_tn_128x128x256.h`.
   Grouped:
   `gemm/threadblock/maca_group_mma_multistage/maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h`.
   The file contains the selector, the constants (`kTileM/N/K`, `kStage`,
   `kThreadNum`, `kWaveM/N`), and the `ldg`/`lds`/`mma` schedule.
2. **Change only the predicate and constants first.** The `std::enable_if`
   must require the exact `BlockShape_::kM/N/K`, both iterator layouts and both
   element types; a partial match is not a fallback. On the grouped path keep
   `static constexpr bool MacaSpecialTag = true` (the primary hard-codes
   `false` and its `operator()` is empty). Dense per-shape files do not expose
   that member; their positive marker is `kSmemSize > 0`.
3. **Set the resources deliberately.** Static shared memory is
   `(kTileM + kTileN) * kTileK * sizeof(Element)` for the two double-buffered
   tiles (64 KiB for BF16/FP16 128x128x128). The thread count is
   `64 * kWaveM * kWaveN`. The template `Stages` is metadata; the body's
   `kStage` is the actual pipeline depth.
4. **Copy the matching epilogue.** Dense:
   `epilogue/threadblock/maca_epilogue_direct_store/maca_epilogue_direct_store_*`.
   Grouped:
   `epilogue/threadblock/maca_group_epilogue_direct_store/maca_group_epilogue_direct_store_*`.
   Its `enable_if` must match the mainloop's shape/element/layout exactly, or
   the adapter selects the empty primary epilogue and stores nothing.
5. **Register both headers.** Nothing auto-discovers them:
   add the mainloop include to
   `gemm/threadblock/maca_mma_multistage/maca_mma_multistage_kernel.h`
   (or `maca_group_mma_multistage_kernel.h`), and the epilogue include to
   `maca_epilogue_direct_store_kernel.h` (or
   `maca_group_epilogue_direct_store_kernel.h`). These lists are pulled in by
   `maca_default_mma_core.h` (dense), `maca_default_group_mma.h` (grouped), and
   `maca_epilogue_direct_store.h` (both epilogues).
6. **Select it.** `DefaultMacaGemm` / `DefaultGroupGemm` map the template
   arguments to `MacaMmaMultistage` / `MacaGroupMmaMultistage` at compile time;
   there is no runtime dispatch. Shape-dependent choice is your selector's job
   (the frontend's `gemmKernel` enum in `frontend_op/mctlass_gemm_scale.h:83-120`
   is the model). `can_implement` will not choose or validate the tile.
7. **Prove it matched.** Dense: `static_assert(Mma::kSmemSize > 0)` — every
   dense per-shape file overrides the base's zero, and the empty primary keeps
   it zero. Grouped: `Mma::MacaSpecialTag` is not a universal probe — several
   grouped specializations hardcode it false (e.g.
   `maca_group_mma_multistage_fp32_tn_128x128x32.h:91`), so assert it only for
   files known to set it true. Otherwise sentinel-fill D and check the numeric
   result.
8. **Stay out of `/opt/maca/include`.** Copy the new headers into your own
   include tree and include them before the first instantiation of your `Gemm`
   type. A partial specialization of `mctlass::gemm::threadblock::MacaMmaMultistage`
   is legal in a header you own; editing the SDK umbrella headers is not
   required and makes the build non-reproducible.

The failure mode to expect: the new files compile, the launch returns
`kSuccess`, and the output buffer never changes. That means one of the two
`enable_if`s did not match, not that the schedule is wrong.

## 11. MACA vs public / CUTLASS boundary

- The production front end is SDK-only: `gemm/{device,kernel,threadblock}/maca_*`,
  `epilogue/*/maca_*`, `arch/maca_*`, `frontend_op/`, `mctlassEx`. The public
  2.20.2 tree has no `maca_*`-named files, but it does carry MACA layout fast
  paths inside common headers: 8 public `MmaMultistage` Maca-layout
  specializations and the `Maca*` smem-layout cores in
  `default_mma_core_sm80.h` (`lang-mctlass` file census: 256 SDK-only files).
- The public-named layers (`device::Gemm`, `DefaultGemm`, `MmaTensorOpPolicy`,
  `mma_multistage.h`) look portable, which is the trap: in the SDK several
  selected MACA replacements are empty (see §9), and public 2.20.2's common
  core is not buildable as-is (`matrix.h` `set_slice3x3`). A successful build
  is not evidence of a working kernel.
- `arch::Sm80`/`arch::Sm86` are template tags, not chips. C500 device code is
  selected by `__MACA_ARCH__ == 1000`; `arch::Mma` bodies switch on
  `__MACA_ARCH__ == 1000/1500/1600` (`arch/maca_mma.h:85`, `:118`, `:193`).
- `mctlassEx` is a third version axis: the Python wheel is
  `0.1.1+metax3.8.2.2torch2.10`, the C++ header is `mctlassEx.h`, and the
  prebuilt `libmctlassEx.so` was built from a header revision that does not match
  the installed `mctlass` tree (symbol signatures; §3). Compiling your own
  operator against installed headers therefore produces a *different*
  specialization set from the prebuilt library; both can coexist, but you cannot
  regenerate the library's kernels from these headers.
- C550: no C550 host exists. `xcore1500` is a compile target; the C550 product
  summary says it is the same XCORE 1.0 family. All C550 statements here are
  family-inherited and **unverified**.

### Vendored mcTlass trees (FlashMLA @ b246af19, flashattn @ 8f27984, McFlashInfer @ 4d23f89)

If you author inside FlashMLA or flashattn against the vendored `csrc/mctlass`,
that GEMM stack is dormant at both pins: no non-mctlass source includes
`mctlass/gemm/gemm.h` or any `gemm/threadblock/*` header, and the kernels use
CuTe atoms (`kernel_traits.h`) instead. Do not treat it as the SDK path in §4.

- In both vendor trees warp width is 64 (`FlashMLA gemm/warp/mma.h:50-51`;
  `FlashMLA mctlass/mctlass.h:202`), while the warp operators/factories still
  use `kThreadCount=32` (`FlashMLA mma_tensor_op.h:215`,
  `FlashMLA default_mma_tensor_op.h:101`).
- `DefaultMma` selects two general pipeline families — `MmaPipelined` (six
  entries, `Stages==2` static_assert `FlashMLA mma_pipelined.h:137`) and
  `MmaMultistage` (three entries) — plus `MmaSingleStage` for WMMA. The
  multistage header says MACA lacks the PTX cp.async group primitives and
  disables staged accumulation (`FlashMLA mma_multistage.h:535-543`; merge
  only after the loop `:662-665`).
- `mma_with_reduction_multistage.h` is syntactically broken at both pins
  (FlashMLA and flashattn `:237-241`, `:270-274`) and is reached only through
  `gemm/device/gemm_with_k_reduction.h`, which no non-mctlass TU includes.
  Adding that include breaks the build.
- The vendored files are a trimmed older fork (745-line `mma_multistage.h` vs
  6,121 public / 6,157 SDK). Use the vendor locators in
  `api-mctlass-threadblock-mma`, `api-mctlass-warp-mma` and
  `api-mctlass-threadblock-catalog`, never the public/SDK ranges.
- McFlashInfer `3rdparty/mcTlass` @ `4d23f89` (include root
  `3rdparty/mcTlass/include/mctlass/`) is a third lineage (92-file device+kernel
  slice: 21 identical / 51 changed / 20 added vs public+SDK) and is not a Maca
  threadblock port: 745-line `mma_multistage.h` with 0 lines containing `Maca`,
  698-line `gemm_universal.h` without the Maca specialization. Its live
  grouped kernel launches `64 * WarpCount::kCount` threads
  (`gemm/kernel/gemm_grouped.h:116`) while the persistent visitor stays 32-lane
  (`gemm/kernel/grouped_problem_visitor.h:219, :248, :255, :303, :313`); do not
  assume the public/SDK grouped contract, and runtime coherence is unverified.
  Its vendor-only 3.x files are dead:
  `gemm/kernel/gemm_universal.hpp:68-73` includes only `sm70_gemm.hpp`, the sm90
  TMA includes are commented `// TODO(qili)`, and
  `gemm/kernel/sm90_tile_scheduler.hpp:156-165` assumes GH100 GPCs.

## 12. Evidence locators

- Dense type chain: `/opt/maca/include/mctlass/frontend_op/gemm_config.h:16-107`;
  `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm_universal.h:99-213`;
  `/opt/maca/include/mctlass/gemm/kernel/maca_default_gemm.h:164-200`;
  `/opt/maca/include/mctlass/gemm/threadblock/maca_default_mma.h:122-165`;
  `/opt/maca/include/mctlass/gemm/threadblock/maca_default_mma_core.h:102-166`.
- Dense kernel: `/opt/maca/include/mctlass/gemm/kernel/maca_gemm_universal.h:27-546`
  (primary), `:548-986` (mixed dtype).
- Dense host: `/opt/maca/include/mctlass/gemm/device/maca_gemm_universal_base.h`;
  `/opt/maca/include/mctlass/gemm/device/maca_gemm_universal_adapter.h`.
- Grouped: `/opt/maca/include/mctlass/gemm/device/maca_gemm_grouped.h:21-138`,
  `maca_gemm_grouped_base.h`, `kernel/maca_default_gemm_grouped.h:139-210`,
  `kernel/maca_default_group_gemm.h:162-189`, `threadblock/maca_default_group_mma.h:120-165`.
- Specializations: `/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage/`
  (20 files + `maca_mma_multistage_kernel.h` include list);
  `/opt/maca/include/mctlass/epilogue/threadblock/maca_epilogue_direct_store/`
  (15 files + kernel include list);
  `/opt/maca/include/mctlass/gemm/threadblock/maca_group_mma_multistage/` (20 files).
- Epilogue ops: `/opt/maca/include/mctlass/epilogue/thread/maca_linear_combination_scale.h:26-99`;
  `/opt/maca/include/mctlass/epilogue/thread/scale_type.h:52-92`.
- Frontend reference implementations: `frontend_op/mctlass_gemm_scale.h`
  (selector `:83-120`, W8A16 `:873-914`, i8 128x128x256 `:1820-1858`, logging `:759-855`);
  `frontend_op/gemm_group_config.h:108-168`;
  `frontend_op/mctlass_splitk_parallel_gemm.h:534-610`.
- Python: `/opt/conda/lib/python3.12/site-packages/mctlassEx/ScaledGEMM.py:182-236`.
- Vendored roots: `/mnt2/kezengxiang/inference/kerenl/FlashMLA/csrc/mctlass/include/mctlass/gemm/`
  @ `b246af19`; `/mnt2/kezengxiang/inference/kerenl/flashattn/csrc/mctlass/include/mctlass/gemm/`
  @ `8f27984`; `/mnt2/kezengxiang/inference/kerenl/McFlashInfer/3rdparty/mcTlass/include/mctlass/gemm/`
  @ `4d23f89`.
- Symbols: `/opt/maca/lib/libmctlassEx.so`; parse recipe in §6.
- Status: `/opt/maca/include/mctlass/mctlass.h:88-101`.
- Contract: `api-mctlass-ex-scaled-gemm`.

## Verbatim anchor

`/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage.h:119-123`
(the primary template that matches when no shape specialization exists):

```cpp
  MCTLASS_DEVICE
  void operator()(const void *Aptr, const void *Bptr,
                  int M, int N, int K, INT4 output_[4], void *smem_data_ = nullptr,
                  int tid = threadIdx.x, int bidx = blockIdx.y,
                  int bidy = blockIdx.x, int bidz = blockIdx.z){}
```

`/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage/maca_mma_multistage_i8_tn_128x128x256.h:66-72`
(the selector that must match for compute):

```cpp
    typename std::enable_if<
        (BlockShape_::kM == 128 && BlockShape_::kN == 128 && BlockShape_::kK == 256) &&
        ((std::is_same<typename IteratorA_::Layout, layout::RowMajor>::value) &&
         (std::is_same<typename IteratorB_::Layout, layout::ColumnMajor>::value)) &&
        ((std::is_same<typename IteratorA_::Element, int8_t>::value) &&
         (std::is_same<typename IteratorB_::Element, int8_t>::value)),
        bool>::type>
```

## Related

Worked example and compile probe: `api-mctlass-example-dense-gemm`; Python
W8A8 API: `api-mctlass-ex-scaled-gemm`. Template catalogs:
`api-mctlass-default-gemm`, `api-mctlass-threadblock-catalog`,
`api-mctlass-gemm-kernel-catalog`, `api-mctlass-threadblock-mma`,
`api-mctlass-warp-mma`, `api-mctlass-arch-mma`, `api-mctlass-epilogue`,
`api-mctlass-layout`, `api-mctlass-multistage`. Build and model:
`lang-mctlass`, `lang-mxcc`, `migration-cutlass-to-mctlass`. Failure patterns:
`pattern-silent-wrong-answer`, `pattern-silent-no-launch`. Techniques:
`technique-dispatch-cost-model`, `technique-wave-filling-tiles`,
`technique-shared-memory-tiling`, `technique-register-budgeting`,
`technique-swizzling`, `technique-software-pipeline`,
`technique-epilogue-fusion`, `technique-vectorized-loads`,
`technique-occupancy-tuning`, `technique-grouped-gemm-persistent`.
