---
id: api-mctlass-example-dense-gemm
title: "mcTlass dense GEMM example (C500, FP16/BF16)"
type: api
api_kind: base-template
api_name: "mctlass::gemm::device::MacaGemmGrouped (problem_count=1 dense use)"
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; the public 2.20.2 tree is lineage only"
chips: [c500]
dtypes: [fp16, bf16]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, device-gemm, grouped-gemm, template-programming, api-contract, compile-artifact]
confidence: verified
evidence_basis: "Compiled with mxcc 1.0.0 (MACA 3.8.2.6) and ran on C500 physical GPU 2 on 2026-12-03 (selected with CUDA_VISIBLE_DEVICES=2, which renumbers it to logical 0; pciBusID 0x0e): FP16 256x256x256 max_abs 1.52215e-05, BF16 max_abs 1.12534e-04, both exit 0. The dense device::MacaGemmUniversal blocker is a captured compile failure (exit 1, 3 errors). Header locators are from /opt/maca/include/mctlass; no public-tree line is used as compile truth."
reproducibility: runnable
constraints:
  - "Dense use requires problem_count=1 and a single problem in host_problem_sizes; multi-group scheduling is not exercised."
  - "Layouts are fixed by the specialization: A RowMajor (M,K), B ColumnMajor logical (K,N) stored (N,K) row-major, C/D RowMajor (M,N). Any other layout selects the empty primary MacaMmaMultistage and the example's static_assert fails."
  - "Tile is fixed at CTA 128x128x128, warp 64x64x128, instruction 16x16x16. In SDK 2.10.0 this is the only dense-capable FP16/BF16 specialization family; there is no FP16/BF16 specialization in gemm/threadblock/maca_mma_multistage/."
  - "ElementA == ElementB == ElementC in {mctlass::half_t, mctlass::bfloat16_t}, FP32 accumulator, epilogue LinearCombination<Element,4,float,float> with alpha=1, beta=0."
  - "N%4==0 and K%8==0 are required by the 64-bit epilogue stores and 128-bit mainloop loads. can_implement() returns kSuccess unconditionally, so the caller must enforce them; the example exits 6 instead of launching."
  - "Workspace is 0 bytes. lda/ldb/ldc/ldd and threadblock_count are stored in Params but not read by this specialization; grid_x=N/128, grid_y=M/128 come from host_problem_sizes."
  - "device::MacaGemmUniversal is not a fallback: its dense kernel does not compile against the SDK's classic epilogue (3 errors)."
related: [lang-mctlass, api-mctlass-authoring-guide, api-mctlass-device-gemm, api-mctlass-default-gemm, api-mctlass-multistage, api-mctlass-threadblock-mma, api-mctlass-epilogue, kernel-grouped-gemm, technique-shared-memory-tiling, technique-mctlass-optimization-map]
sources: [sdk-maca-3-8-2-6, exp-c500-mctlass-base-gemm-mismatch, exp-c500-device-selection, doc-mcoplib-gemm-tn-configure, repo-mctlass-readme-mx]
artifact_dir: artifacts/examples/mctlass/dense_gemm_c500_authoring
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass dense GEMM example (C500, FP16/BF16)

For a runnable build, correctness and benchmark harness, open the
[mcTlass dense GEMM template](../templates/operator-template-mctlass-dense-gemm.md).

> **Verdict.** A dense FP16/BF16 GEMM on C500 works through
> `mctlass::gemm::device::MacaGemmGrouped` with `problem_count = 1`. The kernel
> that actually executes is `MacaGroupMmaMultistage<128x128x128, 64x64x128,
> RowMajor, ColumnMajor, half|bfloat16>` plus
> `MacaGroupGemmEpilogueDirectStore<128x128x128, half|bfloat16, RowMajor>`.
> Measured on C500 physical GPU 2 (logical 0 under `CUDA_VISIBLE_DEVICES=2`):
> FP16 `256x256x256` max_abs `1.52215e-05`,
> BF16 max_abs `1.12534e-04`, both `exit 0`.
>
> Two nearby "dense" APIs are **not** usable in SDK 2.10.0: generic
> `device::Gemm` selects an empty warp MMA (the prior negative lab), and dense
> `device::MacaGemmUniversal` does not compile at all (three errors, captured).
> Use the one-group grouped call below; do not infer correctness from
> `Status::kSuccess`.

Copyable bundle:
`artifacts/examples/mctlass/dense_gemm_c500_authoring/` (`dense_gemm_c500.cu`,
`README.md`, `results.txt`, `compile.log`, plus the dense-universal failure
probe and its compile log).

## Full instantiation

Every template argument, from `dense_gemm_c500.cu`:

```cpp
template <typename Element>
using DenseGemm = mctlass::gemm::device::MacaGemmGrouped<
    /* ElementA       */ Element,
    /* LayoutA        */ mctlass::layout::RowMajor,
    /* ElementB       */ Element,
    /* LayoutB        */ mctlass::layout::ColumnMajor,
    /* ElementC       */ Element,
    /* LayoutC        */ mctlass::layout::RowMajor,
    /* Accumulator    */ float,
    /* OperatorClass  */ mctlass::arch::OpClassTensorOp,
    /* ArchTag        */ mctlass::arch::Sm80,
    /* Threadblock    */ mctlass::gemm::GemmShape<128, 128, 128>,
    /* Warp           */ mctlass::gemm::GemmShape<64, 64, 128>,
    /* Instruction    */ mctlass::gemm::GemmShape<16, 16, 16>,
    /* Epilogue       */ mctlass::epilogue::thread::LinearCombination<Element, 4, float, float>,
    /* Swizzle        */ mctlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    /* Stages         */ 2,
    /* AlignmentA     */ 4,
    /* AlignmentB     */ 4>;
```

The source also asserts the specialization at compile time:

```cpp
static_assert(Gemm::GemmKernel::Mma::MacaSpecialTag,
              "selected MacaMmaMultistage is the empty primary template, ...");
```

`MacaSpecialTag` is `true` only in the real group-MMA partial specializations
and is hard-coded `false` in the primary template, so this catches a template
change that would silently run the no-op primary.

### Runtime contract

| Item | Value for this example |
|---|---|
| `Arguments` | `problem_sizes(device,1)`, `problem_count=1`, `threadblock_count=1`, epilogue `(alpha=1,beta=0)`, device pointer arrays A/B/C/D, lda..ldd device arrays, `host_problem_sizes` |
| A | `(M,K)` row-major, `half_t`/`bfloat16_t` |
| B | logical `(K,N)`; stored `(N,K)` row-major (`LayoutB=ColumnMajor`) |
| C/D | `(M,N)` row-major; same pointer may be passed for both when `beta=0` |
| Grid | `grid_x=ceil(N/128)`, `grid_y=ceil(M/128)`, `grid_z=1` |
| Block | 256 threads (4 x 64-lane waves), 64 KiB static shared memory, 0 dynamic |
| Workspace | 0 bytes; the example queries and allocates only if nonzero |
| Status | `initialize`/`run`/`mcDeviceSynchronize` all checked; numeric check is separate |

## Complete host launcher

Verbatim from `dense_gemm_c500_authoring/dense_gemm_c500.cu` (header comment
omitted; the bundle file is canonical). The `MC_CHECK` macro and
`assert_specialization` helper are defined earlier in that file. This function
allocates device metadata, builds `Gemm::Arguments` for one problem, launches,
and checks the result against a float reference.

```cpp
template <typename Element>
int run_dense_gemm(const char* dtype, int M, int N, int K) {
  using Gemm = DenseGemm<Element>;
  assert_specialization<Element>();

  // The kernel's can_implement() is an unconditional kSuccess, so enforce the
  // vectorized-store/load shape rules here (see the header comment).
  if ((N % 4) != 0 || (K % 8) != 0) {
    std::fprintf(stderr,
                 "unsupported shape M=%d N=%d K=%d: selected 128x128x128 kernel requires "
                 "N%%4==0 and K%%8==0 (got N%%4=%d, K%%8=%d)\n",
                 M, N, K, N % 4, K % 8);
    return 6;
  }

  std::printf("dtype=%s M=%d N=%d K=%d sizeof(Element)=%zu sizeof(Gemm)=%zu\n", dtype, M, N,
              K, sizeof(Element), sizeof(Gemm));
  std::printf(
      "tile=%dx%dx%d warp=%dx%dx%d instr=%dx%dx%d stages=%d alignA=%d alignB=%d "
      "threads=%d\n",
      (int)Gemm::ThreadblockShape::kM, (int)Gemm::ThreadblockShape::kN,
      (int)Gemm::ThreadblockShape::kK, (int)Gemm::WarpShape::kM, (int)Gemm::WarpShape::kN,
      (int)Gemm::WarpShape::kK, (int)Gemm::InstructionShape::kM,
      (int)Gemm::InstructionShape::kN, (int)Gemm::InstructionShape::kK, (int)Gemm::kStages,
      (int)Gemm::kAlignmentA, (int)Gemm::kAlignmentB, (int)Gemm::GemmKernel::kThreadCount);

  // Host data. A is (M,K) row-major. B is logically (K,N) column-major, i.e.
  // stored as (N,K) row-major. C is (M,N) row-major.
  std::vector<Element> hA((size_t)M * K), hB((size_t)N * K), hC((size_t)M * N, Element(0.f));
  for (size_t i = 0; i < hA.size(); ++i) hA[i] = Element(0.01f * float(i % 13) - 0.06f);
  for (size_t i = 0; i < hB.size(); ++i) hB[i] = Element(0.02f * float(i % 11) - 0.10f);

  Element* dA = nullptr;
  Element* dB = nullptr;
  Element* dC = nullptr;
  MC_CHECK(mcMalloc((void**)&dA, hA.size() * sizeof(Element)));
  MC_CHECK(mcMalloc((void**)&dB, hB.size() * sizeof(Element)));
  MC_CHECK(mcMalloc((void**)&dC, hC.size() * sizeof(Element)));
  MC_CHECK(mcMemcpy(dA, hA.data(), hA.size() * sizeof(Element), mcMemcpyHostToDevice));
  MC_CHECK(mcMemcpy(dB, hB.data(), hB.size() * sizeof(Element), mcMemcpyHostToDevice));
  MC_CHECK(mcMemset(dC, 0, hC.size() * sizeof(Element)));

  // Grouped-API metadata for a single dense problem.
  mctlass::gemm::GemmCoord hProblem(M, N, K);
  mctlass::gemm::GemmCoord* dProblem = nullptr;
  MC_CHECK(mcMalloc((void**)&dProblem, sizeof(mctlass::gemm::GemmCoord)));
  MC_CHECK(mcMemcpy(dProblem, &hProblem, sizeof(hProblem), mcMemcpyHostToDevice));

  Element** dAptr = nullptr;
  Element** dBptr = nullptr;
  Element** dCptr = nullptr;
  MC_CHECK(mcMalloc((void**)&dAptr, sizeof(Element*)));
  MC_CHECK(mcMalloc((void**)&dBptr, sizeof(Element*)));
  MC_CHECK(mcMalloc((void**)&dCptr, sizeof(Element*)));
  MC_CHECK(mcMemcpy(dAptr, &dA, sizeof(Element*), mcMemcpyHostToDevice));
  MC_CHECK(mcMemcpy(dBptr, &dB, sizeof(Element*), mcMemcpyHostToDevice));
  MC_CHECK(mcMemcpy(dCptr, &dC, sizeof(Element*), mcMemcpyHostToDevice));

  // The specialized group kernel derives strides from the problem size, so
  // these arrays are not read; they are supplied for API completeness.
  using LongIndex = typename mctlass::layout::RowMajor::Stride::LongIndex;
  LongIndex* dLd = nullptr;
  MC_CHECK(mcMalloc((void**)&dLd, 4 * sizeof(LongIndex)));
  LongIndex ld[4] = {(LongIndex)K, (LongIndex)K, (LongIndex)N, (LongIndex)N};
  MC_CHECK(mcMemcpy(dLd, ld, sizeof(ld), mcMemcpyHostToDevice));

  typename Gemm::EpilogueOutputOp::Params epilogue(1.0f, 0.0f);
  typename Gemm::Arguments args(dProblem, /*problem_count=*/1, /*threadblock_count=*/1, epilogue,
                                dAptr, dBptr, dCptr, dCptr, dLd, dLd + 1, dLd + 2, dLd + 3,
                                &hProblem);

  // Workspace. This kernel reports 0 bytes; keep the general path so the
  // example still works if the epilogue or split-K policy changes.
  size_t workspace_bytes = Gemm::get_workspace_size(args);
  void* workspace = nullptr;
  if (workspace_bytes != 0) {
    MC_CHECK(mcMalloc(&workspace, workspace_bytes));
  }
  std::printf("workspace=%zu can_implement=%d\n", workspace_bytes,
              (int)Gemm::can_implement(args));

  Gemm gemm_op;
  mctlass::Status status = gemm_op.initialize(args, workspace, nullptr);
  std::printf("initialize=%d\n", (int)status);
  if (status != mctlass::Status::kSuccess) return 2;
  status = gemm_op.run(nullptr);
  std::printf("run=%d\n", (int)status);
  if (status != mctlass::Status::kSuccess) return 3;
  mcError_t sync = mcDeviceSynchronize();
  std::printf("sync=%d (%s)\n", (int)sync, mcGetErrorString(sync));
  if ((int)sync != 0) return 5;
  MC_CHECK(mcMemcpy(hC.data(), dC, hC.size() * sizeof(Element), mcMemcpyDeviceToHost));

  // CPU reference in float, error statistics in double.
  double max_abs = 0.0, sum_sq = 0.0;
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float ref = 0.0f;
      for (int k = 0; k < K; ++k) {
        ref += static_cast<float>(hA[(size_t)i * K + k]) *
               static_cast<float>(hB[(size_t)j * K + k]);
      }
      double diff = std::fabs(static_cast<double>(static_cast<float>(hC[(size_t)i * N + j])) -
                              static_cast<double>(ref));
      max_abs = std::max(max_abs, diff);
      sum_sq += diff * diff;
    }
  }
  double rmse = std::sqrt(sum_sq / (double)((size_t)M * N));
  std::printf("max_abs=%.6g rmse=%.6g C[0]=%.6f C[1,1]=%.6f C[last]=%.6f\n", max_abs, rmse,
              (float)hC[0], (float)hC[(size_t)N + 1], (float)hC[(size_t)M * N - 1]);

  mcFree(dA);
  mcFree(dB);
  mcFree(dC);
  mcFree(dProblem);
  mcFree(dAptr);
  mcFree(dBptr);
  mcFree(dCptr);
  mcFree(dLd);
  if (workspace) mcFree(workspace);

  const double tol = 0.05;  // observed <= 8.1e-05 for both dtypes
  std::printf("result=%s\n", max_abs < tol ? "PASS" : "FAIL");
  return max_abs < tol ? 0 : 4;
}

int main(int argc, char** argv) {
  const char* dtype = argc > 1 ? argv[1] : "fp16";
  int M = argc > 2 ? std::atoi(argv[2]) : 256;
  int N = argc > 3 ? std::atoi(argv[3]) : 256;
  int K = argc > 4 ? std::atoi(argv[4]) : 256;
  if (M <= 0 || N <= 0 || K <= 0) {
    std::fprintf(stderr, "usage: %s [fp16|bf16] [M] [N] [K]\n", argv[0]);
    return 1;
  }
  if (std::strcmp(dtype, "fp16") == 0) return run_dense_gemm<mctlass::half_t>("fp16", M, N, K);
  if (std::strcmp(dtype, "bf16") == 0)
    return run_dense_gemm<mctlass::bfloat16_t>("bf16", M, N, K);
  std::fprintf(stderr, "usage: %s [fp16|bf16] [M] [N] [K]\n", argv[0]);
  return 1;
}
```

## Build and run

Verified with `mxcc 1.0.0 (890c70f3aa)`, MACA 3.8.2.6, KMD 2.15.9, C500
physical GPU 2 (`CUDA_VISIBLE_DEVICES=2`, logical 0, `pciBusID` 0x0e),
2026-12-03:

```bash
cd artifacts/examples/mctlass/dense_gemm_c500_authoring

mxcc -x maca -std=c++17 -O2 -Wno-macro-redefined -I/opt/maca/include \
  dense_gemm_c500.cu -o dense_gemm_c500 \
  --maca-path=/opt/maca -lmcruntime

CUDA_VISIBLE_DEVICES=2 ./dense_gemm_c500 fp16 256 256 256
CUDA_VISIBLE_DEVICES=2 ./dense_gemm_c500 bf16 256 256 256
```

`CUDA_VISIBLE_DEVICES=2` selects physical GPU 2 and renumbers it to logical 0.
This example does not call `mcSetDevice`, so `mcGetDevice()` would report 0
while `mcGetDeviceProperties().pciBusID` is `0x0e` (physical 2). Record the
bus id/UUID when physical provenance matters; see `exp-c500-device-selection`.

Observed (exact, FP16):

```text
dtype=fp16 M=256 N=256 K=256 sizeof(Element)=2 sizeof(Gemm)=160
tile=128x128x128 warp=64x64x128 instr=16x16x16 stages=2 alignA=4 alignB=4 threads=256
workspace=0 can_implement=0
initialize=0
run=0
sync=0 (no error)
max_abs=1.52215e-05 rmse=4.73522e-06 C[0]=-0.008202 C[1,1]=0.023209 C[last]=-0.006401
result=PASS
```

BF16 `256x256x256` observed `max_abs=0.000112534 rmse=3.74205e-05`, `result=PASS`.
`160x192x160` FP16 observed `max_abs=1.42232e-05`. Exit codes: 0 pass, 1 MACA
call, 2 initialize, 3 run, 4 numeric, 5 sync, 6 rejected shape. The build emits
warning diagnostics only; `compile.log` is the full stderr.

## Line-level map

Paths are under `/opt/maca/include/mctlass` (installed SDK, MCTLASS 2.10.0).

| Symbol | Locator | Role |
|---|---|---|
| `device::MacaGemmGrouped` | `gemm/device/maca_gemm_grouped.h:91-191` | Device wrapper used by the example; `GemmKernel = Base::BaseKernel` at `:137` |
| `MacaGemmGroupedBase::initialize` | `gemm/device/maca_gemm_grouped_base.h:278-325` | Computes `grid_x` from `host_problem_sizes[0][1]` and `grid_y` from `[0][0]` at `:286-287`, then fills `Params` |
| `MacaGemmGroupedBase::run` | `gemm/device/maca_gemm_grouped_base.h:331-360` | Launches `Kernel<BaseKernel>` with `grid(grid_x,grid_y,grid_z)`, block `kThreadCount`, smem 0 |
| `get_workspace_size` | `gemm/device/maca_gemm_grouped_base.h:140` | Returns 0 |
| `MacaDefaultGemmGrouped` | `gemm/kernel/maca_default_gemm_grouped.h:143-209` | Maps the device template to the kernel; wraps at `:205` |
| `DefaultGroupGemm` | `gemm/kernel/maca_default_group_gemm.h:153-191` | Selects `DefaulMacaGroupMma` at `:173`; builds `kernel::MacaGemm` at `:188` (only `Mma`/`Epilogue` are consumed) |
| `DefaulMacaGroupMma` | `gemm/threadblock/maca_default_group_mma.h:122-166` | `DefaultMacaMmaCore` at `:142`; `MacaGroupMmaMultistage` at `:162-164` |
| group MMA specialization | `gemm/threadblock/maca_group_mma_multistage/maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h:57-75` | Enable-if: 128x128x128, RowMajor/ColumnMajor, half or bfloat16; `operator()` at `:133` |
| group MMA body constants | same file `:175-202`, `:322-324` | `kStage=4`, `kThreadNum=256`, 64 KiB `__shared__`, `accum[4][4]` INT4, `a`/`b` 64 mtregs each |
| group epilogue specialization | `epilogue/threadblock/maca_group_epilogue_direct_store/maca_group_epilogue_direct_store_fp16_and_bf16_tn_128x128x128.h:32-52` | Same shape/type/layout enable-if; `operator()` at `:97` |
| epilogue source gate | `epilogue/thread/linear_combination.h:246-266` | Reads C only when `is_source_needed()` (beta != 0); `beta=0` makes C/D aliasing safe |
| `MacaGemmGrouped::can_implement` | `gemm/kernel/maca_gemm_grouped.h:300-306` | Unconditional `kSuccess`; validates nothing |
| group kernel body | `gemm/kernel/maca_gemm_grouped.h:317-392` | Picks group index, runs `Mma::operator()`, then the epilogue |

### Mechanism in one pass

`MacaGemmGroupedBase::initialize` turns `host_problem_sizes[0]` into a
`grid_x x grid_y` launch (`N/128`, `M/128`). `run()` launches 256 threads per
CTA with no dynamic shared memory; the static 64 KiB buffer is declared inside
`MacaGroupMmaMultistage::operator()`. Because `problem_count=1`, the
`same_m`/`same_n` path is taken and the problem index is 0. The kernel builds
`tA = (M,K)` with stride `(K,1)` and `tB = (N,K)` with stride `(K,1)`, streams
128x128 K-slices through shared memory with `__builtin_mxc_ldg_b128_bsm` and a
4-deep register pipeline, issues `__builtin_mxc_mma_16x16x16f16` or
`...bf16` (`:149-155`), and stores 4-element vectors with
`LinearCombination<Element,4,float,float>`. `MacaSpecialTag`, the tile, and the
layout are all compile-time; `M`, `N`, `K`, pointer arrays and `same_m/same_n`
are runtime.

## Optimizations in the selected kernel

The example does not tune these knobs; they are hard-coded in
`maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h` and its epilogue
sibling. The general treatment (what each knob means on other paths) is in
`technique-mctlass-optimization-map`.

| Optimization | Locator | What it does in this example |
|---|---|---|
| Four 64-lane waves, 2x2 warp grid | `maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h:174-182` | 256 threads (`kThreadNum=256`); `kWaveM=2`, `kWaveN=2`; each wave owns a 64x64 C quadrant |
| Fixed 128x128x128 CTA tile, 16x16x16 MMA | same `:174-176`, macro `:143-149` | 4x4 MMA atoms per 64x64 warp tile; `accum[kStage][kStage]` is 16 `INT4` accumulators |
| Four-deep register pipeline with double-buffered shared memory | `:177`, `:202`, `:324` | `kStage=4`; A and B each hold 128x128 elements (32 KiB each, 64 KiB static shared); the template `Stages=2` does not change this |
| 16-byte asynchronous global-to-shared copies | `:152-163`, `:338-350` | `__builtin_mxc_ldg_b128_bsm_predicator` streams the K tile in two per-thread rounds per stage; the K tail is predicated with `MACA_ICMP_SLT` |
| XOR shared-memory swizzle | `:326`, `:358` | `colA_rowB` and `lds_k` XOR lane/row bits so MMA reads spread across LDS banks; no padding array is used |
| MMA / LDG / LDS interleaving | `:139-140`, `:370-383` | the main loop issues the next tile's LDG and LDS while MMA runs; `arrive_gvmcnt`/`arrive_bsmcnt` plus the barrier gate buffer reuse |
| In-bounds tail handling | `:329-332` | row/column indices clamp to `limit-1`; an M tail (for example M=130) stays in bounds |
| Vectorized direct-store epilogue | `maca_group_epilogue_direct_store_fp16_and_bf16_tn_128x128x128.h:97-180` | four-element stores at `colC`; with beta=0 the epilogue never reads C; D receives the result |
| Grid derived from the problem | `maca_gemm_grouped_base.h:286-294` | `grid_x=ceil(N/128)`, `grid_y=ceil(M/128)`, `grid_z=1`; one CTA per output tile, no persistent loop or split-K |

Not used on this path: the template `Stages`, `AlignmentA/B` for load width
(the loads are fixed 16-byte), `ThreadblockSwizzle`, `threadblock_count`,
`lda..ldd`, and the workspace. That is why the declaration says two stages
while the kernel header defines `kStage=4`, and why the example still enforces
`N%4==0` / `K%8==0` by hand.

## Invariants and failure modes

| Condition | What happens |
|---|---|
| Tile != 128x128x128, LayoutA != RowMajor, LayoutB != ColumnMajor, or dtype not half/bfloat16 | No partial specialization matches; the empty primary `MacaMmaMultistage` is selected and the `static_assert(MacaSpecialTag)` fails at compile time |
| `N % 4 != 0` | Epilogue stores 4-element vectors gated only on the first column. Pre-guard: `N=134` gave `max_abs 0.0486` (wrong tail but under a 0.05 threshold); `N=127` produced a GPU memory-violation trap (`sync=700`). `N=132` was accurate |
| `K % 8 != 0` | Mainloop issues 8-element (128-bit) loads and predicates on the vector's first element. Pre-guard: `K=132` gave `max_abs 0.0216`; `K=127` trapped. `K=136` was accurate |
| `M` not a multiple of 128 | Supported; rows are clamped (`M=130` accurate at `1.49e-05`) |
| Nonzero `beta` with `C != D` | Reads C through the epilogue; not tested in this lab |
| Trusting `can_implement() == kSuccess` | It always returns success; alignment, tails and layout are unchecked at runtime |

## Why the dense wrappers are not used

| Candidate | Evidence | Outcome |
|---|---|---|
| `device::Gemm` generic | `gemm/warp/maca_mma_tensor_op.h:247-249` — `MacaMmaTensorOp::operator()` is empty; prior lab `exp-c500-mctlass-base-gemm-mismatch` measured `max_abs 0.0554119` with `C[1,1]` wrong while `can_implement` and launch returned 0 | No-op/partial MMA; not a reference |
| dense `device::MacaGemmUniversal` | `gemm/kernel/maca_gemm_universal.h:74` uses `Epilogue::kMacaEpilogueReduceTag`, `:465` uses host `kAccumVecSize` in `__device__`, `:478` calls a 5-arg epilogue constructor that the dense classic `Epilogue` does not have | Compile error (exit 1); see `probe_dense_universal_compile.log` |
| dense `DefaultMacaGemm` -> `MacaMmaMultistage` | primary `operator()` empty at `gemm/threadblock/maca_mma_multistage.h:120-123`; `MacaSpecialTag=false` at `:79`; no FP16/BF16 partial specialization in `maca_mma_multistage/` | Would be a no-op |
| one-group `device::MacaGemmGrouped` | this page / bundle | Executes and matches the CPU reference |

The SDK's own frontend reaches the same conclusion: for TNT FP16/BF16,
`frontend_op/mctlass_splitk_parallel_gemm.h:331-361` selects
`GEMM_*_TN_128X128X128`, and `:527-661` builds
`GemmGroupConfig<..., 128x128x128, 64x64x128, 16x16x16, Stages=2, align 4/4,
OutputBits=64>`, whose `GemmGroup` is `device::MacaGemmGrouped`
(`frontend_op/gemm_group_config.h:144-169`). The example expands that
configuration explicitly.

## MACA vs public / CUTLASS boundary

- Every class on this path is SDK-only (`MacaGemmGrouped`, `MacaDefaultGemmGrouped`,
  `MacaGroupMmaMultistage`, `MacaGroupGemmEpilogueDirectStore`); the public
  2.20.2 snapshot has no `frontend_op/` and no Maca production stack. Do not
  paste public line ranges into an SDK build; compile against
  `/opt/maca/include/mctlass`.
- `arch::Sm80` is a template tag, not a MetaX chip identity; C500 execution is
  evidenced by this lab, C550 is not tested.
- The kernel body emits MACA builtins (`__builtin_mxc_ldg_b128_bsm_predicator`,
  `__builtin_mxc_mma_16x16x16f16/bf16`, `arrive_gvmcnt`/`arrive_bsmcnt`,
  `__builtin_mxc_barrier_inst`), not NVIDIA PTX `cp.async`/`mma.sync`.
- Only the FP16/BF16 TN path is exercised. The INT8 and FP32/TF32 group
  specializations are separate enable-ifs and are not covered here.

## Blocker evidence (dense `MacaGemmUniversal`)

`probe_dense_universal_fail.cu` in the bundle reproduces the failure with the
same explicit template arguments and a launch. Compile command and exact
result:

```text
$ mxcc -x maca -std=c++17 -O0 -I/opt/maca/include probe_dense_universal_fail.cu \
    -o probe_dense_universal_fail --maca-path=/opt/maca -lmcruntime
exit: 1 (stdout empty)
/opt/maca/include/mctlass/gemm/kernel/maca_gemm_universal.h:74:52:
  error: no member named 'kMacaEpilogueReduceTag' in '...::Epilogue<...>'
/opt/maca/include/mctlass/gemm/kernel/maca_gemm_universal.h:465:28:
  error: reference to __host__ variable 'kAccumVecSize' in __device__ function
/opt/maca/include/mctlass/gemm/kernel/maca_gemm_universal.h:478:18:
  error: no matching constructor for initialization of 'Epilogue'
```

This is a blocker, not a pass: the dense universal wrapper cannot be used with
the SDK's dense default configuration. The one-group grouped kernel above is
the closest complete, executing source skeleton for a dense FP16/BF16 GEMM.

## Evidence locators

- Primary artifact: `artifacts/examples/mctlass/dense_gemm_c500_authoring/`
  (`dense_gemm_c500.cu`, `README.md`, `results.txt`, `compile.log`,
  `probe_dense_universal_fail.cu`, `probe_dense_universal_compile.log`,
  `PROVENANCE.yaml`).
- Prior negative lab: `sources/experiments/exp-c500-mctlass-base-gemm-mismatch.md`
  (`max_abs 0.0554119`, `C[1,1] diff -0.019606`, `can_implement=0`, launch=0).
- SDK source of truth: `sources/sdk/3.8.2.6/header-manifest.sha256`,
  `/opt/maca/include/mctlass/version.h` (2.10.0).
- Frontend selection: `doc-mcoplib-gemm-tn-configure` and
  `/opt/maca/include/mctlass/frontend_op/mctlass_splitk_parallel_gemm.h:331-361,527-661`.
- Environment: MACA 3.8.2.6, KMD 2.15.9, mxcc 1.0.0 (890c70f3aa), C500 physical
  GPU 2 (`CUDA_VISIBLE_DEVICES=2`, logical 0, `pciBusID` 0x0e),
  2026-12-03.

## Verbatim anchor

The empty primary that makes the dense path a no-op
(`/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage.h:119-123`):

```cpp
  MCTLASS_DEVICE
  void operator()(const void *Aptr, const void *Bptr,
                  int M, int N, int K, INT4 output_[4], void *smem_data_ = nullptr,
                  int tid = threadIdx.x, int bidx = blockIdx.y,
                  int bidy = blockIdx.x, int bidz = blockIdx.z){}
```

## Related reading

- Authoring guide / reading map:
  [`references/mctlass-reading-guide.md`](../../references/mctlass-reading-guide.md)
  (layer stack, template parameters to record, public-vs-SDK rules).
- API pages: [`api-mctlass-device-gemm`](mctlass-device-gemm.md),
  [`api-mctlass-default-gemm`](mctlass-default-gemm.md),
  [`api-mctlass-multistage`](mctlass-multistage.md),
  [`api-mctlass-threadblock-mma`](mctlass-threadblock-mma.md),
  [`api-mctlass-epilogue`](mctlass-epilogue.md),
  [`api-mctlass-gemm-kernel-catalog`](mctlass-gemm-kernel-catalog.md).
- Language model: [`lang-mctlass`](../languages/mctlass.md).
- Consumer configuration: `doc-mcoplib-gemm-tn-configure`
  (`mcoplib/op/sglang/include/gemm_tn_configure.h`, INT8 masked-grouped, not
  this dense FP16/BF16 path).
