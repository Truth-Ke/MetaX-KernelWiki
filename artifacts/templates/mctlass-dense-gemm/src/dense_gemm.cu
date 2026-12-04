// dense_gemm.cu
//
// Operator template: a dense FP16/BF16 GEMM for MetaX C500 using only the
// installed SDK mcTlass headers (/opt/maca/include/mctlass, MCTLASS 2.10.0,
// MACA 3.8.2.6). Derived from the compile-verified example at
// artifacts/examples/mctlass/dense_gemm_c500_authoring/dense_gemm_c500.cu;
// the correctness path is unchanged and a benchmark mode was added.
//
// Selected specialization
//   mctlass::gemm::device::MacaGemmGrouped
//     -> kernel::MacaGemmGrouped<Mma, Epilogue, ...>
//     -> threadblock::MacaGroupMmaMultistage
//          <128x128x128, 64x64x128, RowMajor/ColumnMajor, half|bfloat16>
//        (maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h)
//     -> epilogue::threadblock::MacaGroupGemmEpilogueDirectStore
//          <128x128x128, half|bfloat16, RowMajor>
//
// Why not device::MacaGemmUniversal: its dense kernel
// (kernel/maca_gemm_universal.h) references Epilogue::kMacaEpilogueReduceTag,
// uses kAccumVecSize inside a __device__ function, and constructs the epilogue
// with a 5-argument signature. The dense DefaultMacaGemm supplies the classic
// 4-argument Epilogue, so that template is not instantiable; the reproducer
// and compiler log are in the source example bundle at
// artifacts/examples/mctlass/dense_gemm_c500_authoring/
// (probe_dense_universal_fail.cu, probe_dense_universal_compile.log).
//
// The one-group MacaGemmGrouped call is a dense GEMM: problem_count = 1 and
// the group kernel is exactly the TNT FP16/BF16 kernel the SDK frontend
// macaMctlassGemmSplitkParallel selects for GEMM_TNT.
//
// Layout contract (row-major C):
//   A: (M,K) row-major
//   B: logical (K,N) column-major == (N,K) row-major in memory
//   C: (M,N) row-major
//   D = alpha * A*B + beta * C, alpha = 1, beta = 0
//
// Shape constraints (verified on C500; the kernel does NOT check them):
//   N % 4 == 0  - epilogue stores 4-element (64-bit) vectors, gated only on
//                 the first column; N%4 != 0 writes past each row.
//   K % 8 == 0  - mainloop issues 8-element (128-bit) loads per thread;
//                 the tail predicate is on the vector's first element.
//   M has no tile multiple requirement (partial rows are clamped).
// Observed before the guard was added (example bundle): N=134 (N%4=2)
// max_abs 0.0486 and N=127 a memory violation; K=132 (K%8=4) max_abs 0.0216
// and K=127 a memory violation. Those boundary runs are recorded in
// artifacts/examples/mctlass/dense_gemm_c500_authoring/results.txt; this
// template's results.txt records the guarded runs.
//
// Build (verified; see build.sh):
//   mxcc -x maca -std=c++17 -O2 -Wno-macro-redefined -I/opt/maca/include \
//     src/dense_gemm.cu -o build/dense_gemm --maca-path=/opt/maca -lmcruntime
// Run (verified on C500, physical GPU 5 renumbered to logical 0):
//   CUDA_VISIBLE_DEVICES=5 ./build/dense_gemm fp16 256 256 256
//   CUDA_VISIBLE_DEVICES=5 ./build/dense_gemm bf16 256 256 256
// Benchmark mode (5 warm-up calls, then bench_iters timed calls):
//   CUDA_VISIBLE_DEVICES=5 ./build/dense_gemm fp16 4096 4096 4096 100
// Bench mode skips the O(M*N*K) CPU reference and prints result=SKIP; the
// correctness path below is unchanged when bench_iters is absent or 0.

#include <mc_runtime.h>

#include <mctlass/mctlass.h>
#include <mctlass/gemm/device/maca_gemm_grouped.h>
#include <mctlass/gemm/threadblock/threadblock_swizzle.h>
#include <mctlass/epilogue/thread/linear_combination.h>
#include <mctlass/layout/matrix.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ---------------------------------------------------------------------------
// Explicit instantiation. Every template argument is spelled out so an agent
// can change one knob at a time.
// ---------------------------------------------------------------------------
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

// The group MMA specialization sets MacaSpecialTag = true; the primary
// MacaMmaMultistage template hard-codes false and its operator() is empty.
// This assertion fails to compile if a change in template arguments drops the
// instantiation back to the no-op primary.
template <typename Element>
void assert_specialization() {
  using Gemm = DenseGemm<Element>;
  static_assert(Gemm::GemmKernel::Mma::MacaSpecialTag,
                "selected MacaMmaMultistage is the empty primary template, not the "
                "bf16/fp16 128x128x128 specialization");
  static_assert(Gemm::ThreadblockShape::kM == 128 && Gemm::ThreadblockShape::kN == 128 &&
                    Gemm::ThreadblockShape::kK == 128,
                "unexpected threadblock shape");
}

#define MC_CHECK(expr)                                                              \
  do {                                                                              \
    mcError_t err__ = (expr);                                                       \
    if ((int)err__ != 0) {                                                          \
      std::fprintf(stderr, "MACA error %d (%s) at %s:%d: %s\n", (int)err__,         \
                   mcGetErrorString(err__), __FILE__, __LINE__, #expr);             \
      std::exit(1);                                                                 \
    }                                                                               \
  } while (0)

// ---------------------------------------------------------------------------
// Host launcher
// ---------------------------------------------------------------------------
template <typename Element>
int run_dense_gemm(const char* dtype, int M, int N, int K, int bench_iters) {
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

  int exit_code = 0;
  if (bench_iters > 0) {
    // Five untimed calls fill caches and settle clocks; the timed calls run
    // back-to-back on the default stream between one event pair.
    for (int i = 0; i < 5; ++i) {
      status = gemm_op.run(nullptr);
      if (status != mctlass::Status::kSuccess) return 3;
    }
    mcEvent_t start = nullptr;
    mcEvent_t stop = nullptr;
    MC_CHECK(mcEventCreate(&start));
    MC_CHECK(mcEventCreate(&stop));
    MC_CHECK(mcEventRecord(start, nullptr));
    for (int i = 0; i < bench_iters; ++i) {
      status = gemm_op.run(nullptr);
      if (status != mctlass::Status::kSuccess) return 3;
    }
    MC_CHECK(mcEventRecord(stop, nullptr));
    MC_CHECK(mcEventSynchronize(stop));
    float total_ms = 0.0f;
    MC_CHECK(mcEventElapsedTime(&total_ms, start, stop));
    MC_CHECK(mcEventDestroy(start));
    MC_CHECK(mcEventDestroy(stop));
    const double bench_ms = (double)total_ms / bench_iters;
    const double gflops = 2.0 * (double)M * N * K / (bench_ms * 1e-3) / 1e9;
    std::printf("bench_iters=%d bench_total_ms=%.3f bench_ms=%.4f gflops=%.2f\n", bench_iters,
                (double)total_ms, bench_ms, gflops);
    // The CPU reference is O(M*N*K): a 4096^3 benchmark would spend minutes on
    // the host. Bench mode reports timing only; correctness is checked by
    // tests/test_dense_gemm.py on small shapes through the path below.
    std::printf("result=SKIP\n");
  } else {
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

    const double tol = 0.05;  // observed <= 8.1e-05 for both dtypes
    std::printf("result=%s\n", max_abs < tol ? "PASS" : "FAIL");
    exit_code = max_abs < tol ? 0 : 4;
  }

  mcFree(dA);
  mcFree(dB);
  mcFree(dC);
  mcFree(dProblem);
  mcFree(dAptr);
  mcFree(dBptr);
  mcFree(dCptr);
  mcFree(dLd);
  if (workspace) mcFree(workspace);

  return exit_code;
}

int main(int argc, char** argv) {
  const char* dtype = argc > 1 ? argv[1] : "fp16";
  int M = argc > 2 ? std::atoi(argv[2]) : 256;
  int N = argc > 3 ? std::atoi(argv[3]) : 256;
  int K = argc > 4 ? std::atoi(argv[4]) : 256;
  int bench_iters = argc > 5 ? std::atoi(argv[5]) : 0;
  if (M <= 0 || N <= 0 || K <= 0 || bench_iters < 0) {
    std::fprintf(stderr, "usage: %s [fp16|bf16] [M] [N] [K] [bench_iters]\n", argv[0]);
    return 1;
  }
  if (std::strcmp(dtype, "fp16") == 0)
    return run_dense_gemm<mctlass::half_t>("fp16", M, N, K, bench_iters);
  if (std::strcmp(dtype, "bf16") == 0)
    return run_dense_gemm<mctlass::bfloat16_t>("bf16", M, N, K, bench_iters);
  std::fprintf(stderr, "usage: %s [fp16|bf16] [M] [N] [K] [bench_iters]\n", argv[0]);
  return 1;
}
