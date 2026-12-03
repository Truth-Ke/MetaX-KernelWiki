// probe_dense_universal_fail.cu
//
// Evidence file, not a usable example: compiling this file is EXPECTED TO FAIL.
//
// It instantiates the dense device::MacaGemmUniversal with the SDK's own dense
// default configuration (kernel::MacaDefaultGemmUniversal -> DefaultMacaGemm ->
// DefaultMacaMma -> MacaMmaMultistage). That kernel body cannot be instantiated
// against the classic epilogue that DefaultMacaGemm selects:
//   kernel/maca_gemm_universal.h:74  Epilogue::kMacaEpilogueReduceTag is absent
//   kernel/maca_gemm_universal.h:465 kAccumVecSize (host constexpr) used in __device__
//   kernel/maca_gemm_universal.h:478 no 5-argument Epilogue constructor
//
// The working dense path is dense_gemm_c500.cu (one-group MacaGemmGrouped).
//
// Compile command (fails):
//   mxcc -x maca -std=c++17 -O0 -I/opt/maca/include \
//     probe_dense_universal_fail.cu -o probe_dense_universal_fail \
//     --maca-path=/opt/maca -lmcruntime
#include <mc_runtime.h>

#include <mctlass/mctlass.h>
#include <mctlass/gemm/device/maca_gemm_universal.h>
#include <mctlass/epilogue/thread/linear_combination.h>
#include <mctlass/layout/matrix.h>

#include <cstdio>
#include <vector>

using Element = mctlass::half_t;

using DenseUniversal = mctlass::gemm::device::MacaGemmUniversal<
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
    /* Swizzle        */ mctlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    /* Stages         */ 4>;

int main() {
  const int M = 128, N = 128, K = 128;
  Element *dA = nullptr, *dB = nullptr, *dC = nullptr;
  mcMalloc((void**)&dA, (size_t)M * K * sizeof(Element));
  mcMalloc((void**)&dB, (size_t)N * K * sizeof(Element));
  mcMalloc((void**)&dC, (size_t)M * N * sizeof(Element));

  typename DenseUniversal::EpilogueOutputOp::Params epilogue(1.0f, 0.0f);
  typename DenseUniversal::Arguments args(
      mctlass::gemm::GemmUniversalMode::kGemm, {M, N, K}, /*batch_count=*/1, epilogue, dA, dB,
      dC, dC, /*batch_stride_A=*/0, /*batch_stride_B=*/0, /*batch_stride_C=*/0,
      /*batch_stride_D=*/0, (int64_t)K, (int64_t)K, (int64_t)N, (int64_t)N);

  DenseUniversal op;
  mctlass::Status status = op(args, /*workspace=*/nullptr, /*stream=*/nullptr);
  std::printf("status=%d\n", (int)status);
  return 0;
}
