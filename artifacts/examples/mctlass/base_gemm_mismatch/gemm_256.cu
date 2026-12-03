// Minimal mcTlass GEMM lab for C500 / MACA 3.8.2.6.
// M=N=K=256, half input/output, FP32 accumulate, row-major.
// Compile: mxcc -x maca -std=c++17 -O3 -I/opt/maca/include gemm_256.cu \
//          -o gemm_256 --maca-path=/opt/maca -lmcruntime
#include <mc_runtime.h>

#include <mctlass/mctlass.h>
#include <mctlass/gemm/device/gemm.h>
#include <mctlass/layout/matrix.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Element = mctlass::half_t;
using Layout = mctlass::layout::RowMajor;

using Gemm = mctlass::gemm::device::Gemm<
    Element, Layout,
    Element, Layout,
    Element, Layout,
    float,
    mctlass::arch::OpClassTensorOp,
    mctlass::arch::Sm80,
    mctlass::gemm::GemmShape<128, 128, 32>,
    mctlass::gemm::GemmShape<64, 64, 32>,
    mctlass::gemm::GemmShape<16, 8, 16>,
    mctlass::epilogue::thread::LinearCombination<Element, 8, float, float>,
    mctlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3>;

#define MC_CHECK(expr)                                                        \
  do {                                                                        \
    mcError_t err = (expr);                                                   \
    if ((int)err != 0) {                                                   \
      std::fprintf(stderr, "MACA error %d (mcSuccess=%d) at %s:%d: %s\n", (int)err, (int)mcSuccess,          \
                   __FILE__, __LINE__, #expr);                                \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

int main() {
  const int M = 256, N = 256, K = 256;
  const size_t elems = (size_t)M * N;
  std::vector<Element> hA((size_t)M * K), hB((size_t)K * N), hC(elems);

  // Simple deterministic data that exercises scale and sign.
  for (int i = 0; i < M; ++i)
    for (int k = 0; k < K; ++k)
      hA[(size_t)i * K + k] = Element(0.01f * (float)((i + k) % 17) - 0.08f);
  for (int k = 0; k < K; ++k)
    for (int j = 0; j < N; ++j)
      hB[(size_t)k * N + j] = Element(0.02f * (float)((k * 3 + j) % 11) - 0.1f);

  Element *dA = nullptr, *dB = nullptr, *dC = nullptr;
  MC_CHECK(mcMalloc((void **)&dA, hA.size() * sizeof(Element)));
  MC_CHECK(mcMalloc((void **)&dB, hB.size() * sizeof(Element)));
  MC_CHECK(mcMalloc((void **)&dC, hC.size() * sizeof(Element)));
  mcError_t eA = mcMemcpy(dA, hA.data(), hA.size() * sizeof(Element),
                          mcMemcpyHostToDevice);
  mcError_t eB = mcMemcpy(dB, hB.data(), hB.size() * sizeof(Element),
                          mcMemcpyHostToDevice);
  std::printf("mcMemcpy A rc=%lld B rc=%lld success=%lld sizeof=%zu\n", (long long)eA, (long long)eB, (long long)mcSuccess, sizeof(eA));
  if ((int)eA != 0 || (int)eB != 0) { std::exit(1); }

  std::printf("sizeof(Gemm)=%zu\n", sizeof(Gemm)); std::fflush(stdout);
  std::printf("before Gemm ctor\n"); std::fflush(stdout);
  Gemm *gemm_op = new Gemm();
  std::printf("after Gemm ctor\n"); std::fflush(stdout);
  typename Gemm::Arguments args(
      {M, N, K},
      {dA, K}, {dB, N}, {dC, N}, {dC, N},
      {Element(1.0f), Element(0.0f)});

  std::printf("before can_implement\n"); std::fflush(stdout);
  mctlass::Status status = gemm_op->can_implement(args);
  std::printf("after can_implement status=%d\n", (int)status); std::fflush(stdout);
  if (status != mctlass::Status::kSuccess) {
    std::fprintf(stderr, "can_implement failed: %d\n", (int)status);
    return 2;
  }
  size_t workspace_bytes = Gemm::get_workspace_size(args);
  void *workspace = nullptr;
  if (workspace_bytes) {
    MC_CHECK(mcMalloc(&workspace, workspace_bytes));
  }
  std::printf("before launch\n"); std::fflush(stdout);
  status = (*gemm_op)(args, workspace, nullptr);
  std::printf("after launch status=%d\n", (int)status); std::fflush(stdout);
  if (status != mctlass::Status::kSuccess) {
    std::fprintf(stderr, "gemm failed: %d\n", (int)status);
    return 3;
  }
  MC_CHECK(mcDeviceSynchronize());
  MC_CHECK(mcMemcpy(hC.data(), dC, hC.size() * sizeof(Element),
                    mcMemcpyDeviceToHost));

  // CPU reference in float.
  double max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0;
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float ref = 0.0f;
      for (int k = 0; k < K; ++k)
        ref += static_cast<float>(hA[(size_t)i * K + k]) *
               static_cast<float>(hB[(size_t)k * N + j]);
      float got = static_cast<float>(hC[(size_t)i * N + j]);
      double abs_err = std::fabs((double)got - (double)ref);
      double denom = std::max(1e-6, std::fabs((double)ref));
      max_abs = std::max(max_abs, abs_err);
      max_rel = std::max(max_rel, abs_err / denom);
      sum_sq += abs_err * abs_err;
    }
  }
  double rmse = std::sqrt(sum_sq / (double)elems);
  std::printf("M=%d N=%d K=%d workspace=%zu\n", M, N, K, workspace_bytes);
  std::printf("max_abs=%.6g max_rel=%.6g rmse=%.6g\n", max_abs, max_rel, rmse);
  std::printf("sample C[0]=%.6f C[last]=%.6f\n",
              static_cast<float>(hC[0]), static_cast<float>(hC[elems - 1]));
  for (int idx = 0; idx < 4; ++idx) {
    int i = idx, j = idx;
    float ref = 0.0f;
    for (int k = 0; k < K; ++k)
      ref += static_cast<float>(hA[(size_t)i * K + k]) *
             static_cast<float>(hB[(size_t)k * N + j]);
    std::printf("C[%d,%d] got=%.6f ref=%.6f diff=%.6f\n", i, j,
                static_cast<float>(hC[(size_t)i * N + j]), ref,
                static_cast<float>(hC[(size_t)i * N + j]) - ref);
  }

  FILE *fa = std::fopen("/tmp/lab_hA.bin", "wb"); std::fwrite(hA.data(), sizeof(Element), hA.size(), fa); std::fclose(fa);
  FILE *fb = std::fopen("/tmp/lab_hB.bin", "wb"); std::fwrite(hB.data(), sizeof(Element), hB.size(), fb); std::fclose(fb);
  FILE *fc = std::fopen("/tmp/lab_hC.bin", "wb"); std::fwrite(hC.data(), sizeof(Element), hC.size(), fc); std::fclose(fc);
  MC_CHECK(mcFree(dA));
  MC_CHECK(mcFree(dB));
  MC_CHECK(mcFree(dC));
  if (workspace) MC_CHECK(mcFree(workspace));
  return (max_abs < 0.05 && max_rel < 0.02) ? 0 : 4;
}
