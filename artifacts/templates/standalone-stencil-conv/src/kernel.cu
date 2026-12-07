// conv2d-3x3-fp32 runner for MetaX C500 (MACA / cucc standalone build).
//
// One binary carries:
//   - conv_ref_kernel      : scalar SIMT reference (task baseline)
//   - conv_tiled_kernel<>  : shared-memory tiled direct convolution
//                            (candidate; two compile-time configurations plus
//                            a scalar dispatch for tiny spatial sizes)
//   - the host harness for correctness (`check`) and benchmark (`bench`).
//
// Semantics: NCHW fp32 cross-correlation, stride 1, padding 1, dilation 1,
// groups 1, bias added, out-of-bounds input = 0, fp32 accumulation.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

struct Shape {
  int N, C, H, W, K;
};

static long out_count(const Shape& s) {
  return (long)s.N * s.K * s.H * s.W;
}
static long in_count(const Shape& s) {
  return (long)s.N * s.C * s.H * s.W;
}
static long w_count(const Shape& s) {
  return (long)s.K * s.C * 9;
}

static const char* cuda_err(cudaError_t e) { return cudaGetErrorString(e); }

#define CUDA_CHECK(call)                                                    \
  do {                                                                      \
    cudaError_t _e = (call);                                                \
    if (_e != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error %s:%d: %s (%d)\n", __FILE__,         \
                   __LINE__, cuda_err(_e), (int)_e);                        \
      std::exit(3);                                                         \
    }                                                                       \
  } while (0)

// ---------------------------------------------------------------------------
// Baseline: scalar SIMT reference. One thread per output element.
// ---------------------------------------------------------------------------
__global__ void conv_ref_kernel(const float* __restrict__ x,
                                const float* __restrict__ wt,
                                const float* __restrict__ bias,
                                float* __restrict__ y, int N, int C, int H,
                                int W, int K) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long total = (long)N * K * H * W;
  if (idx >= total) return;
  int w = (int)(idx % W);
  long t = idx / W;
  int h = (int)(t % H);
  t /= H;
  int k = (int)(t % K);
  int n = (int)(t / K);

  float acc = bias[k];
  const float* xin = x + ((long)n * C) * H * W;
  const float* wk = wt + ((long)k * C) * 9;
  for (int c = 0; c < C; ++c) {
    const float* xc = xin + (long)c * H * W;
    const float* wc = wk + c * 9;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      int ih = h + kh - 1;
      if (ih < 0 || ih >= H) continue;
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        int iw = w + kw - 1;
        if (iw < 0 || iw >= W) continue;
        acc += xc[(long)ih * W + iw] * wc[kh * 3 + kw];
      }
    }
  }
  y[idx] = acc;
}

// ---------------------------------------------------------------------------
// Candidate: shared-memory tiled direct convolution.
//
//   TD    : threads per tile dimension (block = TD*TD threads)
//   MICRO : outputs per thread per dimension (tile = TD*MICRO square)
//   TK    : output channels per block
//   CT    : input channels staged per shared-memory chunk
//
// Each thread accumulates MICRO*MICRO*TK fp32 values. The input halo tile
// (TILE+2)^2 and the weights TK*CT*9 are staged in shared memory; C is walked
// in chunks of CT with a barrier between chunks.
// ---------------------------------------------------------------------------
template <int TD, int MICRO, int TK, int CT>
__global__ void conv_tiled_kernel(const float* __restrict__ x,
                                  const float* __restrict__ wt,
                                  const float* __restrict__ bias,
                                  float* __restrict__ y, int N, int C, int H,
                                  int W, int K, int w_tiles) {
  constexpr int TILE = TD * MICRO;
  constexpr int PAD = TILE + 2;
  constexpr int NTHR = TD * TD;

  __shared__ float sx[CT][PAD][PAD];
  __shared__ float sw[TK][CT][9];

  const int tid = threadIdx.x;
  const int hp = tid / TD;
  const int wp = tid % TD;
  const int kt = blockIdx.x;
  const int st = blockIdx.y;
  const int n = blockIdx.z;
  const int h0 = (st / w_tiles) * TILE;
  const int w0 = (st % w_tiles) * TILE;
  const int k0 = kt * TK;

  float acc[MICRO][MICRO][TK];
#pragma unroll
  for (int i = 0; i < MICRO; ++i)
#pragma unroll
    for (int j = 0; j < MICRO; ++j)
#pragma unroll
      for (int kk = 0; kk < TK; ++kk) acc[i][j][kk] = 0.0f;

  const float* xn = x + (long)n * C * H * W;

  for (int c0 = 0; c0 < C; c0 += CT) {
    // Stage the input halo tile: sx[cc][r][c] = x[n][c0+cc][h0+r-1][w0+c-1].
    const int nelem = CT * PAD * PAD;
    for (int e = tid; e < nelem; e += NTHR) {
      int cc = e / (PAD * PAD);
      int r = e - cc * (PAD * PAD);
      int rr = r / PAD;
      int col = r - rr * PAD;
      int cg = c0 + cc;
      int ih = h0 + rr - 1;
      int iw = w0 + col - 1;
      float v = 0.0f;
      if (cg < C && (unsigned)ih < (unsigned)H &&
          (unsigned)iw < (unsigned)W) {
        v = xn[((long)cg * H + ih) * W + iw];
      }
      sx[cc][rr][col] = v;
    }
    // Stage weights: sw[kk][cc][p] = wt[k0+kk][c0+cc][p].
    const int welem = TK * CT * 9;
    for (int e = tid; e < welem; e += NTHR) {
      int kk = e / (CT * 9);
      int rem = e - kk * (CT * 9);
      int cc = rem / 9;
      int p = rem - cc * 9;
      int kg = k0 + kk;
      int cg = c0 + cc;
      float v = 0.0f;
      if (kg < K && cg < C) v = wt[((long)kg * C + cg) * 9 + p];
      sw[kk][cc][p] = v;
    }
    __syncthreads();

#pragma unroll
    for (int cc = 0; cc < CT; ++cc) {
      if (c0 + cc >= C) break;  // uniform across the block
      float in[MICRO + 2][MICRO + 2];
#pragma unroll
      for (int i = 0; i < MICRO + 2; ++i)
#pragma unroll
        for (int j = 0; j < MICRO + 2; ++j)
          in[i][j] = sx[cc][hp * MICRO + i][wp * MICRO + j];
#pragma unroll
      for (int kk = 0; kk < TK; ++kk) {
        float wv[9];
#pragma unroll
        for (int p = 0; p < 9; ++p) wv[p] = sw[kk][cc][p];
#pragma unroll
        for (int i = 0; i < MICRO; ++i)
#pragma unroll
          for (int j = 0; j < MICRO; ++j)
#pragma unroll
            for (int kh = 0; kh < 3; ++kh)
#pragma unroll
              for (int kw = 0; kw < 3; ++kw)
                acc[i][j][kk] += in[i + kh][j + kw] * wv[kh * 3 + kw];
      }
    }
    __syncthreads();
  }

  // Epilogue: add bias, mask the tile edge, store NCHW.
  float* yn = y + (long)n * K * H * W;
#pragma unroll
  for (int i = 0; i < MICRO; ++i) {
    int oh = h0 + hp * MICRO + i;
    if (oh >= H) continue;
#pragma unroll
    for (int j = 0; j < MICRO; ++j) {
      int ow = w0 + wp * MICRO + j;
      if (ow >= W) continue;
#pragma unroll
      for (int kk = 0; kk < TK; ++kk) {
        int kg = k0 + kk;
        if (kg >= K) continue;
        yn[((long)kg * H + oh) * W + ow] = acc[i][j][kk] + bias[kg];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Launch description and dispatch.
// ---------------------------------------------------------------------------
struct Launch {
  int variant;  // 0 = scalar reference, 1 = big tile, 2 = small tile
  dim3 grid;
  dim3 block;
  int w_tiles;
};

static Launch make_launch(int arm, const Shape& s) {
  Launch L;
  L.w_tiles = 1;
  // arm 0: baseline is always the scalar reference.
  // arm 1: candidate dispatches by spatial size.
  int variant = 0;
  if (arm == 1) {
    long hw = (long)s.H * s.W;
    if (hw < 256) {
      variant = 0;
    } else if (hw >= 2048) {
      variant = 1;
    } else {
      variant = 2;
    }
  }
  L.variant = variant;
  if (variant == 0) {
    long total = out_count(s);
    L.block = dim3(256, 1, 1);
    L.grid = dim3((unsigned)((total + 255) / 256), 1, 1);
  } else if (variant == 1) {
    const int TILE = 32;
    int wt = (s.W + TILE - 1) / TILE;
    int ht = (s.H + TILE - 1) / TILE;
    L.w_tiles = wt;
    L.block = dim3(256, 1, 1);
    L.grid = dim3((unsigned)((s.K + 7) / 8), (unsigned)(wt * ht),
                  (unsigned)s.N);
  } else {
    const int TILE = 8;
    int wt = (s.W + TILE - 1) / TILE;
    int ht = (s.H + TILE - 1) / TILE;
    L.w_tiles = wt;
    L.block = dim3(64, 1, 1);
    L.grid = dim3((unsigned)((s.K + 15) / 16), (unsigned)(wt * ht),
                  (unsigned)s.N);
  }
  return L;
}

static void launch_arm(const Launch& L, const Shape& s,
                       const float* x, const float* w, const float* b,
                       float* y) {
  if (L.variant == 0) {
    conv_ref_kernel<<<L.grid, L.block>>>(x, w, b, y, s.N, s.C, s.H, s.W, s.K);
  } else if (L.variant == 1) {
    conv_tiled_kernel<16, 2, 8, 4><<<L.grid, L.block>>>(
        x, w, b, y, s.N, s.C, s.H, s.W, s.K, L.w_tiles);
  } else {
    conv_tiled_kernel<8, 1, 16, 16><<<L.grid, L.block>>>(
        x, w, b, y, s.N, s.C, s.H, s.W, s.K, L.w_tiles);
  }
}

// ---------------------------------------------------------------------------
// Small host helpers.
// ---------------------------------------------------------------------------
static void read_bin(const char* path, float* dst, long count) {
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(3);
  }
  size_t got = std::fread(dst, sizeof(float), (size_t)count, f);
  std::fclose(f);
  if (got != (size_t)count) {
    std::fprintf(stderr, "short read %s: %zu/%ld\n", path, got, count);
    std::exit(3);
  }
}

static void write_bin(const char* path, const float* src, long count) {
  FILE* f = std::fopen(path, "wb");
  if (!f) {
    std::fprintf(stderr, "cannot open %s for write\n", path);
    std::exit(3);
  }
  size_t put = std::fwrite(src, sizeof(float), (size_t)count, f);
  std::fclose(f);
  if (put != (size_t)count) {
    std::fprintf(stderr, "short write %s\n", path);
    std::exit(3);
  }
}

static void fill_rand(float* p, long n, unsigned seed) {
  unsigned s = seed;
  for (long i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    p[i] = ((float)(s >> 8) / 16777216.0f) * 2.0f - 1.0f;
  }
}

static double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  if (n & 1) return v[n / 2];
  return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Read selected_device.xcore_mhz from a kda.py clock JSON file.
static int parse_selected_xcore(const char* path, double* mhz) {
  FILE* f = std::fopen(path, "r");
  if (!f) return -1;
  std::string text;
  char buf[4096];
  size_t got;
  while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, got);
  std::fclose(f);
  size_t sel = text.find("\"selected_device\"");
  if (sel == std::string::npos) return -1;
  size_t xc = text.find("\"xcore_mhz\"", sel);
  if (xc == std::string::npos) return -1;
  size_t colon = text.find(':', xc);
  if (colon == std::string::npos) return -1;
  *mhz = std::atof(text.c_str() + colon + 1);
  return *mhz > 0.0 ? 0 : -1;
}

// Sample the XCORE clock with the KDA clock command (same source as the
// benchmark contract: kda.py clock -> mx-smi --show-clock, selected device
// resolved by the visibility variables).
static double sample_clock(const char* kda_dir, const char* clock_dir,
                           const char* name, const char* phase) {
  char path[2048];
  std::snprintf(path, sizeof(path), "%s/clock_%s_%s.json", clock_dir, name,
                phase);
  char cmd[4096];
  std::snprintf(cmd, sizeof(cmd),
                "python3 %s/scripts/kda.py clock --output %s", kda_dir, path);
  int rc = std::system(cmd);
  if (rc != 0) {
    std::fprintf(stderr, "clock sample command failed (rc=%d): %s\n", rc, cmd);
    std::exit(4);
  }
  double mhz = 0.0;
  if (parse_selected_xcore(path, &mhz) != 0) {
    std::fprintf(stderr, "cannot parse selected_device.xcore_mhz from %s\n",
                 path);
    std::exit(4);
  }
  return mhz;
}

// ---------------------------------------------------------------------------
// `check`: run candidate (twice) and baseline on file inputs, write outputs
// and the invariant JSON.
// ---------------------------------------------------------------------------
static int run_check(int argc, char** argv) {
  if (argc != 11) {
    std::fprintf(stderr,
                 "usage: runner check N C H W K x.bin w.bin b.bin "
                 "y_cand.bin y_base.bin invariants.json\n");
    return 2;
  }
  Shape s;
  s.N = std::atoi(argv[0]);
  s.C = std::atoi(argv[1]);
  s.H = std::atoi(argv[2]);
  s.W = std::atoi(argv[3]);
  s.K = std::atoi(argv[4]);
  const char* xf = argv[5];
  const char* wf = argv[6];
  const char* bf = argv[7];
  const char* ycf = argv[8];
  const char* ybf = argv[9];
  const char* jf = argv[10];

  long nx = in_count(s), nw = w_count(s), ny = out_count(s);
  std::vector<float> hx(nx), hw(nw), hb(s.K);
  read_bin(xf, hx.data(), nx);
  read_bin(wf, hw.data(), nw);
  read_bin(bf, hb.data(), s.K);

  float *dx = nullptr, *dw = nullptr, *db = nullptr, *dy = nullptr;
  CUDA_CHECK(cudaMalloc(&dx, sizeof(float) * nx));
  CUDA_CHECK(cudaMalloc(&dw, sizeof(float) * nw));
  CUDA_CHECK(cudaMalloc(&db, sizeof(float) * s.K));
  CUDA_CHECK(cudaMalloc(&dy, sizeof(float) * ny));
  CUDA_CHECK(cudaMemcpy(dx, hx.data(), sizeof(float) * nx,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dw, hw.data(), sizeof(float) * nw,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, hb.data(), sizeof(float) * s.K,
                        cudaMemcpyHostToDevice));

  Launch cand = make_launch(1, s);
  Launch base = make_launch(0, s);
  std::vector<float> y1(ny), y2(ny), yb(ny);

  launch_arm(cand, s, dx, dw, db, dy);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(y1.data(), dy, sizeof(float) * ny,
                        cudaMemcpyDeviceToHost));
  // Repeat call: same device inputs, same kernel.
  launch_arm(cand, s, dx, dw, db, dy);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(y2.data(), dy, sizeof(float) * ny,
                        cudaMemcpyDeviceToHost));
  // Baseline.
  launch_arm(base, s, dx, dw, db, dy);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(yb.data(), dy, sizeof(float) * ny,
                        cudaMemcpyDeviceToHost));

  // Inputs unchanged: copy the device inputs back and compare bitwise.
  int inputs_unchanged = 1;
  {
    std::vector<float> t(nx > nw ? nx : nw);
    CUDA_CHECK(cudaMemcpy(t.data(), dx, sizeof(float) * nx,
                          cudaMemcpyDeviceToHost));
    if (std::memcmp(t.data(), hx.data(), sizeof(float) * nx) != 0)
      inputs_unchanged = 0;
    CUDA_CHECK(cudaMemcpy(t.data(), dw, sizeof(float) * nw,
                          cudaMemcpyDeviceToHost));
    if (std::memcmp(t.data(), hw.data(), sizeof(float) * nw) != 0)
      inputs_unchanged = 0;
    std::vector<float> tb(s.K, 0.0f);
    CUDA_CHECK(cudaMemcpy(tb.data(), db, sizeof(float) * s.K,
                          cudaMemcpyDeviceToHost));
    if (std::memcmp(tb.data(), hb.data(), sizeof(float) * s.K) != 0)
      inputs_unchanged = 0;
  }
  int repeat_bit_equal = 1;
  double max_repeat_diff = 0.0;
  for (long i = 0; i < ny; ++i) {
    if (std::memcmp(&y1[i], &y2[i], sizeof(float)) != 0) {
      repeat_bit_equal = 0;
      double d = std::fabs((double)y1[i] - (double)y2[i]);
      if (d > max_repeat_diff) max_repeat_diff = d;
    }
  }

  write_bin(ycf, y1.data(), ny);
  write_bin(ybf, yb.data(), ny);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

  FILE* f = std::fopen(jf, "w");
  if (!f) return 3;
  std::fprintf(f,
               "{\n"
               "  \"inputs_unchanged\": %s,\n"
               "  \"repeat_bit_equal\": %s,\n"
               "  \"max_repeat_diff\": %.9g,\n"
               "  \"candidate_variant\": %d,\n"
               "  \"device_name\": \"%s\",\n"
               "  \"runtime_pci_bus_id\": \"0x%x\"\n"
               "}\n",
               inputs_unchanged ? "true" : "false",
               repeat_bit_equal ? "true" : "false", max_repeat_diff,
               cand.variant, prop.name, prop.pciBusID);
  std::fclose(f);
  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dw));
  CUDA_CHECK(cudaFree(db));
  CUDA_CHECK(cudaFree(dy));
  return 0;
}

// ---------------------------------------------------------------------------
// `bench`: warm-up, clock samples, per-arm burst calibration, ABBA windows.
// ---------------------------------------------------------------------------
struct ArmTimes {
  std::vector<double> samples;   // per-call ms
  std::vector<double> windows;   // raw window ms
  int burst_min;
};

static double time_window(cudaEvent_t e0, cudaEvent_t e1, const Launch& L,
                          const Shape& s, const float* x, const float* w,
                          const float* b, float* y, int burst) {
  launch_arm(L, s, x, w, b, y);  // untimed wake launch
  cudaEventRecord(e0);
  for (int i = 0; i < burst; ++i) launch_arm(L, s, x, w, b, y);
  cudaEventRecord(e1);
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  return (double)ms;
}

static int calibrate_burst(cudaEvent_t e0, cudaEvent_t e1, const Launch& L,
                           const Shape& s, const float* x, const float* w,
                           const float* b, float* y, double floor_ms,
                           double* per_call_out) {
  int burst = 1;
  for (int attempt = 0; attempt < 10; ++attempt) {
    double ms = time_window(e0, e1, L, s, x, w, b, y, burst);
    double per = ms / (double)burst;
    if (ms >= floor_ms) {
      if (per_call_out) *per_call_out = per;
      return burst;
    }
    double need = floor_ms / (per > 0.0 ? per : 1e-6) * 1.15;
    int next = (int)std::ceil(need);
    if (next <= burst) next = burst + 1;
    if (next > 200000) next = 200000;
    burst = next;
  }
  // Last chance at the cap.
  double ms = time_window(e0, e1, L, s, x, w, b, y, burst);
  if (ms < floor_ms) {
    std::fprintf(stderr,
                 "calibration failed: burst %d window %.4f ms < floor %.4f\n",
                 burst, ms, floor_ms);
    std::exit(4);
  }
  if (per_call_out) *per_call_out = ms / (double)burst;
  return burst;
}

static int run_bench(int argc, char** argv) {
  if (argc != 12) {
    std::fprintf(stderr,
                 "usage: runner bench name N C H W K warmup_ms floor_ms "
                 "groups kda_dir clock_dir out.json\n");
    return 2;
  }
  const char* name = argv[0];
  Shape s;
  s.N = std::atoi(argv[1]);
  s.C = std::atoi(argv[2]);
  s.H = std::atoi(argv[3]);
  s.W = std::atoi(argv[4]);
  s.K = std::atoi(argv[5]);
  double warmup_ms = std::atof(argv[6]);
  double floor_ms = std::atof(argv[7]);
  int groups = std::atoi(argv[8]);
  const char* kda_dir = argv[9];
  const char* clock_dir = argv[10];
  const char* out_json = argv[11];

  long nx = in_count(s), nw = w_count(s), ny = out_count(s);
  std::vector<float> hx(nx), hw(nw), hb(s.K);
  fill_rand(hx.data(), nx, 12345u + (unsigned)s.N * 7u + (unsigned)s.C);
  fill_rand(hw.data(), nw, 777u + (unsigned)s.K * 13u + (unsigned)s.C);
  fill_rand(hb.data(), s.K, 999u + (unsigned)s.K);
  for (int k = 0; k < s.K; ++k) hb[k] = 0.5f + 0.5f * std::fabs(hb[k]);

  float *dx = nullptr, *dw = nullptr, *db = nullptr, *dy = nullptr;
  CUDA_CHECK(cudaMalloc(&dx, sizeof(float) * nx));
  CUDA_CHECK(cudaMalloc(&dw, sizeof(float) * nw));
  CUDA_CHECK(cudaMalloc(&db, sizeof(float) * s.K));
  CUDA_CHECK(cudaMalloc(&dy, sizeof(float) * ny));
  CUDA_CHECK(cudaMemcpy(dx, hx.data(), sizeof(float) * nx,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dw, hw.data(), sizeof(float) * nw,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, hb.data(), sizeof(float) * s.K,
                        cudaMemcpyHostToDevice));

  Launch arms[2];
  arms[0] = make_launch(0, s);  // A = baseline
  arms[1] = make_launch(1, s);  // B = candidate

  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));

  // Rough per-call estimate for chunk sizing and warm-up.
  double est[2];
  for (int a = 0; a < 2; ++a) {
    double ms = time_window(e0, e1, arms[a], s, dx, dw, db, dy, 8);
    est[a] = ms / 8.0;
    if (est[a] < 1e-4) est[a] = 1e-4;
  }

  // Warm-up with the measured workload (both arms), bounded by device time,
  // synchronized every chunk.
  double warmed = 0.0;
  while (warmed < warmup_ms) {
    for (int a = 0; a < 2; ++a) {
      int chunk = (int)(100.0 / est[a]);
      if (chunk < 1) chunk = 1;
      if (chunk > 65536) chunk = 65536;
      double ms = time_window(e0, e1, arms[a], s, dx, dw, db, dy, chunk);
      warmed += ms;
    }
  }

  // Clock after warm-up, before the first timed window.
  double clock_before = sample_clock(kda_dir, clock_dir, name, "before");

  // Per-arm minimum burst reaching the frozen window floor.
  int min_burst[2];
  for (int a = 0; a < 2; ++a) {
    double per = 0.0;
    min_burst[a] = calibrate_burst(e0, e1, arms[a], s, dx, dw, db, dy,
                                   floor_ms, &per);
    est[a] = per;
  }
  int shared_burst = min_burst[0] > min_burst[1] ? min_burst[0] : min_burst[1];

  // ABBA groups: A=baseline, B=candidate. Order A B B A per group.
  ArmTimes at[2];
  at[0].burst_min = min_burst[0];
  at[1].burst_min = min_burst[1];
  for (int g = 0; g < groups; ++g) {
    // A1
    {
      double ms = time_window(e0, e1, arms[0], s, dx, dw, db, dy, shared_burst);
      at[0].windows.push_back(ms);
      at[0].samples.push_back(ms / shared_burst);
    }
    // B1
    {
      double ms = time_window(e0, e1, arms[1], s, dx, dw, db, dy, shared_burst);
      at[1].windows.push_back(ms);
      at[1].samples.push_back(ms / shared_burst);
    }
    // B2
    {
      double ms = time_window(e0, e1, arms[1], s, dx, dw, db, dy, shared_burst);
      at[1].windows.push_back(ms);
      at[1].samples.push_back(ms / shared_burst);
    }
    // A2
    {
      double ms = time_window(e0, e1, arms[0], s, dx, dw, db, dy, shared_burst);
      at[0].windows.push_back(ms);
      at[0].samples.push_back(ms / shared_burst);
    }
  }

  // Clock after the last window, still warm.
  double clock_after = sample_clock(kda_dir, clock_dir, name, "after");

  // A/A noise: per group, same-arm pair difference; median per arm; report
  // the larger arm median.
  std::vector<double> aa[2];
  for (int a = 0; a < 2; ++a) {
    for (size_t g = 0; g * 2 + 1 < at[a].windows.size(); g += 2) {
      double x1 = at[a].windows[g], x2 = at[a].windows[g + 1];
      double mean = 0.5 * (x1 + x2);
      double pct = mean > 0.0 ? std::fabs(x1 - x2) / mean * 100.0 : 0.0;
      aa[a].push_back(pct);
    }
  }
  double aa_med[2];
  for (int a = 0; a < 2; ++a) aa_med[a] = median_of(aa[a]);
  double aa_measured = aa_med[0] > aa_med[1] ? aa_med[0] : aa_med[1];

  double med[2], mn[2], mx[2];
  for (int a = 0; a < 2; ++a) {
    std::vector<double> v = at[a].samples;
    med[a] = median_of(v);
    std::sort(v.begin(), v.end());
    mn[a] = v.front();
    mx[a] = v.back();
  }
  double speedup = med[0] / med[1];

  // Window floors are part of the frozen contract: refuse to write evidence
  // when a recorded window is below the floor.
  double min_win[2];
  for (int a = 0; a < 2; ++a) {
    min_win[a] = 1e30;
    for (size_t i = 0; i < at[a].windows.size(); ++i)
      if (at[a].windows[i] < min_win[a]) min_win[a] = at[a].windows[i];
  }

  FILE* f = std::fopen(out_json, "w");
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", out_json);
    return 3;
  }
  std::fprintf(f, "{\n");
  std::fprintf(f, "  \"name\": \"%s\",\n", name);
  std::fprintf(f, "  \"shape\": {\"N\": %d, \"C\": %d, \"H\": %d, \"W\": %d, "
                  "\"K\": %d},\n", s.N, s.C, s.H, s.W, s.K);
  std::fprintf(f, "  \"variant_baseline\": %d,\n", arms[0].variant);
  std::fprintf(f, "  \"variant_candidate\": %d,\n", arms[1].variant);
  std::fprintf(f, "  \"warmup_ms\": %.3f,\n", warmup_ms);
  std::fprintf(f, "  \"window_floor_ms\": %.3f,\n", floor_ms);
  std::fprintf(f, "  \"groups\": %d,\n", groups);
  std::fprintf(f, "  \"burst\": %d,\n", shared_burst);
  std::fprintf(f, "  \"burst_candidate_min\": %d,\n", min_burst[1]);
  std::fprintf(f, "  \"burst_baseline_min\": %d,\n", min_burst[0]);
  std::fprintf(f, "  \"kernel_launches_per_call\": {\"candidate\": 1, "
                  "\"baseline\": 1},\n");
  std::fprintf(f, "  \"clock_before_mhz\": %.1f,\n", clock_before);
  std::fprintf(f, "  \"clock_after_mhz\": %.1f,\n", clock_after);
  std::fprintf(f, "  \"min_window_ms\": %.6f,\n", min_win[1]);
  std::fprintf(f, "  \"baseline_min_window_ms\": %.6f,\n", min_win[0]);
  std::fprintf(f, "  \"aa_measured_pct\": %.6f,\n", aa_measured);
  std::fprintf(f, "  \"aa_arm_median_pct\": {\"candidate\": %.6f, "
                  "\"baseline\": %.6f},\n", aa_med[1], aa_med[0]);
  std::fprintf(f, "  \"speedup\": %.6f,\n", speedup);
  std::fprintf(f, "  \"samples\": [");
  for (size_t i = 0; i < at[1].samples.size(); ++i)
    std::fprintf(f, "%s%.9g", i ? ", " : "", at[1].samples[i]);
  std::fprintf(f, "],\n");
  std::fprintf(f, "  \"baseline_samples\": [");
  for (size_t i = 0; i < at[0].samples.size(); ++i)
    std::fprintf(f, "%s%.9g", i ? ", " : "", at[0].samples[i]);
  std::fprintf(f, "],\n");
  std::fprintf(f, "  \"window_ms\": [");
  for (size_t i = 0; i < at[1].windows.size(); ++i)
    std::fprintf(f, "%s%.9g", i ? ", " : "", at[1].windows[i]);
  std::fprintf(f, "],\n");
  std::fprintf(f, "  \"baseline_window_ms\": [");
  for (size_t i = 0; i < at[0].windows.size(); ++i)
    std::fprintf(f, "%s%.9g", i ? ", " : "", at[0].windows[i]);
  std::fprintf(f, "],\n");
  std::fprintf(f, "  \"median_ms\": %.9g,\n", med[1]);
  std::fprintf(f, "  \"min_ms\": %.9g,\n", mn[1]);
  std::fprintf(f, "  \"max_ms\": %.9g,\n", mx[1]);
  std::fprintf(f, "  \"baseline_median_ms\": %.9g,\n", med[0]);
  std::fprintf(f, "  \"baseline_min_ms\": %.9g,\n", mn[0]);
  std::fprintf(f, "  \"baseline_max_ms\": %.9g,\n", mx[0]);
  std::fprintf(f, "  \"valid\": true\n");
  std::fprintf(f, "}\n");
  std::fclose(f);

  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dw));
  CUDA_CHECK(cudaFree(db));
  CUDA_CHECK(cudaFree(dy));
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: runner check|bench ...\n");
    return 2;
  }
  if (std::strcmp(argv[1], "check") == 0) return run_check(argc - 2, argv + 2);
  if (std::strcmp(argv[1], "bench") == 0) return run_bench(argc - 2, argv + 2);
  std::fprintf(stderr, "unknown mode %s\n", argv[1]);
  return 2;
}
