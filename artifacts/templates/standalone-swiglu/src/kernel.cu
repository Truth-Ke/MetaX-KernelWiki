// swiglu-bf16: y[t,h] = bf16(silu(float(gate[t,h])) * float(up[t,h])),
// silu(x) = x / (1 + exp(-x)).
//
// One translation unit carries:
//   - the scalar simt-reference baseline kernel,
//   - the vectorized candidate kernels,
//   - three deliberately wrong negative kernels for the correctness matrix,
//   - the validate and benchmark drivers (same binary, one process, ABBA).
//
// Host-side grammar: this file is compiled with the validated cucc line
//   "$CUCC_PATH/bin/cucc" src/kernel.cu -O3 -o <runner> --maca-path="$MACA_PATH" -lmcruntime

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <sstream>
#include <fstream>
#include <algorithm>
#include <chrono>

#include <sys/stat.h>
#include <unistd.h>

#define CHECK_CUDA(expr)                                                       \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,         \
              __LINE__, cudaGetErrorString(_e));                               \
      std::exit(2);                                                            \
    }                                                                          \
  } while (0)

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ float silu_ref_f32(float x) {
  return x / (1.0f + expf(-x));
}

// MACA fast path: g * rcp(1 + exp(-g)) with the MACA builtins (mcoplib).
__device__ __forceinline__ float silu_fast_f32(float x) {
  return x * __builtin_mxc_rcpf(1.0f + __builtin_expf(-x));
}

__device__ __forceinline__ float swiglu_one(float g, float u, bool fast) {
  float s = fast ? silu_fast_f32(g) : silu_ref_f32(g);
  return s * u;
}

// Scalar simt reference: one bf16 element per thread.
__global__ void swiglu_scalar_kernel(const __nv_bfloat16* __restrict__ g,
                                     const __nv_bfloat16* __restrict__ u,
                                     __nv_bfloat16* __restrict__ y,
                                     long long n, int fast) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float gf = __bfloat162float(g[i]);
    float uf = __bfloat162float(u[i]);
    y[i] = __float2bfloat16_rn(swiglu_one(gf, uf, fast != 0));
  }
}

union Vec8 {
  int4 v;
  __nv_bfloat16 h[8];
};

// One thread per 16-byte vector (8 bf16). The last thread of the grid also
// handles the scalar tail when n is not a multiple of 8.
__global__ void swiglu_vec8_kernel(const __nv_bfloat16* __restrict__ g,
                                   const __nv_bfloat16* __restrict__ u,
                                   __nv_bfloat16* __restrict__ y,
                                   long long n, int fast) {
  long long vec = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long base = vec * 8;
  if (base + 8 <= n) {
    const int4* gv4 = reinterpret_cast<const int4*>(g);
    const int4* uv4 = reinterpret_cast<const int4*>(u);
    int4* yv4 = reinterpret_cast<int4*>(y);
    Vec8 gv, uv, yv;
    gv.v = gv4[vec];
    uv.v = uv4[vec];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float gf = __bfloat162float(gv.h[k]);
      float uf = __bfloat162float(uv.h[k]);
      yv.h[k] = __float2bfloat16_rn(swiglu_one(gf, uf, fast != 0));
    }
    yv4[vec] = yv.v;
  } else {
    for (long long i = base; i < n; ++i) {
      float gf = __bfloat162float(g[i]);
      float uf = __bfloat162float(u[i]);
      y[i] = __float2bfloat16_rn(swiglu_one(gf, uf, fast != 0));
    }
  }
}

// Two 16-byte vectors per thread (16 bf16) for more memory-level parallelism.
__global__ void swiglu_vec16_kernel(const __nv_bfloat16* __restrict__ g,
                                    const __nv_bfloat16* __restrict__ u,
                                    __nv_bfloat16* __restrict__ y,
                                    long long n, int fast) {
  long long vec = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 2;
  long long base = vec * 8;
  if (base + 16 <= n) {
    const int4* gv4 = reinterpret_cast<const int4*>(g);
    const int4* uv4 = reinterpret_cast<const int4*>(u);
    int4* yv4 = reinterpret_cast<int4*>(y);
    Vec8 g0, u0, y0, g1, u1, y1;
    g0.v = gv4[vec];
    u0.v = uv4[vec];
    g1.v = gv4[vec + 1];
    u1.v = uv4[vec + 1];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float gf = __bfloat162float(g0.h[k]);
      float uf = __bfloat162float(u0.h[k]);
      y0.h[k] = __float2bfloat16_rn(swiglu_one(gf, uf, fast != 0));
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float gf = __bfloat162float(g1.h[k]);
      float uf = __bfloat162float(u1.h[k]);
      y1.h[k] = __float2bfloat16_rn(swiglu_one(gf, uf, fast != 0));
    }
    yv4[vec] = y0.v;
    yv4[vec + 1] = y1.v;
  } else {
    for (long long i = base; i < n; ++i) {
      float gf = __bfloat162float(g[i]);
      float uf = __bfloat162float(u[i]);
      y[i] = __float2bfloat16_rn(swiglu_one(gf, uf, fast != 0));
    }
  }
}

// Negative case 1: sigmoid without the x factor.
__global__ void swiglu_neg_sigmoid_kernel(const __nv_bfloat16* __restrict__ g,
                                          const __nv_bfloat16* __restrict__ u,
                                          __nv_bfloat16* __restrict__ y,
                                          long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float gf = __bfloat162float(g[i]);
    float uf = __bfloat162float(u[i]);
    float s = 1.0f / (1.0f + expf(-gf));
    y[i] = __float2bfloat16_rn(s * uf);
  }
}

// Negative case 2: gate * up, SiLU omitted.
__global__ void swiglu_neg_mul_kernel(const __nv_bfloat16* __restrict__ g,
                                      const __nv_bfloat16* __restrict__ u,
                                      __nv_bfloat16* __restrict__ y,
                                      long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float gf = __bfloat162float(g[i]);
    float uf = __bfloat162float(u[i]);
    y[i] = __float2bfloat16_rn(gf * uf);
  }
}

// Negative case 3: gate and up swapped (silu applied to up).
__global__ void swiglu_neg_swap_kernel(const __nv_bfloat16* __restrict__ g,
                                       const __nv_bfloat16* __restrict__ u,
                                       __nv_bfloat16* __restrict__ y,
                                       long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float gf = __bfloat162float(g[i]);
    float uf = __bfloat162float(u[i]);
    y[i] = __float2bfloat16_rn(silu_ref_f32(uf) * gf);
  }
}

__global__ void fill_pattern_kernel(__nv_bfloat16* p, long long n,
                                    unsigned salt, float scale) {
  long long stride = (long long)gridDim.x * blockDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    unsigned v = (unsigned)((i * 2654435761ull + salt * 40503ull) % 4001ull);
    float x = ((float)v - 2000.0f) * scale;
    p[i] = __float2bfloat16_rn(x);
  }
}

// ---------------------------------------------------------------------------
// Variant registry
// ---------------------------------------------------------------------------

enum Variant {
  V_BASELINE = 0,
  V_VEC8,
  V_VEC8_FAST,
  V_VEC16,
  V_VEC8_B512,
  V_VEC16_B512,
  V_VEC16_FAST,
  V_NEG_SIGMOID,
  V_NEG_MUL,
  V_NEG_SWAP,
  V_COUNT
};

struct VariantSpec {
  const char* name;
  int fast;
  int negative;
};

static const VariantSpec kVariants[V_COUNT] = {
    {"baseline", 0, 0},   {"vec8", 0, 0},        {"vec8_fast", 1, 0},
    {"vec16", 0, 0},      {"vec8_b512", 0, 0},   {"vec16_b512", 0, 0},  {"vec16_fast", 1, 0},
    {"neg_sigmoid", 0, 1}, {"neg_mul", 0, 1},    {"neg_swap", 0, 1},
};

static bool variant_from_name(const std::string& name, Variant* out) {
  for (int i = 0; i < V_COUNT; ++i) {
    if (name == kVariants[i].name) {
      *out = static_cast<Variant>(i);
      return true;
    }
  }
  return false;
}

// Launch one operator call (exactly one kernel launch for every variant).
static void launch_variant(Variant v, const __nv_bfloat16* g,
                           const __nv_bfloat16* u, __nv_bfloat16* y,
                           long long n) {
  const int fast = kVariants[v].fast;
  if (v == V_BASELINE) {
    long long blocks = (n + 255) / 256;
    swiglu_scalar_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
  } else if (v == V_VEC8) {
    // Size dispatch: below 2048 elements a single vectorized block does not
    // spread across APs and loses to the scalar grid, so use the scalar
    // mapping for that tail of the shape space.
    if (n < 2048) {
      long long blocks = (n + 255) / 256;
      swiglu_scalar_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    } else {
      long long vecs = (n + 7) / 8;
      long long blocks = (vecs + 255) / 256;
      swiglu_vec8_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    }
  } else if (v == V_VEC8_FAST) {
    if (n < 2048) {
      long long blocks = (n + 255) / 256;
      swiglu_scalar_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    } else {
      long long vecs = (n + 7) / 8;
      long long blocks = (vecs + 255) / 256;
      swiglu_vec8_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    }
  } else if (v == V_VEC8_B512) {
    if (n < 2048) {
      long long blocks = (n + 255) / 256;
      swiglu_scalar_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    } else {
      long long vecs = (n + 7) / 8;
      long long blocks = (vecs + 511) / 512;
      swiglu_vec8_kernel<<<(unsigned)blocks, 512>>>(g, u, y, n, fast);
    }
  } else if (v == V_VEC16) {
    // Adaptive: a 16-element thread needs >= 8192 elements (32 blocks) to
    // spread across APs; medium shapes use the 8-element vector mapping and
    // tiny shapes the scalar grid.
    if (n < 2048) {
      long long blocks = (n + 255) / 256;
      swiglu_scalar_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    } else if (n < 8192) {
      long long vecs = (n + 7) / 8;
      long long blocks = (vecs + 255) / 256;
      swiglu_vec8_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    } else {
      long long vecs = (n + 15) / 16;
      long long blocks = (vecs + 255) / 256;
      swiglu_vec16_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    }
  } else if (v == V_VEC16_B512) {
    if (n < 2048) {
      long long blocks = (n + 255) / 256;
      swiglu_scalar_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    } else {
      long long vecs = (n + 15) / 16;
      long long blocks = (vecs + 511) / 512;
      swiglu_vec16_kernel<<<(unsigned)blocks, 512>>>(g, u, y, n, fast);
    }
  } else if (v == V_VEC16_FAST) {
    if (n < 2048) {
      long long blocks = (n + 255) / 256;
      swiglu_scalar_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    } else if (n < 8192) {
      long long vecs = (n + 7) / 8;
      long long blocks = (vecs + 255) / 256;
      swiglu_vec8_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    } else {
      long long vecs = (n + 15) / 16;
      long long blocks = (vecs + 255) / 256;
      swiglu_vec16_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n, fast);
    }
  } else if (v == V_NEG_SIGMOID) {
    long long blocks = (n + 255) / 256;
    swiglu_neg_sigmoid_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n);
  } else if (v == V_NEG_MUL) {
    long long blocks = (n + 255) / 256;
    swiglu_neg_mul_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n);
  } else if (v == V_NEG_SWAP) {
    long long blocks = (n + 255) / 256;
    swiglu_neg_swap_kernel<<<(unsigned)blocks, 256>>>(g, u, y, n);
  }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

static bool file_exists(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0;
}

static void touch_file(const std::string& path) {
  FILE* f = fopen(path.c_str(), "w");
  if (!f) {
    fprintf(stderr, "cannot create marker %s\n", path.c_str());
    std::exit(2);
  }
  fputs("ok\n", f);
  fclose(f);
}

static double wall_now_s() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static bool read_u16_file(const std::string& path, std::vector<uint16_t>* out,
                          long long expected) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    fprintf(stderr, "cannot open %s\n", path.c_str());
    return false;
  }
  std::streamsize bytes = in.tellg();
  in.seekg(0);
  if (bytes < 0 || (bytes % 2) != 0) {
    fprintf(stderr, "%s: size %lld is not a uint16 payload\n", path.c_str(),
            (long long)bytes);
    return false;
  }
  long long count = (long long)(bytes / 2);
  if (expected >= 0 && count != expected) {
    fprintf(stderr, "%s: got %lld elements, expected %lld\n", path.c_str(),
            count, expected);
    return false;
  }
  out->resize((size_t)count);
  in.read(reinterpret_cast<char*>(out->data()), bytes);
  return (bool)in;
}

static bool write_u16_file(const std::string& path,
                           const std::vector<uint16_t>& data) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    fprintf(stderr, "cannot write %s\n", path.c_str());
    return false;
  }
  out.write(reinterpret_cast<const char*>(data.data()),
            (std::streamsize)(data.size() * 2));
  return (bool)out;
}

struct DeviceInfo {
  std::string name;
  int major;
  int minor;
  int sm_count;
  size_t shared_per_block;
  unsigned pci_bus_id;
};

static DeviceInfo query_device() {
  int dev = 0;
  CHECK_CUDA(cudaGetDevice(&dev));
  cudaDeviceProp prop;
  std::memset(&prop, 0, sizeof(prop));
  CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
  DeviceInfo info;
  info.name = prop.name;
  info.major = prop.major;
  info.minor = prop.minor;
  info.sm_count = prop.multiProcessorCount;
  info.shared_per_block = (size_t)prop.sharedMemPerBlock;
  info.pci_bus_id = (unsigned)prop.pciBusID;
  return info;
}

static std::string device_json(const DeviceInfo& d) {
  char buf[512];
  snprintf(buf, sizeof(buf),
           "{\"name\": \"%s\", \"compute_capability\": \"%d.%d\", "
           "\"multi_processor_count\": %d, \"shared_mem_per_block\": %zu, "
           "\"runtime_pci_bus_id\": \"0x%02x\"}",
           d.name.c_str(), d.major, d.minor, d.sm_count, d.shared_per_block,
           d.pci_bus_id);
  return std::string(buf);
}

static std::vector<std::string> split_commas(const std::string& s) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == ',') {
      if (!cur.empty()) out.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

// ---------------------------------------------------------------------------
// Validate driver
// ---------------------------------------------------------------------------

static int run_validate(int argc, char** argv) {
  std::string case_name, gate_path, up_path, outdir, variants_csv;
  long long n = -1;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return std::string(argv[++i]);
    };
    if (a == "--case") case_name = next();
    else if (a == "--n") n = std::atoll(next().c_str());
    else if (a == "--gate") gate_path = next();
    else if (a == "--up") up_path = next();
    else if (a == "--outdir") outdir = next();
    else if (a == "--variants") variants_csv = next();
    else {
      fprintf(stderr, "unknown validate argument %s\n", a.c_str());
      return 2;
    }
  }
  if (case_name.empty() || n <= 0 || gate_path.empty() || up_path.empty() ||
      outdir.empty() || variants_csv.empty()) {
    fprintf(stderr,
            "validate requires --case --n --gate --up --outdir --variants\n");
    return 2;
  }

  std::vector<uint16_t> host_g, host_u;
  if (!read_u16_file(gate_path, &host_g, n)) return 2;
  if (!read_u16_file(up_path, &host_u, n)) return 2;

  const size_t bytes = (size_t)n * sizeof(uint16_t);
  __nv_bfloat16* dev_g = nullptr;
  __nv_bfloat16* dev_u = nullptr;
  __nv_bfloat16* dev_y = nullptr;
  __nv_bfloat16* dev_y2 = nullptr;
  CHECK_CUDA(cudaMalloc(&dev_g, bytes));
  CHECK_CUDA(cudaMalloc(&dev_u, bytes));
  CHECK_CUDA(cudaMalloc(&dev_y, bytes));
  CHECK_CUDA(cudaMalloc(&dev_y2, bytes));
  CHECK_CUDA(cudaMemcpy(dev_g, host_g.data(), bytes, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dev_u, host_u.data(), bytes, cudaMemcpyHostToDevice));

  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));

  std::vector<std::string> names = split_commas(variants_csv);
  std::ostringstream report;
  report << "{\n  \"case\": \"" << case_name << "\",\n";
  report << "  \"numel\": " << n << ",\n";
  report << "  \"device\": " << device_json(query_device()) << ",\n";
  report << "  \"variants\": {\n";

  std::vector<uint16_t> check_g, check_u;
  std::vector<uint16_t> out, out2;
  bool ok = true;
  for (size_t vi = 0; vi < names.size(); ++vi) {
    Variant v;
    if (!variant_from_name(names[vi], &v)) {
      fprintf(stderr, "unknown variant %s\n", names[vi].c_str());
      return 2;
    }
    launch_variant(v, dev_g, dev_u, dev_y, n);  // warm/unchecked call
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev0));
    launch_variant(v, dev_g, dev_u, dev_y, n);
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float first_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&first_ms, ev0, ev1));

    bool repeat_equal = true;
    if (!kVariants[v].negative) {
      launch_variant(v, dev_g, dev_u, dev_y2, n);
      CHECK_CUDA(cudaDeviceSynchronize());
      out.resize((size_t)n);
      out2.resize((size_t)n);
      CHECK_CUDA(cudaMemcpy(out.data(), dev_y, bytes, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(out2.data(), dev_y2, bytes, cudaMemcpyDeviceToHost));
      repeat_equal = std::memcmp(out.data(), out2.data(), bytes) == 0;
    } else {
      out.resize((size_t)n);
      CHECK_CUDA(cudaMemcpy(out.data(), dev_y, bytes, cudaMemcpyDeviceToHost));
    }
    if (!repeat_equal) ok = false;

    // Inputs must be unchanged after every call.
    check_g.resize((size_t)n);
    check_u.resize((size_t)n);
    CHECK_CUDA(cudaMemcpy(check_g.data(), dev_g, bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(check_u.data(), dev_u, bytes, cudaMemcpyDeviceToHost));
    bool inputs_unchanged =
        std::memcmp(check_g.data(), host_g.data(), bytes) == 0 &&
        std::memcmp(check_u.data(), host_u.data(), bytes) == 0;
    if (!inputs_unchanged) ok = false;

    std::string out_path = outdir + "/" + case_name + "_" + names[vi] + ".bin";
    if (!write_u16_file(out_path, out)) return 2;

    if (vi) report << ",\n";
    report << "    \"" << names[vi] << "\": {\"inputs_unchanged\": "
           << (inputs_unchanged ? "true" : "false")
           << ", \"repeat_equal\": " << (repeat_equal ? "true" : "false")
           << ", \"first_call_ms\": " << (double)first_ms
           << ", \"output\": \"" << out_path << "\"}";
  }
  report << "\n  },\n  \"pass\": " << (ok ? "true" : "false") << "\n}\n";

  std::string report_path = outdir + "/" + case_name + "_report.json";
  {
    std::ofstream out_file(report_path);
    out_file << report.str();
  }
  printf("%s\n", report_path.c_str());

  CHECK_CUDA(cudaEventDestroy(ev0));
  CHECK_CUDA(cudaEventDestroy(ev1));
  CHECK_CUDA(cudaFree(dev_g));
  CHECK_CUDA(cudaFree(dev_u));
  CHECK_CUDA(cudaFree(dev_y));
  CHECK_CUDA(cudaFree(dev_y2));
  return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Benchmark driver
//
// One process times both arms with device-side events. The driver warms up
// with the measured workload, waits for benchmark.sh's clock gate, calibrates
// one shared burst per workload, runs ABBA groups, then keeps the device warm
// while benchmark.sh takes the post-region clock sample.
// ---------------------------------------------------------------------------

struct BenchConfig {
  std::string case_name;
  std::string variant_name;
  std::string out_path;
  std::string sync_dir;
  long long n = -1;
  double aa_threshold_pct = 3.0;
  double floor_ms = 2.0;
  double warmup_ms = 1500.0;
  int groups = 6;
  int max_attempts = 3;
  int calib_reps = 3;
};

static double time_window(Variant v, const __nv_bfloat16* g,
                          const __nv_bfloat16* u, __nv_bfloat16* y, long long n,
                          int burst, cudaEvent_t ev0, cudaEvent_t ev1) {
  // Untimed wake launch: the first launch after an idle gap can cost ~0.9 ms.
  launch_variant(v, g, u, y, n);
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaEventRecord(ev0));
  for (int i = 0; i < burst; ++i) launch_variant(v, g, u, y, n);
  CHECK_CUDA(cudaEventRecord(ev1));
  CHECK_CUDA(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
  return (double)ms;
}

static int calibrate_burst(Variant v, const __nv_bfloat16* g,
                           const __nv_bfloat16* u, __nv_bfloat16* y, long long n,
                           double floor_ms, cudaEvent_t ev0, cudaEvent_t ev1,
                           int reps) {
  int burst = 1;
  while (burst <= 65536) {
    std::vector<double> w;
    for (int r = 0; r < reps; ++r) {
      w.push_back(time_window(v, g, u, y, n, burst, ev0, ev1));
    }
    std::sort(w.begin(), w.end());
    double median = w[w.size() / 2];
    if (median >= floor_ms) return burst;
    burst *= 2;
  }
  return -1;
}

static void keep_warm_until(const std::string& marker, Variant v,
                            const __nv_bfloat16* g, const __nv_bfloat16* u,
                            __nv_bfloat16* y, long long n, int chunk_launches,
                            double timeout_s) {
  double t0 = wall_now_s();
  while (!file_exists(marker)) {
    if (wall_now_s() - t0 > timeout_s) {
      fprintf(stderr, "timeout waiting for marker %s\n", marker.c_str());
      std::exit(3);
    }
    for (int i = 0; i < chunk_launches; ++i) launch_variant(v, g, u, y, n);
    CHECK_CUDA(cudaDeviceSynchronize());
  }
}

static double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static int run_bench(int argc, char** argv) {
  BenchConfig cfg;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return std::string(argv[++i]);
    };
    if (a == "--case") cfg.case_name = next();
    else if (a == "--n") cfg.n = std::atoll(next().c_str());
    else if (a == "--variant") cfg.variant_name = next();
    else if (a == "--out") cfg.out_path = next();
    else if (a == "--sync-dir") cfg.sync_dir = next();
    else if (a == "--aa-threshold") cfg.aa_threshold_pct = std::atof(next().c_str());
    else if (a == "--floor-ms") cfg.floor_ms = std::atof(next().c_str());
    else if (a == "--warmup-ms") cfg.warmup_ms = std::atof(next().c_str());
    else if (a == "--groups") cfg.groups = std::atoi(next().c_str());
    else {
      fprintf(stderr, "unknown bench argument %s\n", a.c_str());
      return 2;
    }
  }
  if (cfg.case_name.empty() || cfg.n <= 0 || cfg.variant_name.empty() ||
      cfg.out_path.empty() || cfg.sync_dir.empty()) {
    fprintf(stderr,
            "bench requires --case --n --variant --out --sync-dir "
            "[--aa-threshold --floor-ms --warmup-ms --groups]\n");
    return 2;
  }
  Variant cand_v;
  if (!variant_from_name(cfg.variant_name, &cand_v)) {
    fprintf(stderr, "unknown candidate variant %s\n", cfg.variant_name.c_str());
    return 2;
  }
  const Variant base_v = V_BASELINE;
  const long long n = cfg.n;
  const size_t bytes = (size_t)n * sizeof(uint16_t);

  __nv_bfloat16* dev_g = nullptr;
  __nv_bfloat16* dev_u = nullptr;
  __nv_bfloat16* dev_y = nullptr;
  CHECK_CUDA(cudaMalloc(&dev_g, bytes));
  CHECK_CUDA(cudaMalloc(&dev_u, bytes));
  CHECK_CUDA(cudaMalloc(&dev_y, bytes));
  long long fill_blocks = (n + 255) / 256;
  if (fill_blocks > 4096) fill_blocks = 4096;
  fill_pattern_kernel<<<(unsigned)fill_blocks, 256>>>(dev_g, n, 1u, 0.002f);
  fill_pattern_kernel<<<(unsigned)fill_blocks, 256>>>(dev_u, n, 2u, 0.002f);
  CHECK_CUDA(cudaDeviceSynchronize());

  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));

  // Warm up with the measured workload, bounded by device time. Size each
  // chunk to ~20 ms of device work so tiny (launch-bound) workloads also get
  // a steady ~1.5 s of load without a host-time bound.
  double per_call_ms = time_window(cand_v, dev_g, dev_u, dev_y, n, 1, ev0, ev1);
  if (per_call_ms < 0.001) per_call_ms = 0.001;
  int warm_reps = (int)(20.0 / per_call_ms);
  if (warm_reps < 16) warm_reps = 16;
  if (warm_reps > 8192) warm_reps = 8192;
  double warmed_ms = 0.0;
  int chunks = 0;
  while (warmed_ms < cfg.warmup_ms && chunks < 1000) {
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < warm_reps; ++i)
      launch_variant(cand_v, dev_g, dev_u, dev_y, n);
    for (int i = 0; i < warm_reps; ++i)
      launch_variant(base_v, dev_g, dev_u, dev_y, n);
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    warmed_ms += (double)ms;
    ++chunks;
  }

  // Clock gate: benchmark.sh samples the XCORE clock after warm-up and
  // before the first timed window; keep the device busy while it does.
  std::string ready = cfg.sync_dir + "/ready";
  std::string go = cfg.sync_dir + "/go";
  std::string timing_done = cfg.sync_dir + "/timing_done";
  std::string exit_marker = cfg.sync_dir + "/exit";
  touch_file(ready);
  keep_warm_until(go, cand_v, dev_g, dev_u, dev_y, n, 256, 300.0);

  // Calibrate one shared burst: each arm's minimum burst that reaches the
  // window floor, then the larger of the two for both arms.
  int cand_min = calibrate_burst(cand_v, dev_g, dev_u, dev_y, n, cfg.floor_ms,
                                 ev0, ev1, cfg.calib_reps);
  int base_min = calibrate_burst(base_v, dev_g, dev_u, dev_y, n, cfg.floor_ms,
                                 ev0, ev1, cfg.calib_reps);
  if (cand_min < 0 || base_min < 0) {
    fprintf(stderr, "burst calibration failed for %s\n", cfg.case_name.c_str());
    return 3;
  }
  int burst = std::max(cand_min, base_min);

  std::vector<double> win_c, win_b;  // window elapsed times (ms)
  double aa = 0.0;
  int attempts = 0;
  bool valid = false;
  for (int attempt = 1; attempt <= cfg.max_attempts; ++attempt) {
    attempts = attempt;
    win_c.clear();
    win_b.clear();
    for (int group = 0; group < cfg.groups; ++group) {
      // A B B A
      double w1 = time_window(cand_v, dev_g, dev_u, dev_y, n, burst, ev0, ev1);
      double w2 = time_window(base_v, dev_g, dev_u, dev_y, n, burst, ev0, ev1);
      double w3 = time_window(base_v, dev_g, dev_u, dev_y, n, burst, ev0, ev1);
      double w4 = time_window(cand_v, dev_g, dev_u, dev_y, n, burst, ev0, ev1);
      win_c.push_back(w1);
      win_c.push_back(w4);
      win_b.push_back(w2);
      win_b.push_back(w3);
    }
    bool floor_ok = true;
    for (double w : win_c) if (w < cfg.floor_ms) floor_ok = false;
    for (double w : win_b) if (w < cfg.floor_ms) floor_ok = false;

    std::vector<double> aa_c, aa_b;
    for (int group = 0; group < cfg.groups; ++group) {
      double a1 = win_c[2 * group], a2 = win_c[2 * group + 1];
      double b1 = win_b[2 * group], b2 = win_b[2 * group + 1];
      aa_c.push_back(std::fabs(a1 - a2) / (0.5 * (a1 + a2)) * 100.0);
      aa_b.push_back(std::fabs(b1 - b2) / (0.5 * (b1 + b2)) * 100.0);
    }
    aa = std::max(median_of(aa_c), median_of(aa_b));
    if (floor_ok && aa <= cfg.aa_threshold_pct) {
      valid = true;
      break;
    }
    if (attempt < cfg.max_attempts) {
      burst *= 2;  // raise the shared window; minima stay at calibration
    }
  }

  // Keep the device warm while benchmark.sh takes the post-region clock
  // sample; it then writes `exit`.
  touch_file(timing_done);
  int warm_chunk = std::max(64, burst * 2);
  keep_warm_until(exit_marker, cand_v, dev_g, dev_u, dev_y, n, warm_chunk,
                  300.0);

  std::vector<double> per_c, per_b;
  for (double w : win_c) per_c.push_back(w / (double)burst);
  for (double w : win_b) per_b.push_back(w / (double)burst);

  std::ostringstream js;
  js.setf(std::ios::fixed);
  js.precision(9);
  js << "{\n";
  js << "  \"case\": \"" << cfg.case_name << "\",\n";
  js << "  \"variant\": \"" << cfg.variant_name << "\",\n";
  js << "  \"baseline_variant\": \"baseline\",\n";
  js << "  \"numel\": " << n << ",\n";
  js << "  \"burst\": " << burst << ",\n";
  js << "  \"burst_candidate_min\": " << cand_min << ",\n";
  js << "  \"burst_baseline_min\": " << base_min << ",\n";
  js << "  \"groups\": " << cfg.groups << ",\n";
  js << "  \"attempts\": " << attempts << ",\n";
  js << "  \"valid\": " << (valid ? "true" : "false") << ",\n";
  js << "  \"floor_ms\": " << cfg.floor_ms << ",\n";
  js << "  \"warmup_ms\": " << warmed_ms << ",\n";
  js << "  \"aa_threshold_pct\": " << cfg.aa_threshold_pct << ",\n";
  js << "  \"aa_measured_pct\": " << aa << ",\n";
  js << "  \"samples\": [";
  for (size_t i = 0; i < per_c.size(); ++i) {
    if (i) js << ", ";
    js << per_c[i];
  }
  js << "],\n  \"baseline_samples\": [";
  for (size_t i = 0; i < per_b.size(); ++i) {
    if (i) js << ", ";
    js << per_b[i];
  }
  js << "],\n  \"window_ms\": [";
  for (size_t i = 0; i < win_c.size(); ++i) {
    if (i) js << ", ";
    js << win_c[i];
  }
  js << "],\n  \"baseline_window_ms\": [";
  for (size_t i = 0; i < win_b.size(); ++i) {
    if (i) js << ", ";
    js << win_b[i];
  }
  js << "]\n}\n";

  {
    std::ofstream out_file(cfg.out_path);
    out_file << js.str();
  }

  CHECK_CUDA(cudaEventDestroy(ev0));
  CHECK_CUDA(cudaEventDestroy(ev1));
  CHECK_CUDA(cudaFree(dev_g));
  CHECK_CUDA(cudaFree(dev_u));
  CHECK_CUDA(cudaFree(dev_y));
  if (!valid) {
    fprintf(stderr, "%s: no valid window (A/A %.3f%% vs %.3f%%)\n",
            cfg.case_name.c_str(), aa, cfg.aa_threshold_pct);
    return 4;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

static int run_info() {
  DeviceInfo d = query_device();
  printf("{%s}\n", device_json(d).c_str());
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr,
            "usage: runner info | validate --case .. | bench --case ..\n");
    return 2;
  }
  std::string mode = argv[1];
  if (mode == "info") return run_info();
  if (mode == "validate") return run_validate(argc, argv);
  if (mode == "bench") return run_bench(argc, argv);
  fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 2;
}
