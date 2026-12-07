// scatter-add-rows-fp32: baseline, shape-dispatched candidate, negatives,
// and an in-process ABBA benchmark harness for MetaX C500 (MACA cu-bridge).
//
// Semantics of one operator call:
//   zero out[C,D]; for i in [0,T): out[idx[i], :] += src[i, :]
// Duplicate idx values accumulate; add order is unspecified.
//
// Arms in this binary:
//   baseline : simt-reference (scalar zero + scalar global atomicAdd scatter)
//   candidate: shape dispatch
//     shared  : small C*D -> per-block shared accumulation, one flush atomic
//               per element per block
//     vec4    : D%4==0, small T -> vectorized zero + float4 loads, 4 atomics
//     scalar  : fallback scalar zero + scalar atomic scatter
//     gather  : large T -> histogram + prefix scan + row-id scatter + atomic-free
//               per-(c,d) sum; the output is written once so the zero pass is
//               fused into the final store.
//
// Negatives used only by the correctness matrix: last_wins, idx_plus1, no_zero.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>
#include <algorithm>

static const int BLOCK = 256;
static const int SCAN_BLOCK = 1024;
static const long long SHARED_LIMIT_BYTES = 32768;
static const long long BURST_CAP = 1 << 20;

#define CUDA_OK(call)                                                        \
  do {                                                                       \
    cudaError_t err_ = (call);                                               \
    if (err_ != cudaSuccess) {                                               \
      fprintf(stderr, "CUDA_FAIL %s:%d code=%d\n", __FILE__, __LINE__,       \
              (int)err_);                                                    \
      exit(4);                                                               \
    }                                                                        \
  } while (0)

static cudaDeviceProp g_prop;

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__global__ void zero_flat_scalar(float* out, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (long long)gridDim.x * blockDim.x) {
    out[i] = 0.0f;
  }
}

__global__ void zero_flat_vec4(float* out, long long n) {
  long long nv = n >> 2;
  long long tail = n & 3;
  long long work = nv + tail;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < work;
       i += (long long)gridDim.x * blockDim.x) {
    if (i < nv) {
      reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
      out[(nv << 2) + (i - nv)] = 0.0f;
    }
  }
}

__global__ void fill_flat(float* out, long long n, float v) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (long long)gridDim.x * blockDim.x) {
    out[i] = v;
  }
}

__global__ void scatter_scalar_atomic(float* out, const float* __restrict__ src,
                                      const int* __restrict__ idx, int T, int D) {
  long long n = (long long)T * D;
  for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < n;
       e += (long long)gridDim.x * blockDim.x) {
    int i = (int)(e / D);
    int d = (int)(e - (long long)i * D);
    int c = idx[i];
    atomicAdd(out + (long long)c * D + d, src[e]);
  }
}

__global__ void scatter_vec4_atomic(float* out, const float* __restrict__ src,
                                    const int* __restrict__ idx, int T, int D) {
  int dv = D >> 2;
  long long nv = (long long)T * dv;
  for (long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x; v < nv;
       v += (long long)gridDim.x * blockDim.x) {
    int i = (int)(v / dv);
    int q = (int)(v - (long long)i * dv);
    float4 x = reinterpret_cast<const float4*>(src)[v];
    float* o = out + (long long)idx[i] * D + (long long)q * 4;
    atomicAdd(o + 0, x.x);
    atomicAdd(o + 1, x.y);
    atomicAdd(o + 2, x.z);
    atomicAdd(o + 3, x.w);
  }
}

// Two adjacent elements per thread with two scalar atomics: more independent
// memory/atomic work per thread than the one-element mapping while keeping a
// large thread count (the float4 mapping with four atomics measured slower).
__global__ void scatter_vec2_atomic(float* out, const float* __restrict__ src,
                                    const int* __restrict__ idx, int T, int D) {
  long long n2 = ((long long)T * D) >> 1;
  for (long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x; v < n2;
       v += (long long)gridDim.x * blockDim.x) {
    long long e = 2 * v;
    int i = (int)(e / D);
    int d = (int)(e - (long long)i * D);
    float2 x = reinterpret_cast<const float2*>(src)[v];
    float* o = out + (long long)idx[i] * D + d;
    atomicAdd(o + 0, x.x);
    atomicAdd(o + 1, x.y);
  }
}

// Small-C path: the whole output fits in shared memory. Each block accumulates
// its source chunk into a private shared copy with shared atomics, then emits
// one global atomic per element per block.
__global__ void scatter_shared_small(float* out, const float* __restrict__ src,
                                     const int* __restrict__ idx, int T, int D,
                                     int CD) {
  extern __shared__ float sm[];
  for (int k = threadIdx.x; k < CD; k += blockDim.x) {
    sm[k] = 0.0f;
  }
  __syncthreads();
  long long n = (long long)T * D;
  for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < n;
       e += (long long)gridDim.x * blockDim.x) {
    int i = (int)(e / D);
    int d = (int)(e - (long long)i * D);
    int c = idx[i];
    atomicAdd(&sm[c * D + d], src[e]);
  }
  __syncthreads();
  for (int k = threadIdx.x; k < CD; k += blockDim.x) {
    float v = sm[k];
    if (v != 0.0f) {
      atomicAdd(out + k, v);
    }
  }
}

__global__ void zero_int(int* p, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    p[i] = 0;
  }
}

__global__ void hist_rows(const int* __restrict__ idx, int* counts, int T) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T;
       i += gridDim.x * blockDim.x) {
    atomicAdd(&counts[idx[i]], 1);
  }
}

// Single-block exclusive scan of counts[0..C) into starts[0..C] and cursor[0..C).
// cursor[i] is the write position for the row-id scatter, starts[c] the final
// row range start. counts is left untouched.
__global__ void scan_counts(const int* __restrict__ counts, int* __restrict__ starts,
                            int* __restrict__ cursor, int C) {
  __shared__ int sh[SCAN_BLOCK];
  const int B = blockDim.x;
  const int tid = threadIdx.x;
  int chunk = (C + B - 1) / B;
  int base = tid * chunk;
  int end = base + chunk;
  if (end > C) end = C;
  int sum = 0;
  if (base < end) {
    for (int i = base; i < end; ++i) sum += counts[i];
  }
  sh[tid] = sum;
  __syncthreads();
  for (int off = 1; off < B; off <<= 1) {
    int y = (tid >= off) ? sh[tid - off] : 0;
    __syncthreads();
    sh[tid] += y;
    __syncthreads();
  }
  int run = sh[tid] - sum;  // exclusive prefix for this thread's chunk
  if (base < end) {
    for (int i = base; i < end; ++i) {
      cursor[i] = run;
      starts[i + 1] = run + counts[i];
      run += counts[i];
    }
  }
  if (tid == 0) starts[0] = 0;
}

__global__ void scatter_ids(const int* __restrict__ idx, int* __restrict__ cursor,
                            int* __restrict__ row_ids, int T) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T;
       i += gridDim.x * blockDim.x) {
    int pos = atomicAdd(&cursor[idx[i]], 1);
    row_ids[pos] = i;
  }
}

// Atomic-free combine: out[c,d] = sum over the destination row list of
// src[row,d]. Every output element is written exactly once (zero fused).
__global__ void gather_rows(float* __restrict__ out,
                            const float* __restrict__ src,
                            const int* __restrict__ row_ids,
                            const int* __restrict__ starts, int C, int D) {
  long long total = (long long)C * D;
  for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total;
       e += (long long)gridDim.x * blockDim.x) {
    int c = (int)(e / D);
    int d = (int)(e - (long long)c * D);
    int b = starts[c];
    int en = starts[c + 1];
    float acc = 0.0f;
    for (int j = b; j < en; ++j) {
      acc += src[(long long)row_ids[j] * D + d];
    }
    out[e] = acc;
  }
}

// Negative-case kernels (correctness matrix only).
__global__ void neg_last_wins_rows(float* out, const float* __restrict__ src,
                                   const int* __restrict__ idx, int T, int D) {
  long long n = (long long)T * D;
  for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < n;
       e += (long long)gridDim.x * blockDim.x) {
    int i = (int)(e / D);
    int d = (int)(e - (long long)i * D);
    out[(long long)idx[i] * D + d] = src[e];  // last writer wins
  }
}

__global__ void neg_idx_plus1(float* out, const float* __restrict__ src,
                              const int* __restrict__ idx, int T, int D, int C) {
  long long n = (long long)T * D;
  for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < n;
       e += (long long)gridDim.x * blockDim.x) {
    int i = (int)(e / D);
    int d = (int)(e - (long long)i * D);
    int c = (idx[i] + 1) % C;
    atomicAdd(out + (long long)c * D + d, src[e]);
  }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

enum Path { P_AUTO = 0, P_SHARED, P_VEC2, P_VEC4, P_SCALAR, P_GATHER };

struct Workspace {
  int* counts = nullptr;
  int* starts = nullptr;
  int* cursor = nullptr;
  int* row_ids = nullptr;
  int capC = 0;
  int capT = 0;
};

static const char* path_name(Path p) {
  switch (p) {
    case P_SHARED: return "shared";
    case P_VEC2: return "vec2";
    case P_VEC4: return "vec4";
    case P_SCALAR: return "scalar";
    case P_GATHER: return "gather";
    default: return "auto";
  }
}

static int path_launches(Path p) {
  switch (p) {
    case P_SHARED: return 2;
    case P_VEC2: return 2;
    case P_VEC4: return 2;
    case P_SCALAR: return 2;
    case P_GATHER: return 5;
    default: return 0;
  }
}

static Path choose_path(int T, int D, int C) {
  long long cd = (long long)C * D;
  if (cd * (long long)sizeof(float) <= SHARED_LIMIT_BYTES) {
    // The shared copy only pays off when the per-block flush atomics are far
    // fewer than the direct per-element atomics (guard_dup yes; guard_d7 no,
    // where the flush count is comparable to the direct count).
    long long elems = (long long)T * D;
    long long blocks = (elems + BLOCK - 1) / BLOCK;
    long long cap = (long long)g_prop.multiProcessorCount * 8;
    if (blocks > cap) blocks = cap;
    if (blocks < 1) blocks = 1;
    if (blocks * cd * 2 < elems) return P_SHARED;
    return (D % 2 == 0) ? P_VEC2 : P_SCALAR;
  }
  if (D % 2 == 0) return P_VEC2;
  return P_SCALAR;
}

static Path parse_path(const char* s) {
  if (strcmp(s, "auto") == 0 || strcmp(s, "hybrid_dispatch") == 0) return P_AUTO;
  if (strcmp(s, "shared") == 0) return P_SHARED;
  if (strcmp(s, "vec2") == 0) return P_VEC2;
  if (strcmp(s, "vec4") == 0) return P_VEC4;
  if (strcmp(s, "scalar") == 0) return P_SCALAR;
  if (strcmp(s, "gather") == 0) return P_GATHER;
  return P_AUTO;
}

static bool path_feasible(Path p, int T, int D, int C, const Workspace& ws) {
  long long cd = (long long)C * D;
  switch (p) {
    case P_SHARED: return cd * (long long)sizeof(float) <= SHARED_LIMIT_BYTES;
    case P_VEC2: return D % 2 == 0;
    case P_VEC4: return D % 4 == 0;
    case P_SCALAR: return true;
    case P_GATHER: return T <= ws.capT && C <= ws.capC;
    default: return false;
  }
}

static int grid_cap(long long total, int block, int bpsm) {
  long long blocks = (total + (block - 1)) / block;
  long long cap = (long long)g_prop.multiProcessorCount * bpsm;
  if (blocks > cap) blocks = cap;
  if (blocks < 1) blocks = 1;
  if (blocks > 2147483647LL) blocks = 2147483647LL;
  return (int)blocks;
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

static void ws_alloc(Workspace& ws, int maxT, int maxC) {
  if (maxC > ws.capC) {
    if (ws.counts) cudaFree(ws.counts);
    if (ws.starts) cudaFree(ws.starts);
    if (ws.cursor) cudaFree(ws.cursor);
    CUDA_OK(cudaMalloc(&ws.counts, (size_t)maxC * sizeof(int)));
    CUDA_OK(cudaMalloc(&ws.starts, (size_t)(maxC + 1) * sizeof(int)));
    CUDA_OK(cudaMalloc(&ws.cursor, (size_t)maxC * sizeof(int)));
    ws.capC = maxC;
  }
  if (maxT > ws.capT) {
    if (ws.row_ids) cudaFree(ws.row_ids);
    CUDA_OK(cudaMalloc(&ws.row_ids, (size_t)maxT * sizeof(int)));
    ws.capT = maxT;
  }
}

static void launch_zero(float* out, long long n, bool vec) {
  if (vec) {
    long long work = (n >> 2) + (n & 3);
    zero_flat_vec4<<<grid_cap(work, BLOCK, 16), BLOCK>>>(out, n);
  } else {
    zero_flat_scalar<<<grid_cap(n, BLOCK, 16), BLOCK>>>(out, n);
  }
}

static void launch_scatter_atomic(float* out, const float* src, const int* idx,
                                  int T, int D, bool vec) {
  if (vec && D % 4 == 0) {
    int dv = D >> 2;
    long long nv = (long long)T * dv;
    scatter_vec4_atomic<<<grid_cap(nv, BLOCK, 16), BLOCK>>>(out, src, idx, T, D);
  } else {
    long long n = (long long)T * D;
    scatter_scalar_atomic<<<grid_cap(n, BLOCK, 16), BLOCK>>>(out, src, idx, T, D);
  }
}

static void launch_scatter_vec2(float* out, const float* src, const int* idx,
                                int T, int D) {
  long long n2 = ((long long)T * D) >> 1;
  scatter_vec2_atomic<<<grid_cap(n2, BLOCK, 32), BLOCK>>>(out, src, idx, T, D);
}

static void launch_gather(float* out, const float* src, const int* idx, int T,
                          int D, int C, Workspace& ws) {
  zero_int<<<grid_cap(C, BLOCK, 16), BLOCK>>>(ws.counts, C);
  hist_rows<<<grid_cap(T, BLOCK, 16), BLOCK>>>(idx, ws.counts, T);
  scan_counts<<<1, SCAN_BLOCK>>>(ws.counts, ws.starts, ws.cursor, C);
  scatter_ids<<<grid_cap(T, BLOCK, 16), BLOCK>>>(idx, ws.cursor, ws.row_ids, T);
  long long total = (long long)C * D;
  gather_rows<<<grid_cap(total, BLOCK, 16), BLOCK>>>(out, src, ws.row_ids,
                                                     ws.starts, C, D);
}

static void launch_shared(float* out, const float* src, const int* idx, int T,
                          int D, int C) {
  int CD = C * D;
  size_t bytes = (size_t)CD * sizeof(float);
  long long n = (long long)T * D;
  int grid = grid_cap(n, BLOCK, 8);
  scatter_shared_small<<<grid, BLOCK, bytes>>>(out, src, idx, T, D, CD);
}

static void candidate_call(float* out, const float* src, const int* idx, int T,
                           int D, int C, Path p, Workspace& ws) {
  long long out_n = (long long)C * D;
  switch (p) {
    case P_SHARED:
      launch_zero(out, out_n, false);
      launch_shared(out, src, idx, T, D, C);
      break;
    case P_VEC2:
      launch_zero(out, out_n, false);
      launch_scatter_vec2(out, src, idx, T, D);
      break;
    case P_VEC4:
      launch_zero(out, out_n, false);
      launch_scatter_atomic(out, src, idx, T, D, true);
      break;
    case P_SCALAR:
      launch_zero(out, out_n, false);
      launch_scatter_atomic(out, src, idx, T, D, false);
      break;
    case P_GATHER:
      launch_gather(out, src, idx, T, D, C, ws);
      break;
    default:
      break;
  }
}

static void baseline_call(float* out, const float* src, const int* idx, int T,
                          int D, int C) {
  launch_zero(out, (long long)C * D, false);
  launch_scatter_atomic(out, src, idx, T, D, false);
}

static void negative_call(float* out, const float* src, const int* idx, int T,
                          int D, int C, const char* neg, Path p,
                          Workspace& ws) {
  long long out_n = (long long)C * D;
  if (strcmp(neg, "last_wins") == 0) {
    launch_zero(out, out_n, false);
    neg_last_wins_rows<<<grid_cap((long long)T * D, BLOCK, 16), BLOCK>>>(
        out, src, idx, T, D);
  } else if (strcmp(neg, "idx_plus1") == 0) {
    launch_zero(out, out_n, false);
    neg_idx_plus1<<<grid_cap((long long)T * D, BLOCK, 16), BLOCK>>>(
        out, src, idx, T, D, C);
  } else if (strcmp(neg, "no_zero") == 0) {
    fill_flat<<<grid_cap(out_n, BLOCK, 16), BLOCK>>>(out, out_n, 2.5f);
    if (D % 2 == 0) {
      launch_scatter_vec2(out, src, idx, T, D);
    } else {
      launch_scatter_atomic(out, src, idx, T, D, false);
    }
  } else {
    (void)p;
    (void)ws;
    fprintf(stderr, "unknown negative: %s\n", neg);
    exit(2);
  }
}

// ---------------------------------------------------------------------------
// File helpers
// ---------------------------------------------------------------------------

static void* read_file(const char* path, size_t bytes) {
  FILE* f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path);
    exit(2);
  }
  void* buf = malloc(bytes);
  if (!buf) {
    fprintf(stderr, "malloc failed for %s (%zu bytes)\n", path, bytes);
    exit(2);
  }
  size_t got = fread(buf, 1, bytes, f);
  fclose(f);
  if (got != bytes) {
    fprintf(stderr, "short read %s: %zu of %zu\n", path, got, bytes);
    exit(2);
  }
  return buf;
}

static void write_file(const char* path, const void* buf, size_t bytes) {
  FILE* f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "cannot write %s\n", path);
    exit(2);
  }
  size_t put = fwrite(buf, 1, bytes, f);
  fclose(f);
  if (put != bytes) {
    fprintf(stderr, "short write %s\n", path);
    exit(2);
  }
}

// ---------------------------------------------------------------------------
// Clock sampling (mx-smi --show-clock, same source/parser as kda.py clock)
// ---------------------------------------------------------------------------

static bool clock_state_boost(double mhz) { return mhz >= 900.0; }

static double sample_clock_mhz(const char* target_pci) {
  if (!target_pci || !target_pci[0]) return -1.0;
  FILE* f = popen("mx-smi --show-clock 2>/dev/null", "r");
  if (!f) return -1.0;
  char line[512];
  bool in_block = false;
  bool found = false;
  double mhz = -1.0;
  while (fgets(line, sizeof(line), f)) {
    int gpu_index = -1;
    char model[64];
    char pci[128];
    if (sscanf(line, "GPU#%d %63s %127s", &gpu_index, model, pci) == 3) {
      in_block = (strcmp(pci, target_pci) == 0);
      continue;
    }
    if (in_block && strstr(line, "XCORE")) {
      const char* colon = strchr(line, ':');
      if (colon) {
        int v = atoi(colon + 1);
        if (v > 0) {
          mhz = (double)v;
          found = true;
          break;
        }
      }
    }
  }
  pclose(f);
  return found ? mhz : -1.0;
}

// ---------------------------------------------------------------------------
// Modes
// ---------------------------------------------------------------------------

static int mode_info() {
  CUDA_OK(cudaGetDeviceProperties(&g_prop, 0));
  printf("name=%s sm_count=%d warp=%d shared_per_block=%zu l2=%d pci=0x%x\n",
         g_prop.name, g_prop.multiProcessorCount, g_prop.warpSize,
         (size_t)g_prop.sharedMemPerBlock, (int)g_prop.l2CacheSize,
         (unsigned)g_prop.pciBusID);
  return 0;
}

static int mode_run(int argc, char** argv) {
  if (argc < 9) {
    fprintf(stderr,
            "usage: runner run <T> <D> <C> <src> <idx> <out> <candidate|baseline> "
            "[path|negative]\n");
    return 2;
  }
  int T = atoi(argv[2]);
  int D = atoi(argv[3]);
  int C = atoi(argv[4]);
  const char* src_path = argv[5];
  const char* idx_path = argv[6];
  const char* out_path = argv[7];
  const char* arm = argv[8];
  const char* mode = (argc > 9) ? argv[9] : "auto";

  CUDA_OK(cudaGetDeviceProperties(&g_prop, 0));
  Workspace ws;
  ws_alloc(ws, T, C);

  size_t n_src = (size_t)T * D;
  float* h_src = (float*)read_file(src_path, n_src * sizeof(float));
  int* h_idx = (int*)read_file(idx_path, (size_t)T * sizeof(int));
  float* h_out = (float*)malloc((size_t)C * D * sizeof(float));
  if (!h_out) return 2;

  float* d_src = nullptr;
  int* d_idx = nullptr;
  float* d_out = nullptr;
  CUDA_OK(cudaMalloc(&d_src, n_src * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_idx, (size_t)T * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_out, (size_t)C * D * sizeof(float)));
  CUDA_OK(cudaMemcpy(d_src, h_src, n_src * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_idx, h_idx, (size_t)T * sizeof(int), cudaMemcpyHostToDevice));

  bool is_negative = (strcmp(mode, "last_wins") == 0 ||
                      strcmp(mode, "idx_plus1") == 0 ||
                      strcmp(mode, "no_zero") == 0);
  const char* dispatch = "baseline";
  int launches = 2;
  if (is_negative) {
    negative_call(d_out, d_src, d_idx, T, D, C, mode, P_AUTO, ws);
    dispatch = mode;
    launches = (strcmp(mode, "no_zero") == 0) ? 2 : 2;
  } else if (strcmp(arm, "baseline") == 0) {
    baseline_call(d_out, d_src, d_idx, T, D, C);
    dispatch = "baseline";
    launches = 2;
  } else {
    Path p = parse_path(mode);
    if (p == P_AUTO) p = choose_path(T, D, C);
    if (!path_feasible(p, T, D, C, ws)) {
      fprintf(stderr, "infeasible path %s for T=%d D=%d C=%d\n", path_name(p), T,
              D, C);
      return 2;
    }
    candidate_call(d_out, d_src, d_idx, T, D, C, p, ws);
    dispatch = path_name(p);
    launches = path_launches(p);
  }
  CUDA_OK(cudaDeviceSynchronize());
  CUDA_OK(cudaMemcpy(h_out, d_out, (size_t)C * D * sizeof(float),
                     cudaMemcpyDeviceToHost));
  write_file(out_path, h_out, (size_t)C * D * sizeof(float));
  printf("DISPATCH %s %d\n", dispatch, launches);
  printf("RUNTIME_PCI 0x%x\n", (unsigned)g_prop.pciBusID);

  free(h_src);
  free(h_idx);
  free(h_out);
  cudaFree(d_src);
  cudaFree(d_idx);
  cudaFree(d_out);
  if (ws.counts) cudaFree(ws.counts);
  if (ws.starts) cudaFree(ws.starts);
  if (ws.cursor) cudaFree(ws.cursor);
  if (ws.row_ids) cudaFree(ws.row_ids);
  return 0;
}

// --------------------------- benchmark mode --------------------------------

struct Workload {
  std::string name;
  int T = 0, D = 0, C = 0;
  float* src = nullptr;
  int* idx = nullptr;
  float* out = nullptr;
};

static unsigned g_rng = 1234567u;
static float rnd_uniform() {
  g_rng = g_rng * 1664525u + 1013904223u;
  return ((g_rng >> 8) & 0xFFFFFF) / 16777216.0f;
}

static void fill_host_float(float* p, long long n) {
  for (long long i = 0; i < n; ++i) p[i] = rnd_uniform() * 2.0f - 1.0f;
}

static void fill_host_idx(int* p, long long n, int C) {
  for (long long i = 0; i < n; ++i) p[i] = (int)(rnd_uniform() * (float)C);
  if (C > 0) {
    for (long long i = 0; i < n; ++i) {
      if (p[i] >= C) p[i] = C - 1;
      if (p[i] < 0) p[i] = 0;
    }
  }
}

static double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  if (n % 2) return v[n / 2];
  return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void launch_call(Workload& w, int arm, Path p, Workspace& ws) {
  if (arm == 0) {
    candidate_call(w.out, w.src, w.idx, w.T, w.D, w.C, p, ws);
  } else {
    baseline_call(w.out, w.src, w.idx, w.T, w.D, w.C);
  }
}

static cudaEvent_t g_ev_start, g_ev_stop;

// One timed window = `burst` operator calls inside one event pair, preceded by
// an untimed wake launch of the candidate arm (device work of the same shape).
static double time_window(Workload& w, int arm, Path p, Workspace& ws,
                          int burst) {
  launch_call(w, 0, p, ws);  // wake
  CUDA_OK(cudaDeviceSynchronize());
  CUDA_OK(cudaEventRecord(g_ev_start));
  for (int k = 0; k < burst; ++k) launch_call(w, arm, p, ws);
  CUDA_OK(cudaEventRecord(g_ev_stop));
  CUDA_OK(cudaEventSynchronize(g_ev_stop));
  float ms = 0.0f;
  CUDA_OK(cudaEventElapsedTime(&ms, g_ev_start, g_ev_stop));
  if (ms <= 0.0f) ms = 0.001f;
  return (double)ms;
}

static double estimate_call_ms(Workload& w, Path p, Workspace& ws) {
  launch_call(w, 0, p, ws);
  CUDA_OK(cudaDeviceSynchronize());
  int burst = 8;
  double ms = time_window(w, 0, p, ws, burst);
  double per = ms / burst;
  if (per < 0.002) {
    burst = 64;
    ms = time_window(w, 0, p, ws, burst);
    per = ms / burst;
  }
  if (per < 1e-4) per = 1e-4;
  return per;
}

static void warm_workload(Workload& w, Path p, Workspace& ws, double per_call_ms,
                          double budget_ms) {
  double chunk_ms = 50.0;
  int chunks = (int)std::ceil(budget_ms / chunk_ms);
  long long per_chunk = (long long)std::ceil(chunk_ms / per_call_ms);
  if (per_chunk < 1) per_chunk = 1;
  if (per_chunk > 2000000LL) per_chunk = 2000000LL;
  for (int c = 0; c < chunks; ++c) {
    (void)time_window(w, 0, p, ws, (int)per_chunk);
  }
}

// Finds the minimum burst whose window reaches floor_ms for one arm.
static int calibrate_burst(Workload& w, int arm, Path p, Workspace& ws,
                           double floor_ms, std::vector<double>* out_windows) {
  int b = 1;
  std::vector<double> probes;
  double t = time_window(w, arm, p, ws, b);
  probes.push_back(t);
  int prev = 0;
  while (t < floor_ms && b < (int)BURST_CAP) {
    prev = b;
    b = (b < 2) ? 2 : b * 2;
    if (b > (int)BURST_CAP) b = (int)BURST_CAP;
    t = time_window(w, arm, p, ws, b);
    probes.push_back(t);
  }
  int result = b;
  if (t >= floor_ms) {
    int lo = prev + 1;
    int hi = b;
    while (lo < hi) {
      int mid = lo + (hi - lo) / 2;
      double tm = time_window(w, arm, p, ws, mid);
      probes.push_back(tm);
      if (tm >= floor_ms) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    result = lo;
  }
  if (out_windows) *out_windows = probes;
  return result;
}

static double pair_pct(double a, double b) {
  double mean = 0.5 * (a + b);
  if (mean <= 0.0) return 0.0;
  return std::fabs(a - b) / mean * 100.0;
}

static bool clock_ok(double before, double after, double* spread_pct) {
  double spread = std::fabs(after - before) / std::max(before, after) * 100.0;
  if (spread_pct) *spread_pct = spread;
  return clock_state_boost(before) && clock_state_boost(after) && spread <= 10.0;
}

struct BenchArgs {
  std::string wl_path;
  std::string raw_path;
  std::string pci;
  double aa_threshold = 3.0;
  double floor_ms = 2.0;
  int groups = 8;
  Path cand_path = P_AUTO;
};

static int mode_bench(int argc, char** argv) {
  if (argc < 8) {
    fprintf(stderr,
            "usage: runner bench <workloads.tsv> <raw_out> <pci> <aa_pct> "
            "<floor_ms> <groups> [candidate_path]\n");
    return 2;
  }
  BenchArgs args;
  args.wl_path = argv[2];
  args.raw_path = argv[3];
  args.pci = argv[4];
  args.aa_threshold = atof(argv[5]);
  args.floor_ms = atof(argv[6]);
  args.groups = atoi(argv[7]);
  if (argc > 8) args.cand_path = parse_path(argv[8]);
  if (args.groups < 6) args.groups = 6;

  CUDA_OK(cudaGetDeviceProperties(&g_prop, 0));
  printf("BENCH_DEVICE sm_count=%d pci_runtime=0x%x target_pci=%s floor_ms=%.3f "
         "aa_pct=%.3f groups=%d\n",
         g_prop.multiProcessorCount, (unsigned)g_prop.pciBusID, args.pci.c_str(),
         args.floor_ms, args.aa_threshold, args.groups);

  // Parse workloads.
  std::vector<Workload> workloads;
  FILE* wf = fopen(args.wl_path.c_str(), "r");
  if (!wf) {
    fprintf(stderr, "cannot open workload file %s\n", args.wl_path.c_str());
    return 2;
  }
  char name[128];
  int T, D, C;
  while (fscanf(wf, "%127s %d %d %d", name, &T, &D, &C) == 4) {
    Workload w;
    w.name = name;
    w.T = T;
    w.D = D;
    w.C = C;
    workloads.push_back(w);
  }
  fclose(wf);
  if (workloads.empty()) {
    fprintf(stderr, "no workloads in %s\n", args.wl_path.c_str());
    return 2;
  }

  // Allocate everything up front so no allocation enters a timed window.
  int maxT = 1, maxC = 1;
  for (auto& w : workloads) {
    size_t n_src = (size_t)w.T * w.D;
    std::vector<float> h_src(n_src);
    std::vector<int> h_idx((size_t)w.T);
    fill_host_float(h_src.data(), (long long)n_src);
    fill_host_idx(h_idx.data(), (long long)w.T, w.C);
    CUDA_OK(cudaMalloc(&w.src, n_src * sizeof(float)));
    CUDA_OK(cudaMalloc(&w.idx, (size_t)w.T * sizeof(int)));
    CUDA_OK(cudaMalloc(&w.out, (size_t)w.C * w.D * sizeof(float)));
    CUDA_OK(cudaMemcpy(w.src, h_src.data(), n_src * sizeof(float),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(w.idx, h_idx.data(), (size_t)w.T * sizeof(int),
                       cudaMemcpyHostToDevice));
    if (w.T > maxT) maxT = w.T;
    if (w.C > maxC) maxC = w.C;
  }
  Workspace ws;
  ws_alloc(ws, maxT, maxC);

  CUDA_OK(cudaEventCreate(&g_ev_start));
  CUDA_OK(cudaEventCreate(&g_ev_stop));

  FILE* raw = fopen(args.raw_path.c_str(), "w");
  if (!raw) {
    fprintf(stderr, "cannot write %s\n", args.raw_path.c_str());
    return 2;
  }

  bool all_ok = true;
  for (auto& w : workloads) {
    time_t wl_start = time(NULL);
    Path p = args.cand_path;
    if (p == P_AUTO) p = choose_path(w.T, w.D, w.C);
    if (!path_feasible(p, w.T, w.D, w.C, ws)) {
      fprintf(stderr, "infeasible path %s for %s\n", path_name(p),
              w.name.c_str());
      return 2;
    }
    printf("WORKLOAD %s T=%d D=%d C=%d path=%s launches=%d\n", w.name.c_str(),
           w.T, w.D, w.C, path_name(p), path_launches(p));
    fflush(stdout);

    double per = estimate_call_ms(w, p, ws);
    printf("  estimate per-call %.6f ms\n", per);
    fflush(stdout);
    warm_workload(w, p, ws, per, 1200.0);

    // Calibrate one burst per arm; the shared burst is the larger minimum.
    int min_cand = calibrate_burst(w, 0, p, ws, args.floor_ms, nullptr);
    int min_base = calibrate_burst(w, 1, p, ws, args.floor_ms, nullptr);
    int burst = std::max(min_cand, min_base);
    printf("  burst_min candidate=%d baseline=%d shared=%d\n", min_cand,
           min_base, burst);
    fflush(stdout);

    std::vector<double> cand_windows, base_windows;
    std::vector<double> cand_samples, base_samples;
    std::vector<double> cand_pairs, base_pairs;
    double cb = -1.0, ca = -1.0, aa_measured = 0.0, aa_cand = 0.0, aa_base = 0.0;
    int attempts = 0;
    bool ok = false;
    std::string reason;

    for (int attempt = 0; attempt < 3; ++attempt) {
      attempts = attempt + 1;
      if (attempt > 0) {
        warm_workload(w, p, ws, per, 500.0);
      }
      // Clock before the first evidence window, after warm-up/calibration.
      cb = sample_clock_mhz(args.pci.c_str());
      int clock_tries = 0;
      while (!clock_state_boost(cb) && clock_tries < 3) {
        warm_workload(w, p, ws, per, 1200.0);
        cb = sample_clock_mhz(args.pci.c_str());
        ++clock_tries;
      }

      cand_windows.clear();
      base_windows.clear();
      for (int g = 0; g < args.groups; ++g) {
        cand_windows.push_back(time_window(w, 0, p, ws, burst));  // A
        base_windows.push_back(time_window(w, 1, p, ws, burst));  // B
        base_windows.push_back(time_window(w, 1, p, ws, burst));  // B
        cand_windows.push_back(time_window(w, 0, p, ws, burst));  // A
      }
      ca = sample_clock_mhz(args.pci.c_str());

      cand_pairs.clear();
      base_pairs.clear();
      for (int g = 0; g < args.groups; ++g) {
        cand_pairs.push_back(pair_pct(cand_windows[4 * g], cand_windows[4 * g + 3]));
        base_pairs.push_back(pair_pct(base_windows[4 * g + 1], base_windows[4 * g + 2]));
      }
      aa_cand = median_of(cand_pairs);
      aa_base = median_of(base_pairs);
      aa_measured = std::max(aa_cand, aa_base);

      double spread = 0.0;
      bool cok = clock_ok(cb, ca, &spread);
      bool floor_ok = true;
      double min_win = 1e30;
      for (double v : cand_windows) min_win = std::min(min_win, v);
      for (double v : base_windows) min_win = std::min(min_win, v);
      if (min_win < args.floor_ms) floor_ok = false;
      bool aa_ok = aa_measured <= args.aa_threshold;

      printf("  attempt %d: aa=%.4f%% (cand %.4f base %.4f) clock %.0f->%.0f "
             "spread=%.2f%% min_window=%.4f ms\n",
             attempt + 1, aa_measured, aa_cand, aa_base, cb, ca, spread, min_win);
      fflush(stdout);

      if (cok && floor_ok && aa_ok) {
        ok = true;
        break;
      }
      if (!aa_ok || !floor_ok) {
        burst *= 2;  // raise the shared burst, re-time both arms
        if (burst > (int)BURST_CAP) burst = (int)BURST_CAP;
      }
      if (!cok) {
        reason = "clock state invalid";
      } else if (!floor_ok) {
        reason = "window below floor";
      } else {
        reason = "A/A above threshold";
      }
      if (time(NULL) - wl_start > 180) {
        reason = "workload watchdog";
        break;
      }
    }

    cand_samples.clear();
    base_samples.clear();
    for (double v : cand_windows) cand_samples.push_back(v / burst);
    for (double v : base_windows) base_samples.push_back(v / burst);

    double cand_med = median_of(cand_samples);
    double base_med = median_of(base_samples);
    printf("  final: status=%s burst=%d cand_med=%.6f base_med=%.6f speedup=%.3f "
           "attempts=%d\n",
           ok ? "ok" : "fail", burst, cand_med, base_med,
           cand_med > 0 ? base_med / cand_med : 0.0, attempts);
    fflush(stdout);
    if (!ok) all_ok = false;

    fprintf(raw, "WORKLOAD %s %d %d %d\n", w.name.c_str(), w.T, w.D, w.C);
    fprintf(raw, "PATH %s %d %d\n", path_name(p), path_launches(p), 2);
    fprintf(raw, "BURST_MIN_CAND %d\n", min_cand);
    fprintf(raw, "BURST_MIN_BASE %d\n", min_base);
    fprintf(raw, "BURST %d\n", burst);
    fprintf(raw, "CLOCK_BEFORE %.3f\n", cb);
    fprintf(raw, "CLOCK_AFTER %.3f\n", ca);
    fprintf(raw, "ATTEMPTS %d\n", attempts);
    fprintf(raw, "CAND_WINDOWS");
    for (double v : cand_windows) fprintf(raw, " %.6f", v);
    fprintf(raw, "\nCAND_SAMPLES");
    for (double v : cand_samples) fprintf(raw, " %.9f", v);
    fprintf(raw, "\nBASE_WINDOWS");
    for (double v : base_windows) fprintf(raw, " %.6f", v);
    fprintf(raw, "\nBASE_SAMPLES");
    for (double v : base_samples) fprintf(raw, " %.9f", v);
    fprintf(raw, "\nAA_CAND_PCT %.6f\nAA_BASE_PCT %.6f\nAA_MEASURED_PCT %.6f\n",
            aa_cand, aa_base, aa_measured);
    fprintf(raw, "STATUS %s %s\n", ok ? "ok" : "fail",
            reason.empty() ? "-" : reason.c_str());
    fprintf(raw, "END\n");
    fflush(raw);

    // Free this workload's buffers before the next one.
    cudaFree(w.src);
    cudaFree(w.idx);
    cudaFree(w.out);
    w.src = nullptr;
    w.idx = nullptr;
    w.out = nullptr;
  }
  fclose(raw);
  return all_ok ? 0 : 3;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: runner <info|run|bench> ...\n");
    return 2;
  }
  if (strcmp(argv[1], "info") == 0) return mode_info();
  if (strcmp(argv[1], "run") == 0) return mode_run(argc, argv);
  if (strcmp(argv[1], "bench") == 0) return mode_bench(argc, argv);
  fprintf(stderr, "unknown mode: %s\n", argv[1]);
  return 2;
}
