// attention_decode_gqa on MetaX C500 (MACA 3.8.2.6, cucc 1.0.0)
//
// Operator: single-query (decode) grouped-query attention over a bf16 KV
// cache with fp32 softmax/accumulation and one bf16 RNE output rounding.
//
//   hkv   = hq / (Hq/Hkv)
//   score = dot(float(q[hq,:]), float(k[s,hkv,:])) / sqrt(D)
//   m     = max_s score; p = exp(score - m); denom = sum_s p
//   out[hq,d] = bf16_rne( sum_s (p/denom) * float(v[s,hkv,d]) )
//
// The binary contains:
//   * the simt-reference baseline (one block per query head, one thread per
//     output element, scalar bf16 loads, online fp32 softmax),
//   * the grouped split-KV candidate (one block per (kv_head, split), all
//     G=Hq/Hkv query heads of that kv head per block, 16-byte vector loads
//     and 8/16-lane warp dots, online fp32 softmax, partial (m,l,acc) merge),
//   * a check harness that reads raw bf16 files and writes the raw output
//     plus invariant flags (the numpy float64 reference lives in
//     scripts/correctness.py, never here),
//   * a benchmark runner that times both arms with device events in ABBA
//     groups, one shared burst per workload, and a file-based handshake with
//     scripts/bench.py so the XCORE clock is sampled while the GPU is warm.
//
// bf16 is decoded by bit manipulation on the raw 16-bit payload
// (payload << 16 is the exact float32 representation for finite values);
// __bfloat162ushort is absent from the cu-bridge header, so raw payloads are
// never extracted with that intrinsic.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

typedef __nv_bfloat16 bf16;

// ---------------------------------------------------------------------------
// bf16 helpers (device)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf2f_lo(uint32_t w) {
  return __uint_as_float(w << 16);
}
__device__ __forceinline__ float bf2f_hi(uint32_t w) {
  return __uint_as_float(w & 0xffff0000u);
}
__device__ __forceinline__ float bf2f_scalar(bf16 x) {
  return __bfloat162float(x);
}

// ---------------------------------------------------------------------------
// Block-wide reductions over D threads (D = 64 or 128 => NW = 2 or 4 warps)
// ---------------------------------------------------------------------------

template <int G, int NW>
__device__ __forceinline__ void block_sum(float (&v)[G], float (*red)[4]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float x = v[g];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      x += __shfl_xor_sync(0xffffffffu, x, off);
    if (lane == 0) red[g][warp] = x;
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float x = red[g][0];
#pragma unroll
    for (int w = 1; w < NW; ++w) x += red[g][w];
    v[g] = x;
  }
  __syncthreads();
}

template <int G, int NW>
__device__ __forceinline__ void block_max(float (&v)[G], float (*red)[4]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float x = v[g];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    if (lane == 0) red[g][warp] = x;
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float x = red[g][0];
#pragma unroll
    for (int w = 1; w < NW; ++w) x = fmaxf(x, red[g][w]);
    v[g] = x;
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// Baseline: scalar simt-reference. One block per query head, one thread per
// output element (hq, d). Scores are computed by the same threads with scalar
// bf16 loads; online fp32 max/exp/sum; fp32 V accumulation. Deliberately weak
// and labeled simt-reference.
// ---------------------------------------------------------------------------

constexpr int TS = 128;  // rows per tile

template <int D>
__global__ void baseline_kernel(const bf16* __restrict__ q,
                                const bf16* __restrict__ k,
                                const bf16* __restrict__ v,
                                bf16* __restrict__ out, int S, int Hkv, int G,
                                float scale) {
  constexpr int NW = D / 32;
  const int hq = blockIdx.x;
  const int hkv = hq / G;
  const int tid = threadIdx.x;
  __shared__ float qs[D];
  __shared__ float sc[TS];
  __shared__ float red[1][4];

  qs[tid] = bf2f_scalar(q[(size_t)hq * D + tid]);
  __syncthreads();

  float acc = 0.f;
  float m = -INFINITY;
  float l = 0.f;

  for (int base = 0; base < S; base += TS) {
    const int rows = min(TS, S - base);
    for (int r = tid; r < rows; r += D) {
      const bf16* krow = k + ((size_t)(base + r) * Hkv + hkv) * D;
      float dot = 0.f;
      for (int j = 0; j < D; ++j)
        dot = fmaf(qs[j], bf2f_scalar(krow[j]), dot);
      sc[r] = dot * scale;
    }
    __syncthreads();

    float tmax = -INFINITY;
    for (int r = tid; r < rows; r += D) tmax = fmaxf(tmax, sc[r]);
    {
      float one[1];
      one[0] = tmax;
      block_max<1, NW>(one, red);
      tmax = one[0];
    }

    const float mn = fmaxf(m, tmax);
    const float alpha = expf(m - mn);
    float tsum = 0.f;
    for (int r = tid; r < rows; r += D) {
      const float p = expf(sc[r] - mn);
      sc[r] = p;
      tsum += p;
    }
    {
      float one[1];
      one[0] = tsum;
      block_sum<1, NW>(one, red);
      tsum = one[0];
    }

    acc *= alpha;
    l = l * alpha + tsum;
    for (int r = 0; r < rows; ++r) {
      const float p = sc[r];
      acc = fmaf(p,
                 bf2f_scalar(v[((size_t)(base + r) * Hkv + hkv) * D + tid]),
                 acc);
    }
    m = mn;
    __syncthreads();
  }
  out[(size_t)hq * D + tid] = __float2bfloat16_rn(acc / l);
}

// ---------------------------------------------------------------------------
// Candidate: grouped split-KV flash decode. One block per (kv_head, split).
// The block computes all G = Hq/Hkv query heads sharing that kv head, so K/V
// are read once. Score rows are produced by 8/16-lane warp groups with a
// single 16-byte load per lane; softmax and V accumulation are per-d in
// registers; partials go to a float workspace for the combine kernel. With
// n_splits == 1 the block writes the bf16 output directly.
// ---------------------------------------------------------------------------

template <int D, int G, bool HEAD_MAJOR>
__global__ void decode_split_kernel(const bf16* __restrict__ q,
                                    const bf16* __restrict__ k,
                                    const bf16* __restrict__ v,
                                    float* __restrict__ ws,
                                    bf16* __restrict__ out, int S, int Hkv,
                                    int group_size, int n_splits, int chunk_len,
                                    float scale, int gqa_mode, int v_mode) {
  constexpr int LANES = D / 8;   // 16 (D=128) or 8 (D=64) lanes per row
  constexpr int RPI = 32 / LANES;  // rows per warp per iteration: 2 or 4
  constexpr int NW = D / 32;       // warps per block: 4 or 2

  // HEAD_MAJOR: one query head per block (blockIdx.y = hq), used for tiny S
  // where the per-block critical path dominates. Grouped: one kv head per
  // block (blockIdx.y = hkv) and all G query heads of that kv head.
  int hkv;
  int hq0 = 0;
  if (HEAD_MAJOR) {
    hq0 = blockIdx.y;
    hkv = gqa_mode ? (hq0 % Hkv) : (hq0 / group_size);
  } else {
    hkv = blockIdx.y;
  }
  const int split = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int lrow = lane % LANES;  // lane position inside its row group
  const int slot = lane / LANES;  // which row this lane group owns

  __shared__ float qs[G][D];
  __shared__ float sc[G][TS];
  __shared__ float red[G][4];

  for (int i = tid; i < G * D; i += D) {
    const int g = i / D;
    const int d = i % D;
    const int hq = HEAD_MAJOR ? hq0
                              : (gqa_mode ? (g * Hkv + hkv) : (hkv * G + g));
    qs[g][d] = bf2f_scalar(q[(size_t)hq * D + d]);
  }
  __syncthreads();

  float qv[G][8];
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[g][i] = qs[g][lrow * 8 + i];

  float acc[G], m[G], l[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    acc[g] = 0.f;
    m[g] = -INFINITY;
    l[g] = 0.f;
  }

  const int start = split * chunk_len;
  const int end = min(S, start + chunk_len);

  for (int t0 = start; t0 < end; t0 += TS) {
    // Previous tile's p[] in sc[] is dead before this tile's score writes.
    __syncthreads();
    const int rows = min(TS, end - t0);
    const int iters = (rows + NW * RPI - 1) / (NW * RPI);

    for (int it = 0; it < iters; ++it) {
      const int r = it * (NW * RPI) + warp * RPI + slot;
      uint4 kv4;
      kv4.x = kv4.y = kv4.z = kv4.w = 0u;
      if (r < rows) {
        const uint4* kp = reinterpret_cast<const uint4*>(
            k + ((size_t)(t0 + r) * Hkv + hkv) * D + lrow * 8);
        kv4 = *kp;
      }
      float e[8];
      e[0] = bf2f_lo(kv4.x);
      e[1] = bf2f_hi(kv4.x);
      e[2] = bf2f_lo(kv4.y);
      e[3] = bf2f_hi(kv4.y);
      e[4] = bf2f_lo(kv4.z);
      e[5] = bf2f_hi(kv4.z);
      e[6] = bf2f_lo(kv4.w);
      e[7] = bf2f_hi(kv4.w);
#pragma unroll
      for (int g = 0; g < G; ++g) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(qv[g][i], e[i], s);
#pragma unroll
        for (int off = LANES / 2; off > 0; off >>= 1)
          s += __shfl_xor_sync(0xffffffffu, s, off, LANES);
        if (lrow == 0 && r < rows) sc[g][r] = s * scale;
      }
    }
    __syncthreads();

    // Tile max, online update, tile sum, then V accumulation.
    float tmax[G];
#pragma unroll
    for (int g = 0; g < G; ++g) tmax[g] = -INFINITY;
    for (int r = tid; r < rows; r += D) {
#pragma unroll
      for (int g = 0; g < G; ++g) tmax[g] = fmaxf(tmax[g], sc[g][r]);
    }
    block_max<G, NW>(tmax, red);

    float mnew[G], alpha[G], psum[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      mnew[g] = fmaxf(m[g], tmax[g]);
      alpha[g] = expf(m[g] - mnew[g]);
      psum[g] = 0.f;
    }
    for (int r = tid; r < rows; r += D) {
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const float p = expf(sc[g][r] - mnew[g]);
        sc[g][r] = p;
        psum[g] += p;
      }
    }
    block_sum<G, NW>(psum, red);

#pragma unroll
    for (int g = 0; g < G; ++g) {
      acc[g] *= alpha[g];
      l[g] = l[g] * alpha[g] + psum[g];
      m[g] = mnew[g];
    }

    if (v_mode) {
      // Eight rows in flight: the per-row 2-byte loads are independent and a
      // serial loop exposes their latency (measured ~20-50 us on main). The
      // batch keeps G*8 FMAs per step and hides the global-load latency.
      const bf16* vbase = v + ((size_t)t0 * Hkv + hkv) * D + tid;
      const size_t stride = (size_t)Hkv * D;
      int r = 0;
      for (; r + 7 < rows; r += 8) {
        const float v0 = bf2f_scalar(vbase[(size_t)(r + 0) * stride]);
        const float v1 = bf2f_scalar(vbase[(size_t)(r + 1) * stride]);
        const float v2 = bf2f_scalar(vbase[(size_t)(r + 2) * stride]);
        const float v3 = bf2f_scalar(vbase[(size_t)(r + 3) * stride]);
        const float v4 = bf2f_scalar(vbase[(size_t)(r + 4) * stride]);
        const float v5 = bf2f_scalar(vbase[(size_t)(r + 5) * stride]);
        const float v6 = bf2f_scalar(vbase[(size_t)(r + 6) * stride]);
        const float v7 = bf2f_scalar(vbase[(size_t)(r + 7) * stride]);
#pragma unroll
        for (int g = 0; g < G; ++g) {
          acc[g] = fmaf(sc[g][r + 0], v0, acc[g]);
          acc[g] = fmaf(sc[g][r + 1], v1, acc[g]);
          acc[g] = fmaf(sc[g][r + 2], v2, acc[g]);
          acc[g] = fmaf(sc[g][r + 3], v3, acc[g]);
          acc[g] = fmaf(sc[g][r + 4], v4, acc[g]);
          acc[g] = fmaf(sc[g][r + 5], v5, acc[g]);
          acc[g] = fmaf(sc[g][r + 6], v6, acc[g]);
          acc[g] = fmaf(sc[g][r + 7], v7, acc[g]);
        }
      }
      for (; r < rows; ++r) {
        const float vf = bf2f_scalar(vbase[(size_t)r * stride]);
#pragma unroll
        for (int g = 0; g < G; ++g) acc[g] = fmaf(sc[g][r], vf, acc[g]);
      }
    }
  }

#pragma unroll
  for (int g = 0; g < G; ++g) {
    const int hq = HEAD_MAJOR ? hq0
                              : (gqa_mode ? (g * Hkv + hkv) : (hkv * G + g));
    if (n_splits == 1) {
      out[(size_t)hq * D + tid] = __float2bfloat16_rn(acc[g] / l[g]);
    } else {
      float* base = ws + ((size_t)hq * n_splits + split) * (D + 2);
      base[0] = m[g];
      base[1] = l[g];
      base[2 + tid] = acc[g];
    }
  }
}

template <int D>
__global__ void combine_kernel(const float* __restrict__ ws,
                               bf16* __restrict__ out, int n_splits) {
  const int hq = blockIdx.x;
  const int d = threadIdx.x;
  const float* base = ws + (size_t)hq * n_splits * (D + 2);
  float mmax = -INFINITY;
  for (int i = 0; i < n_splits; ++i)
    mmax = fmaxf(mmax, base[(size_t)i * (D + 2)]);
  float lsum = 0.f, acc = 0.f;
  for (int i = 0; i < n_splits; ++i) {
    const float w = expf(base[(size_t)i * (D + 2)] - mmax);
    lsum += w * base[(size_t)i * (D + 2) + 1];
    acc += w * base[(size_t)i * (D + 2) + 2 + d];
  }
  out[(size_t)hq * D + d] = __float2bfloat16_rn(acc / lsum);
}

__global__ void fill_kernel(bf16* p, size_t n, unsigned seed) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) {
    unsigned x = (unsigned)(i * 1664525u) + seed * 1013904223u;
    x = x * 1664525u + 1013904223u;
    const float f = ((float)(x >> 8) / 8388608.0f) - 1.0f;  // [-1, 1)
    p[i] = __float2bfloat16_rn(f);
  }
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

static const int MAX_SPLITS = 128;

enum Variant {
  V_BASELINE = 0,
  V_CANDIDATE = 1,
  V_NEG_SCALE = 2,
  V_NEG_GQA = 3,
  V_NEG_VZERO = 4,
};

struct Params {
  int S;
  int Hq;
  int Hkv;
  int D;
};

static int parse_variant(const char* s) {
  if (!strcmp(s, "baseline") || !strcmp(s, "simt_reference")) return V_BASELINE;
  if (!strcmp(s, "candidate") || !strcmp(s, "grouped_splitkv"))
    return V_CANDIDATE;
  if (!strcmp(s, "neg_scale")) return V_NEG_SCALE;
  if (!strcmp(s, "neg_gqa")) return V_NEG_GQA;
  if (!strcmp(s, "neg_vzero")) return V_NEG_VZERO;
  return -1;
}

static const char* variant_name(int v) {
  switch (v) {
    case V_BASELINE: return "simt_reference";
    case V_CANDIDATE: return "grouped_splitkv";
    case V_NEG_SCALE: return "neg_scale";
    case V_NEG_GQA: return "neg_gqa";
    case V_NEG_VZERO: return "neg_vzero";
  }
  return "?";
}

static int choose_splits(int S, int D) {
  // Target a short chunk per split so each block's serial score/V chains are
  // short and the grid fills the 104 C500 APs. Measured on C500: 64-row
  // chunks win for D=128 (fewer per-block prologues); D=64 blocks are only
  // 2 warps, so 32-row chunks with twice the grid win there.
  const int chunk = (D == 64) ? 32 : 64;
  const int cap = (D == 64) ? 128 : 64;
  int ns = (S + chunk - 1) / chunk;
  if (ns < 1) ns = 1;
  if (ns > cap) ns = cap;
  return ns;
}

static bool candidate_path_ok(const Params& p) {
  return (p.D == 64 || p.D == 128) && (p.Hq % p.Hkv == 0) && p.Hq > 0;
}

// The grouped kernel is specialized for G = Hq/Hkv = 4; other ratios and
// tiny sequences use the head-major single-head instantiation, which is
// general but reads K/V once per query head.
static bool use_grouped_kernel(const Params& p) {
  return (p.Hq / p.Hkv) == 4 && p.S > 64;
}

struct ArmInfo {
  bool cand_is_baseline;
  int gqa_mode;
  int v_mode;
  float scale;
  int n_splits;
  int candidate_launches;
};

static ArmInfo arm_info(const Params& p, int variant) {
  ArmInfo a;
  a.cand_is_baseline = (variant == V_BASELINE);
  a.gqa_mode = (variant == V_NEG_GQA) ? 1 : 0;
  a.v_mode = (variant == V_NEG_VZERO) ? 0 : 1;
  a.scale = (variant == V_NEG_SCALE) ? 1.0f
                                     : 1.0f / sqrtf((float)p.D);
  a.n_splits = choose_splits(p.S, p.D);
  if (a.cand_is_baseline || !candidate_path_ok(p)) {
    a.n_splits = 1;
    a.candidate_launches = 1;
  } else {
    a.candidate_launches = (a.n_splits > 1) ? 2 : 1;
  }
  return a;
}

template <int D>
static void launch_baseline(const Params& p, const bf16* dq, const bf16* dk,
                            const bf16* dv, bf16* dout, float scale) {
  const int G = p.Hq / p.Hkv;
  baseline_kernel<D><<<p.Hq, D>>>(dq, dk, dv, dout, p.S, p.Hkv, G, scale);
}

template <int D>
static void launch_candidate(const Params& p, const bf16* dq, const bf16* dk,
                             const bf16* dv, float* ws, bf16* dout,
                             const ArmInfo& a) {
  const int group_size = p.Hq / p.Hkv;
  const int chunk = (p.S + a.n_splits - 1) / a.n_splits;
  if (use_grouped_kernel(p)) {
    decode_split_kernel<D, 4, false><<<dim3(a.n_splits, p.Hkv), D>>>(
        dq, dk, dv, ws, dout, p.S, p.Hkv, group_size, a.n_splits, chunk,
        a.scale, a.gqa_mode, a.v_mode);
  } else {
    decode_split_kernel<D, 1, true><<<dim3(a.n_splits, p.Hq), D>>>(
        dq, dk, dv, ws, dout, p.S, p.Hkv, group_size, a.n_splits, chunk,
        a.scale, a.gqa_mode, a.v_mode);
  }
  if (a.n_splits > 1)
    combine_kernel<D><<<p.Hq, D>>>(ws, dout, a.n_splits);
}

// arm: 0 = candidate variant, 1 = baseline.
template <int D>
static void launch_arm(const Params& p, const ArmInfo& a, int arm,
                       const bf16* dq, const bf16* dk, const bf16* dv, float* ws,
                       bf16* dout) {
  if (arm == 1) {
    launch_baseline<D>(p, dq, dk, dv, dout, 1.0f / sqrtf((float)p.D));
  } else if (a.cand_is_baseline) {
    launch_baseline<D>(p, dq, dk, dv, dout, a.scale);
  } else if (candidate_path_ok(p)) {
    launch_candidate<D>(p, dq, dk, dv, ws, dout, a);
  } else {
    launch_baseline<D>(p, dq, dk, dv, dout, a.scale);
  }
}

static void launch_arm_dispatch(const Params& p, const ArmInfo& a, int arm,
                                const bf16* dq, const bf16* dk, const bf16* dv,
                                float* ws, bf16* dout) {
  if (p.D == 128)
    launch_arm<128>(p, a, arm, dq, dk, dv, ws, dout);
  else
    launch_arm<64>(p, a, arm, dq, dk, dv, ws, dout);
}

static bool ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
    return false;
  }
  return true;
}

static double now_s() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool file_exists(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0;
}

static std::string read_text(const std::string& path) {
  std::string out;
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return out;
  char buf[4096];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
  fclose(f);
  return out;
}

static bool write_text_atomic(const std::string& path, const std::string& data) {
  const std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) return false;
  const size_t n = fwrite(data.data(), 1, data.size(), f);
  fclose(f);
  if (n != data.size()) return false;
  return rename(tmp.c_str(), path.c_str()) == 0;
}

static int json_int(const std::string& text, const char* key) {
  const std::string pat = std::string("\"") + key + "\"";
  size_t pos = text.find(pat);
  if (pos == std::string::npos) return -1;
  pos = text.find(':', pos);
  if (pos == std::string::npos) return -1;
  return (int)strtol(text.c_str() + pos + 1, nullptr, 10);
}

static std::string visibility_string() {
  const char* cuda = getenv("CUDA_VISIBLE_DEVICES");
  const char* maca = getenv("MACA_VISIBLE_DEVICES");
  if (cuda && *cuda) return std::string("CUDA_VISIBLE_DEVICES=") + cuda;
  if (maca && *maca) return std::string("MACA_VISIBLE_DEVICES=") + maca;
  return "unset";
}

static std::string runtime_pci_string() {
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return "unknown";
  char buf[64];
  snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", prop.pciDomainID,
           prop.pciBusID, prop.pciDeviceID, 0);
  return std::string(buf);
}

static bool read_bytes(const std::string& path, std::vector<char>& out,
                       size_t expect) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path.c_str());
    return false;
  }
  out.resize(expect);
  const size_t n = fread(out.data(), 1, expect, f);
  fclose(f);
  if (n != expect) {
    fprintf(stderr, "%s: expected %zu bytes, got %zu\n", path.c_str(), expect, n);
    return false;
  }
  return true;
}

static bool write_bytes(const std::string& path, const void* data, size_t n) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) return false;
  const size_t w = fwrite(data, 1, n, f);
  fclose(f);
  return w == n;
}

// ---------------------------------------------------------------------------
// check mode
// ---------------------------------------------------------------------------

struct Args {
  int S = 0, Hq = 0, Hkv = 0, D = 0;
  std::string variant;
  std::string q, k, v, out, report;
  std::string workload;
  std::string control;
  int groups = 6;
  double floor_ms = 2.0;
};

static bool parse_args(int argc, char** argv, Args& a) {
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&](std::string& dst) {
      if (i + 1 >= argc) return false;
      dst = argv[++i];
      return true;
    };
    auto nexti = [&](int& dst) {
      if (i + 1 >= argc) return false;
      dst = atoi(argv[++i]);
      return true;
    };
    if (k == "--S") { if (!nexti(a.S)) return false; }
    else if (k == "--Hq") { if (!nexti(a.Hq)) return false; }
    else if (k == "--Hkv") { if (!nexti(a.Hkv)) return false; }
    else if (k == "--D") { if (!nexti(a.D)) return false; }
    else if (k == "--groups") { if (!nexti(a.groups)) return false; }
    else if (k == "--floor-ms") {
      if (i + 1 >= argc) return false;
      a.floor_ms = atof(argv[++i]);
    }
    else if (k == "--variant") { if (!next(a.variant)) return false; }
    else if (k == "--q") { if (!next(a.q)) return false; }
    else if (k == "--k") { if (!next(a.k)) return false; }
    else if (k == "--v") { if (!next(a.v)) return false; }
    else if (k == "--out") { if (!next(a.out)) return false; }
    else if (k == "--report") { if (!next(a.report)) return false; }
    else if (k == "--workload") { if (!next(a.workload)) return false; }
    else if (k == "--control") { if (!next(a.control)) return false; }
    else {
      fprintf(stderr, "unknown argument: %s\n", k.c_str());
      return false;
    }
  }
  return true;
}

static int do_check(const Args& args) {
  const Params p{args.S, args.Hq, args.Hkv, args.D};
  if (p.S <= 0 || p.Hq <= 0 || p.Hkv <= 0 || p.D <= 0 || p.Hq % p.Hkv != 0) {
    fprintf(stderr, "invalid shape\n");
    return 2;
  }
  const int variant = parse_variant(args.variant.c_str());
  if (variant < 0) {
    fprintf(stderr, "unknown variant %s\n", args.variant.c_str());
    return 2;
  }
  if (variant != V_BASELINE && !candidate_path_ok(p)) {
    fprintf(stderr, "candidate variant unsupported for this shape\n");
    return 2;
  }
  const ArmInfo a = arm_info(p, variant);

  const size_t qn = (size_t)p.Hq * p.D;
  const size_t kn = (size_t)p.S * p.Hkv * p.D;
  const size_t on = (size_t)p.Hq * p.D;

  std::vector<char> hq_buf, hk_buf, hv_buf;
  if (!read_bytes(args.q, hq_buf, qn * 2)) return 3;
  if (!read_bytes(args.k, hk_buf, kn * 2)) return 3;
  if (!read_bytes(args.v, hv_buf, kn * 2)) return 3;

  bf16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr,
       *dout2 = nullptr;
  float* ws = nullptr;
  const size_t ws_n = (size_t)p.Hq * MAX_SPLITS * (p.D + 2);
  bool ok = true;
  ok &= ck(cudaMalloc(&dq, qn * 2), "malloc q");
  ok &= ck(cudaMalloc(&dk, kn * 2), "malloc k");
  ok &= ck(cudaMalloc(&dv, kn * 2), "malloc v");
  ok &= ck(cudaMalloc(&dout, on * 2), "malloc out");
  ok &= ck(cudaMalloc(&dout2, on * 2), "malloc out2");
  ok &= ck(cudaMalloc(&ws, ws_n * sizeof(float)), "malloc ws");
  if (!ok) return 3;
  ok &= ck(cudaMemcpy(dq, hq_buf.data(), qn * 2, cudaMemcpyHostToDevice), "copy q");
  ok &= ck(cudaMemcpy(dk, hk_buf.data(), kn * 2, cudaMemcpyHostToDevice), "copy k");
  ok &= ck(cudaMemcpy(dv, hv_buf.data(), kn * 2, cudaMemcpyHostToDevice), "copy v");
  if (!ok) return 3;

  for (int rep = 0; rep < 2; ++rep) {
    bf16* target = (rep == 0) ? dout : dout2;
    // Each call is a fresh sequence of kernel launches, exactly as the
    // operator would be called by a consumer.
    if (variant == V_BASELINE) {
      if (p.D == 128)
        launch_baseline<128>(p, dq, dk, dv, target, a.scale);
      else
        launch_baseline<64>(p, dq, dk, dv, target, a.scale);
    } else {
      if (p.D == 128)
        launch_candidate<128>(p, dq, dk, dv, ws, target, a);
      else
        launch_candidate<64>(p, dq, dk, dv, ws, target, a);
    }
    ok &= ck(cudaGetLastError(), "launch");
    ok &= ck(cudaDeviceSynchronize(), "sync");
    if (!ok) return 4;
  }

  std::vector<char> ho(on * 2), ho2(on * 2);
  std::vector<char> hq2(qn * 2), hk2(kn * 2), hv2(kn * 2);
  ok &= ck(cudaMemcpy(ho.data(), dout, on * 2, cudaMemcpyDeviceToHost), "read out");
  ok &= ck(cudaMemcpy(ho2.data(), dout2, on * 2, cudaMemcpyDeviceToHost), "read out2");
  ok &= ck(cudaMemcpy(hq2.data(), dq, qn * 2, cudaMemcpyDeviceToHost), "read q");
  ok &= ck(cudaMemcpy(hk2.data(), dk, kn * 2, cudaMemcpyDeviceToHost), "read k");
  ok &= ck(cudaMemcpy(hv2.data(), dv, kn * 2, cudaMemcpyDeviceToHost), "read v");
  if (!ok) return 4;

  const bool inputs_unchanged =
      memcmp(hq2.data(), hq_buf.data(), qn * 2) == 0 &&
      memcmp(hk2.data(), hk_buf.data(), kn * 2) == 0 &&
      memcmp(hv2.data(), hv_buf.data(), kn * 2) == 0;
  const bool repeat_bit_equal = memcmp(ho.data(), ho2.data(), on * 2) == 0;

  if (!write_bytes(args.out, ho.data(), on * 2)) {
    fprintf(stderr, "cannot write %s\n", args.out.c_str());
    return 3;
  }

  char report[2048];
  snprintf(report, sizeof(report),
           "{\n"
           "  \"variant\": \"%s\",\n"
           "  \"workload\": \"%s\",\n"
           "  \"S\": %d, \"Hq\": %d, \"Hkv\": %d, \"D\": %d,\n"
           "  \"candidate_path\": \"%s\",\n"
           "  \"n_splits\": %d,\n"
           "  \"kernel_launches\": %d,\n"
           "  \"inputs_unchanged\": %s,\n"
           "  \"repeat_bit_equal\": %s,\n"
           "  \"runtime_pci_bus_id\": \"%s\",\n"
           "  \"visibility\": \"%s\"\n"
           "}\n",
           variant_name(variant), args.workload.c_str(), p.S, p.Hq, p.Hkv, p.D,
           a.cand_is_baseline ? "baseline" : "decode_split", a.n_splits,
           a.candidate_launches, inputs_unchanged ? "true" : "false",
           repeat_bit_equal ? "true" : "false", runtime_pci_string().c_str(),
           visibility_string().c_str());
  if (!write_text_atomic(args.report, report)) {
    fprintf(stderr, "cannot write %s\n", args.report.c_str());
    return 3;
  }

  printf("check variant=%s S=%d Hq=%d Hkv=%d D=%d launches=%d "
         "inputs_unchanged=%d repeat_bit_equal=%d\n",
         variant_name(variant), p.S, p.Hq, p.Hkv, p.D, a.candidate_launches,
         (int)inputs_unchanged, (int)repeat_bit_equal);
  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
  cudaFree(dout2); cudaFree(ws);
  return (inputs_unchanged && repeat_bit_equal) ? 0 : 5;
}

// ---------------------------------------------------------------------------
// bench mode: ABBA windows, one shared burst per workload, file handshake with
// scripts/bench.py so kda.py clock samples happen while the GPU is warm.
// ---------------------------------------------------------------------------

static double time_window(const Params& p, const ArmInfo& a, int arm, int burst,
                          const bf16* dq, const bf16* dk, const bf16* dv,
                          float* ws, bf16* dout, cudaEvent_t e0,
                          cudaEvent_t e1) {
  // Untimed wake launch: the first launch after an idle gap can cost ~0.9 ms
  // and must not land in the timed region.
  launch_arm_dispatch(p, a, arm, dq, dk, dv, ws, dout);
  cudaEventRecord(e0);
  for (int i = 0; i < burst; ++i)
    launch_arm_dispatch(p, a, arm, dq, dk, dv, ws, dout);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, e0, e1);
  return (double)ms;
}

static int calibrate(const Params& p, const ArmInfo& a, int arm,
                     double floor_ms, const bf16* dq, const bf16* dk,
                     const bf16* dv, float* ws, bf16* dout, cudaEvent_t e0,
                     cudaEvent_t e1) {
  int burst = 1;
  while (true) {
    const double ms = time_window(p, a, arm, burst, dq, dk, dv, ws, dout, e0, e1);
    fprintf(stderr, "calibrate arm=%d burst=%d window_ms=%.4f\n", arm, burst, ms);
    if (ms >= floor_ms) return burst;
    if (burst >= (1 << 20)) return burst;
    burst *= 2;
  }
}

static void keeper_once(const Params& p, const ArmInfo& a, int burst,
                        const bf16* dq, const bf16* dk, const bf16* dv,
                        float* ws, bf16* dout) {
  for (int i = 0; i < burst; ++i)
    launch_arm_dispatch(p, a, 0, dq, dk, dv, ws, dout);
  cudaDeviceSynchronize();
}

static bool wait_file(const std::string& path, double timeout_s, const Params& p,
                      const ArmInfo& a, int keeper_burst, const bf16* dq,
                      const bf16* dk, const bf16* dv, float* ws, bf16* dout) {
  const double t0 = now_s();
  while (now_s() - t0 < timeout_s) {
    if (file_exists(path)) return true;
    keeper_once(p, a, keeper_burst, dq, dk, dv, ws, dout);
  }
  return false;
}

static std::string state_json(const char* state, const Params& p, int bc,
                              int bb, const char* extra = "") {
  char buf[512];
  snprintf(buf, sizeof(buf),
           "{\"state\":\"%s\",\"S\":%d,\"Hq\":%d,\"Hkv\":%d,\"D\":%d,"
           "\"burst_candidate_min\":%d,\"burst_baseline_min\":%d%s}\n",
           state, p.S, p.Hq, p.Hkv, p.D, bc, bb, extra);
  return std::string(buf);
}

static int do_bench(const Args& args) {
  const Params p{args.S, args.Hq, args.Hkv, args.D};
  if (p.S <= 0 || p.Hq <= 0 || p.Hkv <= 0 || p.D <= 0 || p.Hq % p.Hkv != 0) {
    fprintf(stderr, "invalid shape\n");
    return 2;
  }
  const int variant = parse_variant(args.variant.c_str());
  if (variant < 0) {
    fprintf(stderr, "unknown variant %s\n", args.variant.c_str());
    return 2;
  }
  if (!candidate_path_ok(p) && variant != V_BASELINE) {
    fprintf(stderr, "candidate variant unsupported for this shape\n");
    return 2;
  }
  const ArmInfo a = arm_info(p, variant);
  const std::string ctl = args.control;
  if (ctl.empty()) {
    fprintf(stderr, "--control is required\n");
    return 2;
  }

  const size_t qn = (size_t)p.Hq * p.D;
  const size_t kn = (size_t)p.S * p.Hkv * p.D;
  const size_t on = (size_t)p.Hq * p.D;
  const size_t ws_n = (size_t)p.Hq * MAX_SPLITS * (p.D + 2);

  bf16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
  float* ws = nullptr;
  bool ok = true;
  ok &= ck(cudaMalloc(&dq, qn * 2), "malloc q");
  ok &= ck(cudaMalloc(&dk, kn * 2), "malloc k");
  ok &= ck(cudaMalloc(&dv, kn * 2), "malloc v");
  ok &= ck(cudaMalloc(&dout, on * 2), "malloc out");
  ok &= ck(cudaMalloc(&ws, ws_n * sizeof(float)), "malloc ws");
  if (!ok) return 3;

  // Untimed initialization. Data content does not change the kernel's access
  // pattern; a deterministic pseudo-random fill avoids all-zero pathologies.
  fill_kernel<<<1024, 256>>>(dq, qn, 1u);
  fill_kernel<<<1024, 256>>>(dk, kn, 2u);
  fill_kernel<<<1024, 256>>>(dv, kn, 3u);
  ok &= ck(cudaGetLastError(), "fill");
  ok &= ck(cudaDeviceSynchronize(), "fill sync");
  if (!ok) return 3;

  cudaEvent_t e0, e1;
  ok &= ck(cudaEventCreate(&e0), "event");
  ok &= ck(cudaEventCreate(&e1), "event");
  if (!ok) return 3;

  // Warm both arms with the measured workload itself.
  for (int arm = 0; arm < 2; ++arm) {
    for (int w = 0; w < 2; ++w) {
      for (int i = 0; i < 32; ++i)
        launch_arm_dispatch(p, a, arm, dq, dk, dv, ws, dout);
      cudaDeviceSynchronize();
    }
  }

  write_text_atomic(ctl + "/state.json", state_json("warm", p, 0, 0));

  // The caller samples the clock while the keeper keeps the measured workload
  // running, then drops "calibrate".
  if (!wait_file(ctl + "/calibrate", 300.0, p, a, 8, dq, dk, dv, ws, dout)) {
    write_text_atomic(ctl + "/state.json", state_json("error", p, 0, 0,
                                                      ",\"error\":\"no-calibrate\""));
    return 4;
  }

  const int bc = calibrate(p, a, 0, args.floor_ms, dq, dk, dv, ws, dout, e0, e1);
  const int bb = calibrate(p, a, 1, args.floor_ms, dq, dk, dv, ws, dout, e0, e1);
  const int shared_guess = bc > bb ? bc : bb;
  write_text_atomic(ctl + "/state.json", state_json("calibrated", p, bc, bb));

  if (!wait_file(ctl + "/go.json", 240.0, p, a, shared_guess, dq, dk, dv, ws,
                 dout)) {
    write_text_atomic(ctl + "/state.json", state_json("error", p, bc, bb,
                                                      ",\"error\":\"no-go\""));
    return 4;
  }
  const int burst = json_int(read_text(ctl + "/go.json"), "burst");
  if (burst < shared_guess) {
    fprintf(stderr, "shared burst %d below max(per-arm minima) %d\n", burst,
            shared_guess);
    write_text_atomic(ctl + "/state.json",
                      state_json("error", p, bc, bb, ",\"error\":\"bad-burst\""));
    return 4;
  }

  const int ngroups = args.groups > 0 ? args.groups : 6;
  struct Group {
    double c_win[2];
    double c_call[2];
    double b_win[2];
    double b_call[2];
  };
  std::vector<Group> groups((size_t)ngroups);
  for (int g = 0; g < ngroups; ++g) {
    const int order[4] = {0, 1, 1, 0};  // A B B A
    for (int j = 0; j < 4; ++j) {
      const int arm = order[j];
      const double ms = time_window(p, a, arm, burst, dq, dk, dv, ws, dout, e0,
                                    e1);
      Group& gr = groups[(size_t)g];
      if (arm == 0) {
        const int idx = (j == 0) ? 0 : 1;
        gr.c_win[idx] = ms;
        gr.c_call[idx] = ms / (double)burst;
      } else {
        const int idx = (j == 1) ? 0 : 1;
        gr.b_win[idx] = ms;
        gr.b_call[idx] = ms / (double)burst;
      }
    }
  }

  // Report the measured windows and keep warming until the caller has taken
  // the post-window clock sample.
  std::string raw;
  {
    char buf[1024];
    snprintf(buf, sizeof(buf),
             "{\n  \"workload\": \"%s\",\n  \"variant\": \"%s\",\n"
             "  \"S\": %d, \"Hq\": %d, \"Hkv\": %d, \"D\": %d,\n"
             "  \"candidate_is_baseline\": %s,\n"
             "  \"n_splits\": %d,\n"
             "  \"candidate_launches\": %d,\n  \"baseline_launches\": 1,\n"
             "  \"burst\": %d,\n  \"burst_candidate_min\": %d,\n"
             "  \"burst_baseline_min\": %d,\n  \"floor_ms\": %.3f,\n"
             "  \"groups\": [\n",
             args.workload.c_str(), variant_name(variant), p.S, p.Hq, p.Hkv,
             p.D, a.cand_is_baseline ? "true" : "false", a.n_splits,
             a.candidate_launches, burst, bc, bb, args.floor_ms);
    raw += buf;
    for (int g = 0; g < ngroups; ++g) {
      const Group& gr = groups[(size_t)g];
      snprintf(buf, sizeof(buf),
               "    {\"candidate_window_ms\": [%.6f, %.6f], "
               "\"candidate_per_call_ms\": [%.6f, %.6f], "
               "\"baseline_window_ms\": [%.6f, %.6f], "
               "\"baseline_per_call_ms\": [%.6f, %.6f]}%s\n",
               gr.c_win[0], gr.c_win[1], gr.c_call[0], gr.c_call[1],
               gr.b_win[0], gr.b_win[1], gr.b_call[0], gr.b_call[1],
               (g + 1 < ngroups) ? "," : "");
      raw += buf;
    }
    snprintf(buf, sizeof(buf),
             "  ],\n  \"runtime_pci_bus_id\": \"%s\",\n"
             "  \"visibility\": \"%s\"\n}\n",
             runtime_pci_string().c_str(), visibility_string().c_str());
    raw += buf;
  }
  if (!write_text_atomic(args.out, raw)) {
    fprintf(stderr, "cannot write %s\n", args.out.c_str());
    return 3;
  }
  write_text_atomic(ctl + "/state.json", state_json("measured", p, bc, bb));

  if (!wait_file(ctl + "/exit", 240.0, p, a, burst, dq, dk, dv, ws, dout)) {
    return 4;
  }

  printf("bench workload=%s variant=%s burst=%d cand_min=%d base_min=%d "
         "launches=%d\n",
         args.workload.c_str(), variant_name(variant), burst, bc, bb,
         a.candidate_launches);
  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(ws);
  return 0;
}

// ---------------------------------------------------------------------------
// props mode (diagnose)
// ---------------------------------------------------------------------------

static int do_props() {
  int count = 0;
  if (!ck(cudaGetDeviceCount(&count), "device count")) return 3;
  cudaDeviceProp prop;
  if (!ck(cudaGetDeviceProperties(&prop, 0), "device props")) return 3;
  printf("{\n  \"device_count\": %d,\n  \"name\": \"%s\",\n"
         "  \"multi_processor_count\": %d,\n"
         "  \"warp_size\": %d,\n  \"max_threads_per_block\": %d,\n"
         "  \"shared_mem_per_block\": %lu,\n"
         "  \"shared_mem_per_mp\": %lu,\n  \"l2_cache_size\": %d,\n"
         "  \"runtime_pci_bus_id\": \"%s\",\n"
         "  \"visibility\": \"%s\"\n}\n",
         count, prop.name, prop.multiProcessorCount, prop.warpSize,
         prop.maxThreadsPerBlock, (unsigned long)prop.sharedMemPerBlock,
         (unsigned long)prop.sharedMemPerMultiprocessor, prop.l2CacheSize,
         runtime_pci_string().c_str(), visibility_string().c_str());
  return 0;
}

// ---------------------------------------------------------------------------

static void usage() {
  fprintf(stderr,
          "usage:\n"
          "  runner check --variant V --S n --Hq n --Hkv n --D n "
          "--q f --k f --v f --out f --report f [--workload name]\n"
          "  runner bench --variant V --S n --Hq n --Hkv n --D n "
          "--control dir --out f [--workload name] [--groups n] "
          "[--floor-ms f]\n"
          "  runner props\n");
}

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 2;
  }
  const std::string mode = argv[1];
  if (mode == "props") return do_props();
  Args args;
  if (!parse_args(argc, argv, args)) {
    usage();
    return 2;
  }
  if (mode == "check") return do_check(args);
  if (mode == "bench") return do_bench(args);
  usage();
  return 2;
}
