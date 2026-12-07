#include <cuda_runtime.h>
#include <cstdint>

__device__ float from_bf16(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

__device__ uint16_t to_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffff) > 0x7f800000) return (bits >> 16) | 0x40;
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

template <int outputs>
__global__ void gemm_tile(const uint16_t* a, const uint16_t* b, uint16_t* c,
                          int m, int n, int k) {
    constexpr int depth = 16;
    constexpr int tile = depth * outputs;
    __shared__ float left[tile][depth + 1];
    __shared__ float right[depth][tile];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * tile + ty;
    int col = blockIdx.x * tile + tx;
    float sum[outputs][outputs] = {};
    for (int base = 0; base < k; base += depth) {
        for (int i = 0; i < outputs; ++i) {
            int r = row + i * depth, j = col + i * depth;
            left[ty + i * depth][tx] = r < m && base + tx < k
                ? from_bf16(a[r * k + base + tx]) : 0;
            right[ty][tx + i * depth] = j < n && base + ty < k
                ? from_bf16(b[(base + ty) * n + j]) : 0;
        }
        __syncthreads();
        for (int q = 0; q < depth; ++q)
            for (int i = 0; i < outputs; ++i)
                for (int j = 0; j < outputs; ++j)
                    sum[i][j] = fmaf(left[ty + i * depth][q], right[q][tx + j * depth], sum[i][j]);
        __syncthreads();
    }
    for (int i = 0; i < outputs; ++i)
        for (int j = 0; j < outputs; ++j) {
            int r = row + i * depth, t = col + j * depth;
            if (r < m && t < n) c[r * n + t] = to_bf16(sum[i][j]);
        }
}

constexpr int threads = 128;
constexpr int row_chunk = 128;

__global__ void rms_dx(const uint16_t* x, const uint16_t* gy, const uint16_t* w,
                       uint16_t* dx, float* reciprocal, int h) {
    __shared__ float squares[threads], weighted[threads];
    int row = blockIdx.x, lane = threadIdx.x;
    int offset = row * h;
    float sq = 0, dot = 0;
    for (int j = lane; j < h; j += threads) {
        float value = from_bf16(x[offset + j]);
        float scaled_grad = from_bf16(gy[offset + j]) * from_bf16(w[j]);
        sq = fmaf(value, value, sq);
        dot = fmaf(scaled_grad, value, dot);
    }
    squares[lane] = sq;
    weighted[lane] = dot;
    __syncthreads();
    for (int step = threads / 2; step > 0; step /= 2) {
        if (lane < step) {
            squares[lane] += squares[lane + step];
            weighted[lane] += weighted[lane + step];
        }
        __syncthreads();
    }
    float inverse = rsqrtf(squares[0] / h + 1.0e-5f);
    float factor = weighted[0] * inverse * inverse * inverse / h;
    if (lane == 0) reciprocal[row] = inverse;
    for (int j = lane; j < h; j += threads) {
        float scaled_grad = from_bf16(gy[offset + j]) * from_bf16(w[j]);
        dx[offset + j] = to_bf16(fmaf(-from_bf16(x[offset + j]), factor, scaled_grad * inverse));
    }
}

template <bool partial>
__global__ void rms_dw(const uint16_t* x, const uint16_t* gy, const float* inverse,
                       float* out, int rows, int h) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= h) return;
    int begin = partial ? blockIdx.y * row_chunk : 0;
    int end = partial && begin + row_chunk < rows ? begin + row_chunk : rows;
    float value = 0;
    for (int row = begin; row < end; ++row) {
        int i = row * h + col;
        value = fmaf(from_bf16(x[i]) * from_bf16(gy[i]), inverse[row], value);
    }
    out[blockIdx.y * h + col] = value;
}

__global__ void rms_dw_merge(const float* parts, float* dw, int count, int h) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= h) return;
    float sum = 0;
    for (int i = 0; i < count; ++i) sum += parts[i * h + col];
    dw[col] = sum;
}

extern "C" int tiled_bf16_gemm(const uint16_t* a, const uint16_t* b, uint16_t* c,
                                int m, int n, int k, int baseline, cudaStream_t stream) {
    if (baseline || m < 64 || n < 64)
        gemm_tile<1><<<dim3((n+15)/16, (m+15)/16), dim3(16,16), 0, stream>>>(a, b, c, m, n, k);
    else
        gemm_tile<2><<<dim3((n+31)/32, (m+31)/32), dim3(16,16), 0, stream>>>(a, b, c, m, n, k);
    return cudaGetLastError();
}

extern "C" int rms_backward(const uint16_t* x, const uint16_t* gy, const uint16_t* w,
                             uint16_t* dx, float* dw, float* inverse, float* parts,
                             int rows, int h, int baseline, cudaStream_t stream) {
    rms_dx<<<rows, threads, 0, stream>>>(x, gy, w, dx, inverse, h);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    int grid = (h + threads - 1) / threads;
    int count = (rows + row_chunk - 1) / row_chunk;
    if (baseline || count < 8)
        rms_dw<false><<<grid, threads, 0, stream>>>(x, gy, inverse, dw, rows, h);
    else {
        rms_dw<true><<<dim3(grid, count), threads, 0, stream>>>(x, gy, inverse, parts, rows, h);
        error = cudaGetLastError();
        if (error != cudaSuccess) return error;
        rms_dw_merge<<<grid, threads, 0, stream>>>(parts, dw, count, h);
    }
    return cudaGetLastError();
}
