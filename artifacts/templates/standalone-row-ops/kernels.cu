#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

constexpr int threads = 128;
constexpr int items_per_lane = 8;

template <bool maximum>
__device__ float reduce(float value, float* scratch) {
    int lane = threadIdx.x;
    scratch[lane] = value;
    __syncthreads();
    for (int step = threads / 2; step > 0; step /= 2) {
        if (lane < step)
            scratch[lane] = maximum ? fmaxf(scratch[lane], scratch[lane + step])
                                    : scratch[lane] + scratch[lane + step];
        __syncthreads();
    }
    float result = scratch[0];
    __syncthreads();
    return result;
}

__global__ void softmax_scalar(const float* x, const uint8_t* keep, float* y,
                               int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    x += row * cols;
    y += row * cols;
    keep += row * cols;
    float peak = -INFINITY;
    for (int j = 0; j < cols; ++j)
        if (keep[j]) peak = fmaxf(peak, x[j]);
    float sum = 0;
    for (int j = 0; j < cols; ++j) {
        y[j] = keep[j] ? expf(x[j] - peak) : 0;
        sum += y[j];
    }
    for (int j = 0; j < cols; ++j) y[j] /= sum;
}

__global__ void softmax_block(const float* x, const uint8_t* keep, float* y, int cols) {
    __shared__ float partial[threads];
    int lane = threadIdx.x;
    x += blockIdx.x * cols;
    y += blockIdx.x * cols;
    keep += blockIdx.x * cols;
    float local = -INFINITY;
    for (int j = lane; j < cols; j += threads)
        if (keep[j]) local = fmaxf(local, x[j]);
    float peak = reduce<true>(local, partial);
    local = 0;
    for (int j = lane; j < cols; j += threads)
        local += keep[j] ? expf(x[j] - peak) : 0;
    float inverse = 1.0f / reduce<false>(local, partial);
    for (int j = lane; j < cols; j += threads)
        y[j] = keep[j] ? expf(x[j] - peak) * inverse : 0;
}

__global__ void product_scalar(const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    x += row * cols;
    y += row * cols;
    float prefix = 1;
    for (int j = 0; j < cols; ++j) {
        prefix *= x[j];
        y[j] = prefix;
    }
}

__global__ void product_block(const float* x, float* y, int cols) {
    constexpr int chunk = threads * items_per_lane;
    __shared__ float totals[threads];
    __shared__ float input[chunk];
    __shared__ float output[chunk];
    int lane = threadIdx.x;
    x += blockIdx.x * cols;
    y += blockIdx.x * cols;
    float carry = 1;
    for (int base = 0; base < cols; base += chunk) {
        for (int i = lane; i < chunk; i += threads)
            input[i] = base + i < cols ? x[base + i] : 1;
        __syncthreads();
        float local[items_per_lane];
        float product = 1;
        for (int i = 0; i < items_per_lane; ++i) {
            product *= input[lane * items_per_lane + i];
            local[i] = product;
        }
        totals[lane] = product;
        __syncthreads();
        for (int step = 1; step < threads; step *= 2) {
            float previous = lane >= step ? totals[lane - step] : 1;
            __syncthreads();
            totals[lane] *= previous;
            __syncthreads();
        }
        float start = carry * (lane > 0 ? totals[lane - 1] : 1);
        carry *= totals[threads - 1];
        for (int i = 0; i < items_per_lane; ++i)
            output[lane * items_per_lane + i] = start * local[i];
        __syncthreads();
        for (int i = lane; i < chunk && base + i < cols; i += threads)
            y[base + i] = output[i];
        __syncthreads();
    }
}

extern "C" int row_softmax(const float* x, const uint8_t* mask, float* y, int rows, int cols,
                            int baseline, cudaStream_t stream) {
    if (baseline || cols <= 128)
        softmax_scalar<<<(rows + threads - 1) / threads, threads, 0, stream>>>
            (x, mask, y, rows, cols);
    else
        softmax_block<<<rows, threads, 0, stream>>>(x, mask, y, cols);
    return cudaGetLastError();
}

extern "C" int row_cumprod(const float* x, float* y, int rows, int cols,
                            int baseline, cudaStream_t stream) {
    if (baseline || cols <= 128)
        product_scalar<<<(rows + threads - 1) / threads, threads, 0, stream>>>
            (x, y, rows, cols);
    else
        product_block<<<rows, threads, 0, stream>>>(x, y, cols);
    return cudaGetLastError();
}
