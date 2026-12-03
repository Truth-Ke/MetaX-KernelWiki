import os, time, statistics
import torch
import tilelang
import tilelang.language as T

M = N = K = 512

@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M=64, block_N=64, block_K=64,
           dtype="bfloat16", accum_dtype="float", threads=128):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), dtype)
            B_s = T.alloc_shared((block_K, block_N), dtype)
            C_l = T.alloc_fragment((block_M, block_N), accum_dtype)
            bar = T.alloc_maca_barrier(2)
            T.clear(C_l)
            for k in T.serial(T.ceildiv(K, block_K)):
                T.maca_async_copy(A[by * block_M, k * block_K], A_s, bar[0])
                T.maca_async_copy(B[k * block_K, bx * block_N], B_s, bar[1])
                T.maca_barrier_arrive_and_wait(bar[0])
                T.maca_barrier_arrive_and_wait(bar[1])
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, C[by * block_M, bx * block_N])
    return main

torch.manual_seed(0)
a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
t0 = time.time()
kernel = matmul(M, N, K)
print("compile+jit wall time: %.2fs" % (time.time() - t0))
c = kernel(a, b)
ref = a @ b
diff = (c.float() - ref.float()).abs()
print("max_abs_err", diff.max().item(), "mean_abs_err", diff.mean().item())
torch.testing.assert_close(c, ref, rtol=2e-2, atol=2e-2)
print("CORRECTNESS: PASS")
for _ in range(20):
    c = kernel(a, b)
torch.cuda.synchronize()
times = []
for _ in range(100):
    ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record(); c = kernel(a, b); ev1.record(); torch.cuda.synchronize()
    times.append(ev0.elapsed_time(ev1))
med = statistics.median(times)
print("median latency: %.4f ms, TFLOPS %.3f" % (med, 2*M*N*K/(med*1e-3)/1e12))
src = kernel.get_kernel_source()
print("contains memcpy_async:", "memcpy_async" in src, "| contains barrier_arrive_and_wait:", "barrier_arrive_and_wait" in src)
for line in src.splitlines():
    if "memcpy_async" in line or "barrier_arrive_and_wait" in line:
        print("SRC:", line.strip())
