import os, time, statistics
import torch
import tilelang
import tilelang.language as T

M = N = K = 512

@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M=64, block_N=64, block_K=64,
           dtype="bfloat16", accum_dtype="float", threads=128, num_stages=2):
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
            T.clear(C_l)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, k * block_K], A_s)
                T.copy(B[k * block_K, bx * block_N], B_s)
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
print("c dtype", c.dtype, "shape", tuple(c.shape))
print("max_abs_err", diff.max().item(), "mean_abs_err", diff.mean().item())
rel = diff.max().item() / ref.float().abs().max().item()
print("max_rel_err", rel)
torch.testing.assert_close(c, ref, rtol=2e-2, atol=2e-2)
print("CORRECTNESS: PASS")

# benchmark median latency with CUDA events
for _ in range(20):
    c = kernel(a, b)
torch.cuda.synchronize()
times = []
for _ in range(100):
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    c = kernel(a, b)
    ev1.record()
    torch.cuda.synchronize()
    times.append(ev0.elapsed_time(ev1))
med = statistics.median(times)
print("median latency: %.4f ms (min %.4f, mean %.4f)" % (med, min(times), statistics.mean(times)))
flops = 2 * M * N * K
print("TFLOPS: %.3f" % (flops / (med * 1e-3) / 1e12))

# torch reference timing
for _ in range(20):
    ref = a @ b
torch.cuda.synchronize()
tt = []
for _ in range(100):
    ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record(); ref = a @ b; ev1.record(); torch.cuda.synchronize()
    tt.append(ev0.elapsed_time(ev1))
tmed = statistics.median(tt)
print("torch.matmul median latency: %.4f ms, TFLOPS: %.3f" % (tmed, flops / (tmed * 1e-3) / 1e12))
print("speedup vs torch: %.3fx" % (tmed / med))

print("=== kernel source (first 120 lines) ===")
src = kernel.get_kernel_source()
print("\n".join(src.splitlines()[:120]))
