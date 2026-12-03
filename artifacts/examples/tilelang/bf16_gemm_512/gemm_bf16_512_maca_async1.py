import torch, tilelang
import tilelang.language as T
M=N=K=512
@tilelang.jit(out_idx=[-1])
def matmul(M,N,K,block_M=64,block_N=64,block_K=64,dtype="bfloat16",accum_dtype="float",threads=128):
    @T.prim_func
    def main(A: T.Tensor((M,K),dtype), B: T.Tensor((K,N),dtype), C: T.Tensor((M,N),dtype)):
        with T.Kernel(T.ceildiv(N,block_N), T.ceildiv(M,block_M), threads=threads) as (bx,by):
            A_s=T.alloc_shared((block_M,block_K),dtype)
            B_s=T.alloc_shared((block_K,block_N),dtype)
            C_l=T.alloc_fragment((block_M,block_N),accum_dtype)
            bar=T.alloc_maca_barrier()
            T.clear(C_l)
            for k in T.serial(T.ceildiv(K,block_K)):
                T.maca_async_copy(A[by*block_M,k*block_K], A_s, bar)
                T.maca_barrier_arrive_and_wait(bar)
                T.copy(B[k*block_K,bx*block_N], B_s)
                T.gemm(A_s,B_s,C_l)
            T.copy(C_l,C[by*block_M,bx*block_N])
    return main
torch.manual_seed(0)
a=torch.randn(M,K,device="cuda",dtype=torch.bfloat16); b=torch.randn(K,N,device="cuda",dtype=torch.bfloat16)
k=matmul(M,N,K); c=k(a,b); ref=a@b
print("max_abs_err",(c.float()-ref.float()).abs().max().item())
torch.testing.assert_close(c,ref,rtol=2e-2,atol=2e-2); print("CORRECTNESS: PASS")
src=k.get_kernel_source()
print("memcpy_async:", "memcpy_async" in src)
