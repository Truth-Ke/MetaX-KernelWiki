"""Reconstructed mcTriton lab: vector add + fp16 matmul on MACA C500.

Reconstruction of the missing `triton_lab.py` behind
sources/experiments/exp-c500-mctriton-vector-add-matmul.md.
Run on GPU 3 with CUDA_VISIBLE_DEVICES=3 MACA_VISIBLE_DEVICES=3.

Configuration notes:
  * vector add: N = 1<<20 fp32, BLOCK_SIZE = 1024 (exact 0.02330 ms match).
  * matmul: 256^3 fp16, BLOCK_M = BLOCK_N = BLOCK_K = 32, num_warps = 4.
    The page does not state num_stages.  The same tile gives the page's
    0.02022 ms median with num_stages=2 and the page's LLIR signature
    (2 mma calls + 1 declaration = 3 textual occurrences).  The build
    default (num_stages=3) gives a ~6% faster 0.01894-0.01920 ms, so both
    are measured below.
"""
import re
import torch
import triton
import triton.language as tl

print("triton", triton.__version__)
print("torch", torch.__version__)
print("device", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0))


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr,
                  M, N, K,
                  stride_am, stride_ak,
                  stride_bk, stride_bn,
                  stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c = acc.to(tl.float16)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, c)


def artifacts(kernel):
    print("ARTIFACT_KEYS", list(kernel.asm.keys()))
    ttgir = kernel.asm.get("ttgir", "")
    llir = kernel.asm.get("llir", "")
    mma_enc = [ln.strip() for ln in ttgir.splitlines() if "maca_mma" in ln]
    print("TTGIR_MACA_MMA_LINES", len(mma_enc))
    for ln in mma_enc[:4]:
        print("TTGIR:", ln)
    pat = "llvm.mxc.mma.f32.16x16x16f16"
    print("LLIR_MXC_MMA_OCCURRENCES", llir.count(pat))
    print("LLIR_MXC_MMA_CALLS", sum(1 for ln in llir.splitlines() if pat in ln and "declare" not in ln))
    for ln in llir.splitlines():
        if pat in ln:
            print("LLIR:", ln.strip())
    fat = kernel.asm.get("mcfatbin", b"")
    if isinstance(fat, bytes):
        print("MCFATBIN_PREFIX", repr(fat[:16]))


torch.manual_seed(0)

# ---------------- vector add, 1<<20 fp32 ----------------
N = 1 << 20
BLOCK_SIZE = 1024
x = torch.randn(N, device="cuda", dtype=torch.float32)
y = torch.randn(N, device="cuda", dtype=torch.float32)
out = torch.empty_like(x)
grid = (triton.cdiv(N, BLOCK_SIZE),)
add_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
torch.cuda.synchronize()
ref = x + y
print("VECADD max_abs_diff", (out - ref).abs().max().item())
add_med = triton.testing.do_bench(
    lambda: add_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE),
    return_mode="median")
add_mean = triton.testing.do_bench(
    lambda: add_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE),
    return_mode="mean")
print("VECADD median_ms %.5f mean_ms %.5f" % (add_med, add_mean))
add_k = add_kernel.warmup(x, y, out, N, BLOCK_SIZE=BLOCK_SIZE, grid=grid)
print("== VECADD ==")
artifacts(add_k)

# ---------------- 256^3 fp16 matmul ----------------
M = K = N = 256
BLOCK_M = BLOCK_N = BLOCK_K = 32
a = torch.randn((M, K), device="cuda", dtype=torch.float16)
b = torch.randn((K, N), device="cuda", dtype=torch.float16)
c = torch.empty((M, N), device="cuda", dtype=torch.float16)
grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)


def launch(ns=None):
    kw = {} if ns is None else {"num_stages": ns}
    return lambda: matmul_kernel[grid](a, b, c, M, N, K,
                                       a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                       c.stride(0), c.stride(1),
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, **kw)


launch(2)()
torch.cuda.synchronize()
ref = a @ b
diff = (c.float() - ref.float()).abs()
print("MATMUL c", c.dtype, tuple(c.shape))
print("MATMUL max_abs_err", diff.max().item())
print("MATMUL mean_abs_err", diff.mean().item())
print("MATMUL mean_abs_over_mean_ref", (diff.mean() / ref.float().abs().mean()).item())
print("MATMUL mean_rel_clamped_1e-3", (diff / ref.float().abs().clamp_min(1e-3)).mean().item())
torch.testing.assert_close(c, ref, rtol=2e-2, atol=2e-2)
print("MATMUL CORRECTNESS: PASS")
mat_med2 = triton.testing.do_bench(launch(2), return_mode="median")
mat_mean2 = triton.testing.do_bench(launch(2), return_mode="mean")
mat_med_def = triton.testing.do_bench(launch(None), return_mode="median")
mat_mean_def = triton.testing.do_bench(launch(None), return_mode="mean")
print("MATMUL median_ms ns=2 %.5f mean_ms ns=2 %.5f | default(ns=3) median_ms %.5f mean_ms %.5f"
      % (mat_med2, mat_mean2, mat_med_def, mat_mean_def))
mat_k = matmul_kernel.warmup(a, b, c, M, N, K,
                             a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                             c.stride(0), c.stride(1),
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                             grid=grid, num_stages=2)
print("== MATMUL (num_stages=2) ==")
artifacts(mat_k)
print("ALL_DONE")
