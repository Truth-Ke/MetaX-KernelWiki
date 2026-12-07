# Standalone BF16 GEMM and RMSNorm backward

Run `bash build.sh /tmp/bf16-training.so` from this directory. The exported C
entry points use contiguous device buffers and the caller's CUDA stream.
Baseline selector 0 runs the candidate; 1 runs the control. Callers
synchronize the stream to check asynchronous errors.

GEMM takes row-major BF16 A[M,K], B[K,N] and C[M,N]. The control accumulates
one output per thread and the candidate holds a 2×2 output tile per thread.
Both zero-pad input tails in shared tiles, accumulate in FP32 and round to
BF16 once. Dimensions below 64 use the control.

RMSNorm backward takes BF16 x[T,H], dy[T,H] and weight[H]. Allocate BF16
dx[T,H], FP32 dw[H], FP32 reciprocal[T] and FP32 parts[ceil(T/128),H].
The first kernel uses FP32 sum-of-squares and weighted dot reductions.
The gradient for weight uses a fixed order across partial rows. With fewer
than eight row chunks, the candidate uses the control to avoid a merge launch. Epsilon is
1e-5, with BF16 rounding only at the dx store.

From the Wiki root, run the [round-10 replay entry point](../../../scripts/replay-round10.py)
with the library path and a results path. It uses PyTorch for reference tensors,
stream integration and timing. The measured implementation lives in the
cucc-built library.

```bash
export CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0
python3 scripts/replay-round10.py gemm /tmp/example.so /tmp/gemm.json
python3 scripts/replay-round10.py rms /tmp/example.so /tmp/rms.json
```
