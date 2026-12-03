# TileLang-MACA BF16 GEMM 512^3

Scripts used for `sources/experiments/exp-c500-tilelang-bf16-gemm.md`.
Run on C500 with installed TileLang `0.1.9+maca`, MACA 3.8.2.6,
torch `2.10.0+metax3.8.2.2`.

## Files

- `gemm_bf16_512.py` — M=N=K=512, BF16, blocks 64/64/64, 128 threads,
  `T.Pipelined(num_stages=2)`. Emits 0 `memcpy_async` and 2
  `__builtin_mxc_mma_16x16x16bf16`.
- `gemm_bf16_512_maca_async.py` — two-barrier `alloc_maca_barrier(2)` variant;
  deterministically crashes with SIGFPE during `LegalizeVectorizedLoop`.
- `gemm_bf16_512_maca_async1.py` — single-barrier variant; passes and emits
  one `memcpy_async`.
- `run_bf16.log`, `run_async.log`, `run_async1.log` — original run logs.

## Reproduced result (cold cache)

`compile+JIT 4.86 s; max_abs 0.125; median 0.0387 ms; 6.944 TFLOPS;
torch 0.0223 ms / 12.053 TFLOPS; 0.576x`. The page's 5.11 s is the original
cold-cache capture; warm-cache runs take ~1.7 s and are not comparable.

## Limits

One shape, one wheel, one host. The `max_rel_err` printed by the script is
`max_abs / max|ref|`, not a per-element maximum relative error.
