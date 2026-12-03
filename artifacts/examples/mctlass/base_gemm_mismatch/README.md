# mcTlass Base device::Gemm lab (negative result)

Compiled with `mxcc -x maca -std=c++17 -O0 -I/opt/maca/include`.

- Shape M=N=K=256, half A/B/C, FP32 accumulate.
- `can_implement` returned 0; launch returned 0; kernel executed.
- C[0,0] matched the CPU reference; C[1,1] and other elements did not
  (max_abs 0.0554, rmse 0.0173), consistent with an incomplete generic
  specialization or 32/64-lane mapping issue.
- At `-O2/-O3` the `Gemm` constructor segfaulted in this environment; `-O0`
  was required to get past construction.

This is a negative lab, not a reference implementation. Use MCTlassEx
(`api-mctlass-ex-scaled-gemm`) or a consumer-vetted kernel.

`gemm_256.cu`, `compile.log` and `results.txt` are the source and raw outputs
from the reproduction on C500 card 2. The program exits 4 because its own
`max_rel < 0.02` check fails; `can_implement` and the launch both returned 0.
The reproduction observed `max_abs=0.0554119`, `rmse=0.0173312`,
`C[0,0] diff=0.000001`, `C[1,1] diff=-0.019606`.
