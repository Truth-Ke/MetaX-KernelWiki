# mcTriton vector add + 256^3 FP16 matmul

Reconstructed script for `sources/experiments/exp-c500-mctriton-vector-add-matmul.md`.
Run on C500 with installed `triton 3.6.0+metax3.8.2.2`, torch
`2.10.0+metax3.8.2.2`, MACA 3.8.2.6.

## Reproduction

- vector add, 1<<20 fp32, BLOCK_SIZE=1024: exact (max diff 0.0), median
  0.02330 ms.
- 256^3 fp16, 32x32x32 tiles, num_warps=4:
  - num_stages=2: median 0.01997–0.02022 ms (matches the page's 0.02022 ms in
    4/5 runs);
  - build default num_stages=3: median ~0.01894–0.01920 ms (~6% faster).
- TTGIR `#ttg.maca_mma versionMajor=2, versionMinor=0, warpsPerCTA=[2,2],
  elementsMNK=[1,1,4]`; LLIR has 3 textual `llvm.mxc.mma.f32.16x16x16f16`
  occurrences = 2 executable calls + 1 declaration.
- `max_abs` is seed-dependent: seed 0 gives 0.015625; a 100-seed sweep ranges
  0.0078125–0.0625, with 0.03125 in 25/100 seeds. The page's 0.03125 is a
  plausible one-ulp fp16 result, not a fixed-seed fingerprint. The page's
  `6e-7` corresponds to a clamped relative metric; the script prints
  `mean_abs/mean|ref| = 1.63e-7` and `mean_rel_clamped_1e-3 = 8.44e-7`.

The original `triton_lab.py` was not committed; this script was reconstructed
from the page and the observed lowering. The page command is updated to this
artifact.
