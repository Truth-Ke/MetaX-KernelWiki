# gpuBenchmark C500 raw outputs (2026-11-30)

Built and run on one MetaX C500 (`MACA_VISIBLE_DEVICES=2`), MACA 3.8.2.6,
mxcc 1.0.0, cucc from `/opt/maca/tools/cu-bridge/bin`.

## Commands

See `commands.sh`. Each case builds in its own directory with `make CC=cucc`;
there is no top-level Makefile and the binaries are `d2d-memcpy`,
`global_load_full_block`, `thrust_reduce`, `matrixMulti`.

## Raw and converted

| Case | Raw output | Converted |
|---|---|---|
| d2d-memcpy | 647.606506 "GB/s" | 679.2 GB/s one-way; 1358.4 GB/s counting read+write |
| global_load_full_block | 1485.918091 "GB/s", 208 blocks × 1024 threads, 832 MB | 1558.3 GB/s read-only |
| thrust_reduce int32, 256M elements | 1363.498293 GiB/s | 1464.0 GB/s |
| matrixMulti-f32, 1024³, 1000 runs | 0.291439 ms; 7,368,560 "flops" | 7.37 TFLOP/s (printed value is MFLOP/s) |

The memory cases print MiB/ms but label it GB/s. Use ×1.048576 for GB/s. The
thrust case prints GiB/s; use ×1.073741824.

## Limits

- Mean of per-case iterations only; no median/P95, no clock lock, one run.
- Runner does not pin a device; this run used `MACA_VISIBLE_DEVICES=2`.
- Release build (`-O3`), `-arch=sm_80` passed through the cucc bridge to xcore1000.
- These are medium-confidence envelope numbers, not official peaks. The earlier
  research note's 1429 GB/s thrust conversion was wrong; this bundle supersedes it.
