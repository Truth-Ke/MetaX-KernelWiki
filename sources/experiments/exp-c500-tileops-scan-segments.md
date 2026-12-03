---
id: exp-c500-tileops-scan-segments
title: C500 TileOPs segmented cumsum/cumprod regression
chip: c500
maca_version: "3.8.2.6"
compiler_version: "mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: "Exact commands for both pins: artifacts/examples/tileops/scan_segments_c500/environment.txt (git archive child 73995db7 and parent 2c3d069a, then run repro.py with PYTHONPATH=<export>/src)"
notes: >-
  Originally a derived experiment record: results were transcribed from a
  differential run of the pinned child and parent exports on C500 (2026-12-01)
  and the raw console log was not preserved. A later rerun of the same pins
  with the installed tilelang 0.1.9+maca wheel preserved stdout, stderr and
  exit codes in the artifact bundle. repro.py remains a minimized
  reconstruction. TileLang 0.1.11/0.1.15 and C550 were unavailable and remain
  unverified. Treat this as a negative lab with mixed raw/derived evidence, not
  a complete execution transcript.
date: "2026-12-01"
results:
  - metric: cumsum_last
    unit: float
    statistic: value
    value: 1065353728
  - metric: cumsum_expected
    unit: float
    statistic: value
    value: 65536
  - metric: cumprod_8190
    unit: float
    statistic: value
    value: "inf"
  - metric: cumprod_expected
    unit: float
    statistic: value
    value: 3594.87
  - metric: parent_cumsum_last
    unit: float
    statistic: value
    value: 65536
  - metric: parent_cumprod_8190
    unit: float
    statistic: value
    value: 3594.96
related_kernels: [kernel-reduction-scan]
related_techniques: [technique-wave-reduction]
artifact_dir: artifacts/examples/tileops/scan_segments_c500
---

# C500 TileOPs segmented cumsum/cumprod regression

**Evidence mode: mixed raw and derived.** The numeric summary was originally
transcribed from a differential run whose raw console log was not preserved. A
later rerun of the same pinned exports with the installed `tilelang 0.1.9+maca`
wheel preserved stdout, stderr and exit codes in the artifact bundle
(`run-child-73995db7.*`, `run-parent-2c3d069a.*`, `environment.txt`).
`repro.py` is still a minimized reconstruction. TileLang 0.1.11/0.1.15 and C550
were not available.

At commit `73995db72b31d13ef871e34c321573471c6a86a8`, TileOPs-Metax replaced
compiler reductions in the segmented scan with a hand-written per-thread/warp
fold. On C500 with the installed `tilelang 0.1.9+maca` wheel, every row longer
than one segment returns wrong values; the parent commit matches torch for
cumsum and is within fp32 accumulation for cumprod.

## Inputs

- `CumsumFwdOp(dim=-1)(torch.ones(2, 65536))` on C500.
- `CumprodFwdOp(dim=-1)(torch.full((2, 16384), 1.001))` on C500.
- Control: the same ops at length 8192 (single segment) and the parent commit
  `73995db7^` on the same host/driver.

## Result

| Case | Child `73995db7` | Parent `2c3d069a` | torch |
|---|---|---|---|
| cumsum last, `(2, 65536)` | 1,065,353,728 | 65,536 | 65,536 |
| cumprod `[0, 8190]`, `(2, 16384)`, 1.001 | `inf` | 3,594.9617 | 3,594.8687 |
| cumsum last, `(2, 8192)` | 8,192 | 8,192 | 8,192 |
| cumprod `(2, 8192)` | prior transcript: correct | not rerun | not rerun |

The first segment of each row is correct; later segments are wrong. That
isolates the new `_segment_totals_kernel` fold
(`src/tileops/_kernels/reduction/cumulative.py:297-345`) rather than the scan
arithmetic.

## Preserved rerun artifacts

- `run-child-73995db7.stdout.txt`, `.stderr.txt`, `.exit.txt` — raw process
  output for the child; exit 0, empty stderr.
- `run-parent-2c3d069a.stdout.txt`, `.stderr.txt`, `.exit.txt` — raw process
  output for the parent; exit 0, empty stderr.
- `environment.txt` — C500, KMD 2.15.9, MACA 3.8.2.6, mxcc 1.0.0,
  torch 2.10.0+metax3.8.2.2, tilelang 0.1.9+maca.
- The target TileLang 0.1.11/0.1.15 wheels were not installed or found on the
  host; C550 was not available. Those combinations remain unverified.
- The parent cumprod differs from torch by about 0.0026% after 8,190
  multiplications; it is not bitwise equality. No per-position first-difference
  or non-finite count is recorded for the wider shape matrix.

## Interpretation (bounded)

`src/tileops/_utils/utils.py:8` hardcodes `WARP_LANES = 32`, while the C500
hardware wave is 64 threads. The fold combines 32-lane partials; the exact
lane-mapping failure is not proven by a disassembly trace. The commit's arch
gate `[80, 86, 89, 90]` admits C500, and its only new test is a smoke test with
no C500 run. C550 inherits the same family facts and is untested.

**Do not use the segmented scan path on C500/C550 until it is fixed and rerun.**
Single-segment rows are correct.
