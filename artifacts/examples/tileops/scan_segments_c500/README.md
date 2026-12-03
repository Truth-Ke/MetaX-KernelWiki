# TileOPs segmented scan C500 regression

Derived bundle for `exp-c500-tileops-scan-segments`. The reviewer ran
`73995db7` and its parent from `git archive` exports on C500 and compared
`CumsumFwdOp` / `CumprodFwdOp` against torch. `results.txt` transcribes the
values; `repro.py` is a minimized reconstruction of the comparison.

A 2026-12-01 rerun of the same pins with the installed `tilelang 0.1.9+maca`
wheel preserved raw stdout, stderr and exit codes in
`run-child-73995db7.*` and `run-parent-2c3d069a.*`; `environment.txt` records
the host, driver, compiler, torch and TileLang versions. The child fails the
multi-segment cases, the parent matches torch for cumsum and is within
0.0026% for cumprod. The target TileLang 0.1.11/0.1.15 wheels and a C550 host
were not available; those combinations remain unverified.

This is a negative lab for the segmented path, not a benchmark. The parent
commit is the correct baseline for the measured shapes.

Source commit: `73995db72b31d13ef871e34c321573471c6a86a8` (TileOPs-Metax, dev).

