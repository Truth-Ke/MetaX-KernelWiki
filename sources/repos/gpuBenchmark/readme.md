---
id: repo-gpubenchmark-readme
title: MetaX gpuBenchmark methodology
repo: MetaX-MACA/gpuBenchmark
repo_sha: c036397faf50b02173820f4ceba61771c473c181
url: https://github.com/MetaX-MACA/gpuBenchmark/tree/c036397faf50b02173820f4ceba61771c473c181
source_category: repo-doc
chips: [c500]
tags: [maca, benchmark-suite, hbm, hardware, profiling, matrix-core]
retrieved_at: '2026-11-30'
---

25 YAML cases / 14 binaries across Compute, Memory, Op and Algorithm. No latency or
occupancy category.

Methodology limits: WARMUPNUM=10, per-case iterations 20/100/1000, CUDA-event mean only;
README advises clock locking but does not implement it; runner does not pin a device.
Treat single-run numbers as medium confidence.

Measured on C500 in this snapshot:

- d2d memcpy: 647.6 MiB/ms = 679 GB/s one-way; 1358 GB/s counting read+write (74% of
  1843 GB/s theoretical).
- global_load_full_block: 1485.9 MiB/ms = 1558 GB/s read-only (84% of peak).
- thrust_reduce i32: 1363.5 GiB/s = 1464 GB/s, PASS.
- matrixMulti-f32: 0.291439 ms = 7.37 TFLOP/s, PASS (printed "flops"/YAML unit mislabeled;
  value is MFLOP/s).

Commands, environment and raw outputs: `artifacts/compile/gpubenchmark-c500/`
(`commands.sh`, `environment.txt`, `*.txt`). A card-4 re-run reproduced all four
values within 0.4%.
