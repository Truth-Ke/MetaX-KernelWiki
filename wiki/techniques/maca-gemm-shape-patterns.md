---
id: technique-maca-gemm-shape-patterns
title: C500 BF16 MMA GEMM shape decision playbook and tuning order
type: technique
chips: [c500]
tags: [maca, gemm, bf16, mma, optimization-guide, double-buffering, software-pipeline, shared-memory-tiling, swizzling, split-k, vectorized-loads, thread-coarsening, occupancy-tuning]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "The kernel is a handwritten C500 BF16 MMA GEMM with a configurable thread count, warp layout, tile sizes, BK, shared padding, pipeline, and optional Split-K."
  - "A baseline harness can compile and report precision and timing separately from source-reported ratio tables."
related:
  - technique-double-buffering
  - technique-software-pipeline
  - technique-swizzling
  - technique-split-k
  - technique-shared-memory-tiling
  - technique-vectorized-loads
  - technique-thread-coarsening
  - technique-mctlass-optimization-map
  - technique-maca-builtin-bf16-gemm-templates
  - kernel-dense-gemm
sources:
  - doc-gemm-builtin-optimizer-playbook
  - doc-gemm-builtin-handwritten-templates
  - doc-metax-gemm-optimization
evidence_basis: "Local gemm_builtin_optimizer reference/skill playbook and vLLM step02_gen.py slice; static source comparison only, no run logs, environment, benchmark, or C500 execution. Ratio tables are source-reported, not measured here."
---

# C500 BF16 MMA GEMM shape decision playbook and tuning order

Use shape features to choose the initial specialization direction, then tune in
a fixed order. This is an initial search space from static template comparison,
not a substitute for profiling the target shape.

## Default skeleton and specialization order

Default skeleton: `THREADS_PER_BLOCK=256`, `BLOCK_COL_WARPS=2`,
`WARP_TILE_M=1`, `WARP_TILE_N=1`, `OFFSET=0`, double-buffered shared memory.
It targets medium shapes without a dominant imbalance; specialize for tiny
matrices, narrow or wide N, shallow/deep K, and shared-memory conflicts.

Seven-step specialization order:

1. thread count
2. warp layout
3. `WARP_TILE_M/N`
4. `BK` depth
5. shared-memory padding/skew
6. pipeline structure
7. `Split-K`

Decision features are M/N/K scale, narrow or wide N, shallow K, A-side reuse
stronger than B, and synchronization/shared-access stalls. First-wave actions:
add shared padding (often `OFFSET=8`, sometimes 4), add `__launch_bounds__`,
and retune `THREADS_PER_BLOCK`. Wide safe loads use `int4` (128-bit) /
`longlong2` (64-bit) with `safe` and `direct` entries: aligned full tiles use
wide loads; boundary tiles zero-fill or fall back.

## BK and int4 `LOAD_VEC` rule

Increasing BK from 16 to 32/64 doubles per-thread load count. Upgrade from
scalar loads to int4 (128-bit) at the same time or the barrier savings can be
canceled.

```text
LOAD_VEC = BK / (THREADS_PER_BLOCK / BM)
```

- When `LOAD_VEC >= 8`, use int4 wide loads (`load_global_a_int4_bf16`: one
  int4 loads eight bf16 with 16 B alignment check; B analogous).
- `LOAD_VEC` is not better when larger: one int4 covers 8 bf16, so `LOAD_VEC=8`
  needs one int4 instruction and `LOAD_VEC=16` needs two; control BK to target
  `LOAD_VEC=8`.
- Hand calculation for `THREADS_PER_BLOCK=256, BM=32` (8 threads/row):
  `BK=16 -> LOAD_VEC=2`; `BK=32 -> 4`; `BK=64 -> 8` (one int4); `BK=128 -> 16`
  (two int4, worse than `BK=64/LOAD_VEC=8`). Best BK is
  `8 * (THREADS_PER_BLOCK / BM)`; for 256 threads, BM=64 (4 threads/row), best
  BK is 32. With 128 threads and BM=32 (4 threads/row), target BK=32 for
  `LOAD_VEC=8`.
- Source reference table for shape `128_512_1124` (also in
  `technique-double-buffering`): baseline BK=16 scalar LOAD_VEC=4 ratio 7.10x;
  BK=32 scalar LOAD_VEC=8 ratio 2.88x; BK=64 scalar LOAD_VEC=16 ratio 5.91x
  (regression); BK=64 int4 LOAD_VEC=8 ratio 1.44x.
- **Parameter conflict:** the table omits threads and BM; its baseline
  `BK=16 -> LOAD_VEC=4` implies `THREADS_PER_BLOCK/BM=4` (for example 256
  threads, BM=64), while the source text at `:205` uses 256 threads, BM=32
  (`LOAD_VEC=BK/8`) for the same shape. Recalculate before applying table
  values. The source gives no environment, compiler/device version, baseline
  library version, or logs; treat ratios as source-reported and
  environment-bound.

## Shape decision table

| Shape feature | First try | Reason / boundary |
|---|---|---|
| Tiny M/N/K | Lower `THREADS_PER_BLOCK` (down to one warp or near), reduce `BLOCK_COL_WARPS` (down to 1), increase BK to shorten K-loop; keep MMA path but simplify | Launch/sync/scheduling overhead often dominates; try single-warp block first |
| Narrow N, deep K | `BLOCK_COL_WARPS=1` or smaller, tall narrow block, keep BN small and raise BM, evaluate Split-K | N parallelism is naturally low; extra N warps often waste work; suspect Split-K when N tile approaches one MMA tile |
| Shallow K (one stage covers it) | Increase `K_TILE_STEPS`, try BK=32/64, compare double vs single buffer, sometimes remove async pipeline | Not every kernel needs a deep pipeline |
| Deep K (e.g. >=512) | Use int4 wide loads first, push BK to max with `LOAD_VEC=8`; keep `WARP_TILE_M/N=1`; `K_TILE_STEPS=BK/WMMA_K`; keep `BLOCK_COL_WARPS=2` | Barrier count dominates; BK 16->32->64 halves barriers but doubles LOAD_VEC, requiring int4 first; WARP_TILE above 1x1 risks register pressure |
| Medium-large balanced | Test 128 and 256 threads side by side, `__launch_bounds__(128)`, conservative BM/BN, modest BK increase | Resource balance, not "bigger block is better" |
| Wide N | Increase `BLOCK_COL_WARPS`, BN, set at least one of `WARP_TILE_N/M` > 1, raise threads if needed | Spend resources on N throughput rather than only M |
| Wide-tile shared conflict | Check `OFFSET` first; if still conflicted, add B-side `B_SKEW` (B shared stride > `BN+OFFSET`) | OFFSET is generic padding; B_SKEW is more aggressive and mainly for wide tiles/N |
| Strong A-side reuse | Preload A fragments for several K-steps into registers; load B per step | Asymmetric: cache A, stream B |
| Needs Split-K | Add `grid.z`, split K slices, each block accumulates part of K | Compensation when planar parallelism is insufficient, not a universal optimization |

Nine-step tuning order: `THREADS_PER_BLOCK`, `BLOCK_COL_WARPS`,
`WARP_TILE_M/N`, `K_TILE_STEPS/BK`, `OFFSET`, `B_SKEW`, single/double buffer,
`Split-K`, A/B asymmetric preload.

Direction hints (use only when profiling supports them): single buffer for
shallow K; `WARP_TILE_M/N > 1` for wide N or more per-warp compute; B-only skew
after enlarging BN; swizzle for persistent bank conflicts; `ldg_bsm` (GVM->BSM
direct) under register pressure/spills; asymmetric preload for strong A reuse;
Split-K for narrow-N deep-K under-parallelism.

## C500 quick constraints and high-frequency patterns

Source `reference/index.md`: warp size 64; max threads/block 1024; max
warps/AP 32; shared memory/AP 64 KB; L2 cache line 128 B; GVM buffer <=12 safe,
13-16 congested, >=17 severely blocked; BSM buffer 16 entries.

- Blocks usually need at least 8 warps to feed four PEUs.
- Decide compute-bound vs bandwidth-bound before choosing MMA/pipeline vs
  memory-reordering work.
- `ldp`/`stp` or visible `.local` accesses in assembly point to Private Memory
  pressure.
- Common patterns: vectorized access for contiguous aligned data; block/SM
  tiling for reuse; thread coarsening when per-thread work is too small;
  double buffering for stable K-loop pipelines; predicated loads for irregular
  boundary tiles; scheduling constraints for pipeline bubbles.
- Hardware facts and conflicts remain authoritative in `wiki/hardware/`.

## Tuning loop, stop conditions, and source conflicts

Source `SKILL.md` loop:

- Inputs include `M_N_K`, container name, `WORK_DIR`; the source also contains
  machine/credential/path examples that are not copied here.
- Baseline: run `bash run.sh 500 500 0`; output must contain `<time_cublas>`,
  `<time_macabuiltin>`, `<runtime_ratio>`, `<precision>True</precision>` and
  compile cleanly. Stop and report otherwise before trace-report.
- Run external trace-report after baseline. Each iteration: edit only
  `inc/tmp_use.cuh`; run `bash run.sh 500 500 0`; parse
  `<time_macabuiltin>` and `<runtime_ratio>`; append hypothesis/result/analysis
  to `ITERATIONS.md`; commit each semantic change separately (no combined
  commits, no reusing old benchmarks, no ITERATIONS-only commit; no profiling
  or file reads between benchmark and commit).
- Stagnation: after three consecutive iterations with <5% improvement, rerun
  trace-report in a new run directory and read the diagnosis plus direction
  table. If tuning stalls, pick a direction matching the bottleneck and
  benchmark/record it regardless of outcome.
- Stop condition in the source: `runtime_ratio <= 0.5 (within cuBLAS 10%)`, or
  30 iterations with no improvement and profiling showing a physical limit, or
  30+ distinct directions recorded in `ITERATIONS.md`.
- Final: find the best iteration in `ITERATIONS.md`; if best != latest,
  `git checkout <best-sha> -- inc/tmp_use.cuh`, rerun, commit `[final]`.
- **Conflict:** `runtime_ratio = MACA builtin time / baseline time`; `<1` is
  faster, so `<=0.5` is about 2x speedup, while "within cuBLAS 10%" implies
  ~0.9-1.1. The source states both inconsistently; confirm the threshold before
  using it.
- **Stagnation threshold drift:** `readme.md:87` says <5% continuous improvement
  triggers re-profiling; `SKILL.md:186` says three consecutive iterations <5%.
- Readme ratio table (`runtime_ratio = MACA builtin / cuBLAS`, <1 faster) lists
  11 rows from 0.66 to 1.98 (minimum `5000_128_32=0.66`; examples
  `1500_256_40=0.68`, `64_64_64=0.69`, `128_512_1124=1.06`,
  `300_5000_256=1.98`), model `deepseek-v4-pro`; no logs/environment/compiler
  are provided, so these are source-reported/unverified-measured and not
  portable.
- **testgen constraints** (`gemm_builtin_testgen/SKILL.md`): copy the whole
  `64_64_64` template to a fixed workspace for `M_N_K`; change only the three
  integers in `main()`'s `ResultStruct result = test_bf16gemm(...)`; do not edit
  `run.sh`, `Makefile`, `inc/tmp_use.cuh`, or `inc/tmp_ori.cuh` except path
  fixes for a new directory. Run `bash run.sh 10 100 0` in the container;
  require compile success and parseable `<time_cublas>`, `<time_macabuiltin>`,
  `<runtime_ratio>`, `<precision>`. Fixed absolute paths/container names are
  environment-specific and omitted.

## Boundary with vLLM step 2

The 355-line shape playbook, `LOAD_VEC`/`B_SKEW`, nine-step order, and C500
constraint table come from `gemm_builtin_optimizer`, not from vLLM
`gemm-gen-case`. `step02_gen.py` only filters CSV rows (`aten::mm/addmm`,
`backend==mcBLAS`, GPU name containing gemm/gemv while excluding
elementwiseadd), aggregates by `(kernel,M,N,K,phase)`, sums `count`, takes
maximum `dur_avg` as `mcblas_us`, sorts by `(-count,K,N,M)`, uses hardcoded
`LAYER_BY_KN` for Qwen2.5-1.5B, and copies a single `scripts/template/`
replacing `__M__/__N__/__K__`. Its `SKILL.md` says future template selection by
GEMM category/dtype/layout/tile is not yet implemented.
