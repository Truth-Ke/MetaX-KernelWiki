---
id: kernel-reduction-scan
title: Cumulative scan (cumsum/cumprod) on TileOPs-MACA
type: kernel
chips: [c500, c550]
tags:
  - maca
  - metax
  - reduction
  - scan
  - numerical-mismatch
  - wave64
  - debugging
  - test
confidence: source-reported
reproducibility: snippet
kernel_types: [reduction, scan]
languages: [tilelang]
dtypes: [fp16, bf16, fp32]
related:
  - pattern-warp-lane-assumption
  - pattern-wave64-partial-mask
  - technique-wave-reduction
  - hw-maca-execution-model
sources:
  - commit-tileops-metax-73995db72b31
  - exp-c500-tileops-scan-segments
version_sensitive: vs-tilelang-0.1.9-maca
contracts:
  - contract_id: cumprod-row-fp32
    operator: cumprod
    operator_aliases: [cumulative product, cumulative-product]
    routes: [cuda-cpp]
    semantics: Inclusive forward row-wise prefix product in FP32.
    match: {dtype: fp32, layout: row-major, segments: single, inclusive: true}
    fields:
      reference: 'y[t,h] is the product of x[t,0:h+1]. Round-10 inputs range from 0.995 to 1.005.'
    pending: [row_width, multiplication_order]
    boundary: Standalone task contract. Existing TileOPs measurements apply to different implementations.
  - contract_id: scan-single-segment
    operator: segmented-scan
    routes: [tilelang]
    operator_aliases: [cumsum, cumprod, cumulative-scan, scan]
    semantics: "inclusive cumsum/cumprod along dim=-1 with torch semantics; rows are independent"
    variants: [scan-tileops-segmented-c500, scan-tileops-pre-segment]
    match:
      segments: single
      layout: row-major-last-dim
      dtype: [fp16, bf16, fp32]
    fields:
      shape: "x [..., N]; N is the scan axis"
      segments: "one segment per row; N <= 8192 uses the older single-block scan"
      reference: "torch.cumsum / torch.cumprod on the same input"
    pending: [N, dtype, row_stride, nonfinite_input]
    boundary: "Single-segment rows only. The measured control is (2,8192) cumsum/cumprod; other N values are unverified."
    evidence: [exp-c500-tileops-scan-segments, commit-tileops-metax-73995db72b31]
  - contract_id: scan-multi-segment
    operator: segmented-scan
    routes: [tilelang]
    operator_aliases: [cumsum, cumprod, cumulative-scan, scan]
    semantics: "inclusive cumsum/cumprod over a row split into seeded segments; segment carries combine into the next segment"
    variants: [scan-tileops-segmented-c500, scan-tileops-pre-segment]
    match:
      segments: multi
      layout: row-major-last-dim
      dtype: [fp16, bf16, fp32]
    fields:
      shape: "long rows selected by segments_row (row bytes >= 64 KiB; m*4096 <= row_bytes)"
      segments: "two-launch _segment_totals_kernel + _row_scan_kernel path"
      reference: "torch.cumsum / torch.cumprod compared position by position"
    pending: [shape, segment_length, dtype, row_stride, nonfinite_input]
    boundary: "scan-tileops-segmented-c500 is failed/deprecated: multi-segment cumsum/cumprod is wrong on C500 and untested on C550. scan-tileops-pre-segment is correct only for the measured (2,65536) cumsum and (2,16384) cumprod shapes; do not generalize. C550 is family-inherited; no C550 run exists."
    evidence: [exp-c500-tileops-scan-segments, commit-tileops-metax-73995db72b31]
variants:
  - variant_id: scan-tileops-segmented-c500
    repository: tileops-metax
    source_commit: 73995db72b31d13ef871e34c321573471c6a86a8
    code_path: src/tileops/_kernels/reduction/cumulative.py
    code_sha256: 0d81be3f64f7024a96950e3e64f5acb0629b9eb26388f738d17b5a7f8a2a089b
    backend: maca
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "CumsumFwdOp/CumprodFwdOp follow torch semantics along dim=-1"
        - "segments_row selects the two-launch segmented path for long rows (row bytes >= 64 KiB; m*4096 <= row_bytes)"
        - "single-segment rows N <= 8192 take the older scan; measured exact for (2,8192) cumsum and cumprod, other shapes not run"
        - "arch gate [80, 86, 89, 90] admits C500; C550 is family-inherited and untested"
    correctness:
      status: failed
      test_sources:
        - tests/ops/test_cumulative.py
      tolerance: "torch reference; review compared exact last elements and a cumprod element"
      notes: "C500 raw differential: multi-segment cumsum/cumprod wrong, first segment correct; parent 2c3d069a matches torch (cumprod within 0.0026%). New tests are smoke-only; no C500 run in the commit."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "commit body reports H200 device_busy numbers; no MACA measurement"
    selection:
      status: deprecated
      preferred_for: []
      supersedes: []
      notes: "Do not use on C500/C550 until the fold is fixed and rerun. Single-segment rows were measured exact only for (2,8192) cumsum/cumprod."
  - variant_id: scan-tileops-pre-segment
    repository: tileops-metax
    source_commit: 2c3d069ab0c8b9d2c0ccea4fb268003c4905e81b
    code_path: src/tileops/_kernels/reduction/cumulative.py
    code_sha256: cd55a2e08a06f6e6c41662c0bc72a1c80ef1954bf68f761d9221346b3de0da8d
    backend: maca
    language: tilelang
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp32]
      shape_constraints:
        - "parent of the segmented-scan change; compiler reduction path"
        - "review measured exact cumsum/cumprod for the test shapes on C500"
    correctness:
      status: partial
      test_sources: []
      tolerance: "torch reference, two shapes only"
      notes: "C500 raw differential: matches torch on (2,65536) ones cumsum; cumprod (2,16384) 1.001 differs by 0.0026% after 8,190 multiplies. Not a full-suite run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none on MACA"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Correct baseline for the two measured shapes; the long-row path it uses was replaced for H200 performance."
correctness_status: failed
benchmark_status: unmeasured
hardware_validation: verified-on-chip
performance_claims: []
---

# Cumulative scan (cumsum/cumprod) on TileOPs-MACA

> **Verdict.** Do not use `scan-tileops-segmented-c500` on C500/C550:
> multi-segment cumsum/cumprod is wrong, while the parent commit
> `scan-tileops-pre-segment` matches torch for cumsum and is within fp32
> accumulation for cumprod on the two measured long-row shapes.
> Single-segment rows are correct at `(2, 8192)`. The 32-lane fold versus the
> 64-thread C500 wave is a bounded explanation, not a disassembly proof. C550
> has no run.

## Contract routing

| Caller condition | Contract | Candidate variants | Check before use |
|---|---|---|---|
| one segment per row, torch cumsum/cumprod along `dim=-1` | `scan-single-segment` | `scan-tileops-segmented-c500`, `scan-tileops-pre-segment` | only `(2,8192)` measured; other N unverified |
| long/multi-segment row, segmented two-launch path | `scan-multi-segment` | `scan-tileops-pre-segment` (experimental); never the child | shape, segment length, dtype, torch per-position diff |
| cumprod producing `inf` or extreme values | compare against torch in the same process | child is wrong; parent is within fp32 accumulation | decide whether `inf` is reference overflow or candidate error |
| non-scan reduction | not this page | `kernel-moe`, reductions in other kernel pages | different operator |

`query.py --operator segmented-scan --contract segments=multi` returns this
page with both variants and the pending fields `shape`, `segment_length`,
`dtype`, `row_stride`, and `nonfinite_input`.

TileOPs implements `CumsumFwdOp` and `CumprodFwdOp` as TileLang scans over the
last dimension. The 2026-11-01 change `73995db7` replaced compiler reductions
with a hand-written segmented fold and is **broken on C500** for multi-segment
rows.

## Operator contract

- `cumsum(x, dim=-1)`, `cumprod(x, dim=-1)` with torch semantics.
- Row length is the scan axis; batch/outer dimensions are independent.
- `segments_row` selects the segmented two-launch path for long rows; short
  rows use the original single-block scan.

## Verbatim anchor

`src/tileops/_kernels/reduction/cumulative.py:43-53` at `73995db7`:

```python
@T.macro
def _warp_combine(value, other, combine: Callable):
    """Combine *value* (a one-element local) across the lanes of its warp, into every lane.

    A butterfly of shuffles: each lane ends with the combine of all of them, the operands
    of each step in an order that differs between the two lanes it pairs, so *combine*
    must be commutative. *other* is a one-element local it uses as scratch.
    """
    for step in T.unroll(WARP_LANES.bit_length() - 1):
        other[0] = T.shfl_xor(value[0], T.shift_right(T.int32(WARP_LANES // 2), step))
        value[0] = combine(value[0], other[0])
```

`WARP_LANES` is 32 in `src/tileops/_utils/utils.py:8`. On a 64-thread wave this
butterfly covers only half the wave; the excerpt shows the mechanism, not the
proven lane mapping.

## MACA implementation

The segmented path is two launches:

1. `_segment_totals_kernel` combines each segment's elements into a total
   (`_identity_and_combine`, `_warp_combine`).
2. `_row_scan_kernel` scans each segment seeded with the combine of totals
   ahead of it.

At `73995db7`, the fold uses `WARP_LANES = 32`
(`src/tileops/_utils/utils.py:8`), a shared `warp_parts` array and a thread-0
serial combine. The C500 hardware wave is 64 threads. The arch gate is
`[80, 86, 89, 90]`, which admits C500; C550 inherits the same family facts and
is untested.

## Measured scope (raw logs)

C500 differential from `exp-c500-tileops-scan-segments`, rerun with the
installed `tilelang 0.1.9+maca` wheel. Raw stdout, stderr and exit codes are in
`artifacts/examples/tileops/scan_segments_c500/run-*`:

| Case | `73995db7` | parent `2c3d069a` | torch |
|---|---|---|---|
| cumsum last, `(2, 65536)` | 1,065,353,728 | 65,536 | 65,536 |
| cumprod `[0, 8190]`, `(2, 16384)`, 1.001 | `inf` | 3,594.9617 | 3,594.8687 |
| cumsum last, `(2, 8192)` | 8,192 | 8,192 | 8,192 |

The first segment of every row is correct; later segments are wrong, isolating
the new segment-total fold. The parent matches torch for cumsum and differs by
about 0.0026% for cumprod after 8,190 multiplications. It is not bitwise
equality.

Not covered: TileLang 0.1.11 and 0.1.15 (not installed), C550 (no host), the
`(2, 8192)` cumprod rerun, per-position first-difference and non-finite counts
for the wider shape matrix.

## Re-verification checklist

1. Repeat the same child/parent differential on the target TileLang 0.1.11 and
   0.1.15 wheels; record the actual wheel, MACA suffix and build target.
2. Add both cumsum and cumprod, single and multi-segment, and shapes on both
   sides of the segment-length boundary and the row tail.
3. Compare every position with torch; record first difference, max error,
   non-finite count and segment boundaries. Keep stdout, stderr and exit code
   for each process.
4. If a fix commit exists, run it as a third group under the same inputs; only
   update the variant status when the same scope passes.
5. Repeat on C550 and record the actual chip and compile target separately.

## Performance

The commit body reports H200 `device_busy` gains (e.g. `(8, 65536)` f32
557.34 -> 4.99 us). Those are NVIDIA numbers and are not a MACA claim. No MACA
benchmark exists for either variant.

## Variant selection

- **Do not use `scan-tileops-segmented-c500` on C500/C550.** It is
  `failed`/`deprecated` until the fold is fixed.
- `scan-tileops-pre-segment` is the correct baseline for the two measured
  shapes; choose it if you must run a long scan today and verify your shapes.
- For new work, use a scan whose lane width is read from the backend
  (`warpSize` 64 on MACA), or a shared-memory tree reduction with an explicit
  barrier. See `pattern-warp-lane-assumption`.

## Known issues

- No C500/C550 test in the commit; the new test is a smoke test only.
- The exact lane-mapping failure is not proven by disassembly; the empirical
  attribution is parent-correct / child-wrong in the new fold.
- C550 has no run; the family-inherited status is not a measurement.

## Sources

- `commit-tileops-metax-73995db72b31` — segmented scan change, full path list.
- `exp-c500-tileops-scan-segments` — C500 differential run and artifact bundle.
