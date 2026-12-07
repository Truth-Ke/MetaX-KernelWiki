---
id: exp-c500-mcoplib-mla-offset
title: C500 fused MLA absorb 32-bit address overflow
chip: c500
maca_version: "3.8.2.6"
compiler_version: "cucc/mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: "KDA build, validate and benchmark stages recorded in metax-eval round-9 REPORT.md §9.3"
date: "2026-12-05"
artifact_dir: artifacts/experiments/c500-mcoplib-mla-offset
results:
  - {metric: overflow_workloads_max_normalized_margin, unit: ratio, value: 0.9992006421089172}
related_kernels: [kernel-flashmla]
---
# C500 fused MLA absorb 32-bit address overflow

Pinned mcoplib source: `39511c53f37e309128284b5fd0097cbe3ee721de`.
In `op/sglang/include/bmm.cuh` (archived `src/baseline/bmm.cuh:95,214`),
the address for a packed store is `token * heads * 576 + head * 576 + lane_offset`.
All address terms must fit before the store. A per-token base at or above
2³² alone is enough to wrap. The head and lane terms can also cross that
limit. The absorb RoPE path in `fused_mla_impl.cuh` uses a 32-bit
token/head base. The BMM Q pointer in `bmm.cuh:253` also multiplies signed
32-bit row and stride terms. Cast before multiplication.

At 65,536 × 128 and 1,048,576 × 8, the baseline's q_input cosine against the
independent FP32 reference was about 0.86 and 0.89. The 64-bit candidate's
normalized margin was 0.9992 on both. The report also records an overflow at
1,048,576 × 32 in the sweep. Match the source revision before applying this
finding to an installed wheel or another branch.

Candidate_004 uses 64-bit addressing on the affected absorb paths, retains
M-tiling for the measured head ranges, and uses flat RMS RoPE slots for
heads below 32. Its formal comparison records the high-noise
`absorb_q16384_h128` point separately. The reference is the correctness
criterion at baseline-overflow shapes.

Archive: metax-eval `39e6b202ca285f0e04fd3b5c1314ceae2e3cce50`,
`round-9/evidence/REPORT.md` §§7–9.3 and `runs/run_003/correctness.json`.
See the [overflow rows and hash](../../artifacts/experiments/c500-mcoplib-mla-offset/overflow-correctness.json)
and [report provenance](../../artifacts/experiments/c500-mcoplib-mla-offset/PROVENANCE.yaml).
