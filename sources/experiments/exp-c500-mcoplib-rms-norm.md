---
id: exp-c500-mcoplib-rms-norm
title: C500 mcoplib RMSNorm correctness and bandwidth lab (installed wheel)
chip: c500
maca_version: "3.8.2.6"
compiler_version: "mxcc 1.0.0 (890c70f3aa)"
torch_version: "2.10.0+metax3.8.2.2"
driver_version: "KMD 2.15.9"
command: "rm -rf /tmp/rmsnorm_lab && cp -r artifacts/examples/mcoplib/rms_norm_c500 /tmp/rmsnorm_lab && cd /tmp/rmsnorm_lab && CUDA_VISIBLE_DEVICES=2 python3 test_rms_norm_installed.py"
date: "2026-11-30"
results:
  - metric: cosine_similarity
    unit: dimensionless
    statistic: min
    value: 1.0
    notes: "59 of 59 executed configs; threshold 0.99999"
  - metric: effective_global_memory_bandwidth
    unit: GB/s
    statistic: mean
    value: 1341.0
    shape: "[8192, 7168] bf16, weight [7168]"
  - metric: effective_global_memory_bandwidth
    unit: GB/s
    statistic: mean
    value: 1339.7
    shape: "[8192, 7168] bf16, weight [7168]; saved rerun"
  - metric: effective_global_memory_bandwidth
    unit: GB/s
    statistic: mean
    value: 1339.9
    shape: "[8192, 5376] bf16, weight [5376]"
  - metric: effective_global_memory_bandwidth
    unit: GB/s
    statistic: mean
    value: 1279.1
    shape: "[4096, 7168] bf16, weight [7168]"
  - metric: effective_global_memory_bandwidth
    unit: GB/s
    statistic: mean
    value: 1249.3
    shape: "[4096, 4096] bf16, weight [4096]"
artifact_dir: artifacts/examples/mcoplib/rms_norm_c500
related_kernels: [kernel-rmsnorm]
related_techniques: [technique-vectorized-loads, technique-wave-reduction, technique-occupancy-tuning]
---

# C500 mcoplib RMSNorm correctness and bandwidth lab (installed wheel)

First executed RMSNorm lab in this wiki. It runs the mcoplib vLLM `_C` entry
(`torch.ops._C.rms_norm`) from the installed wheel on a C500 and records both
accuracy and bandwidth. It is **experiment evidence for the installed build**,
not a promotion of a pinned source variant: the wheel's build commit is not
resolvable (see "Provenance gap").

## Provenance gap

| Fact | Value |
|---|---|
| Installed package | `mcoplib 0.4.10+g9ca2367.maca3.8.0.25.torch2.10` |
| Wheel build commit | `9ca2367` (short only, from `mcoplib/version`) |
| Local clone head | `39511c53f37e309128284b5fd0097cbe3ee721de` |
| `git cat-file -t 9ca2367` | invalid object (not in the clone) |
| Public commit URL `.../commit/9ca2367` | HTTP 404 |
| Public refs checked 2026-12-01 | 47 refs (all heads/tags in a bare clone); `9ca2367` is not reachable from any of them |
| Public `main` / `dev` on 2026-12-01 | both `39511c53f37e309128284b5fd0097cbe3ee721de` — the pinned head is current main |
| Release branches | exist through `mcoplib-0.4.16`; the wheel's `0.4.10+g9ca2367` build is not in the public 0.4.10 history either |

The full 40-hex SHA cannot be established offline, so the result cannot be
bound to `source_commit`/`code_sha256` for a variant record. Per the wiki
contract it stays an experiment and does **not** flip any variant to
`verified` or `preferred`.

A second, independent split confirms the wheel differs from the public head:
the installed `_C::rms_norm` schema takes four arguments
(`result, input, weight?, epsilon`) with no `zero_centered`, while
`op/vllm/torch_bindings.cpp` at `39511c53` binds five
(`..., float epsilon, bool zero_centered=False`). The lab therefore skips the
`zero_centered=True` configs and the negative `zero_centered without weight`
test instead of reporting them as passes.

## What ran

`unit_test/test_op_vllm_rms_norm.py` at `39511c53`, adapted in two ways:

1. Dispatch on the loaded schema (4 vs 5 args) and fail loudly on an
   unsupported call. The original wrapper silently fell back to the torch
   reference on almost any exception, which can report `cos_sim=1.0` while the
   kernel never ran.
2. Skip `zero_centered` configs and the `zero_centered` negative test when the
   installed schema has no such argument.

The workload is the upstream one: bf16 input, fp32 torch reference
(`rsqrt(mean(x^2)+eps)`), cosine gate `0.99999`, 5 warmup iterations and 20
timed iterations, one full pass over 4-way `(B,S,H)` and 2-D shapes from 128 to
16384 hidden elements.

## Result

All 59 executed configurations pass with `cos_sim=1.000000` (six decimal
places printed by the harness). Peak effective bandwidth is 1341.0 GB/s at
`(8192, 7168)` bf16, i.e. 98.7% of the 1358 GB/s read+write envelope measured
on this C500 (`data/hardware-profiles.yaml`,
`c500-hbm-bandwidth-copy-measured`). A saved rerun from a fresh copy of the
artifact bundle peaked at 1339.7 GB/s (`results-rerun.txt`): a 0.1% spread
between runs on an idle card. Large shapes cluster tightly:

| Shape | Hidden | GB/s | ms (mean of 20) |
|---|---|---|---|
| (8192, 7168) | 7168 | 1341.0 | 0.1752 |
| (8192, 5376) | 5376 | 1339.9 | 0.1315 |
| (4096, 7168) | 7168 | 1279.1 | 0.0918 |
| (4096, 4096) | 4096 | 1249.3 | 0.0537 |
| (512, 8, 4096) | 4096 | 1179.9 | 0.0569 |

Small rows are launch-bound: `(1,128)` reports 0.1 GB/s, `(16,8,128)` reports
3.9 GB/s at 0.0168 ms. The bandwidth number is the harness's
`(input + output + weight bytes) / mean elapsed time`, so it is an effective
application-level figure, not a raw HBM counter.

## Reproduction

```bash
rm -rf /tmp/rmsnorm_lab
cp -r artifacts/examples/mcoplib/rms_norm_c500 /tmp/rmsnorm_lab
cd /tmp/rmsnorm_lab
CUDA_VISIBLE_DEVICES=2 python3 test_rms_norm_installed.py
```

Run it from outside the source tree: importing from a mcoplib checkout shadows
the installed package and fails with `No module named 'mcoplib._C'` because the
source tree is not built on this host. Importing `mcoplib` before `torch` also
fails (`libtorch.so` not found); the script imports torch first.

## Caveats

- One chip (C500), one package build, one dtype (bf16). No C550/C600U host was
  available; do not transfer these numbers.
- The zero_centered path is untested on this wheel (API absent).
- The bandwidth statistic is the harness mean over 20 iterations. Two saved
  runs agree within 0.1% (1341.0 and 1339.7 GB/s). Treat the top values as
  indicative, not a certified peak.
- The source `unit_test/test_op_vllm_rms_norm.py` uses a silent reference
  fallback. Any earlier reporting of this test as a kernel check should be
  treated with suspicion; this lab removed that fallback.
