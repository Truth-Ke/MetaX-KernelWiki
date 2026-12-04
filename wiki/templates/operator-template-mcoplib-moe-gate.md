---
id: template-mcoplib-moe-gate
title: "mcoplib MoE gate operator template"
type: template
library: mcoplib
language: cuda-cpp
chips: [c500]
tags: [maca, metax, moe, routing, topk, cuda-cpp, build]
template_path: artifacts/templates/mcoplib-moe-gate
source_repo: mcoplib
source_commit: 39511c53f37e309128284b5fd0097cbe3ee721de
source_paths:
  - op/fused_moe_gate_deepseek.cu
  - kernel/fused_moe_gate_deepseek.cuh
  - unit_test/test_fused_moe_gate_deepseek.py
  - benchmark/runners/mcoplib_mxbenchmark_fused_moe_gate_deepseek_runners.py
validation:
  status: verified
  chip: c500
  device: "physical GPU 4 via CUDA_VISIBLE_DEVICES=4 (logical 0)"
  commands:
    - "bash build.sh"
    - "CUDA_VISIBLE_DEVICES=4 python3 -m pytest tests/test_fused_moe_gate.py -q"
    - "CUDA_VISIBLE_DEVICES=4 python3 bench/bench_fused_moe_gate.py --json bench/bench_result.json"
  results:
    - "8 passed"
    - "4096x256 bf16: median 0.121240 ms, A/A 0.121268 ms, reference 0.454976 ms"
  date: "2026-12-04"
related:
  - template-kernel-archetypes
  - kernel-moe
  - pattern-moe-routing-corruption
sources:
  - repo-mcoplib-readme
  - sdk-maca-3-8-2-6
evidence_basis:
  - "8/8 correctness cases pass on C500 physical GPU 4"
  - "Benchmark 0.121240 ms median with A/A 0.121268 ms at burst 32"
  - "Source pinned at mcoplib 39511c53f37e309128284b5fd0097cbe3ee721de"
confidence: verified
---

# mcoplib MoE gate operator template

Use this template when the operator is a fused MoE gate: sigmoid or softmax
scores, a correction bias for selection, grouped top-k, optional
renormalization, routed scaling, and optional shared experts. It is the
`mcoplib` implementation path; the kernel pattern card is
`template-kernel-archetypes` (MoE routing).

The standalone tree is `artifacts/templates/mcoplib-moe-gate/`. It is derived
from mcoplib at `39511c53f37e309128284b5fd0097cbe3ee721de`; the kernel math and
launch table are unchanged, the debug trace/dump plumbing is removed, and the
test/benchmark harness is rewritten in pytest + torch events.

## Files

```
src/fused_moe_gate.cu             host dispatch + pybind-facing function
src/fused_moe_gate_kernel.cuh     device kernel (verbatim)
src/fused_moe_gate.h              declaration
src/pybind.cpp                    pybind module
reference.py                      torch reference
tests/test_fused_moe_gate.py      correctness and rejection cases
bench/bench_fused_moe_gate.py     burst-amortized event timing
build.sh                          cucc + c++ build
```

## Build, test, benchmark

```bash
bash build.sh
CUDA_VISIBLE_DEVICES=4 python3 -m pytest tests/test_fused_moe_gate.py -q
CUDA_VISIBLE_DEVICES=4 python3 bench/bench_fused_moe_gate.py --json bench/bench_result.json
```

The build uses `cucc -x maca` and the torch headers; it does not build the
mcoplib package. The test imports the built module directly.

## Landing map

| Standalone | mcoplib |
|---|---|
| `src/fused_moe_gate.cu` | `op/fused_moe_gate_deepseek.cu` |
| `src/fused_moe_gate_kernel.cuh` | `kernel/fused_moe_gate_deepseek.cuh` |
| `src/pybind.cpp` | `op/pybind.cpp` (`m.def("fused_moe_gate_deepseek", ...)`) |
| `tests/test_fused_moe_gate.py` | `unit_test/test_fused_moe_gate_deepseek.py` |
| `bench/bench_fused_moe_gate.py` | `benchmark/runners/mcoplib_mxbenchmark_fused_moe_gate_deepseek_runners.py` |

The library build target is `mcoplib.op`. The op is registered in the shared
`op/pybind.cpp`; there is no per-op module.

## Adaptation seams

- **Kernel header.** The block is one token, the block size is the expert
  count, and the warp sort selects the top-k. Replace the selection rule or the
  group mask there; keep the sorted-row comparison in the test.
- **Host launch table.** `LAUNCH_MOE_GATE` lists the supported
  `(shared_experts, experts, groups, topk, moe_type)` tuples. Add the new shape
  or remove unsupported tuples; the function rejects unknown combinations.
- **Reference.** Keep `reference.py` independent of the kernel. The top-k
  order is not stable; compare sorted rows.
- **Test shapes.** The 256/320/384/448 expert counts are the tuples wired in
  the source launch table; keep one grouped and one ungrouped case.

## Validation

C500, physical GPU 4 via `CUDA_VISIBLE_DEVICES=4` (logical 0), MACA 3.8.2.6,
`cucc` 1.0.0 (`890c70f3aa`), torch 2.10.0+metax.

- Build: `build.sh` exit 0; the module imports.
- Correctness: 8 passed. Expert counts 256, 320, 384 and 448; groups 8 and 1;
  FP16, BF16 and FP32; scales 1.0 to 10.5; unsupported top-k and int32 input
  rejected.
- Benchmark: 4096 tokens x 256 experts, top-k 8, 8 groups, 4 top-k groups,
  BF16, burst 32. Kernel median 0.121240 ms, A/A 0.121268 ms, torch reference
  0.454976 ms. The reference allocates per call; the 3.75x is illustrative, not
  a tuned-library comparison.

## Limits

- Gate only; the expert GEMM and scatter are out of scope.
- `float64` is accepted by the dispatch macro but the kernel prints
  `fused_moegate_topk unsupported double type.` and returns without writing.
  Use FP16, BF16 or FP32; the rejection test uses int32.
- C500 only. C550 is the same xcore1000 family but was not run; C600U is a
  different target.
