# mcoplib MoE gate template

Standalone, runnable extraction of mcoplib's `fused_moe_gate_deepseek` for
MetaX C500. The kernel computes sigmoid scores, adds a correction bias for
selection, selects grouped top-k experts, optionally renormalizes, and writes
FP32 routing weights plus INT32 expert ids.

## Source

- Repository: `MetaX-MACA/mcoplib`, commit
  `39511c53f37e309128284b5fd0097cbe3ee721de` (Apache-2.0).
- Operator: `op/fused_moe_gate_deepseek.cu`.
- Kernel: `kernel/fused_moe_gate_deepseek.cuh`.
- Reference and cases: `unit_test/test_fused_moe_gate_deepseek.py`.
- Benchmark runner: `benchmark/runners/mcoplib_mxbenchmark_fused_moe_gate_deepseek_runners.py`.

## Delta from the library

- Removed the `mcoplib_ops_params_info.hpp` / `mcoplib_ops_params_dump.hpp`
  includes and the two `DEBUG_*` calls. They are debug plumbing and do not
  change the kernel.
- Added a minimal pybind module and `build.sh`. The kernel math, launch table,
  argument checks and reference rule are unchanged.
- The test uses pytest instead of the library's unittest class; the benchmark
  uses torch events instead of the nvbench runner.

## Layout

```
src/fused_moe_gate.cu             host dispatch + pybind-facing function
src/fused_moe_gate_kernel.cuh     device kernel (verbatim from mcoplib)
src/fused_moe_gate.h              function declaration
src/pybind.cpp                    pybind module
reference.py                      torch reference (sigmoid + bias + grouped top-k)
tests/test_fused_moe_gate.py      correctness and rejection cases
bench/bench_fused_moe_gate.py     burst-amortized event timing
build.sh                          cucc + c++ build, no mcoplib package build
```

## Build

```bash
bash build.sh
```

Requires MACA 3.8.2.6, `cucc` from `/opt/maca/tools/cu-bridge/bin`, and
torch 2.10.0+metax. The build compiles one `.cu` with `cucc -x maca` and links
the pybind object against `libtorch_python` and `libmcruntime`.

## Test

```bash
CUDA_VISIBLE_DEVICES=4 python3 -m pytest tests/test_fused_moe_gate.py -q
```

Result: `8 passed` in 12.46 s on C500. The cases cover expert counts 256, 320,
384 and 448; group counts 8 and 1; FP16, BF16 and FP32; scale factors 1.0 to
10.5; an unsupported top-k and an unsupported int32 input.

## Benchmark

```bash
CUDA_VISIBLE_DEVICES=4 python3 bench/bench_fused_moe_gate.py \
  --json bench/bench_result.json
```

4096 tokens, 256 experts, top-k 8, 8 groups, 4 top-k groups, BF16, burst 32:

| run | median ms | min ms | max ms |
|---|---:|---:|---:|
| kernel | 0.121240 | 0.121040 | 0.121440 |
| A/A | 0.121268 | 0.121048 | 0.122152 |
| torch reference | 0.454976 | 0.446776 | 0.456784 |

The reference allocates its own outputs on every call; the ratio (3.75x) is
illustrative, not a comparison against a tuned library. The A/A run shows the
same-process noise is below 1%.

## Landing map

| Standalone | mcoplib |
|---|---|
| `src/fused_moe_gate.cu` | `op/fused_moe_gate_deepseek.cu` |
| `src/fused_moe_gate_kernel.cuh` | `kernel/fused_moe_gate_deepseek.cuh` |
| `tests/test_fused_moe_gate.py` | `unit_test/test_fused_moe_gate_deepseek.py` |
| `bench/bench_fused_moe_gate.py` | `benchmark/runners/mcoplib_mxbenchmark_fused_moe_gate_deepseek_runners.py` |
| `src/pybind.cpp` | `op/pybind.cpp` (`m.def("fused_moe_gate_deepseek", ...)`) |

The library build target is `mcoplib.op`; the op is registered through the
shared `pybind.cpp`, not a per-op module.

## Adaptation seams

- **Kernel header.** Replace the top-k selection and group mask with the new
  rule; keep the block-per-token mapping when the expert count fits the block.
- **Host launch table.** `LAUNCH_MOE_GATE` lists the supported
  `(shared_experts, experts, groups, topk, moe_type)` tuples. Add a tuple for a
  new shape; the function rejects unknown combinations.
- **Reference.** Keep the reference independent of the kernel; compare sorted
  rows because the top-k order is not stable.
- **Test and benchmark shapes.** The expert counts are the tuples wired in the
  source launch table; keep at least one grouped and one ungrouped case.

## Limits

- The template covers the gate only, not the expert GEMM or the scatter.
- The source `AT_DISPATCH_FLOATING_TYPES_AND2` accepts `float64`, but the
  kernel prints `fused_moegate_topk unsupported double type.` and returns
  without writing. Use FP16, BF16 or FP32; the rejection test uses int32.
- The kernel is C500-validated only. C550 is the same xcore1000 family but was
  not run here; C600U is a different target.
