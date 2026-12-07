# MetaX KernelWiki — Index

Agent entry points for MACA kernel work. Start with `SKILL.md` for the query
protocol; this page is a human-readable map.

## Start here

All commands run from the skill root. `SKILL.md` shows the short command path
for each task; `references/workflows.md` has the full recipe with commands, stop
conditions and output contract.

| Task | Start with | Full recipe |
|---|---|---|
| Find an implementation | `python3 scripts/query.py "W4A16 fused MoE" --chip c500 --dtype bf16 --has-code --compact` | [select-implementation](references/workflows.md#select-implementation) |
| Get exact code | `python3 scripts/get_code.py --kernel kernel-grouped-gemm --list-variants` | [trace-code](references/workflows.md#trace-code) |
| Debug a wrong result | `python3 scripts/get_page.py kernel-quantization --follow-sources --body-only` | [debug-wrong-answer](references/workflows.md#debug-wrong-answer) |
| Optimize a kernel | `python3 scripts/query.py --symptom wave-tail --chip c500 --compact` | [optimize-kernel](references/workflows.md#optimize-kernel) |
| Benchmark and promote | `python3 scripts/query.py --benchmark-status measured-unverified --compact` | [benchmark-and-promote](references/workflows.md#benchmark-and-promote) |
| Check version / chip | `python3 scripts/query.py --type api --sdk 3.8.2.6 --no-sdk-fallback --compact` | [version-chip-check](references/workflows.md#version-chip-check) |

### Reference map

- **New to the KB** → `references/primer.md`
- **Choosing a programming route** → `references/mctlass-reading-guide.md`
- **Source conflicts / precedence** → `references/source-precedence.md`
- **Unfamiliar operator / no direct page** → `references/kernel-bases.md`
- **Worked query patterns** → `references/examples.md`
- **Task contract and promotion** → `references/agent-usage.md`

## Operator implementation templates

- `wiki/templates/kernel-archetypes.md` — nine kernel-shape cards: elementwise, row reduction, scan, GEMM, attention, MoE routing, stencil/convolution, gather/scatter, transpose
- `wiki/templates/operator-template-mcoplib-moe-gate.md` — mcoplib MoE gate, standalone tree + landing map, C500-validated
- `wiki/templates/operator-template-mctlass-dense-gemm.md` — mcTlass dense GEMM, standalone tree + SDK landing map, C500-validated
- `wiki/templates/operator-template-mcflashinfer-batch-decode.md` — McFlashInfer paged decode, standalone JIT tree + landing map, C500-validated
- `queries/by-template.md` — generated index
- [By operator](queries/by-operator.md) — contracts and worked trees
- [Operator coverage gaps](queries/coverage-gaps.md) — missing entries for tracked operators

## MCTlass / MCTlassEx (v2 primary route)

- `wiki/languages/mctlass.md` — Base template model, public/SDK diff and layer stack
- `wiki/api/mctlass-authoring-guide.md` — decide the API, instantiate it, build and verify it
- `wiki/api/mctlass-example-dense-gemm.md` — compile-verified C500 FP16/BF16 dense example
- `wiki/api/mctlass-device-gemm.md` — device GEMM API, arguments and default selection
- `wiki/api/mctlass-gemm-kernel-catalog.md` — every kernel class and Maca* factory
- `wiki/api/mctlass-threadblock-mma.md` — CTA tile, stages/async copy, mainloop and class catalog
- `wiki/api/mctlass-warp-mma.md` — warp tile, fragments, policies and conversions
- `wiki/api/mctlass-arch-mma.md` — MACA builtins and MMA mapping
- `wiki/api/mctlass-layout.md` — row/column/tensor-op layouts and transform iterators
- `wiki/api/mctlass-public-transform.md` — public transform iterators, predicates and thread maps
- `wiki/api/mctlass-public-core.md` — public Array/Matrix/TensorRef/numeric core and its traps
- `wiki/kernels/mctlass-integration.md` — per-repo consumer reachability map
- `wiki/api/mctlass-epilogue.md` — accumulator → output
- `wiki/api/mctlass-conv.md` — Conv2d/Conv3d implicit GEMM
- `wiki/api/mctlass-reduction.md` — TensorReduction / ReduceSplitK / maca_reduction
- `wiki/techniques/mctlass-optimization-map.md` — optimization → exact template knob
- `wiki/api/mctlass-ex-fused-moe.md` — FusedMoeGEMM / mctlassMoeGemm
- `wiki/api/mctlass-ex-masked-grouped-gemm.md` — masked/contiguous grouped GEMM
- `wiki/api/mctlass-ex-scaled-gemm.md` — ScaledGEMM / W8A8
- `wiki/kernels/grouped-gemm.md` — cross-repo grouped GEMM variants
- `wiki/kernels/moe.md` — MoE gating + grouped GEMM
- `data/mctlass-api-index.yaml` — machine-readable API ledger
- `sources/sdk/3.8.2.6/environment.md` — installed SDK/header manifest

## Kernels

- `wiki/kernels/rmsnorm.md`
- `wiki/kernels/layernorm.md` — LayerNorm, fused-add, Ada, backward
- `wiki/kernels/elementwise.md` — streaming add, bias add, dropout
- `wiki/kernels/flash-attention.md`
- `wiki/kernels/flashmla.md`
- `wiki/kernels/paged-attention.md`
- `wiki/kernels/rope.md`
- `wiki/kernels/moe.md`
- `wiki/kernels/quantization.md`
- `wiki/kernels/linear-attention.md`
- `wiki/kernels/sampling.md`
- `wiki/kernels/grouped-gemm.md` — grouped/masked grouped GEMM
- `wiki/kernels/dense-gemm.md` — dense BF16/FP8 GEMM
- `wiki/kernels/activation.md` — SiLU/SwiGLU/GELU and fused gated activations
- `wiki/kernels/kv-cache.md` — KV write, reshape, FP8 quant, paged/MLA layout
- `wiki/kernels/reduction-scan.md` — cumsum/cumprod (C500 segmented regression)

## Hardware

- `wiki/hardware/c500.md` — runtime-verified C500 profile
- `wiki/hardware/c550.md` — source-reported/inferred C550 profile
- `wiki/hardware/maca-execution-model.md` — AP / PEU / wave / VPG
- `wiki/hardware/memory-hierarchy.md` — registers, shared, L2, HBM
- `wiki/hardware/matrix-compute.md` — MMA units and instruction families
- `wiki/hardware/compiler-targets.md` — mxcc, `__MACA_ARCH__`, xcore1000/1500

## Techniques

- `wiki/techniques/vectorized-loads.md`
- `wiki/techniques/shared-memory-tiling.md`
- `wiki/techniques/swizzling.md`
- `wiki/techniques/double-buffering.md`
- `wiki/techniques/persistent-kernels.md`
- `wiki/techniques/split-k.md`
- `wiki/techniques/fine-grained-quantization.md`
- `wiki/techniques/epilogue-fusion.md`
- `wiki/techniques/wave-reduction.md`
- `wiki/techniques/async-copy-maca.md`
- `wiki/techniques/wave-filling-tiles.md` — tile selection for a whole-wave grid
- `wiki/techniques/dispatch-cost-model.md` — measured program/split selection
- `wiki/techniques/host-device-geometry-parity.md` — one geometry, host and device
- `wiki/techniques/moe-align-barrier-sentinel.md` — MoE align prefix/fill contract
- `wiki/techniques/stride-and-empty-state-contract.md` — strides and `-inf` states
- `wiki/techniques/topk-aligned-vectorization.md` — aligned-middle top-k vectors

## Languages

- `wiki/languages/mctlass.md`
- `wiki/languages/mxcc.md`
- `wiki/languages/tilelang-maca.md`
- `wiki/languages/mctriton.md`
- `wiki/languages/cuda-cpp-maca.md`

## Patterns

- [Compiler build reproducibility and benchmark provenance](wiki/patterns/build-reproducibility.md)

- `wiki/patterns/memory-bound.md`
- `wiki/patterns/compute-bound.md`
- `wiki/patterns/low-occupancy.md`
- `wiki/patterns/register-pressure.md`
- `wiki/patterns/shared-memory-pressure.md`
- `wiki/patterns/wave-tail.md`
- `wiki/patterns/pipeline-stalls.md`
- `wiki/patterns/reduction-bottleneck.md`
- `wiki/patterns/moe-expert-imbalance.md`
- `wiki/patterns/silent-wrong-answer.md`, `silent-no-launch.md` — silent failures
- `wiki/patterns/int-overflow.md`, `cache-layout-mismatch.md` — offset/layout traps
- `wiki/patterns/arch-gated-kernel.md`, `wave64-partial-mask.md` — arch/wave gates
- `wiki/patterns/op-schema-drift.md` — installed-wheel schema drift
- `wiki/patterns/moe-routing-corruption.md`, `strided-layout-misread.md` — data contracts
- `wiki/patterns/split-k-accumulation-drift.md`, `vector-access-boundary-fault.md`
- `wiki/patterns/attention-merge-empty-state.md`, `warp-lane-assumption.md`

## Migration

- `wiki/migration/cuda-to-maca.md`
- `wiki/migration/cutlass-to-mctlass.md`
- `wiki/migration/c500-to-c550.md`
- `wiki/migration/tilelang-cuda-to-maca.md`

## Query indices

- `queries/by-kernel-type.md`
- `queries/by-api.md`
- `queries/by-technique.md`
- `queries/by-chip.md`
- `queries/by-sdk.md`
- `queries/by-repo.md`
- `queries/by-language.md`
- `queries/by-programming-model.md`
- `queries/by-hardware-feature.md`
- `queries/by-problem.md`
- `queries/by-version.md`

## Status

Run `python3 scripts/repo_status.py`. Frozen repository heads and the corpus
cutoff are in `data/repos.yaml` and `data/refresh-cutoff.yaml`.
