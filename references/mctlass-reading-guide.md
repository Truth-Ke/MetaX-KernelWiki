# How to Read mcTlass

mcTlass is CUTLASS-shaped. Read it top-down; never start at `mma_sm80.h` and
guess the chip. For an authoring recipe (which API to use, valid template
arguments, build/run skeleton and optimization knobs), continue to
`wiki/api/mctlass-authoring-guide.md` after this reading map.

For the public 2.20.2-only layers, read `wiki/api/mctlass-public-core.md`
(Array/Matrix/TensorRef/numeric traps) and
`wiki/api/mctlass-public-transform.md` (predicated/regular iterators and thread
maps). For which repository actually instantiates which surface, read
`wiki/kernels/mctlass-integration.md`; do not infer a GEMM consumer from a
vendored `csrc/mctlass` directory.

## Layer stack

```text
Application / operator
  -> mctlass::gemm::device::Gemm          (device API, arguments, workspace)
  -> DefaultGemm / kernel configuration   (template selection)
  -> GemmKernel                            (CTA tile, mainloop, epilogue)
  -> ThreadblockMma                        (shared-memory iterators, warp tile)
  -> WarpMma                               (fragments, per-warp MMA)
  -> arch::Mma<...>                        (MACA builtin mapping)
  -> mxcc builtin / instruction
```

For each layer ask: why does it exist, what data does it take/produce, what is
decided at compile time vs runtime, and which MACA code does it lower to?

## Two products, one name

| | mcTlass Base | mcTlassEx |
|---|---|---|
| Form | C++ header templates | SDK specialized APIs + Python package |
| Use | build/compose GEMM kernels | reuse existing GEMM/MoE/quant kernels |
| Evidence | SDK headers, public repo | SDK headers, `mctlassEx`, consumer code |
| Typical APIs | `gemm::device::Gemm`, `GemmShape`, epilogue, layout | `mctlassMoeGemm`, `MacaDefaultMaskedGroupedGemm`, `ScaledGEMM`, `FusedMoeGEMM` |

Do not call `mctlassMoeGemm` "an mcTlass example". It is an Ex API with its own
contract, version and constraints.

## Template parameters to record

`ElementA/B/C`, `LayoutA/B/C`, `ElementAccumulator`, `ElementCompute`,
`OpClass`, `ArchTag`, threadblock shape, warp shape, instruction shape,
epilogue, threadblock swizzle, stages, alignment, cache operation.

The mcoplib INT8 masked grouped GEMM config (`128x128x256` CTA,
`64x64x256` warp, `16x16x16` instruction) is one real configuration, not a
universal optimum.

## Three separations that prevent most mistakes

1. **ArchTag ≠ chip.** `Sm80` is a template tag. C500/C550 mapping requires
   `__MACA_ARCH__` and SDK evidence.
2. **Template warp ≠ hardware wave.** `NUM_THREADS_PER_WARP` may be 32 while
   C500 hardware wave is 64; mcTriton/TileLang may use 64-lane logical warps.
3. **Kernel selection ≠ execution.** `get_kernel_m` / `gemm_kernel_mnk` picks
   a kernel shape; a different call builds `Arguments` and launches.

## Async copy

There are two distinct paths:

- NVIDIA PTX `cp.async` — disabled in the MACA branch.
- MACA builtin — the installed SDK uses
  `__builtin_mxc_ldg_b{32,64,128}_bsm[_predicator]` with
  `__builtin_mxc_arrive`/`__builtin_mxc_barrier`; the public 2.20.2 snapshot
  declares `_vmov_cp_async` instead. Do not copy the public spelling into an SDK
  build.

Record initiating threads, transfer granularity, shared layout, barrier
counts, wait conditions, buffer lifetime, stage dependencies, and whether real
copy/compute overlap was demonstrated. Do not write "MACA has no async copy"
because the CUDA path is disabled. Exact public/SDK lines are in
`wiki/languages/mctlass.md` and `wiki/api/mctlass-threadblock-mma.md`.

## What to capture for every API

Name, header, SDK version(s), chip scope, dtype/layout/alignment, shape and
group-size constraints, scale/zero-point format, padding/expert-ID rules,
kernel-selection knobs, workspace/stream, failure modes, consumer examples,
test/benchmark evidence, commit URL.
