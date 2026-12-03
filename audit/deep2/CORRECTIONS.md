# Deep-pass 2 cross-check corrections

Independent locator cross-check (170 samples over s01-s17, 60+ consumer
locators) found five report-level precision errors. None changes a headline
conclusion; the pages were checked separately and one propagated locator list
was fixed.

| Report | Original statement | Correction | Page impact |
|---|---|---|---|
| s02 warp MMA | bf16 16x8x8 atom `MCTLASS_NOT_IMPLEMENTED()` at `arch/mma_sm80.h:117` | The macro is at `:128`; `:117` is an asm operand line. The atom is `#if 0` at `:107`. | none |
| s05 BLAS3 split-K | `mma_sm60.h:909,996` both index `ptr_D[n*kM+m]` | `:898` reads `n*kM+m` (RowMajor inner product); `:909` writes `m*kN+n`; `:996` is the ColumnMajor write and is self-consistent. The RowMajor read/write pair is internally inconsistent. | none |
| s06 threadblock | "the primary and eight specializations" define `MacaSpecialTag` | The primary plus seven specializations do; S6 (`mma_multistage.h:4101`) has only the template parameter. | page already correct |
| s09 epilogue | `MacaEpilogueDirectStore` appears only at its definition and constructor | The adapter at `threadblock/default_epilogue_direct_store.h:72-86` names it; the adapter itself has no caller. | `mctlass-epilogue.md` wording corrected |
| s15 arch compiler | `_clamp` symbols at `cc:2477/2503/2588/2605/2630/2645`; selection `cc:2462-2480` | `cc:2605-2606` and `cc:2645-2646` are the non-clamp `else` branch; clamp sites are `2477,2503,2588-2589,2630-2631` plus gated `2471,2497,2584,2586,2601,2603`; selection starts at `cc:2470`, `cc:2462` is the signature. | `mctlass-arch-mma.md:335` corrected |

Also fixed in this pass:

- Coverage reached 100% for the public-tree slices (s01-s16) and the consumer
  slices (c01-c08).
- `wiki/api/mctlass-gemm-kernel-catalog.md` qualifies the `GemmSplitKParallel`
  locators as `gemm/kernel/`, because the same-named device file has unrelated
  content at those lines.

SDK label note: `/opt/maca` is a symlink to `/opt/maca-3.8.2`. The installed
MCTLASS headers declare 2.10.0 inside MACA 3.8.2.6; "SDK 2.10.0" and "SDK
3.8.2.6" name the same tree, not two.

## Consumer cross-check corrections (R6)

| Finding | Correction | Files |
|---|---|---|
| W4A16 claimed `int32` accumulation | The class typedef is `int32_t`, but `run_w4a16` instantiates `gemmMoeConfig<...,float,...>` and `MacaLinearCombinationMoe<float,2,...>` (`mctlass_moe_gemm.h:2404-2520`); W4A16 accumulates in float. Only W8A8 uses int32. | `mctlass-integration.md`, `mctlass-ex-fused-moe.md` |
| vLLM pin cited `maca_private.txt:25,10` | torch is line 9 (line 10 is torchaudio); triton is line 13, deep_gemm line 38. | `mctlass-integration.md`, `mctlass-ex-fused-moe.md`, `quantization.md`, `report-c07.md` |
| McFlashInfer called "compile-only" | Its include closure is unsatisfied, so the TU cannot compile at this pin. Relabeled "source-instantiated; not compilable". | `mctlass-integration.md` |
| vLLM C++ called "compiled" | `scaled_mm_c2x.cu` is built only when `SCALED_MM_2X_ARCHS` is non-empty; the MACA build is unverified and serving uses the wheel. | `mctlass-integration.md` |
| FlashMLA/flashattn called "not-a-consumer" while the page definition included them | The page now separates operator consumers from type-layer consumers; both are type-layer consumers, tilelang is not a consumer. | `mctlass-integration.md` |
| All vendors said to carry 2017-2023 + MetaX 2026 lines | 262/475 headers per vendor are 2017-2023, 178 remain 2017-2022; only FlashMLA's LICENSE.txt has the MetaX 2026 line (the other two dropped LICENSE.txt). | `mctlass-integration.md`, `README_MX.md`, `report-c09.md` |
| Minor locators | `moe_fused_w4a16.cpp:4-11`; `gemm_tn_configure.h:68-95` (file is 95 lines); FlashMLA `setup.py:350-351`; McFI `matrix.h:7828,7848,14008,14028`. | consumer pages/reports |

## Warp/threadblock cross-check corrections (R2)

The SDK double-accumulator insertion boundary is after public `:9337`, not
`:9073`; the pages were corrected. Report s01/s02 still carry the old boundary
in their prose; page locators are authoritative.

## Cross-page consistency corrections (R7/R4)

- `lang-mctlass` called the mode enum `GemmKind` and cited `:406-411`. The
  public enum is `GemmUniversalMode` at `gemm/gemm.h:404-410`, SDK
  `:404-412` (two extra values at `:409-410`); SDK `GemmKind` is a different
  `library/library.h` enum.
- `arch-mma` had one residual `set_slice_3x3` locator pair; now lists all four
  definitions.
- `authoring-guide` attributed the empty `MacaMmaTensorOp::operator()` to the
  public `DefaultGemm` path; public has no `MacaMmaTensorOp`. The empty path is
  the SDK `MacaDefaultMmaTensorOp` shim. The "everything that computes is
  SDK-only" bullet now distinguishes `maca_*` production files from the public
  Maca layout fast paths.
- `version-claims` said consumer repos bundle "supersets"; they are neither
  supersets nor linear successors.
- Vendor counts aligned: 395 shared mctlass headers, 80/86/86 byte-identical to
  SDK, 80/88/88 to public; changed headers 315/307/307; McFlashInfer 86 of 395.
- `public-core` Matrix span corrected to `:60-14092` (4x4 starts `:12315`).
- Conv ranges: multistage `:565-1043`; fprop `:1985-2100`.
- SDK-only count labeled 254 `.h` + 2 `.hpp` = 256 files.
- Precompute-iterator line counts use logical lines: public 4,959 / SDK 5,875
  (`wc -l` 4,958/5,874 because neither file has a final newline).
- SDK Maca-named count labeled files (178) vs paths (190); FlashMLA 548 =
  475 + 71 + 2 metadata; migration says 652 files (650 `.h` + 2 `.hpp`) plus
  one mctlassEx header.
- `mctlass-gemm-kernel-catalog`, `mctlass-threadblock-catalog` and
  `mctlass-warp-policy-catalog` now declare `version_sensitive` and are in the
  registry.
- `public-core` and `public-transform` gained a minimal code snippet;
  `public-core` gained `evidence_scope: family-inherited`.
- `lang-mctlass`'s `mctlass_ex.h` xcore1500/1600 compile claim is now scoped to
  the earlier SDK sanity check; only xcore1000 was re-run in the authoring lab.

## GEMM/commit cross-check corrections (R1)

Report s04 said the four SDK-added `DefaultMmaCore<...,GemmShape<16,16,4>,...>`
cores select the Maca `kernel::GemmUniversal` specialization. They are fp64
cores with 64-bit-scaled layouts and cannot match the 16-/8-bit `enable_if`
pairs at `gemm_universal.h:705-742`; they fall back to the primary. Report s04
now says so. The commit page's stale reference to an untracked byte-identical
slice copy under the mcTlass worktree was removed; the copy no longer exists.


