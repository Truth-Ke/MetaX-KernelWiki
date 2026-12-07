---
id: lang-mctlass
title: mcTlass C++ template model
type: language
chips: [c500, c550]
tags: [mctlass, mctlass-base, mctlass-ex, template-programming, arch-tag, async-copy, api-contract]
related: [api-mctlass-device-gemm, api-mctlass-device-gemm, api-mctlass-threadblock-mma, api-mctlass-warp-mma, api-mctlass-arch-mma, api-mctlass-threadblock-mma, api-mctlass-public-core, api-mctlass-public-transform]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, doc-mcoplib-code-structure, doc-metax-mxmaca-language-compiler, doc-metax-c550-product-summary, repo-flashmla-kernel-traits, exp-c500-mctlass-base-gemm-mismatch]
reproducibility: snippet
confidence: verified
evidence_basis: "Installed SDK 3.8.2.6 headers (MCTLASS 2.10.0) plus the C500 Base GEMM negative lab are the primary evidence. Header-tree claims come from SHA256 comparison of all 396 public 2.20.2 headers against /opt/maca/include/mctlass and a full read of the unified diff for all 48 differing files (2026-12-03). The 39 core utility headers (17,744 lines) and matrix.h (14,129 lines) were read line-by-line and SHA256-compared: 32/39 utility headers byte-identical, 7 differ, and matrix.h differs only by four same-line set_slice3x3/set_slice_3x3 renames. Host probes used mxcc 1.0.0 with -maca-host-only; no device runtime was executed. Public 2.20.2 is lineage only and its matrix.h does not parse. No preferred implementation is claimed."
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass C++ template model

mcTlass is a CUTLASS-shaped, header-only C++ template library for MACA. It is the
Base layer under MCTlassEx. The public repo and the installed SDK do **not**
contain the same code, and neither is a strict superset of the other.

## Two artifacts, one lineage

| Artifact | Content | Use |
|---|---|---|
| Public `MetaX-MACA/mcTlass` branch 2.20.2 (`3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`) | 396 `.h`, no `version.h`, no `frontend_op/`, no build system; `README_MX.md` says "MCTLASS 2.10" | structure/history |
| Installed SDK `/opt/maca/include/mctlass` (MACA 3.8.2.6) | 652 files (650 `.h` + 2 `.hpp`), `version.h` = **2.10.0**, 256 SDK-only files, 178 `[Mm]aca`-named files (190 paths including directories) | compile-time truth |
| FlashMLA `csrc/mctlass` (`b246af1`) | 475 mctlass + 71 cute headers (cute is SDK-derived; see below), no `version.h`; CUTLASS-3.x lineage with Stream-K/ell/sparse-row additions absent from public 2.20.2 | consumer type layer; not an SDK overlay |
| flashattn vendored `csrc/mctlass` (`8f27984`) | 475 + 71 headers (cute is SDK-derived); same 151-file addition set as FlashMLA; code-identical to it except five comment-only files in the gemm device/kernel slice, plus eight files across the root/arch and transform slices (seven comment-only, one behavioral bf16 fast-cvt guard) | consumer type layer; generated TUs |
| McFlashInfer vendored `3rdparty/mcTlass` (`4d23f89`) | 475 + 71 headers (cute is SDK-derived); trimmed CuTe SM80 subset | source-instantiated grouped GEMM |
| Installed Python `mctlassEx` 0.1.1+metax3.8.2.2torch2.10 | six modules + two `.so` (`ScaledGEMM`, `FusedMoeGEMM`, `ContinuousGroupedGEMM`, `MaskedGroupedGEMM`, `HcPrenormGEMM`, `__init__`) | a third version axis; see `vs-mctlassex-0.1.1` |

The vendored `mctlass/` trees are a fourth artifact class, not copies of public
2.20.2 and not the SDK. Their `cute/` directories are a separate case: the
installed SDK ships `/opt/maca/include/cute` with the same 71 relative paths,
and the consumer copies are SDK-derived (counts below). FlashMLA's consumer
translation units include only
`mctlass/mctlass.h`, `array.h`, `bfloat16.h`, `fast_math.h`,
`numeric_conversion.h`, `numeric_types.h` and `layout/layout.h`; `arch/mma.h`
pulls `gemm/gemm.h` base types only. No FlashMLA or flashattn TU reaches
`gemm/device/*` or `gemm/kernel/*`, so the full 92-file device/kernel slice is
exported-but-dead at those pins. McFlashInfer is the exception: it
source-instantiates `device::GemmGrouped` against its own copy.

The public tree is a source derivative of NVIDIA CUTLASS 2.10.0: 394/395 upstream
header paths exist, 393/396 headers retain the NVIDIA copyright, and there are blind
`cu→mc` rename artifacts. One public-only-looking header,
`gemm/warp/mma_tensor_op_tile_precompute_iterator.h`, is MetaX-added (absent from
CUTLASS 2.10.0/2.11.0, no NVIDIA copyright); the SDK also carries it, and the SDK
version is heavily extended. It is not a GitHub fork object and there is no vendor
statement naming the CUTLASS version. SDK `version.h` reports `2.10.0`.

### Vendored consumer trees (source-read, no runtime)

The attention vendors' `mctlass/` trees are a separate artifact class, not
copies of either tree above; their `cute/` directories are SDK-derived (counts
below). Locators in this subsection are **vendor-tree lines only** for
`mctlass/`; they do not re-open in the public or SDK headers.

| Vendor tree | Pin | Audited content | Identity |
|---|---|---|---|
| FlashMLA `csrc/mctlass` | `b246af19465084b1a97d4de480c3ea0c1b356e4c` (git tree object `01590543daf3d1454c50de6b428352d129004c9f`) | root/arch/detail/platform: 69 files / 45,606 lines; transform/reduction/thread/pipeline/collective: 55 files / 30,938 lines; all read to EOF | 475 `mctlass/` + 71 `cute/` headers (cute is SDK-derived; see below), no `version.h` |
| flashattn `csrc/mctlass` | `8f279843ce18cb5c1c9e695267e28060d0b6273c` | same slices; 69 files / 45,636 lines | 475 + 71 headers (cute is SDK-derived), no `version.h` |

- **Content-distinct from public and SDK.** In the 69-file slice, 69/69 files
  `cmp`-differ from public 2.20.2 (`3d125cd`); in the flashattn copy 7/69 are
  byte-identical to SDK 3.8.2.6, so the SDK copy is also a different file set.
  Widths show the divergence: vendor `array.h` 2,461 lines vs SDK 585, vendor
  `numeric_conversion.h` 2,649 vs SDK 1,815, vendor `mma_sm80.h` 2,339 vs SDK
  3,066, vendor `mctlass.h` 245 vs SDK 209. No public/SDK line range addresses
  the vendor copy.
- **The two vendors are near-identical.** 61/69 files in the 69-file slice are
  byte-identical between FlashMLA and flashattn. Across both audited slices, 8
  files differ: seven are comment-only (`arch/memory_sm75.h`,
  `arch/simd_sm60.h`, `complex.h`, `fast_math.h`, `quaternion.h`, `uint128.h`,
  `platform/platform.h`) and one is behavioral: flashattn
  `numeric_conversion.h:471` enables `__builtin_mxc_cvt_f32tobf16_fast` for
  `__MACA_ARCH__ == 1500 || 1600`, while FlashMLA enables it for 1500 only.
- **CuTe is SDK-shipped, not vendor-only.** Installed SDK 3.8.2.6 ships
  `/opt/maca/include/cute` with the same 71 relative paths as the consumer
  trees: SDK vs FlashMLA 60/71 identical by sha256 (11 differ), SDK vs
  flashattn 62/71 (9 differ), SDK vs McFlashInfer 62/71 (9 differ). Only
  public 2.20.2 (`3d125cd`) has no `cute/`. The consumer trees therefore carry
  SDK-derived `cute/` copies with fork/MACA modifications; do not describe
  `cute/` as vendor-only.
- **CuTe-era `mctlass/` headers (not the `cute/` directory).** 17 of the 55
  transform, reduction, thread and pipeline/collective files are vendor-only
  (absent from public and SDK): nine
  `gemm/collective/*`, `gemm/dispatch_policy.hpp`, two `pipeline/*`,
  `transform/collective/sm90_wgmma_transpose.hpp`, three `ell_*` headers and
  `regular_tile_access_iterator_pitch_linear_direct_conv.h`. The vendor
  `gemm/gemm.h` adds the 3.x bridge at `:428-477`, `:484-572` and `:609-614`
  and disables the TMA 128-bit alignment branch with `if (0)` at `:539-541`;
  the audited slice contains no `Maca*` layout/iterator names.
- **Consumer reachability.** FlashMLA's direct mctlass includes are seven
  headers: `mctlass/mctlass.h`, `array.h`, `bfloat16.h`, `fast_math.h`,
  `numeric_conversion.h`, `numeric_types.h`, `layout/layout.h`. flashattn's
  `csrc/flash_attn` set is five (`mctlass.h`, `numeric_types.h`, `array.h`,
  `numeric_conversion.h`, `layout/layout.h`), with `csrc/flash_api` adding
  `bfloat16.h` and `fast_math.h`. The transitive closure of the 55-file slice
  reaches only `gemm/gemm.h` and `transform/thread/unary_op.h`, so the
  collective/pipeline/reduction/transform bulk is exported-but-dead at these
  pins.
- **Build facts (FlashMLA).** `setup.py:395-425` adds `-D__FAST_HALF_CVT__`,
  `--use_fast_math`, `-Xclang -menable-no-nans` and `-fno-strict-aliasing`,
  and does **not** define `__FAST_BF16_CVT__`; the vendor include root is wired
  at `setup.py:435`. These are build-configuration facts, not runtime results.

Consumer-visible consequences are on `api-mctlass-public-core`,
`api-mctlass-arch-mma`, `api-mctlass-public-transform`,
`api-mctlass-reduction` and `api-mctlass-threadblock-mma`; kernel surfaces are on
`kernel-flashmla` and `kernel-flash-attention`.

## Version boundary: public 2.20.2 vs SDK MCTLASS 2.10.0

The branch label and the SDK version are **different version axes**. Branch 2.20.2 is
a vendor source branch containing the 2.10.0 Base lineage plus local edits; it is not
an SDK release number and not a newer drop of the installed SDK.

| Axis | Public 2.20.2 | Installed SDK 2.10.0 |
|---|---|---|
| Root | `/mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass` | `/opt/maca/include/mctlass` |
| Version signal | `README_MX.md:1` "MCTLASS 2.10"; no `version.h` | `version.h:4-7` `MCTLASS_MAJOR 2`, `MINOR 10`, `PATCH 0`; `getVersionString()="2.10.0"` |
| File count | 396 `.h` | 650 `.h` + 2 `.hpp` |
| Ex frontend | absent | `mctlass_ex.h` + `frontend_op/` (9 headers) + `/opt/maca/include/mctlassEx/mctlassEx.h` |
| Maca production stack | absent (only Maca *layout* primitives in the common `layout/*` headers) | `gemm/{device,kernel,threadblock}/maca_*`, `epilogue/*/maca_*`, `arch/maca_*` |
| Live async copy | `_vmov_cp_async` asm symbol (public `arch/memory_sm80.h:52-53`) | `__builtin_mxc_ldg_b{32,64,128}_bsm_predicator`; zero `_vmov_cp_async` declarations |
| MMA arch gating | blanket `MCTLASS_ARCH_MMA_SM80_ENABLED` | same **plus** `__MACA_ARCH__ == 1000` around the builtin bodies |
| `float8.h` | absent | SDK-only root header |
| Include closure | 396/396 `mctlass/...` includes resolve inside the public tree | 651/652 in normal mode; `float8.h:58` includes `mctlass/floating_point_nvrtc.h` only under `__MACACC_RTC__`, and that file is absent |

### What a build actually sees

- `mxcc -I$MACA_PATH/include` (the mcoplib CMake fatal-errors without it) resolves
  every `#include <mctlass/...>` to `/opt/maca/include/mctlass`. `version.h` then
  answers 2.10.0 even if the source tree checked out is branch 2.20.2.
- The public tree is include-closed (verified: every quoted `mctlass/...` target maps
  to one of its 396 files), but **include-closed is not buildable**. Public
  `matrix.h` fails at first inclusion (see "Public-tree buildability boundary"),
  so its include dir supplies the complete Base *path* set, not a compilable Base
  tree. Point `-I` at the SDK and use public for structure.
- The 396 shared relative paths cannot merge: a single `-I` order picks one tree for
  all of them. SDK-only paths are never shadowed, so public-first still resolves
  `mctlass/frontend_op/*` and `mctlass/arch/maca_*.h` from the SDK, while their
  `mctlass/...` includes resolve to public 2.20.2 headers. That mixed build has no
  vendor support; it is expected to fail because the public tree lacks
  `DefaultMacaEpilogueTensorOp`, `TensorOpMacaPolicy`, the double `MmaCore`
  specializations and the new `GemmUniversalMode` values these headers use
  (header read, not compiled).
- **Practical rule: never paste a public line range into an SDK build.** Line numbers
  agree only for the 348 byte-identical headers. For a differing header, locate the
  symbol in the tree the compiler actually uses, e.g.
  `grep -n '<symbol>' /opt/maca/include/mctlass/<path>`. Corollary: do not copy
  `_vmov_cp_async`, `set_slice3x3`, or `__1int2bfloat16_rn` snippets from public
  into SDK code; those spellings have no SDK definition.

## Public core and transform module census

The public tree's 396 headers contain a CUTLASS-shaped core utility layer, the
layout primitives, and the transform iterator tree. Two line-by-line passes
cover the core: 39 utility headers (17,744 lines: 38 root `*.h` plus
`platform/platform.h` and `thread/matrix.h`, excluding `matrix.h`) and
`matrix.h` itself (14,129 lines). SHA256 against SDK 2.10.0: **32/39 utility
headers byte-identical, 7 differ** (`bfloat16.h`, `device_kernel.h`,
`functional.h`, `half.h`, `numeric_conversion.h`, `numeric_types.h`,
`uint128.h`); `matrix.h` differs by four same-line
`set_slice3x3` -> `set_slice_3x3` renames and is otherwise byte-identical.

| Module | Public headers | Role | SDK 2.10.0 delta |
|---|---|---|---|
| Fixed-size geometry | `matrix.h` | `Matrix` 1x2..4x4, value semantics, row-major `Array` storage; used only by `quaternion.h` and the `core_io.h` printer | 4 same-line renames; no other diff |
| Scalar numerics | `half.h`, `bfloat16.h`, `tfloat32.h`, `integer_subbyte.h`, `numeric_types.h` | storage, alignment, rounding and limits for half, bf16, tf32 and subbyte ints; `sizeof_bits` | `half.h`/`bfloat16.h`/`numeric_types.h` differ (float8 ctors, builtin rename, `using v4i`); `tfloat32.h`/`integer_subbyte.h` identical |
| Arrays and storage | `array.h`, `array_subbyte.h`, `aligned_buffer.h`, `array_planar_complex.h`, `wmma_array.h` | register vs packed storage; `Array`, `AlignedArray`, `AlignedBuffer`, planar array, WMMA fragment array | all byte-identical |
| Conversion and math | `numeric_conversion.h`, `constants.h`, `functional.h`, `fast_math.h`, `real.h`, `relatively_equal.h`, `complex.h`, `quaternion.h`, `blas3.h` | rounding modes, converters, constants, functors, tolerance contracts | `numeric_conversion.h` and `functional.h` differ (SDK adds Maca converters and `maca_*`/`relu_backward`/`NumericLoading`); the other 7 identical |
| Coordinates and shapes | `coord.h`, `matrix_coord.h`, `tensor_coord.h`, `pitch_linear_coord.h`, `matrix_shape.h` | componentwise coordinate arithmetic and `dot` linear offsets | all byte-identical |
| Tensor access | `tensor_ref.h`, `tensor_view.h`, `tensor_ref_planar_complex.h`, `tensor_view_planar_complex.h`, `subbyte_reference.h` | non-owning pointer + layout (+ extent); subbyte reference proxies | all byte-identical |
| Platform and runtime | `platform/platform.h`, `mctlass.h`, `semaphore.h`, `predicate_vector.h`, `device_kernel.h`, `kernel_launch.h`, `trace.h`, `core_io.h`, `uint128.h` | type traits, macros/Status, semaphore, predicate vector, kernel shim, launch config, debug trace, host IO, 128-bit integer | `device_kernel.h` (SDK two-tile kernel) and `uint128.h` (printf disabled) differ; the other 7 identical |
| Dead | `thread/matrix.h` | `thread::Matrix`; no consumers | byte-identical |

The transform tree is a separate 25-header module (18,938 lines):
`transform/pitch_linear_thread_map.h`; `transform/thread/{transpose,unary_op}.h`;
21 `transform/threadblock/*` headers (predicated and regular tile/vector
access and iterator families, scale-bias and params); and
`transform/warp/vector_fragment_iterator.h`. All 25 paths exist in the SDK,
which adds `transform/threadblock/maca_predicated_tile_access_iterator.h`
(26 headers). The line-level iterator contract is on
`api-mctlass-public-transform`.

### Public-tree buildability boundary

1. **`matrix.h` fails at first inclusion.** Public 2.20.2 calls
   `m.set_slice3x3({...})` at `matrix.h:7828`, `:7848`, `:14008` and
   `:14028`, but declares only `set_slice_3x3` (`:7150`, `:8440`, `:11441`,
   `:12862`). The call is on the current instantiation, so lookup is
   non-dependent and the error fires while parsing the template body. Host
   probe: an empty TU including public `matrix.h` reports four `no member
   named 'set_slice3x3'` errors; an SDK `matrix.h` TU compiles with zero
   errors. The SDK uses `set_slice_3x3` at the same four lines.
2. **The blocker propagates through the core.** `matrix.h` is included by
   `quaternion.h:41` and `core_io.h:43`; `functional.h:42` includes
   `quaternion.h`; `trace.h:48` and `gemm/kernel/trmm_universal.h:45` include
   `core_io.h`; 35 public headers directly include `functional.h`. Host
   probe: including public `functional.h` fails at `matrix.h:7828`. So the
   public epilogue/reduction/conv/gemm-kernel headers that reach
   `functional.h` cannot be compiled from the public tree either.
3. **Public 2.20.2 is not a newer core.** The seven differing utility headers
   are older or smaller than the SDK's, not fixes: public `functional.h` is
   2,380 lines vs SDK 3,393; public `numeric_conversion.h` lacks the SDK
   `NumericArrayConverter<half_t,int8_t,N>` and `maca_bfloat16` converters;
   public `numeric_types.h` uses `typedef __NATIVE_VECTOR__(4,int)` instead
   of `using`, and has no `float8.h`; public `bfloat16.h:156` calls
   `__1int2bfloat16_rn` where the SDK calls `__int2bfloat16_rn`; public
   `device_kernel.h` lacks the SDK two-tile kernel; public `half.h` lacks the
   `float_e4m3_t`/`float_e5m2_t` constructors. Only the `matrix.h` rename is
   a public regression fixed in the SDK.
4. **What the public tree is still valid for.** The 32 byte-identical
   utility headers, all nine `layout/*` headers (per `api-mctlass-layout`),
   and the 25 common transform paths (all present in the SDK, with only
   whitespace in `predicated_tile_access_iterator_params.h`) carry the same
   code and are safe for structure and line-level reading. The 7 differing
   headers are not: locate their symbols in `/opt/maca/include/mctlass`.
5. **Compilable is not correct.** The SDK compiles `matrix.h`, but `at()` is
   column-major, unary minus returns zero, non-square `from_diagonal()` /
   `diagonal()` are wrong or OOB, `cross()` has a wrong y component, the
   subbyte `Array`/`TensorRef` contract is unsafe, tfloat32 limits collapse
   to zero, and `Semaphore`/`uint128_t` are not what their names suggest.
   Those defects are shared with public 2.20.2 and are catalogued in
   `api-mctlass-public-core`; "the SDK builds" is not a correctness claim.
6. **Chip scope.** C500 and C550 are the declared targets; C550 claims here
   are family-inherited (same XCORE 1.0), not independently compiled or run.

## Header-set diff (verified 2026-12-03)

Method: per-file SHA256 of both trees at the same relative path, then `diff -u` for
every non-identical common path; all 48 diffs were read end to end. Machine-readable:

```yaml
comparison:
  public_root: /mnt2/kezengxiang/inference/kerenl/mcTlass/include/mctlass
  sdk_root: /opt/maca/include/mctlass
  public_files: 396          # all .h
  sdk_files: 652             # 650 .h + 2 .hpp
  common_paths: 396
  byte_identical: 348
  differing: 48
  public_only: 0
  sdk_only: 256              # 254 .h + 2 .hpp
  unified_diff_hunks: 462
  added_lines: 4758
  removed_lines: 776
  differing_breakdown:
    whitespace_only: 1                                    # gemm/kernel/gemm_grouped.h
    diagnostic_or_comment_only: 16                        # printf disabled / #if 0 text / whitespace
    code_api_or_behavior: 31
sdk_only_composition:
  gemm: 108
  epilogue: 67
  util: 54
  frontend_op: 9
  library: 7
  arch: 3                    # maca_fp8_tmp.h, maca_memory.h, maca_mma.h
  transform: 1
  reduction: 1
  root_headers: 6            # float8.h, maca_fuse_moe_params.h, maca_kernel_utils.hpp,
                             # maca_quant_scale_params.h, mctlass_ex.h, version.h
```

- **Only in public: none.** All 396 public paths exist in the SDK.
- **Only in SDK: 256.** Includes the entire `frontend_op/`, `library/`, `util/`
  reference tree, `float8.h`, `version.h`, the `Maca*` device/kernel/threadblock/
  epilogue specializations, and the `mctlassEx` frontend header.
- **Byte-identical: 348.** Includes `mctlass.h`, `constants.h`, `coord.h`,
  `fast_math.h`, `platform/*`, all nine `layout/*` headers (so the Maca layout
  primitives exist in public), `gemm/device/gemm.h`, `gemm/threadblock/default_mma_core_sm70.h`.
- The 16 diagnostic-only files differ solely in disabled diagnostic text —
  `printf(...)` → `//TLASS_PRINTF(...)`, already-commented prints, or `#if 0` debug
  blocks — plus whitespace: `arch/arch.h`, `arch/memory.h`, `arch/memory_sm75.h`,
  `arch/mma_sm70.h`, `conv/threadblock/conv2d_params.h`,
  `conv/warp/scale_bias_relu_transform.h`,
  `epilogue/thread/linear_combination_leaky_relu.h`,
  `epilogue/threadblock/epilogue_with_broadcast.h`,
  `epilogue/threadblock/epilogue_with_reduction.h`,
  `epilogue/threadblock/predicated_tile_iterator_affine.h`,
  `epilogue/threadblock/predicated_tile_iterator_affine_layout_params.h`,
  `epilogue/threadblock/predicated_tile_iterator_params.h`,
  `gemm/warp/layernorm_scale_bias_transform.h`,
  `gemm/warp/mma_complex_tensor_op_tile_iterator_sm80.h`,
  `transform/threadblock/predicated_tile_access_iterator_params.h`, `uint128.h`.

## Line-level map of the 31 semantic differences

All ranges are inclusive; `public` and `SDK` are the roots above.

| Change | Public | SDK | Effect |
|---|---|---|---|
| `_vmov_cp_async` removed, builtins inserted | `arch/memory_sm80.h:48-53`, `:191-206`, `:439-454`, `:458-468` | `arch/memory_sm80.h:187-227`, `:459-499`, `:508-549` | async copy implementation swap |
| `__MACA_ARCH__ == 1000` guards around f32/int8 MMA | `arch/mma_sm80.h:320-326`, `:606-619`, `:663-669`, `:1094-1105`, `:1580-1585`, `:2480-2491`, `:2542-2554` | `arch/mma_sm80.h:323`, `:610`, `:667`, `:1199`, `:1687`, `:2589`, `:2652` | no compute outside arch 1000 |
| New F64 `Mma<16,16,4>` | absent | `arch/mma_sm80.h:794-849` | `__builtin_mxc_mma_16x16x4f64` |
| New S8×S4 saturate `Mma` | absent | `arch/mma_sm80.h:916-966` | body is `assert(0)` |
| Empty BF16/F16/E4M3 `Mma` | absent | `arch/mma_sm80.h:2849-2884`, `:2886-2921`, `:2923-2958` | empty `operator()` = silent no-op |
| Empty BF16×S8 `Mma` | absent | `arch/mma_sm80.h:3019-3059` | empty `operator()` |
| MACA stage-2 conv multistage | absent | `conv/threadblock/implicit_gemm_multistage.h:565-1043` | `async128` double buffering |
| Conv2dFprop 16×16×32 stage-2 wiring | absent | `conv/kernel/default_conv2d_fprop.h:1985-2100` | selects the above |
| Two-tile kernel template | absent | `device_kernel.h:60-112` | `kApNum=104`, big/small tile split |
| `DefaultMacaEpilogueTensorOp` | absent | `epilogue/threadblock/default_epilogue_tensor_op.h:406-499` | 64-thread epilogue defaults |
| `DefaultMacaThreadMapTensorOp` | absent | `epilogue/threadblock/default_thread_map_tensor_op.h:115-167` | `kWarpSize=64` |
| `MacaRowArrangement`, `OutputTileOptimalMacaThreadMap` | absent | `epilogue/threadblock/output_tile_thread_map.h:276-350`, `:369-684` | 64-lane output tiling |
| `TensorOpMacaPolicy`, `FragmentIteratorMacaTensorOp` | absent | `epilogue/warp/tensor_op_policy.h:151-242`; `epilogue/warp/fragment_iterator_tensor_op.h:175-385` | `kElementsPerAccess=4` |
| Double Base path | absent | `gemm/threadblock/default_mma.h:386-421`; `default_mma_core_sm80.h:3863-3964`, `:4113-4218`, `:4499-4606`, `:4757-4864`; `mma_tensor_op_tile_iterator.h:9339-9626`; `mma_tensor_op_tile_precompute_iterator.h:3066-3546`, `:3976-4356`; `epilogue_direct_store.h:644-703` | f64 GEMM end to end |
| int32 16×16×32 lane mapping/store | `epilogue/threadblock/epilogue.h:235-252`; `epilogue/warp/tile_iterator_tensor_op.h` (no branch) | `epilogue.h:241`; `tile_iterator_tensor_op.h:83-87`, `:152-170`, `:229-236`; `tile_iterator_simt.h:77` | new lane map; needs `OperatorShape` alias |
| `arrive` count in 2nd multistage | `gemm/threadblock/mma_multistage.h:4488-4707` (`64 + 3`, 7 sites) | `mma_multistage.h:4518-4737` (`64`, 7 sites); other 7 `64 + 3` remain at `:3771-3995` | barrier arrival count changed |
| MACA conv `arrive/barrier` | absent | `conv/threadblock/implicit_gemm_multistage.h:941`, `:967`, `:1004`, `:1029` | `arrive(64)` + `barrier()` |
| New epilogue activations | absent | `epilogue/thread/activation.h:151`, `:170`, `:394`, `:409`, `:433`, `:449`, `:473`, `:490`, `:514`, `:530` | ReLuBackward, Sine, Exponential, Squareplus, Softplus |
| `FragmentSource` masked-source overloads | absent | `epilogue/thread/linear_combination.h:79`, `:246-269`; `linear_combination_generic.h:82`, `:204-227`; `linear_combination_relu.h:93`, `:292-315`, `:345`, `:578-601` | `Array<void*,4>` + `NumericLoading` |
| `maca_multiplies` / `maca_multiply_add` / `NumericLoading` | partial bf16 fallback only | `functional.h:2292-3093`, `:3227-3390` | `pk_fma_f32`, `hfma2`, `ldg_b*_predicator` |
| Quant scale enums | absent | `epilogue/thread/scale_type.h:63-92` | `ScaleBiasKind`, `ScaleBlockwiseKind` |
| `set_slice3x3` call sites | `matrix.h:7828`, `:7848`, `:14008`, `:14028` | same lines now `set_slice_3x3` | public calls have no definition |
| bf16 int-convert builtin | `bfloat16.h:156` `__1int2bfloat16_rn` | `bfloat16.h:156` `__int2bfloat16_rn` | builtin rename |
| float8 surface | absent | `float8.h`; `half.h:82`, `:393-405`; `numeric_types.h:95` | `float_e4m3_t`/`float_e5m2_t` |
| `v4i` typedef | `numeric_types.h:82` `typedef __NATIVE_VECTOR__(4,int)` | `numeric_types.h:82` `using v4i = ...` | alias form |
| `GemmUniversalMode` enum | `gemm/gemm.h:404-410` | `gemm/gemm.h:404-412` | adds `kGroupedContiguous`, `kGemmQuantB` at `:409-410` |
| int8→half array converter | absent | `numeric_conversion.h:1050-1075` | `NumericArrayConverter<half_t,int8_t,N>` |
| f32→bf16 packed converter | absent | `numeric_conversion.h:1678-1745` | arch-1000 byte-perm vs 1500/1600 cvt |

## Mechanism: what the semantic groups actually do

### 1. cp.async replaced by MACA builtins

`MACA_CP_ASYNC_ACTIVATED` is 0 in both trees (`arch/memory_sm80.h:45`). In the
public tree the `CacheOperation::Builtin`/`Builtin,false` fallbacks call the extern
asm symbol `_vmov_cp_async` (`:52-53`) and, for `cp_async_zfill`, explicitly write
`Array<uint8_t,SizeInBytes>` zeros when `pred_guard` is false (`:191-206`). The SDK
has no `_vmov_cp_async` declaration. Its fallbacks add
`static_assert(SizeInBytes == 4 || 8 || 16)` and dispatch with `if constexpr` to
`__builtin_mxc_ldg_b32/64/128_bsm_predicator(...)`, passing `pred_guard` as a
predicate argument (`:187-227`, `:459-499`, `:508-549`). Two consequences follow
from the text: (a) sizes other than 4/8/16 are a compile error in SDK, whereas
public accepted any size for the asm symbol; (b) SDK contains no explicit zero-fill
on the invalid path — whether the predicated builtin zero-fills is **unverified**
from headers and should be treated as a correctness question for `zfill` users.

### 2. `__MACA_ARCH__ == 1000` guards

The SDK inserts `#if defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1000)` around every
existing `__builtin_mxc_mma_16x16x4f32` / `__builtin_mxc_mma_16x16x16i8` statement
block in `arch/mma_sm80.h` (7 sites listed above). On 1500/1600/1501 the builtin
block disappears and the specialization still matches; only leftover pointer locals
remain, so there is no compute. This is a compile-time no-op, not a guarded fallback.

### 3. Empty specializations that match and do nothing

SDK-only additions in `arch/mma_sm80.h` are selected by ordinary type match but have
an empty `operator()`: `Mma<MmaShape_,32,maca_bfloat16,...>`, `Mma<16,16,16,32,__half,...>`,
`Mma<16,16,16,32,float_e4m3_t,...>`, and `Mma<16,16,16,32,bfloat16_t,...,int8_t,...>`.
The S8×S4 `OpMultiplyAddSaturate` specialization instead calls `assert(0)`; it is also
internally inconsistent (template B is `mctlass::int4b_t`, typedef `ElementB` is
`int8_t`). A kernel can compile and launch against any of these and compute nothing.

### 4. Maca production specializations (64-thread)

The SDK adds a parallel 64-lane machinery: epilogue default policy
(`DefaultMacaThreadMapTensorOp::Detail::kWarpSize=64`), output tiling
(`OutputTileOptimalMacaThreadMap`, `MacaRowArrangement`), warp policy
(`TensorOpMacaPolicy`, `kElementsPerAccess=4`) and iterator
(`FragmentIteratorMacaTensorOp`). `DefaultMacaEpilogueTensorOp` wires them together.
The double path additionally has `MmaCore` specializations for all four layout
combinations, a `DefaultMma` with `MacaTag=true` and 2 stages, accumulator and
precompute iterators, and an fp64 direct-store epilogue
(`compute_source_not_needed_with_fp64_`, `tid_n_fp64`). None of this exists in the
public tree, so public and SDK headers are not interchangeable even for the shared
template names.

### 5. int32 16×16×32

SDK `tile_iterator_tensor_op.h` chooses `TensorOpMacaPolicy` only for
`Element=int32_t` and `OperatorShape=GemmShape<16,16,32>` (`:83-87`), maps lanes as
`quad_id=lane_id&0xf`, `lane_in_quad=lane_id>>4` (`:152-170`) and adds a matching
store path (`:229-236`). `epilogue.h:241` excludes the generic int32 half-shuffle
when `WarpTileIterator::OperatorShape == GemmShape<16,16,32>`, which is why
`tile_iterator_simt.h:77` had to add the `OperatorShape` alias. Public has neither
the branch nor the alias; the same public line would reference a missing member.

### 6. Barrier counts

Public `gemm/threadblock/mma_multistage.h` has 14 `__builtin_mxc_arrive(64 + 3)`
sites; SDK has 7. Seven remain untouched at SDK `:3771-3995`; seven change to
`__builtin_mxc_arrive(64)` at `:4518`, `:4575`, `:4599`, `:4625`, `:4691`, `:4716`,
`:4737`. The new MACA conv multistage uses `arrive(64)`/`barrier()` at `:941`,
`:967`, `:1004`, `:1029`. Arrival-count mismatches are a hang/corruption class, so
the two variants must not be mixed.

## Invariants

1. The compiler sees exactly one common header per path: the first `-I` directory
   among the two roots wins. There is no per-symbol fallback between trees.
2. Public headers never include an SDK-only header (verified include closure), but
   SDK-only headers do include common `mctlass/...` headers, so public-first
   produces a mixed tree for `frontend_op/` and `maca_*` translation units.
3. Every public `mctlass/...` include path exists in the SDK; the reverse is false
   for 256 files.
4. A symbol's header line number is only portable across trees for the 348
   byte-identical headers. For the 48 differing headers cite the tree with the path.
5. `__MACA_ARCH__ == 1000` selects the only compute statements in the guarded
   `mma_sm80.h` specializations; other values leave no compute instructions.
6. Empty `Mma::operator()` bodies are valid C++ and impose no diagnostic at the call
   site; selecting one is a silent wrong-answer path.
7. The public `matrix.h` calls `set_slice3x3` at `:7828`, `:7848`, `:14008`
   and `:14028`, which it never declares (only `set_slice_3x3` at `:7150`,
   `:8440`, `:11441`, `:12862`). Because the call is on the current
   instantiation, lookup is non-dependent and the error fires while parsing
   the header, so every TU that includes public `matrix.h` - directly or via
   `quaternion.h`, `functional.h`, `core_io.h` or `trace.h` - fails. This is
   a first-inclusion parse blocker, not only an instantiation hazard. The SDK
   has `set_slice_3x3` at the same four lines and compiles.
8. The SDK `frontend_op` classes are global (`using namespace mctlass;` at
   `frontend_op/mctlass_moe_gemm.h:13-14`); `frontend_op::mctlassMoeGemm` does not
   compile.

## Failure modes

- Silent no-op: empty BF16/F16/E4M3 `Mma` specializations (SDK `mma_sm80.h:2849-2958`,
  `:3019-3059`); `assert(0)` S8×S4 at `:916-966`.
- Silent no-op on non-1000 arch: guarded f32/int8 MMA bodies (`mma_sm80.h:323` etc.).
- Silent no-op risk already on the page: `BUILTIN_MMA_16X16X16_I8` expands to 0 on
  1500/1501/1600, while `mctlassMoeGemm` uses `ShapeMMA16x16x16`.
- `MacaMmaTensorOp::operator()` is empty in the SDK; compute lives in threadblock
  specializations. The primary `MacaMmaMultistage` is a no-op; only specific
  i8/W8A16/W4A16 specializations exist. `Status::kSuccess` is not proof that a
  specialization computed anything.
- Compile-error traps when porting: public `_vmov_cp_async` (no SDK declaration),
  public `__1int2bfloat16_rn` (SDK has `__int2bfloat16_rn`), public `set_slice3x3`
  call sites (no definition), public code compiled against SDK headers expecting
  the two extra `GemmUniversalMode` values.
- Mixed-include trap: public-first `-I` plus SDK-only headers resolves
  `frontend_op/*` from SDK but its common includes from public; the public tree lacks
  the added Maca defaults/enums the SDK-only headers use.
- `cp_async_zfill` on SDK: no explicit zero fill for a false predicate; verify the
  builtin's semantics before relying on ZFILL for out-of-bounds K tails.
- ODR hazards: `maca_fp8_tmp.h` and file-scope cute/INT4 typedefs.

## MACA vs public/CUTLASS boundary

1. **ArchTag ≠ chip.** `Sm70/75/80/86` are template tags. `__MACA_ARCH__` values seen
   in consumers: 1000/1008 (C500 family), 1500 (C600/xcore1500), 1600 (C600-U label
   in mcoplib; mapping conflicted, see `wiki/hardware/compiler-targets.md`). SDK
   headers also reference 1089/1501, so this list is not exhaustive. C500/C550 use
   xcore1000 (same XCORE 1.0 per the C550 product summary); no C550-specific
   `__MACA_ARCH__` value is observed.
2. **Template warp ≠ hardware wave.** `NUM_THREADS_PER_WARP` is 32 in `mctlass.h`,
   `warp::WarpSize` is 64 in `gemm/warp/mma.h`, and the Maca epilogue defaults added
   by the SDK hard-code 64 (`default_thread_map_tensor_op.h:131`,
   `output_tile_thread_map.h:286/310/374`). C500 hardware wave is 64.
3. **NVIDIA cp.async ≠ MACA builtin.** `MACA_CP_ASYNC_ACTIVATED` is 0; the live SDK
   path is `__builtin_mxc_ldg_b*_bsm[_predicator]` plus
   `__builtin_mxc_arrive/barrier`. The public `_vmov_cp_async` symbol has no SDK
   declaration.
4. **The SDK is the only tree with the production stack.** `frontend_op`, `library`,
   `util`, `float8.h`, `version.h`, and the Maca device/kernel/threadblock/epilogue
   specializations are SDK-only; the public tree is Base-layout lineage.

## Minimal include

```cpp
#include <mctlass/gemm/device/gemm.h>  // declares mctlass::gemm and half_t
// #include <mctlass/mctlass_ex.h>    // Ex frontend; requires C++17

using Gemm = mctlass::gemm::device::Gemm<
  mctlass::half_t, mctlass::layout::RowMajor,
  mctlass::half_t, mctlass::layout::ColumnMajor,
  mctlass::half_t, mctlass::layout::RowMajor>;
```

`mctlass/mctlass.h` is only runtime glue (`mc_runtime_types.h`, `mc_runtime_api.h`,
`assert.h`); it does not declare `mctlass::gemm` or `mctlass::half_t`, so the snippet
above does not compile with it alone (verified: `no member named 'gemm'`).
`mctlass_ex.h` failed to compile without `-std=c++17` in the SDK sanity check.
`maca_mma.h` is not self-contained: a working include order is `functional.h` +
`gemm/gemm.h` + `maca_mma.h`; `mctlass.h` is not sufficient (verified:
`use of undeclared identifier 'gemm'`, then `no template named 'multiply_add'`).
`mctlass_ex.h` includes only `frontend_op/mctlass_{gemm_scale,moe_gemm,contiguous_grouped_gemm}.h`
(`mctlass_ex.h:3-5`).

## Build facts

- Include path: `$MACA_PATH/include` (mcoplib's CMake fatal-errors without it); this
  is the SDK root, not the public checkout.
- `mxcc` 1.0.0, LLVM 19.1.3, MACA 3.8.2.6; compute capability 8.0 for C500.
- **Latest observed API line**: vLLM-Metax pins `mctlassEx==0.1.1+metax3.10.1.3torch2.13`
  with `torch==2.13.0+metax3.10.1.3`. That wheel is not installed here and its
  API behavior was not audited in this pass; the installed 3.8.2.6 SDK remains
  the only compile-verified line. Use the 3.10.1.3 API only when that wheel is
  your environment, and re-check every signature against its headers.
- `mctlass_ex.h` compiled on xcore1000 with `-std=c++17` in the authoring lab;
  the xcore1500/1600 results come from the earlier SDK sanity check and were not
  re-run here.
- No `-fsyntax-only` or `-dM` in mxcc; use a real compile.

## Evidence locators

- Header counts/diff: SHA256 over both roots, `diff -u` for the 48 non-identical
  common files; sources `sdk-maca-3-8-2-6`, `repo-mctlass-readme-mx`.
- SDK version: `/opt/maca/include/mctlass/version.h:4-7`.
- Public identity: `/mnt2/kezengxiang/inference/kerenl/mcTlass/README_MX.md:1`,
  branch 2.20.2 / SHA `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`.
- cp.async: `public arch/memory_sm80.h:48-53,191-206,439-454,458-468`;
  `SDK arch/memory_sm80.h:187-227,459-499,508-549`.
- Empty/guarded MMA: `SDK arch/mma_sm80.h:323,610,667,1199,1687,2589,2652` and
  `:2849-2958,3019-3059`.
- F64 path: `SDK arch/mma_sm80.h:794-849`; `gemm/threadblock/default_mma.h:386-421`;
  `default_mma_core_sm80.h:3863-3964,4113-4218,4499-4606,4757-4864`;
  `gemm/warp/mma_tensor_op_tile_iterator.h:9339-9626`;
  `gemm/warp/mma_tensor_op_tile_precompute_iterator.h:3066-3546,3976-4356`;
  `epilogue/threadblock/epilogue_direct_store.h:644-703`.
- Maca epilogue/warp: `epilogue/threadblock/default_epilogue_tensor_op.h:406-499`,
  `default_thread_map_tensor_op.h:115-167`, `output_tile_thread_map.h:276-350,369-684`,
  `epilogue/warp/tensor_op_policy.h:151-242`, `fragment_iterator_tensor_op.h:175-385`.
- Barrier counts: `public gemm/threadblock/mma_multistage.h:4488-4707`;
  `SDK gemm/threadblock/mma_multistage.h:4518-4737`, `:3771-3995`;
  `SDK conv/threadblock/implicit_gemm_multistage.h:941,967,1004,1029`.
- API spellings: `public matrix.h:7828,7848,14008,14028`;
  `public bfloat16.h:156`; `SDK numeric_types.h:82,95`; `SDK half.h:82,393-405`;
  `SDK float8.h`; `SDK gemm/gemm.h:409-410`.
- Core census: 39 public utility headers / 17,744 lines (38 root `.h` +
  `platform/platform.h` + `thread/matrix.h`, excluding `matrix.h`);
  `matrix.h` 14,129 lines; SHA256 32/39 identical, 7 different; `diff -u`
  of `matrix.h` = 4 hunks / 8 lines, all `set_slice3x3` -> `set_slice_3x3`.
  Transform tree: 25 public headers / 18,938 lines; 26 SDK headers.
- Public buildability: `public matrix.h:7828,7848,14008,14028` (undefined
  `set_slice3x3`) vs `public matrix.h:7150,8440,11441,12862`
  (`set_slice_3x3`); include chain `quaternion.h:41`, `core_io.h:43`,
  `functional.h:42`, `trace.h:48`, `gemm/kernel/trmm_universal.h:45`; 35
  public headers directly include `functional.h`. `SDK matrix.h` has
  `set_slice_3x3` at the same four call lines. Host probe (mxcc 1.0.0,
  `-maca-host-only`): public `matrix.h`/`functional.h` TU = 4 errors, SDK
  `matrix.h` TU = 0 errors.
- SDK core deltas: `functional.h:259,2292,2302,3227`;
  `numeric_conversion.h:1050-1075,1678-1745`; `device_kernel.h:60-110`;
  `half.h:82,393-405`; `numeric_types.h:82,95`; `uint128.h:127`.
- Runtime evidence: `exp-c500-mctlass-base-gemm-mismatch`.

## Verbatim anchor

`SDK arch/memory_sm80.h:190-196` (the public counterpart at `:193-200` instead has
`using AccessType = Array<uint8_t, SizeInBytes>;` then `if (pred_guard) {
_vmov_cp_async(...); }`, with no size assert):

```cpp
      static_assert(SizeInBytes == 4 || SizeInBytes == 8 || SizeInBytes == 16,
        "cp.async only supports CacheOperation::Global when access size is 4B, 8B, and 16B.");
      if constexpr (SizeInBytes == 4) {
        __builtin_mxc_ldg_b32_bsm_predicator(smem_ptr,
                                             const_cast<void *>(global_ptr),
                                             0,
```

`SDK arch/mma_sm80.h:2851-2858` (a matching specialization whose `operator()` body
is empty at `:2882-2883`):

```cpp
struct Mma<
  MmaShape_,
  32,
  maca_bfloat16,
```

## Related

`api-mctlass-device-gemm`, `api-mctlass-threadblock-mma`, `lang-mxcc`,
`wiki/kernels/grouped-gemm`, `references/mctlass-reading-guide.md`.
