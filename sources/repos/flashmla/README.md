---
id: repo-flashmla-readme
repo: MetaX-MACA/FlashMLA
repo_sha: b246af19465084b1a97d4de480c3ea0c1b356e4c
title: FlashMLA (MACA) README
source_category: repo-doc
chips: [c500, c600u]
tags: [maca, attention, mla, decode, xcore-1000, xcore-1500, kv-cache]
url: https://github.com/MetaX-MACA/FlashMLA/blob/b246af19465084b1a97d4de480c3ea0c1b356e4c/README.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/FlashMLA/README.md
---

# FlashMLA (MACA) README

FlashMLA is a forward-only MLA decode/sparse-prefill implementation. README claims
C500/C600; code has `xcore1000` and `xcore1500` specializations. C550 is not mentioned.

Key evidence from the consumer audit:

- `csrc/flash_kernel/kernel_traits.h` defines MACA_16x16x16/16x16x32 atoms.
- xcore1000 dense tiles 64x16/8w, 32x16/4w, 16x16/4w (1 stage); xcore1500 64x32/8w.
- FP8 KV is rejected in `flash_api.cpp`; do not infer FP8 support from GEMM FP8 support.
- Bundled `csrc/mctlass` is a 546-header vendor fork (475 mctlass + 71 cute),
  not a superset of public 2.20.2: the public repo is byte-identical on only
  80 of 395 common paths (census below).

## Vendored mcTlass/CuTe evidence (pin `b246af19`)

Provenance (C1 commit audit, source-reported; tree state verified at the pin):

- V1 of the 546-header vendor tree (475 `mctlass/` + 71 `cute/`, no version
  marker) is added by `d4d889`; the vendor tree at HEAD `b246af19` differs
  from `d4d889` only by `csrc/mctlass/LICENSE.txt`, added in `82c9f1b`
  (NVIDIA BSD-3 plus a 2026 MetaX modification). Sibling variants are
  flashattn V2 (`3251083` + `b04811c`) and McFlashInfer V3 (`4d23f89`, 547
  files including `.gitignore`). At the vendor-add snapshots C1 counts 498/546
  headers identical across all three, 38 differing in both V2 and V3 from V1,
  6 only in V2, and 4 in all three. Public mcTlass `3d125cdd` is byte-identical
  on 80 (V1) / 88 (V2,V3) of the 395 common paths (1 public-only path; 80
  vendor-only paths), so the vendor trees are a separate fork.

Dormant subtrees (verified by include grep at the pin):

- No non-vendored `csrc` file includes `mctlass/gemm/device/*`,
  `mctlass/gemm/kernel/*`, `mctlass/epilogue/*`, or `mctlass/conv/*` (zero
  include lines each). Of the F4a slice only the base layout layer is reached:
  `layout/layout.h` at `csrc/flash_kernel/kernel_traits.h:12` pulls
  `layout/{matrix,pitch_linear,tensor,vector,tensor_op_multiplicand_sm70,sm75}.h`;
  `layout/permute.h` and `layout/tensor_op_multiplicand_sm80.h` are not
  included.
- The include closure also crosses the type-only `gemm/gemm.h`
  (`array.h:38` -> `functional.h:45`, guarded by `MCTLASS_ARCH_WMMA_ENABLED`
  defined at `arch/wmma.h:44` -> `arch/mma.h:41`) and
  `transform/thread/unary_op.h` (`numeric_conversion.h:43`), but no F2 or F3
  file.
- The non-vendored include surface is the core/type layer:
  `mctlass/mctlass.h` (13 files), `mctlass/numeric_types.h` (33),
  `mctlass/array.h` (12), `mctlass/fast_math.h` (1),
  `mctlass/numeric_conversion.h` (1), `mctlass/layout/layout.h` (1), plus one
  `mctlass/bfloat16.h` at `csrc/flash_api/flash_mla.h:10`. `mctlass.h` itself
  pulls only `mc_runtime_types.h`/`mc_runtime_api.h` (no GEMM).
- A representative defect that is therefore latent:
  `csrc/mctlass/include/mctlass/gemm/threadblock/mma_with_reduction_multistage.h:233-243,268-278`
  has orphaned `} else {` branches and unterminated `cp_async<...>` calls.

Slice hash census (sha256 at the pin; public = `3d125cdd`, flashattn =
`8f27984`):

- F2, `csrc/mctlass/include/mctlass/gemm/{device,kernel}` (92 files), vs
  public: 19 identical / 53 changed / 20 added. Added example:
  `gemm/device/ell_gemm.h` (absent from public); changed example:
  `gemm/kernel/gemm_universal.h`.
- F3, `gemm/{thread,threadblock,warp}` (80 files), vs flashattn: 69 identical /
  11 different; example identical file `gemm/warp/mma.h:51` (`WarpSize=64`).
- F4a, `epilogue/conv/layout` (179 files), vs flashattn: 173 identical / 6
  different / 0 missing; vs public: 7 identical / 144 different / 28 missing.
  Missing example: `conv/threadblock/depthwise_direct_conv_params.h:149-151`
  (absent from public).
- Consequence: the F2/F3 subtrees and the epilogue/conv/non-base layout files
  of F4a are vendored but unreachable from any FlashMLA translation unit at
  the pin. Their source defects cannot affect a FlashMLA build; the live
  mctlass use is the core/type headers and base layouts above.

CuTe layer (F5):

- 71 files / 41,089 lines. Public mcTlass `3d125cdd` has no `cute/`, but the
  installed SDK 3.8.2.6 ships `/opt/maca/include/cute` with the same 71
  relative paths; the consumer trees carry SDK-derived copies with MACA/fork
  modifications. This copy shares 60/71 files with the SDK (11 differ), 64/71
  with flashattn `8f27984` (7 differ; only semantic drift is flashattn's
  XCORE1600 support, `cute/config.hpp:64-66`,
  `cute/arch/copy_sm80.hpp:41-43`), and 61/71 with McFlashInfer `4d23f89`
  (trimmed copy, see that page).
- `<cute/tensor.hpp>` is live (`csrc/flash_kernel/feature/softmax.h:11`,
  `csrc/flash_kernel/feature/mask.h:9`; `csrc/utils/utils.h:23` includes
  `cute/algorithm/gemm.hpp`) and parses the dead SM90 GMMA surface:
  `cute/atom/mma_atom.hpp:1059-1062` -> `cute/arch/mma_sm90.hpp:337-338` ->
  the 12,780-line `cute/arch/mma_sm90_gmma.hpp`. TMA traits stay outside the
  default closure because `cute/atom/copy_atom.hpp:694-705` disables the
  include.

Confidence: include grep, tree walks and sha256 counts were re-run at the pin;
commit-level provenance is source-reported from the C1 audit because the
vendor-add snapshots are not checked out. Reachability is static; no build was
run.
