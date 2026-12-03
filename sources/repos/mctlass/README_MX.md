---
id: repo-mctlass-readme-mx
repo: MetaX-MACA/mcTlass
repo_sha: 3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d
title: mcTlass README_MX (public snapshot)
source_category: repo-doc
chips: [unknown]
tags: [mctlass, mctlass-base, template-programming, api, limitations]
url: https://github.com/MetaX-MACA/mcTlass/blob/3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d/README_MX.md
retrieved_at: '2026-11-30'
local_path: /mnt2/kezengxiang/inference/kerenl/mcTlass/README_MX.md
---

# mcTlass README_MX (public snapshot)

Public mcTlass snapshot, branch `2.20.2`, commit `3d125cdd2ae2`, dated 2025-06-05.
README_MX still says `MCTLASS 2.10 - August 2022`.

Evidence limits:

- One commit only; no examples, tests, benchmark or CMake system.
- 396 headers, no CuTe; the SDK copy (3.8.2.6) has 653 mctlass+mctlassEx headers and
  many MACA-specific files not present here.
- Use this repo for template structure/history. Use `sdk-maca-3-8-2-6` for compile-time
  truth.

The branch name is not an SDK version and `Sm80` headers are not C500.

## Vendored derivations (2026-12-03)

Three consumer repositories bundle CuTe-era mcTlass trees. Their `mctlass/`
headers are **not** copies of this commit and not the installed SDK; their
`include/cute/` layers are SDK-derived modified copies (the installed SDK
3.8.2.6 ships `/opt/maca/include/cute` with the same 71 relative paths):

| Repo | Vendored root | Files | vs this commit |
|---|---|---:|---|
| FlashMLA `b246af1` | `csrc/mctlass` | 548 | 81 identical, 316 changed, 151 added, 2 removed |
| flashattn `8f27984` | `csrc/mctlass` | 546 | 88 identical, 307 changed, 151 added, 4 removed |
| McFlashInfer `4d23f89` | `3rdparty/mcTlass` | 547 | 89 identical, 307 changed, 151 added, 3 removed |

All three add the same 151-file set (71 CuTe + 80 mctlass: SM90 collectives/
pipelines; 9 conv, 7 epilogue/threadblock, 5 gemm/device, 5 gemm/threadblock
ell/streamk, 4 transform/threadblock ell/conv; plus `float8.h`,
`floating_point_nvrtc.h`, `barrier.h`, `arch/barrier.h`, `arch/mma_sm90.h`,
`cluster_launch.hpp`, `block_striped.h` and `kernel_hardware_info.hpp`), drop
`mma_tensor_op_tile_precompute_iterator.h`, carry no
`README_MX.md`/`version.h`, and keep NVIDIA 2017-2022/2023 copyright lines
(178 headers remain 2017-2022). Their
`mma_multistage.h` is 745 generic lines versus 6,121 here: the MetaX Maca*
Base specializations are absent. Treat all four trees (this public snapshot,
SDK 3.8.2.6, the vendors) as separate artifacts; never mix include roots or
reuse a line number across them.

### Embedded consumer snapshots (deep3, 2026-12-04)

Reference identity for the counts below: public `MetaX-MACA/mcTlass` pin
`3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`, branch label `2.20.2`, README_MX
"MCTLASS 2.10 - August 2022"; 396 headers (399 files with README_MX, LICENSE,
.gitignore); no `version.h`, no `util/`, no `include/cute/`. Whole-tree hash
census vs installed SDK 3.8.2.6 (MCTLASS 2.10.0): 348/396 headers
byte-identical, 48 differ (1 whitespace-only, 47 substantive), 0 public
headers missing. On the F2 device/kernel slice the two trees are 71/72
identical; the sole difference is `mctlass/gemm/kernel/gemm_grouped.h`
(whitespace-only).

Each row is one deep3 slice at one vendor pin; the file count is the slice
size, not a whole-tree count. Locators in the underlying reads are valid only
inside the named vendor tree; never reuse them as public/SDK line numbers.

| Slice (deep3 manifest) | Vendor tree / pin | Slice files | vs public 3d125cdd and SDK 3.8.2.6 | vs sibling vendor trees |
|---|---|---:|---|---|
| i2a2 `gemm/thread` + `epilogue/thread` (+ conv/reduction/transform thread) | McFlashInfer `4d23f89` | 44 | 4 identical, 27 differ, 13 absent (same partition vs both) | flashattn `8f27984`: 44/44 identical; FlashMLA `b246af19`: 42/44 (2 comment-only) |
| f2 `gemm/device` + `gemm/kernel` | FlashMLA `b246af19` | 92 | 19 identical, 53 differ, 20 absent (same partition vs both) | flashattn `8f27984` and McFlashInfer `4d23f89`: 87/92 identical, 5 differ |
| f3 `gemm/threadblock` + `gemm/warp` (+ 4 `gemm/thread/mma*.h`) | FlashMLA `b246af19` | 80 | 40 identical, 35 differ, 5 absent vs the public 3d125cdd checkout (F3 calls it the 396-header "MCTLASS 2.10" checkout) | flashattn `8f27984`: 69/80 identical; 11/80 differ only by stripped TODO comments |
| f5/a5 CuTe layer | FlashMLA `b246af19`; flashattn `8f27984` | 71 | public has no `include/cute/`; SDK 3.8.2.6 ships the same 71 paths (SDK-derived copies, not byte-equal) | FlashMLA vs flashattn: 64/71; FlashMLA vs McFlashInfer `4d23f89`: 61/71; flashattn vs McFlashInfer: 65/71 |

The McFlashInfer bundle at `4d23f89` is 547 files: 546 headers under
`3rdparty/mcTlass/include` (475 mctlass + 71 cute) plus a root `.gitignore`;
it has no `version.h` and no `mctlass/util/` tree. The 80-file f3 slice is a
threadblock/warp sample, not the 80-file mctlass part of the 151-file addition
set in the table above. The CuTe layer is not vendor-only in an absolute
sense: only public 2.20.2 lacks it. The SDK ships `/opt/maca/include/cute`
with the same 71 relative paths, and the consumer trees are SDK-derived
modified copies (SDK vs FlashMLA 60/71 identical, SDK vs flashattn 62/71, SDK
vs McFlashInfer 62/71). No consumer snapshot is a superset or successor of
public 2.20.2. Vendor-vendor drift is directional (A5: FlashMLA is newer than
flashattn, and flashattn is a strict superset of McFlashInfer for the MACA
additions), but against public F3 reads the FlashMLA mctlass copy as a
trimmed, older, MACA-adapted fork (`mma_multistage.h` 745 vendor lines vs
6,121 public; `mma_tensor_op_tile_iterator.h` 10,135 vs 14,407), and the
whole-tree table above records public files removed by each vendor. The
mctlass copies are a parallel CuTe-era artifact class; for compilation, the
installed SDK 3.8.2.6 headers remain the truth.

Counts are hash censuses over the pinned trees: 348/396 public headers are
byte-identical to SDK 3.8.2.6 (48 differ, 0 missing); the flashattn addition
set has 151 files; the three vendor trees carry 546 headers (475 mctlass + 71
cute) plus a root `.gitignore`; the SDK-cute census is 60/62/62 identical of
71. The per-file hashes are reproducible with `sha256sum` over the pinned
paths, and the vendor tree totals are visible in each tree's `wc -l`.
