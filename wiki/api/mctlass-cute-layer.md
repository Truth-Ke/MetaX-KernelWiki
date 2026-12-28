---
id: api-mctlass-cute-layer
title: mcTlass vendored CuTe layer
type: api
api_kind: base-template
api_name: cute (CUTLASS-3 CuTe layer shipped with MACA)
sdk_versions: ["3.8.2.6"]
sdk_range: "Installed MACA 3.8.2.6 ships /opt/maca/include/cute; public mcTlass 2.20.2 (3d125cdd) has no cute/. Vendor locators are keyed to FlashMLA b246af19 (V1), flashattn 8f27984 / content b04811c (V2), McFlashInfer 4d23f89 (V3). Other SDK versions unverified."
chips: [c500]
dtypes: [fp16, bf16, int8, fp32]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, api-contract, arch-mma, tensorop-layout, template-programming, swizzling, wave64]
confidence: verified
evidence_basis: "All 71 files in each of the four CuTe trees were hashed and compared path-by-path; config, copy, MMA, cluster, numeric, container and consumer headers were read at the cited lines. Deep3 readers F5, A5 and I2b read every file end-to-end; the C1 commit audit supplied the V1/V2/V3 and 546-header provenance. Header facts are verified; consumer instantiation and runtime behavior are inferred; no build or kernel run was performed."
reproducibility: snippet
constraints:
  - "There is no single CuTe tree. SDK, FlashMLA, flashattn and McFlashInfer each ship 71 files with different line numbers; every locator must carry its tree prefix."
  - "CuTe is not exclusive to the consumer repos: public mcTlass 3d125cdd has include/mctlass only, but installed MACA 3.8.2.6 ships /opt/maca/include/cute. Consumer copies are SDK-derived with MACA edits (60-62/71 byte-identical)."
  - "CUTE_RUNTIME_ASSERT is a runtime breakpoint, not a compile-time guard. SDK/FlashMLA/flashattn expand it to assert(0&&x);__brkpt() and the __brkpt survives NDEBUG; McFlashInfer discards the reason and calls plain __brkpt()."
  - "The live async copy atom is consumer-only. SDK's MACA_CP_ASYNC_CACHEGLOBAL is a synchronous store; FlashMLA/flashattn/McFlashInfer call _vmov_cp_async with arrive/barrier commented out, leaving completion to the caller."
  - "int8 gating differs by tree: SDK's 16x16x16 int8 atom is ungated; FlashMLA/flashattn gate 16x16x16 to xcore1000 and 16x16x32 to xcore1500; McFlashInfer has no CuTe int8 atom."
  - "No C550-specific gate exists: the trees know only __MACA_ARCH__ 1000/1500 (flashattn/SDK also treat 1600 as xcore1500); C550 is family-inherited from C500 per vs-mctlass-2.20.2-xcore1, not separately verified."
  - "uint128_t arithmetic on MACA/GCC silently returns 0 or uninitialized data; use it only as a copy payload."
related: [api-mctlass-arch-mma, api-mctlass-warp-mma, api-mctlass-threadblock-mma, api-mctlass-layout, lang-mctlass]
sources: [sdk-maca-3-8-2-6, repo-flashmla-readme, repo-flashmla-kernel-traits, repo-flashattn-readme, repo-flashattn-kernel-traits, repo-mcflashinfer-readme, repo-mctlass-readme-mx]
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass vendored CuTe layer

CuTe is the CUTLASS-3-era layout/tensor/atom layer shipped beside the 2.x
mcTlass headers. Public mcTlass has no copy; installed MACA and each consumer
vendor one. Prefixes never cross trees: `SDK` = `/opt/maca/include/cute` (MACA
3.8.2.6); `MLA` = FlashMLA `csrc/mctlass/include/cute` at `b246af19` (V1);
`FA` = flashattn `csrc/mctlass/include/cute` at `8f27984`/content `b04811c`
(V2); `McFI` = McFlashInfer `3rdparty/mcTlass/include/cute` at `4d23f89` (V3).

## Identity and pins

| Tree | Pin | Files / lines | Identity vs SDK | Identity vs MLA |
|---|---|---|---|---|
| SDK | MACA 3.8.2.6 | 71 / 40,863 | reference | 60/71 |
| MLA (V1) | `b246af19` | 71 / 41,089 | 60/71 (11 differ) | reference |
| FA (V2) | `8f27984` / content `b04811c` | 71 / 41,119 | 62/71 (9 differ) | 64/71 (7 differ) |
| McFI (V3) | `4d23f89` | 71 / 40,681 | 62/71 (9 differ) | 61/71 (10 differ) |
| public | `3d125cdd` | no `cute/` | n/a | n/a |

SDK-vs-consumer differences are mostly comments; the substantive set is
`MACA_16x64x16`, the int8 xcore gate + `MACA_16x16x32_I32I8I8I32` (MLA/FA:
`arch/mma_sm80.hpp:269-315`), `_vmov_cp_async` (all three),
`get_swizzle_offset` (MLA/FA) and XCORE macros (MLA/FA). MLA vs FA differs in
7 files, all but the `1500 || 1600` gate being comments. McFI is trimmed: two
native MACA atoms (`McFI: arch/mma_sm80.hpp:147`, `:382`), no XCORE macros, no
LDS_TRANS trait, no `get_swizzle_offset` (`McFI: swizzle.hpp`, 499 lines),
plain `__brkpt()`.

**Vendor variants V1/V2/V3.** All three consumer trees are 546 headers (475
`mctlass` + 71 `cute`), no version marker. V1 FlashMLA was added by `d4d889`
and is unchanged at HEAD `b246af19` except a repository metadata file; V2 flashattn has root
`3251083` and was modified by `b04811c`; V3 McFlashInfer is at `4d23f89`. At
the pins 504/546 headers are identical across all three; pairwise deltas are
V1-V2 38, V1-V3 42, V2-V3 9. The C1 audit reports a 498/38/6/4 split and names
`cute/arch/util.hpp`, `mctlass/arch/memory_sm75.h`,
`mctlass/gemm/warp/mma_tensor_op_tile_iterator.h` and
`mctlass/numeric_conversion.h` as all-three diffs; `cmp` confirms all four
differ V1-V2 and V1-V3, but only the last two also differ V2-V3 (the split is
source-reported).

flashattn `b04811c` is **not** an older copy: from V2 it re-adds in 17 files the
V1 primitives its xcore1500 kernels need (`MACA_16x16x32`,
`MACA_LDS_TRANS_4X16` + trait, `get_swizzle_offset`, XCORE1000/1500 with
`1500 || 1600`), so final FA = V2 base + 17-file re-add. Public `3d125cdd` has
396 `mctlass` headers and no `cute/`; 80 match V1, 88 match V2/V3. None is the
public snapshot.

## Gate contract

- `CUTE_RUNTIME_ASSERT`: `SDK: config.hpp:122-126` and `MLA: config.hpp:130-134`
  (`FA` same) are `assert(0 && x);__brkpt()` on MACA, two statements without
  `do/while`; `NDEBUG` removes the assert but not `__brkpt()`. `McFI` at
  `config.hpp:122-126` is plain `__brkpt()`, so its reason is discarded.
- `CUTE_INLINE_CONSTANT` is `static const __device__` on MACA, not `constexpr`
  (`SDK`/`MLA`/`FA`/`McFI: config.hpp:54-58`).
- `CUTE_GRID_CONSTANT` always expands empty: `..._SUPPORTED` is inside `#if 0`
  (`SDK: config.hpp:62-64`; `MLA: :70-72`; `McFI: :62-64`) while `..._ENABLED`
  is defined for MACA, so the conjunction fails (`SDK: :71-77`; `MLA: :79-85`;
  `McFI: :71-77`).
- `CUTE_STL_NAMESPACE` is `cuda::std` only under `__MACACC_RTC__`
  (`MLA`/`FA: config.hpp:110-115`; `SDK`/`McFI: :102-107`). XCORE macros are
  absent from SDK/McFI; `MLA: config.hpp:60-66` gates 1000 and 1500
  separately, while `FA: config.hpp:64` widens 1500 to `1500 || 1600`.

## Disabled NVIDIA surface

| Feature | Gate (never defined) | MACA fallback | Locators |
|---|---|---|---|
| SM75 LDSM | activation forced off by `#if 0` | Only x4, x4_B and U16x8 emulate with `__shfl_down_sync`; each starts `if (lane_id >= 32) return`, so lanes 32-63 never write. x1/x2/U16x2/U16x4 have no MACA branch and assert. | `SDK: arch/copy_sm75.hpp:59-63`; `MLA: :59-61`; guards `MLA: :123`, `:159`, `:234`; `SDK: :125`, `:161`, `:236` |
| SM80 cp.async | `defined(__MACA_ARCH__) && 0` | CACHEALWAYS/CACHEGLOBAL become synchronous `*smem = *gmem`; `cp_async_fence()`/`cp_async_wait<N>()` are silent no-ops. | `SDK: arch/copy_sm80.hpp:39-41`; `MLA: :37-39`; `FA: :39-41`; `McFI: :39-41`; sync bodies `MLA: :73-76`, `:105-108`; `McFI: :71-80`, `:109-118`; no-ops `MLA: :146-171`, `McFI: :159-190` |
| SM90 STSM | STSM/TMA gates commented out | Every stmatrix atom is a runtime assert; no MACA lowering. | `MLA: arch/copy_sm90.hpp:39-40`, atoms `:55-166` |
| SM90 TMA | gate commented; atom-chain kill switch | TMA atoms assert (25 `#if` blocks / 50 macro refs in 861 lines). `TmaDescriptor` is `CUtensorMap` only under `#if 0`; on MACA it is a 128-byte `char` blob. Host `make_tma_copy_desc` returns a zeroed descriptor. | `MLA: atom/copy_atom.hpp:694-705` (include commented `:696`, `ENABLED` dead `:699-701`, traits only there `:703-705`); `MLA: arch/copy_sm90_desc.hpp:172-177`; `SDK: :172-177`; `McFI: :172-177`; `MLA: arch/copy_sm90_tma.hpp` (25 `#if` / 50 refs); `MLA: atom/copy_traits_sm90_tma.hpp:644-690` |
| wgmma | 195 `#if` blocks / 390 never-defined `CUTE_ARCH_MMA_SM90A_ENABLED` refs | `warpgroup_arrive/wait/commit_batch` assert; `warpgroup_fence_operand` is only an empty asm compiler barrier. | `MLA: arch/mma_sm90_gmma.hpp:42-76`, fence `:76-95`; `SDK` 195 `#if` / 391 refs in 12,784 lines |
| cluster | gate commented out | Barriers assert; grid/shape fall back to `gridDim`/`blockIdx`, `{0,0,0}`, `{1,1,1}`; `elect_one_sync` is `(threadIdx.x % 64) == 0`; `store_shared_remote` is a silent no-op. | `MLA: arch/cluster_sm90.hpp:36-43`, `:85-148`, `:194`, `:233-241`; `SDK`/`McFI` elect `:194` |

GMMA is still parsed via `MLA: tensor.hpp:956` -> `algorithm/gemm.hpp:40` ->
`mma_atom.hpp:1059-1062`; TMA traits are excluded by the `copy_atom.hpp` kill switch.

## Live MACA path

The SDK ships five native MACA atoms; consumers add more. All are MACA builtins,
not NVIDIA PTX; MLA/FA line numbers agree because that header is byte-identical.

| Atom | SDK | MLA / FA | McFI |
|---|---|---|---|
| f16 16x16x16 | `:147` | `:147` | `:147` |
| f16 16x16x32 | `:174` | `:174` | absent |
| f16 16x64x16 | absent | `:211` | absent |
| bf16 16x16x16 | `:438` | `:528` | `:382` |
| bf16 16x16x32 | `:466` | `:555` | absent |
| bf16 16x64x16 | absent | `:592` | absent |
| int8 16x16x16 | `:210`, ungated | `:269`, xcore1000 `:281-289` | absent |
| int8 16x16x32 | absent | `:295`, xcore1500 `:307-315` | absent |

All locators are `arch/mma_sm80.hpp`; traits are in `MLA`/`FA` at
`atom/mma_traits_sm80.hpp:123-302` (`Layout<_64>`), `SDK: :123-239` (five) and
`McFI: :123-182` (two).

**SM80 16x8x16 emulations.** `SM80_16x8x16_F32F16F16F32_TN` in `MLA`/`FA` at
`arch/mma_sm80.hpp:321` and its BF16 sibling (`:652`) call the 16x16x16 builtin
and re-layout with `__shfl_down_sync`; `:362`/`:375`/`:412` (BF16
`:694`/`:707`/`:744`) select operands for lanes 0-31, while the output write
is gated at `:462` (BF16 `:794`). BF16 type-puns `__maca_bfloat162` as
`_Float16` (`:770-773`); McFI has the same two emulations at `:175`, `:411`.

**Operand order (open).** Native atoms pass `(b, a, ...)` to the builtin
(`SDK`/`MLA`/`FA: :164`, `:195-200`; `MLA`/`FA: :238-259`; BF16 `SDK: :455`,
`MLA`/`FA: :545`), while 16x8x16 emulations pass A-derived operands first
(`MLA: :438-445`, BF16 `:770-777`; `McFI: :292`, `:529`). The builtin ABI is
not declared, so a numerical run is required.

**Copy path.** `MACA_CP_ASYNC_CACHEGLOBAL` is where SDK and consumers diverge:
SDK implements it synchronously (`SDK: arch/copy_sm80.hpp:116-137`), while
MLA/FA/McFI call consumer-added `_vmov_cp_async`
(`llvm.mxc.cp.async.global.to.shared`, shared space 3 / global space 1) with
arrive/barrier commented (`MLA: :118-142`, call `:134-135`, barrier
`:136-137`; `McFI: :129-152`); completion is the caller's job (source-reported).

`MACA_LDS_TRANS_4X16` compiles only under `MACA_ARCH_LDS_TRANS_ENABLED`: MLA
for `__MACA_ARCH__ == 1500` (`MLA: arch/copy_sm80.hpp:41-43`), FA/SDK for
`1500 || 1600` (`FA`/`SDK: :43-45`). The atom calls
`__builtin_mxc_load_shared_trans_4x16_i64` (`MLA: :183-199`) with trait
`ThrID = Layout<_16>` (`MLA: atom/copy_traits_sm80.hpp:89-103`); McFI has
neither.

`__MERGE_LDS_B32` / `__MERGE_LDS_B64` transpose helpers in
`algorithm/copy.hpp` use `__builtin_mxc_mov_raw_shfl` /
`__builtin_mxc_byte_perm`, guarded only by the consumer-defined merge macro
(`MLA: :262-474`; `SDK`/`FA`/`McFI: :262-480`). FA defines
`__MERGE_LDS_B64` (`FA: CMakeLists.txt:101`) and calls `cute::reg_trans`
(`FA: csrc/flash_attn/utils/utils.h:1308`, `:1393`); FlashMLA defines neither
macro, so the helper's internal `reg_trans` calls at `:433`, `:439` are
compiled out and its consumers do not call them. `copy_global_to_reg` uses
`__builtin_mxc_load_global_async128`
(`MLA: :448-458`); `copy_reg_to_share` writes four u32 (`MLA: :463-474`).

## Threading ABI

| Contract | Threads | Locator |
|---|---|---|
| Native MACA MMA traits | `Layout<_64>` | `MLA`/`FA: atom/mma_traits_sm80.hpp:123-302`; `SDK: :123-239`; `McFI: :123-182` |
| SM75 LDSM / SM90 STSM copy traits | `Layout<_32>` | `MLA`/`SDK`/`McFI: atom/copy_traits_sm75.hpp:45-147`, `copy_traits_sm90.hpp:46-121` |
| GMMA traits | `Layout<_128>` | `MLA`/`SDK`/`McFI: atom/mma_traits_sm90_gmma.hpp:445+` |
| MACA cp.async / LDS_TRANS atoms | `_1` / `_16` | `MLA: atom/copy_traits_sm80.hpp:72-84`, `:89-103` |
| cluster elect | 64-lane | `MLA`/`SDK`/`McFI: arch/cluster_sm90.hpp:194` |

One 64-lane wave hosts 32/64/128/16-lane contracts: SM75 LDSM is half-wave,
GMMA `Layout<_128>` has no MACA execution path, and `SM80_16x8x16` writes only
the lower half. Do not infer shuffle width or occupancy from any single trait.

## Numeric and container traps

- `uint128_t`: native `__int128` needs x86_64 **and** not `__MACA_ARCH__` (GCC
  branch also `&& 0`; `MLA`/`SDK` `numeric/uint128.hpp:44-53`); `exception()` is
  empty (`:113-118`) and `operator*`, `/`, `%`, `divmod` return 0/uninitialized
  (`:150-220`). Copy payload only.
- `array_subbyte`: the `const_iterator` postfix operators build an `iterator`
  from `*this` without a converting constructor, a latent compile error
  (`MLA`/`SDK` `container/array_subbyte.hpp:299-311`); `bit_mask_` shifts by
  `sizeof_bits<T>`, which is UB at shift >= 32 (32-bit T with `uint32_t`
  storage, `:69`).
- `cast_smem_ptr_to_uint` returns an uninitialized `uint32_t smem_ptr` on MACA
  (`MLA: arch/util.hpp:113-117`; `McFI: :113-121`), reached by
  `MLA: swizzle_ptr.hpp:220` and `:234`. `complex.hpp` includes
  `<thrust/complex.h>` in non-RTC builds (`MLA`/`SDK` `numeric/complex.hpp:61-65`).

## Consumer map

- **FlashMLA / flashattn.** Kernels include `cute/algorithm/copy.hpp`,
  `cute/tensor.hpp` and `cute/algorithm/gemm.hpp` (`MLA` at
  `csrc/flash_kernel/kernel_traits.h:9`; `csrc/flash_kernel/feature/mask.h:9`;
  `csrc/flash_kernel/feature/softmax.h:11`; `csrc/utils/utils.h:22-23`), but
  instantiate mostly layout/tensor plus a few atoms. FlashMLA uses
  `MACA_16x16x16/16x16x32` f16/bf16 and int8 16x16x32, `UniversalCopy` and
  `Copy_Traits<MACA_LDS_TRANS_4X16>` (`MLA: csrc/flash_kernel/kernel_traits.h:26-42`);
  flashattn adds `MACA_16x64x16`
  (`FA: csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h:26-47`).
  Generic `cute::gemm` is used (`MLA: csrc/utils/utils.h:131`, `:158`, `:166`,
  `:189`); collective smem-gemm, SM90 GMMA/TMA and cluster subtrees are parsed
  but not selected (runtime claims inferred).
- **McFlashInfer.** `include/flashinfer/attention/decode_mla_cute_sm80.cuh` is
  JIT-selected (`McFI: flashinfer/jit/attention/pytorch.py:285`;
  `csrc/batch_decode_mla_cute_sm80.cu:1`) when `use_tensor_cores`, compute
  major >= 8, `num_qo_heads % qo_tile_len == 0`, and q/KV/O are all fp16
  (`pytorch.py:237-249`); bf16 does not compile this file. It uses `cute::Layout`,
  `Swizzle<3,3,3>` composed with an 8x64 layout (`:57-73`), `make_smem_ptr`/
  `cosize` (`:173-190`) and `uint128_t` as payload (`:201-232`), but also
  `SM75_U32x4` (`:252`), `SM75_U32x2` (`:257`), `SM75_U16x2` (`:303`),
  `SM80_16x8x16` (`:238`) and `SM80_16x8x8` (`:287`) via `cute::copy`
  (`:383-394`, `:441`) and `cute::gemm` (`:387`, `:442`). At 4d23f89 x2/U16x2
  LDSM and 16x8x8 have no MACA branch and hit `CUTE_RUNTIME_ASSERT`; the
  x4/16x8x16 emulations write only lanes 0-31, so a MACA run would assert or
  half-write (execution unverified).
- **McFlashInfer SM90 MLA backend.** `include/flashinfer/attention/hopper.cuh`
  at `:23-26` includes the cute TMA/GMMA headers and `:259-272` wraps
  `cute::warpgroup_*`, called from
  `include/flashinfer/attention/mla_hopper.cuh` at `:272-273`, `:310-311`,
  `:329-340`, `:759-907`; on MACA `warpgroup_arrive/wait/commit_batch` are
  `__brkpt()` via `McFI: arch/mma_sm90_gmma.hpp:44-76`, while
  `warpgroup_fence_operand` is an empty compiler barrier (`:80-95`).
  `flashinfer/mla.py:82-92` sends `backend != "fa2"` to the sm90 module; whether
  that path is reachable on MACA is open, so the abort is inferred.

## Related

`api-mctlass-arch-mma` (2.x MMA builtins, operand order), `api-mctlass-warp-mma`
(2.x warp iterators, 64-lane wave), `api-mctlass-threadblock-mma` (2.x cp.async),
`api-mctlass-layout` (2.x tensor-op layouts/swizzles), `lang-mctlass`.
