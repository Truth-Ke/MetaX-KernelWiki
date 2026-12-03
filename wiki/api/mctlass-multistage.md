---
id: api-mctlass-multistage
title: mcTlass multistage and MACA async copy
type: api
api_kind: base-template
api_name: mctlass::gemm::threadblock::MmaMultistage + CacheOperation::Builtin
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 headers in installed MACA 3.8.2.6; public 2.20.2 snapshot 3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d; other SDK versions unverified"
chips: [c500, c550]
dtypes: [fp16, bf16, int8]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-base, multistage, async-copy, pipeline, double-buffering, api-contract]
confidence: verified
evidence_basis: "Line read of public mma_multistage.h (6121 lines) and mma_base.h, plus a full unified diff against installed SDK 3.8.2.6 mma_multistage.h; line read of maca_memory.h (404 lines), maca_kernel_utils.hpp (135 lines), all SDK-only Maca* threadblock class headers, and representative MacaMmaMultistage per-shape bodies. memory_sm80.h gating and Builtin/Global/Always lowerings were read to verify the cp.async gate. Header reading only; no copy/compute overlap benchmark was run."
reproducibility: snippet
constraints:
  - "MACA_CP_ASYNC_ACTIVATED is 0 when __MACA_ARCH__ is defined (memory_sm80.h:44-45); cp.async commit_group/wait_group/wait_all PTX and cp_async_fence()/cp_async_wait() are compiled out. With the gate off, CacheOperation::Global and Always cp_async are synchronous predicated loads/stores, while Builtin lowers to __builtin_mxc_ldg_b{32,64,128}_bsm_predicator."
  - "For CacheOperation::Builtin on MACA, cp_async<SizeInBytes,Builtin> and cp_async_zfill<SizeInBytes,Builtin> emit the same __builtin_mxc_ldg_b*_bsm_predicator call with the same predicate; the zfill/non-zfill distinction has no effect on this path. With the gate on, both assert SizeInBytes == 16."
  - "Generic MmaMultistage emits literal arrive counts: arrive(64)+barrier after the prologue (mma_multistage.h:467-468), arrive(64*64+128*10)+barrier only when CacheOpA==CacheOpB==Builtin at the stage boundary (:603-604, else __syncthreads() at :606), and arrive(64) at the end of every warp_mma_k iteration (:651). It does not call the maca_memory/kernel_utils helpers."
  - "S5 and S6 use arrive(64+3) in their register pipelines; the SDK rewrites the seven S6 sites to arrive(64) (public :4488, :4545, :4569, :4595, :4661, :4686, :4707 -> SDK :4518, :4575, :4599, :4625, :4691, :4716, :4737). S5 keeps arrive(64+3)."
  - "The SDK-only MacaMmaMultistage per-shape bodies use the macros arrive_gvmcnt(count) = __builtin_mxc_arrive(64+count); and arrive_bsmcnt(count) = __builtin_mxc_arrive(4096+128*count); plus __builtin_mxc_barrier_inst(). Their counts are computed from per-shape ldg counts and stage count, and are not the literal constants used by generic MmaMultistage."
  - "There are no mbarrier objects in either path; all synchronization is counter-coded arrive plus a barrier instruction."
  - "Stage count and barrier placement determine overlap; the SDK header does not prove copy/compute overlap by itself."
  - "Public 2.20.2 and installed SDK 2.10.0 are byte-identical for mma_base.h, mma_pipelined.h, mma_singlestage.h, default_mma_core.h and default_mma_core_simt.h; they differ for mma_multistage.h, default_mma.h and default_mma_core_sm80.h (fp64 additions and seven S6 arrive-count changes)."
related: [api-mctlass-threadblock-mma, technique-async-copy-maca, technique-double-buffering, technique-software-pipeline, hw-memory-hierarchy]
sources: [sdk-maca-3-8-2-6, repo-mctlass-readme-mx, doc-metax-c500-architecture, doc-metax-kernel-optimization]
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# mcTlass multistage and MACA async copy

The class signature, specialization census and selection rules are documented on
`api-mctlass-threadblock-mma`; this page covers the copy/barrier layer that page
does not.

This page separates three things that are often conflated:

1. NVIDIA PTX `cp.async` — present in the source tree, **disabled** for MACA.
2. MACA builtin global-to-shared copy — the live path for `CacheOperation::Builtin`.
3. The pipeline/stage policy — how copies and MMA are ordered and where the
   counter-coded arrivals and barriers sit.

All line numbers below are from the installed SDK unless marked public. For
`mma_multistage.h` the public-to-SDK offset is +6 for the S2-S6 regions, +30 for
S7 and +36 for S8 (see `api-mctlass-threadblock-mma`).

## The cp.async gate

`/opt/maca/include/mctlass/arch/memory_sm80.h`:

| Locator | Content |
|---|---|
| `:44-45` | `#if defined(__MACA_ARCH__) //mctlass not support cp_async now` / `#define MACA_CP_ASYNC_ACTIVATED 0` |
| `:129-167` | `cp_async<SizeInBytes, CacheOperation::Always>`; with the gate off it is a software `if (pred_guard) *dst = *src;` |
| `:168-233` | `cp_async_zfill<SizeInBytes, CacheOperation::Builtin>`; gate on asserts 16 B and emits `cp.async.cg.shared.global` with `src_in_bytes = pred ? SizeInBytes : 0`; gate off asserts 4/8/16 B and emits the matching `__builtin_mxc_ldg_b{32,64,128}_bsm_predicator` |
| `:399-436` | `cp_async<SizeInBytes, CacheOperation::Global>`; gate on asserts 16 B and emits predicated `cp.async.cg.shared.global`; gate off is a synchronous predicated copy |
| `:437-505` | `cp_async<SizeInBytes, CacheOperation::Builtin>`; gate off asserts 4/8/16 B and emits `__builtin_mxc_ldg_b{32,64,128}_bsm_predicator` with the same argument list used by the zfill specialization |
| `:554-591` | `cp_async_zfill<SizeInBytes, CacheOperation::Global>`; gate off does a synchronous copy and zero-fills when `pred_guard` is false |
| `:633-638` | `cp_async_fence()`; body is `asm volatile("cp.async.commit_group;")` only under `#if MACA_CP_ASYNC_ACTIVATED` |
| `:643-648` | `cp_async_wait<N>()`; `asm volatile("cp.async.wait_group %0;")` only under the gate |
| `:651-657` | `cp_async_wait<0>()`; `asm volatile("cp.async.wait_all;")` only under the gate |

Consequences:

- With MACA (`MACA_CP_ASYNC_ACTIVATED == 0`), `cp_async_fence()`,
  `cp_async_wait<N>()` and `cp_async_wait<0>()` are empty functions. Code that
  relies on them for ordering or correctness does nothing.
- `CacheOperation::Global` and `Always` are **not** asynchronous on MACA; they
  are synchronous loads/stores with predicate handling.
- `CacheOperation::Builtin` is the MACA global-to-shared builtin path. Because
  `cp_async<...,Builtin>` and `cp_async_zfill<...,Builtin>` have identical gate-off
  bodies, `SharedMemoryClearOption::kZfill` only matters on MACA when the cache
  op is `Global` or `Always` (where the zfill specialization zero-fills in
  software). For `Builtin` the builtin itself receives the predicate.
- The `static_assert`s flip with the gate: gate off accepts 4/8/16 B for
  `Builtin`; gate on accepts only 16 B. `Always` accepts 4/8/16 B in both cases.
  An access size of 12 B exists only in `maca_memory.h`'s
  `maca_cp_async_zfill<12>` (b96 builtin) and has no `cp.async` counterpart.

## Builtin copy in the mainloop

`MmaMultistage::copy_tiles_and_advance` (`mma_multistage.h:243-315` public; same
SDK) chooses the copy primitive per access at compile time:

```text
if constexpr (SharedMemoryClear == SharedMemoryClearOption::kZfill)
    cp_async_zfill<kSrcBytesA, kCacheOpA>(dst, src, valid_tag)
else
    cp_async<kSrcBytesA, kCacheOpA>(dst, src, valid_tag)
```

for A (`:267-273`) and the same for B (`:304-310`). The prologue is different
and asymmetric (`:334-410`): A is always copied with `cp_async_zfill`
(`:360`), B uses `cp_async` only when `kCacheOpB == Builtin` and
`cp_async_zfill` otherwise (`:389-395`). The SDK header still contains the
`@TODO: it need to be filled with zeros while valid_tag[v] is false` comment on
the B prologue (`:388`).

`kSrcBytesA/B = sizeof_bits<Element> * ThreadMap::kElementsPerAccess /
kAccessesPerVector / 8` (`:142-147`); the copy granularity is therefore a
property of the iterator thread map, not a fixed 16 B.

The `Builtin` cache-op pair also changes the stage-boundary synchronization:
the primary uses `arrive(64*64 + 128*10) + barrier` only when
`CacheOpA == CacheOpB == Builtin` (`:601-604`); any other pair falls through to
`if constexpr (!MacaSpecialTag) __syncthreads()` (`:606`). Since the member is
hardcoded false, the `__syncthreads()` branch is always taken in that `else`.

## Synchronization taxonomy in `MmaMultistage`

No named barriers or mbarriers exist. Two primitives appear:

- `__builtin_mxc_arrive(imm)` — a counter-coded arrival with an immediate.
- `__builtin_mxc_barrier()` — the CTA barrier used by the primary and most
  specializations. The SDK-only Maca family uses
  `__builtin_mxc_barrier_inst()` instead.

Active call sites (public, SDK in parentheses where different):

| Region | Sites and order |
|---|---|
| primary prologue | `arrive(64); barrier();` (`:467-468`) |
| primary stage boundary, Builtin+Builtin | `arrive(64*64 + 128*10); barrier();` (`:603-604`); otherwise `__syncthreads()` (`:606`) |
| primary inner iteration | `arrive(64)` after the per-`warp_mma_k` transform (`:651`) |
| primary kZfill shutdown | `cp_async_fence(); cp_async_wait<0>(); __syncthreads();` (`:663-668`) |
| S1 prologue | `arrive(64); barrier();` (`:1132-1133`) |
| S1 `kStages == 2` copy groups | `arrive(64)` before each group (`:1202`, `:1275`) |
| S1 stage boundary | `barrier()` (`:1287`) |
| S1 inner iteration | `arrive(64)` (`:1343`) |
| S2 | same shape: `:1815-1816`, `:1888`, `:1963`, `:1975`, `:2022` |
| S3 prologue | `arrive(64); barrier();` (`:2498-2499`) |
| S3 half-thread loops | two `arrive(64); barrier();` per iteration in each half: `:2543-2544`, `:2566-2567`, `:2594-2595`, `:2619-2620` |
| S4 helper macro | `#define GVM_ARRIVE_CNT(cnt) __builtin_mxc_arrive(64+cnt); __builtin_mxc_barrier();` (`:3065-3067`) |
| S4 prologue | `arrive(64); barrier();` (`:3205-3206`) |
| S4 mainloop | `GVM_ARRIVE_CNT(0)` at `:3246, :3248, :3256, :3258, :3263, :3280` |
| S5 prologue/loop | `arrive(64)` `:3698`; `barrier()` `:3709`; `arrive(64)` `:3724`; seven `arrive(64+3)` at `:3771, :3829, :3854, :3882, :3948, :3974, :3995`; barriers at `:3785, :3809, :3837, :3864, :3906, :3934, :3964, :3984, :4009, :4025` |
| S6 prologue/loop | `arrive(64)` `:4460`; `barrier()` `:4471`; `arrive(64)` `:4486`; `arrive(64)` at the seven former `64+3` sites `:4518, :4575, :4599, :4625, :4691, :4716, :4737`; barriers `:4536, :4561, :4589, :4614, :4649, :4677, :4706, :4726, :4750, :4766` |
| S7 | `arrive(64)` `:5347`; `barrier()` `:5358`; `arrive(64)` `:5379`; then per iteration `barrier()` `:5411`, `arrive(64)` `:5442`, `barrier()` `:5452`, `arrive(64)` `:5482` |
| S8 | `arrive(64)` only on the no-tail prologue `:6022`; `barrier()` `:6039`; `arrive(64)` `:6054`; then per iteration `barrier()` `:6092`, `arrive(64)` `:6104`, `barrier()` `:6114`, `arrive(64)` `:6128` |

Counts worth remembering:

- The generic/primary class uses **literal** counts `64`, `64*64 + 128*10`, and
  `64+3`; it never derives the count from the number of copy instructions.
- S1/S2 add `arrive(64)` only when `Base::kStages == 2`, but their stage
  boundary `barrier()` and per-iteration `arrive(64)` are unconditional.
- S3-S8 are Stage=2-only and therefore contain no `if constexpr (kStages==2)`
  arrive; their barriers are interleaved with register/shared copies.
- S5 (int8 NN) and S6 (four layout pairs) both use the register pipeline. S5
  has seven `arrive(64+3)`; public S6 has seven `arrive(64+3)`, SDK S6 has
  `arrive(64)` at those seven sites.
- S7 has two `arrive(64)` and two `barrier()` per mainloop iteration.
- S8 has two `arrive(64)` and two `barrier()` per mainloop iteration, but its
  tail-enabled prologue (`group_k_ + remain_k_ != 0`) emits no arrival at all
  before the shared-memory writes.

## `maca_memory.h` and `maca_kernel_utils.hpp`

These are the helpers used by the SDK-only `maca_*_mma_multistage` family, not
by generic `MmaMultistage`.

`/opt/maca/include/mctlass/arch/maca_memory.h`:

| Locator | Content |
|---|---|
| `:10-170` | `maca_global_load<SizeInBytes>` for 1/2/4/8/12/16 B; 4/8/12/16 use `__builtin_mxc_ldg_b{32,64,96,128}_predicator`, 1/2 are plain loads (and the 2 B predicated overload has no zero fill) |
| `:174-267` | `maca_global_store<2/4/8/16/32>` using `__builtin_mxc_stg_b{32,64,128}_predicator`; the 32 B case issues two 128-bit predicated stores |
| `:271-386` | `maca_cp_async_zfill<4/8/12/16>` using `__builtin_mxc_ldg_b{32,64,96,128}_bsm_predicator`; the 12 B case exists here even though `memory_sm80.h` has no `cp_async` 12 B specialization |
| `:389-392` | `template <int N> maca_cp_async_wait() { __builtin_mxc_arrive(64 + N); }` |
| `:395-397` | `maca_barrier() { __builtin_mxc_barrier_inst(); }` |

`/opt/maca/include/mctlass/maca_kernel_utils.hpp` (note: directly under
`mctlass/`, not under `arch/`):

```cpp
#define arrive_gvmcnt(count) __builtin_mxc_arrive(64 + count);
#define arrive_bsmcnt(count) __builtin_mxc_arrive(4096 + 128 * count);
```

(`:6-7`; both macros carry a trailing semicolon.) Lines `:9-23` gate the MMA
builtins on `__MACA_ARCH__`: `BUILTIN_MMA_16X16X16_I8` and
`BUILTIN_MMA_16X16X4_F32` expand to the corresponding
`__builtin_mxc_mma_*` only for `__MACA_ARCH__ == 1000 || 1089`; for
`1500 || 1501 || 1600` they expand to `0` with a `TODO: support c600 buildin
function`. On those later arch values an i8/f32 kernel built from these macros
performs no MMA and returns zeros unless another path supplies it. `:25`
defines `cp_async_fenc()` as `asm(";--------------")`, a scheduling no-op.
`:127-134` define `LDS`/`STS` as a copy bracketed by two `cp_async_fenc()`
calls.

The generic `MmaMultistage` does not include `maca_memory.h`,
`maca_kernel_utils.hpp`, or `<cute/tensor.hpp>`; it only includes
`aligned_buffer.h`, `arch/memory.h`, `array.h`, `mctlass.h`, `gemm.h`,
`matrix_shape.h`, `numeric_types.h` and `mma_base.h` (`:37-45` public/SDK).
Do not cite the `arrive_gvmcnt`/`arrive_bsmcnt` pair as the synchronization of
`MmaMultistage`.

## SDK-only `MacaMmaMultistage` sync pattern

The populated bodies under
`/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage/` are per-shape
explicit specializations of the empty primary (`maca_mma_multistage.h:119-123`).
They do not use `mma_multistage.h`'s sync constants. Representative patterns:

- `maca_mma_multistage_i8_tn_16x32x256.h` (`kStages = 2`, 256 threads, wave 64):
  `arrive_gvmcnt((kStages-1)*(kLdgNumA+kLdgNumB)); barrier_inst();` at `:246-247`;
  each mainloop `stage` does `__syncthreadshared()` at `:265`, issues the next
  `ldg_b128_bsm_predicator` copies, runs four MMAs, then
  `arrive_gvmcnt((kStages-1)*(kLdgNumA+kLdgNumB)); barrier_inst();` at `:298-299`
  before the `LDS`s; the last tile does `arrive_gvmcnt(0); barrier_inst();` at
  `:310-311`.
- `maca_mma_multistage_i8_tt_32x64x128.h` (`kStage = 4` prefetch, 2 register
  buffers): `arrive_gvmcnt((kStage-1)*kLdgNum)` `:252`; inside the loop
  `arrive_gvmcnt((kStage-2)*kLdgNum)` `:269`; epilogue stages use
  `(kStage-2)`, `(kStage-3)`, `(kStage-4)` at `:313, :323, :333`, each followed
  by `barrier_inst()`.
- `maca_mma_multistage_i8_tn_128x128x256.h`: defines
  `ARRIVE_GVM_BSM_BARRIER(gvmcnt,bsmcnt)` = `arrive_gvmcnt(gvmcnt);
  arrive_bsmcnt(bsmcnt); __builtin_mxc_barrier_inst();` (`:163-166`); prologue
  `arrive_gvmcnt(2*kLdgNumPerStage*(kStage-1))` `:262`; the mainloop uses
  `ARRIVE_GVM_BSM_BARRIER(2*kLdgNumPerStage*(kStage-2), 0)` at `:274` (and
  analogues). This is the only observed use of `arrive_bsmcnt` in this family,
  and it pairs the GVM and BSM counters before one barrier.

A census over all per-shape files shows the counts are per-kernel, not uniform:
`arrive_gvmcnt` call counts range from 0 to 11 per file and `arrive_bsmcnt`
from 0 to 43 (e.g. `maca_mma_multistage_i8_tt_128x256x128.h` has 32
`arrive_bsmcnt`; `maca_mma_multistage_i8_tn_128x128x128.h` has neither macro).
Treat any statement of the form "the Maca mainloop uses N arrivals" as
specialization-specific.

The `Stages` template argument of `MacaMmaMultistage` is not constrained by any
enable_if and the bodies define their own `kStages`/`kStage`; passing a
different `Stages` changes only `MacaMmaBase`'s `kStages` member, not the
implemented buffering. This is a silent mismatch hazard.

## Pipeline contract

For `MmaMultistage<...Stages, SharedMemoryClear, MacaSpecialTag_, Enable>`:

- `Stages` is the number of shared-memory buffers and the prologue issues
  `Stages-1` complete stages before the mainloop (`mma_multistage.h:334-410`).
- Producer: global-to-shared copy for stage `s` (cp_async builtin or synchronous
  predicated copy, depending on the cache op and the MACA gate).
- Consumer: warp MMA reads stage `s` after the arrival/barrier.
- The mainloop counts `gemm_k_iterations` from the caller's value down to
  `-(Stages-1)`; each stage boundary decrements it once.
- The circular-buffer write and read indices (`smem_write_stage_idx`,
  `smem_read_stage_idx`) wrap at `Stages-1` and apply negative tile offsets to
  the shared/warp iterators. A stage count that disagrees with the one used to
  size `MmaBase::SharedStorage` silently aliases buffers.
- With the MACA gate off there is no commit/wait group; the copy is ordered by
  the arrive/barrier sequence around it. Whether a copy overlaps the previous
  MMA is therefore a property of the specialization's copy/MMA/barrier order,
  not of a hardware async-group mechanism.

The SDK header gives the mechanism, not a measured overlap guarantee. To claim
overlap, collect a trace (mcTracer/CycleTrace) or a controlled A/B benchmark.

### Vendored CuTe-era collective/pipeline layer (source-read)

FlashMLA `csrc/mctlass` at `b246af1` (and flashattn at `8f279843`, 54/55
byte-identical for the audited slice) carries a CuTe-era GEMM/pipeline layer
that is absent from public 2.20.2 and SDK 3.8.2.6. None of the SDK locators
above applies to it. It is present but inert:

- `gemm/collective/collective_mma.hpp:58-73` includes only the SM80 mainloop;
  `sm70_mma_twostage.hpp` and all four SM90 mainloops are commented out. The
  SM90 builders (`builders/sm90_gmma_builder.inl:464-465,559-560,647`) still
  select `MainloopSm90TmaGmma*` policies, for which no `CollectiveMma`
  specialization exists, so an Sm90 builder instantiation hits the primary
  `static_assert` at `collective_mma.hpp:59`. Only the SM80 cp.async path is
  wired.
- `sm90_mma_multistage_gmma_ss.hpp:266-267,576-577` issues
  `cp_async_wait<Stages-2>()` immediately before `cute::gemm` with no
  `__syncthreads()` or warpgroup barrier. This is a barrier hazard inferred
  from the source; it was not run.
- `pipeline/sm90_pipeline.hpp:240-282` initialises the empty barrier with
  `(clusterM + clusterN - 1) * num_consumer_warpgroups` and releases it only
  from `is_signalling_thread_`; if `num_consumers` is neither a multiple of 128
  nor exactly 32, `is_signalling_thread_` is 0 (with a debug `brkpt`), so no
  empty-barrier arrivals occur and the producer stalls (`consumer_release` at
  `:461-468`). Inferred; not run.
- `pipeline/pipeline.hpp:35` includes only `sm90_pipeline.hpp`. No FlashMLA TU
  reaches this layer: the 55-file audit found only `gemm/gemm.h` and
  `transform/thread/unary_op.h` in the FlashMLA closure. Do not document a
  working SM90 builder or TMA pipeline for these consumers.

## Public 2.20.2 vs installed SDK 3.8.2.6

Byte-identical: `mma_base.h`, `mma_pipelined.h`, `mma_singlestage.h`,
`default_mma_core.h`, `default_mma_core_simt.h`.

Different:

- `memory_sm80.h`: the public tree declares `_vmov_cp_async` (`:52`) and calls
  it in the `Always`/`Builtin` paths (`:197, :445, :463`); the installed SDK
  3.8.2.6 contains no `_vmov_cp_async` and uses the
  `__builtin_mxc_ldg_b*_bsm` family. Both trees define
  `MACA_CP_ASYNC_ACTIVATED 0` at `:45`.
- `mma_multistage.h`: SDK 6157 lines vs public 6121. The SDK adds fp64 clauses
  (+6 S1, +24 S6, +6 S8) and rewrites seven S6 `arrive(64+3)` sites to
  `arrive(64)` (public `:4488, :4545, :4569, :4595, :4661, :4686, :4707` -> SDK
  `:4518, :4575, :4599, :4625, :4691, :4716, :4737`).
- `default_mma.h`: SDK adds one fp64 `DefaultMma` for `GemmShape<16,16,4>`
  (`SDK :386-421`).
- `default_mma_core_sm80.h`: SDK adds four fp64 `DefaultMmaCore` specializations
  using Maca `MultipleLdgCrosswise`/`Congruous4x4Perm` layouts (`SDK
  :3863-3964, :4113-4218, :4499-4606, :4757-4864`).
- `linear_combination.h`: the SDK adds a `FragmentSource`/`NumericLoading`
  overlay (see `api-mctlass-epilogue`).

Do not copy a public-repo snippet or line range into an SDK build.

## Constraints and failure modes

- Shared memory: `Stages x (A_tile + B_tile) + epilogue` must fit 64 KiB/AP on
  C500. The generic class has no size static_assert.
- `cp_async_wait<N>()` is a no-op when `MACA_CP_ASYNC_ACTIVATED == 0`; code that
  relies on it for correctness is broken. `cp_async_fence()` is also a no-op.
- Wrong arrive count or barrier placement → hang or race, not a clean error.
  Both CTA halves of S3/S4 must issue identical barrier counts.
- Assuming 16 B is always supported: with the gate off the Builtin
  specializations assert 4/8/16 B; with the gate on they assert 16 B only.
  `cp_async<Always>` asserts 4/8/16 B; only `Global`/`Builtin` PTX asserts 16 B
  when the gate is on.
- `Builtin` is not the live copy instruction when the cache op is `Global` or
  `Always`; with the gate off those are synchronous predicated copies.
- `CacheOperation::Builtin` + `Builtin` is the only pair that gets the
  `64*64 + 128*10` arrival in the primary; mixing Builtin with a non-Builtin op
  selects `__syncthreads()` at the stage boundary.
- S5/S6/S8 gate their mainloop body on `Base::kWarpGemmIterations == 2`; any
  other value compiles the body away.
- S6 mixed-element instantiations miscompute the B register shift because
  `kRegisterShiftB` uses `IteratorA::Element` (`public :4186-4189`).
- The `MacaMmaMultistage` primary `operator()` is empty, so an unmatched
  dtype/layout/shape compiles and launches but performs no mainloop. The
  per-shape bodies also ignore the template `Stages`, and the `MacaTag` computed
  only for `InstructionShape == 16x16x16` is passed as an inert
  `MacaSpecialTag_` (hardcoded false in `maca_mma_multistage.h:78-79`).
- On `__MACA_ARCH__ == 1500/1501/1600`, `BUILTIN_MMA_16X16X16_I8` and
  `BUILTIN_MMA_16X16X4_F32` expand to `0` in `maca_kernel_utils.hpp:12-23`;
  kernels relying on them compute nothing.
- Porting from a C600/xcore1500 kernel may change the copy instruction and
  swizzle; do not assume the C500 builtin list.

C550: family-inherited from C500 (same XCORE 1.0, `xcore1000` target); the copy
and barrier behavior is SDK-header-verified, not C550-measured.

## Code locators

- `/opt/maca/include/mctlass/arch/memory_sm80.h:44-45` (gate), `:129-167`
  (Always), `:168-233` (zfill Builtin), `:399-436` (Global), `:437-505`
  (Builtin), `:554-591` (zfill Global), `:633-657` (fence/wait).
- `/opt/maca/include/mctlass/gemm/threadblock/mma_multistage.h:467-468`,
  `:601-607`, `:651`, `:663-668` (primary sync); `:1132-1133, :1202, :1275,
  :1287, :1343` (S1); `:4460, :4471, :4486, :4518, ... :4766` (S6).
- `/opt/maca/include/mctlass/arch/maca_memory.h:389-397` (`maca_cp_async_wait`,
  `maca_barrier`), `:271-386` (`maca_cp_async_zfill`).
- `/opt/maca/include/mctlass/maca_kernel_utils.hpp:6-7` (`arrive_gvmcnt`,
  `arrive_bsmcnt`), `:9-25` (arch-gated MMA builtins and `cp_async_fenc`).
- `/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage.h:119-123`
  (empty primary), `:78-79` (dead tag).
- `/opt/maca/include/mctlass/gemm/threadblock/maca_mma_multistage/` (20 per-shape
  bodies; `maca_mma_multistage_i8_tn_16x32x256.h:246-311` is a compact
  representative).
- Public older path:
  `https://github.com/MetaX-MACA/mcTlass/blob/3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d/include/mctlass/arch/memory_sm80.h`

## Verbatim anchor

`/opt/maca/include/mctlass/maca_kernel_utils.hpp:6-7` — the two arrival macros
(each includes a trailing semicolon):

```cpp
#define arrive_gvmcnt(count) __builtin_mxc_arrive(64 + count);
#define arrive_bsmcnt(count) __builtin_mxc_arrive(4096 + 128 * count);
```

`/opt/maca/include/mctlass/arch/memory_sm80.h:633-638` — the commit-group fence
that is empty on MACA:

```cpp
MCTLASS_DEVICE
void cp_async_fence() {
  #if MACA_CP_ASYNC_ACTIVATED
  asm volatile("cp.async.commit_group;\n" ::);
  #endif
}
```

## Evidence

- `sdk-maca-3-8-2-6` (primary: installed headers).
- `repo-mctlass-readme-mx` (public 2.20.2 difference).
- `doc-metax-c500-architecture` (64 KiB shared, latency).
- `doc-metax-kernel-optimization` (GVM/BSM buffer pressure).

## Related

`technique-async-copy-maca`, `technique-double-buffering`,
`technique-software-pipeline`, `api-mctlass-threadblock-mma`.
