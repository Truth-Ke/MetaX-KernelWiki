---
id: technique-async-copy-maca
title: Asynchronous global-to-shared copy on MACA
type: technique
chips: [c500, c550, c600u]
tags: [maca, async-copy, async-dma, software-pipeline, double-buffering, barrier, shared-memory, gemm, attention]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "Double buffering or a multistage mainloop is in place"
  - "The shared destination is layout-compatible with the transfer and later reads"
related:
  - technique-double-buffering
  - technique-shared-memory-tiling
  - technique-swizzling
  - technique-vectorized-loads
  - technique-maca-async-copy-predicator-and-template-stubs
sources:
  - repo-mctlass-readme-mx
  - sdk-maca-3-8-2-6
  - doc-metax-gemm-optimization
  - doc-metax-kernel-optimization
  - doc-mcoplib-c500-optimization-guide
  - repo-flashattn-kernel-traits
  - repo-flashmla-kernel-traits
  - repo-mcflashinfer-readme
  - doc-maca-vs-a100-mma-notes
  - doc-gemm-builtin-handwritten-templates
symptoms:
  - pipeline-stalls
  - shared-memory-pressure
  - runtime-error
  - low-throughput
evidence_basis: "Verbatim mcTlass/flashattn headers at explicit pins (flashattn csrc/mctlass @ repo 8f27984 / content b04811c; FlashMLA @ b246af19 / content 82c9f1b; McFlashInfer @ 4d23f89) plus vendor guides. No standalone compile/run of a MACA async-copy program was performed for this page."
---

# Asynchronous global-to-shared copy on MACA

## Problem

A multistage mainloop needs a global-to-shared transfer that does not consume
registers and does not block until the data is actually needed. On NVIDIA that
is `cp.async` plus commit/wait groups. On MACA the situation is different enough
that a direct port is a common source of silent stalls and wrong results: the
NVIDIA PTX path is compiled out in the mcTlass/CuTe MACA branch, while a
separate MACA builtin (`_vmov_cp_async`) and MACA arrive/barrier builtins carry
the transfer. This page separates the two paths and lists what must be verified
before treating an async-copy kernel as correct.

## Mechanism

### Two distinct paths

| Path | Status in the MACA branch | Synchronization |
|---|---|---|
| NVIDIA PTX `cp.async.cg.shared.global` / `commit_group` / `wait_group` | Disabled in mcTlass and CuTe | `cp.async.wait_group` would be the NVIDIA wait, but the enclosing code is compiled out |
| MACA builtin `_vmov_cp_async` | Active in the public/bundled mcTlass headers | `__builtin_mxc_arrive_gvmcnt` / `__builtin_mxc_arrive` plus `__builtin_mxc_barrier*` |
| Installed SDK 3.8.2.6 Builtin | `_vmov_cp_async` is absent; use `__builtin_mxc_ldg_b{32,64,128}_bsm[_predicator]` | Pipeline-level arrive/barrier; the Builtin call itself adds none |

Evidence for the disable is explicit:

- Standalone mcTlass `mctlass/arch/memory_sm80.h:44-46` defines
  `MACA_CP_ASYNC_ACTIVATED 0` under `__MACA_ARCH__`, with the comment
  "mctlass not support cp_async now".
- The bundled CuTe header (`cute/arch/copy_sm80.hpp:39-41` in the flashattn
  `csrc/mctlass` tree at repo `8f27984` / content `b04811c`; `:37-39` in the
  FlashMLA `csrc/mctlass` tree at repo `b246af19` / content `82c9f1b`) writes
  `#if defined(__MACA_ARCH__) && 0`, so `CUTE_ARCH_CP_ASYNC_SM80_ENABLED` is
  never defined on MACA. `cute::cp_async_fence()` and `cute::cp_async_wait<N>()`
  have empty bodies in that configuration.
- The unsuffixed `SM80_CP_ASYNC_CACHEALWAYS`/`CACHEGLOBAL` atoms fall back to a
  synchronous register-mediated assignment when the CuTe gate is off. A kernel
  that includes them and calls `cp_async_fence` is not asynchronous on MACA.

The MACA builtin is declared in the public/bundled mcTlass headers as an extern
device function whose assembler name is
`llvm.mxc.cp.async.global.to.shared`:

```cpp
extern __device__ void
_vmov_cp_async(__attribute__((address_space (3)))int8_t *, __attribute__((address_space (1)))int8_t *, int32_t, int32_t)
 __asm("llvm.mxc.cp.async.global.to.shared");
```

The first pointer is the shared destination (address space 3), the second is the
global source (address space 1), the third argument is `0` in every observed
call, and the fourth is the byte count (4, 8 or 16). Standalone mcTlass exposes
it through `CacheOperation::Builtin`, whose enum comment is "Read global memory
to share memory through builtin function". `cp_async<SizeInBytes,
CacheOperation::Builtin>` calls `_vmov_cp_async` when `MACA_CP_ASYNC_ACTIVATED`
is 0, but it performs no live size check. In the public header both the `Global`
and `Builtin` 16 B `static_assert`s sit inside the dead
`#if MACA_CP_ASYNC_ACTIVATED` block (`mctlass/arch/memory_sm80.h:386-387` and
`:424-425`); the live `Global` fallback is a plain 4/8/16 B copy (`:404-408`),
while the live `Builtin` fallback calls the builtin with no size enforcement
(`:444-447`). The caller must enforce granularity.

### Full chain in the consumer

flashattn's xcore kernels use `MACA_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>` as a
CuTe copy atom, then wrap the wait and barrier with MACA builtins:

1. Producer threads issue per-vector `_vmov_cp_async` calls through the copy
   atom. The atom itself has the `__builtin_mxc_arrive(64)` and
   `__builtin_mxc_barrier()` calls commented out, so it only issues the copy.
2. `flash::cp_async_wait<M>()` calls `__builtin_mxc_arrive_gvmcnt(M)`. It does
   not call a PTX wait-group instruction.
3. `flash::sync_threads()` calls `__builtin_mxc_arrive_bsmcnt(0)` and
   `__builtin_mxc_barrier_ex(2)`. The source comment says
   `barrier_ex(2) == barrier_inst()`.
4. The consumer reads the shared stage and rotates the ring buffer.

This chain describes the forward/split path. Some backward kernels call the
no-op `cute::cp_async_wait` directly, while hdim128 backward kernels use the
MACA-aware wrapper; see the flashattn vendor-pin observation below.

mcTlass's multistage mainloop uses the lower-level pair
`__builtin_mxc_arrive(64)` + `__builtin_mxc_barrier()` instead. The literal
counts (`64`, `64*64 + 128*10`) are opaque ABI operands. The SDK header
`mctlass/maca_kernel_utils.hpp:6-7` defines
`arrive_gvmcnt(count)` as `__builtin_mxc_arrive(64 + count)` and
`arrive_bsmcnt(count)` as `__builtin_mxc_arrive(4096 + 128 * count)`; that is
the closest thing to an ABI definition in this corpus.

### flashattn vendor-pin observation

Everything in this subsection is labeled by tree. It does not change the public
2.20.2 or SDK 3.8.2.6 claims above.

| Tree | `copy_sm80.hpp` | SM80 async gate | Live MACA atom | Fence/wait |
|---|---|---|---|---|
| flashattn `csrc/mctlass` @ repo `8f27984` / content `b04811c` | 215 lines | `:39-41` `#if defined(__MACA_ARCH__) && 0` | `MACA_CP_ASYNC_CACHEGLOBAL` `:133-156`; `_vmov_cp_async` call `:148-149`; arrive/barrier commented `:150-151` | `cp_async_fence` `:163-168`, `cp_async_wait<N>` `:173-193`; both no-ops |
| FlashMLA `csrc/mctlass` @ repo `b246af19` / content `82c9f1b` | 201 lines | `:37-39`, same `&& 0` | `MACA_CP_ASYNC_CACHEGLOBAL` `:119-142`; `_vmov_cp_async` call `:134-135`; arrive/barrier commented `:136-137` | `:146-171`; both no-ops |
| McFlashInfer `3rdparty/mcTlass` @ repo `4d23f89` / content `4d23f89` | 193 lines | `:39-41`, same `&& 0` | `MACA_CP_ASYNC_CACHEGLOBAL` `:129-152`; arrive/barrier commented `:146-147` | `:159-181`; both no-ops |
| SDK 3.8.2.6 `/opt/maca/include/cute` | 71 files / 40,863 lines; `arch/copy_sm80.hpp` 196 lines | `:39-41`, same `&& 0` | `MACA_CP_ASYNC_CACHEGLOBAL` `:115-137` is a synchronous `*smem = *gmem` store (`:129-132`); the SDK tree has no `_vmov_cp_async` | `:141-174`; both no-ops |

Only a consumer bundle (flashattn / FlashMLA / McFlashInfer) provides the live
`_vmov_cp_async` atom; SDK code must use the installed `ldg_b*_bsm` path
described above. For the SDK `Builtin` path the arrive/barrier are
pipeline-level: the Builtin call itself adds none
(`/opt/maca/include/mctlass/arch/memory_sm80.h:437-500` contains no
arrive/barrier), and the consumer pipeline adds `__builtin_mxc_arrive(64)` +
`__builtin_mxc_barrier()`.

flashattn specifics at this pin:

- `SM80_CP_ASYNC_CACHEALWAYS` (`:56-90`) and `SM80_CP_ASYNC_CACHEGLOBAL`
  (`:94-127`) do not issue a transfer. On `__MACA_ARCH__` they execute a plain
  register-mediated `*smem = *gmem` (`:75-78`, `:113-116`); the `_vmov_cp_async`
  call and the arrive/barrier pair are commented (`:79-84`, `:117-122`). The
  "synchronous" label is read from source text; no cycle-level measurement was
  made.
- flashattn still calls `cute::cp_async_fence()` in live xcore kernels, e.g.
  `flash_kernel/fwd_kernel/xcore1000/flash_fwd_kernel.h:244,266`, and
  `flash::cp_async_fence()` in backward xcore1500 kernels (e.g.
  `flash_kernel/bwd_kernel/xcore1500/flash_bwd_kernel_k32_xcore1500.h:594,621,669`).
  The `flash` namespace has only `using namespace cute;` at
  `csrc/flash_attn/utils/utils.h:37` and no `flash::cp_async_fence` definition,
  so those calls resolve to the no-op `cute::cp_async_fence`. That resolution is
  source-inferred by name lookup, not compile-verified.
- Forward/split kernels use `flash::cp_async_wait<M>()` at
  `csrc/flash_attn/utils/utils.h:551-554`, whose body is
  `__builtin_mxc_arrive_gvmcnt(M)`; its comment still describes NVIDIA
  `wait_group` semantics. Some backward kernels do not use it and call the
  no-op `cute::cp_async_wait<N>()` directly, e.g. xcore1000
  `flash_kernel/bwd_kernel/xcore1000/flash_bwd_kernel.h:404,423`,
  `flash_bwd_kernel_k32_32x32.h:423`, and xcore1500
  `flash_kernel/bwd_kernel/xcore1500/flash_bwd_kernel_k32_xcore1500.h:419`.
  Other bwd kernels use the MACA-aware wrapper: xcore1000
  `flash_kernel/bwd_kernel/xcore1000/flash_bwd_kernel_hdim128_32x64.h:390,397`,
  `flash_bwd_kernel_hdim128_32x128.h:495,502`, and xcore1500
  `flash_kernel/bwd_kernel/xcore1500/flash_bwd_kernel_hdim128_32x64_4waves_xcore1500.h:390`.
  `cute::cp_async_wait` is gated off at `cute/arch/copy_sm80.hpp:173-193`, so
  the first set of bwd waits is silently no-op at this pin (source-verified;
  whether the surrounding kernel relies on them is not established here).

Open question (unresolved by either tree): whether `_vmov_cp_async` requires a
separate commit/arrive step, and whether `gvmcnt` is the correct tracking
counter. A silent no-op fence is not evidence that no commit step is needed.
The 1500/1600 XCORE gate drift between the flashattn and FlashMLA trees affects
LDS transpose, not this cp.async atom; see `technique-swizzling`.

### What must be verified

Do not copy a MACA async-copy kernel on the strength of "it compiles". For each
kernel verify:

- initiating thread set and how many arrivals each stage contributes;
- transfer granularity and natural alignment (4, 8 or 16 B; 16 B preferred);
- shared destination addresses against the swizzled compute layout;
- barrier count/scope and whether all consumers reach it;
- wait placement: immediately before the first read, not earlier or later;
- buffer lifetime and the stage dependency graph (no overwrite before consume);
- whether the stage loop actually overlaps copy and compute (cycle trace or
  counters), rather than merely issuing the builtin;
- whether any remaining `cp.async.commit_group`/`wait_group` call is dead code
  under the MACA branch;
- whether the compiler's `_vmov_cp_async` ABI on this SDK still takes the
  observed `(smem, gmem, 0, bytes)` argument list.

## MACA implementation

- Prefer the consumer-bundled CuTe `MACA_CP_ASYNC_CACHEGLOBAL` atom
  (FlashMLA/flashattn/McFlashInfer) only if you also provide the wait/barrier
  chain; in those trees the atom leaves it out on purpose. The SDK 3.8.2.6 atom
  of the same name is a synchronous copy
  (`/opt/maca/include/cute/arch/copy_sm80.hpp:115-137`), so this caveat does not
  apply to it.
- In Base-style mcTlass GEMM, select `CacheOperation::Builtin` for operands
  that should use the builtin; `Global` and the other cache operations use the
  synchronous fallback when `MACA_CP_ASYNC_ACTIVATED` is 0.
- The transfer layout and the compute layout must agree. A swizzled K/V layout
  that is not reflected in the copy atom will read valid bytes from the wrong
  offsets.
- The mcoplib tree contains a separate, upstream-derived raw PTX path
  (`cp.async.cg.shared.global`, `cp.async.commit_group`, `wait_group`,
  `mbarrier`) in `op/vllm/dsv3_fused_a_gemm.cu`, Marlin W4A16 and QServe W4A8.
  The C500 guide presents these as working through cucc. That is a different
  compilation path from the mcTlass MACA branch; do not use it as evidence that
  the mcTlass PTX path is enabled, and do not assume it is reproducible without
  a build log.

## Applicable chips and shapes

| Chip | Evidence | Caveat |
|---|---|---|
| C500 | `_vmov_cp_async` paths in mcTlass/flashattn; raw PTX in mcoplib | Verify wait/barrier counts per kernel |
| C600U | xcore1500 consumer code; 128 KiB shared cap | Do not reuse C500 stage counts; the xcore1500-vs-xcore1600 and C600-vs-C600-U mappings are unresolved |
| C550 | Family-inherited from the C500 xcore1000 async-copy path; no C550 run | Do not map xcore1600 to C550; use as a starting point and verify wait/barrier counts on C550 |

Good fits: GEMM and attention mainloops with at least two stages, 16 B-aligned
global rows, and a shared tile that is read by MMA. Poor fits: single-stage
kernels, transposes with a complex shared permutation, and tiny transfers where
the arrive/barrier overhead dominates.

## Code example

Verbatim excerpt from mcTlass `include/mctlass/arch/memory_sm80.h:44-53` and
`:413-450` at commit `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`, split into two
fragments with the intervening declarations omitted. This is an API locator, not
a standalone program: it does not include the caller, the barrier chain, or a
kernel entry point.

```cpp
#if defined(__MACA_ARCH__) //mctlass not support cp_async now
  #define MACA_CP_ASYNC_ACTIVATED 0
#endif

namespace mctlass {
namespace arch {

extern __device__ void
_vmov_cp_async(__attribute__((address_space (3)))int8_t *, __attribute__((address_space (1)))int8_t *, int32_t, int32_t)
 __asm("llvm.mxc.cp.async.global.to.shared");
```

Intervening `cp_async` declarations and PTX specializations are omitted. Second
verbatim fragment, same file `:413-450`:

```cpp
/// Partial specialization
template <
    /// Size of the access in bytes
    int SizeInBytes>
struct cp_async<SizeInBytes, CacheOperation::Builtin> {

  /// Copy
  MCTLASS_DEVICE
  cp_async(void *smem_ptr, void const *global_ptr, bool pred_guard = true) {
    #if MACA_CP_ASYNC_ACTIVATED

      static_assert(SizeInBytes == 16,
        "cp.async only supports CacheOperation::Global when access size is 16B.");

      unsigned smem_int_ptr = mctlass_get_smem_pointer(smem_ptr);

      asm volatile(
          "{\n"
          "  .reg .pred p;\n"
          "  setp.ne.b32 p, %0, 0;\n"
#if MCTLASS_ENABLE_L2_PREFETCH
          "  @p cp.async.cg.shared.global.L2::128B [%1], [%2], %3;\n"
#else
          "  @p cp.async.cg.shared.global [%1], [%2], %3;\n"
#endif
          "}\n" ::"r"((int)pred_guard),
          "r"(smem_int_ptr), "l"(global_ptr), "n"(SizeInBytes));

    #else
      using AccessType  = Array<uint8_t, SizeInBytes>;

      if (pred_guard) {
        _vmov_cp_async((__attribute__((address_space (3)))int8_t *)(smem_ptr),
            (__attribute__((address_space (1)))int8_t *)(global_ptr), 0, SizeInBytes);
      }
    #endif
  }
};
```

Because `MACA_CP_ASYNC_ACTIVATED` is 0, the `#else` branch is the one compiled:
the PTX block is dead code and the builtin call is the transfer. The 16 B
`static_assert` in both the `Global` and `Builtin` specializations lives inside
the dead branch, so neither constrains the live path.

Verbatim excerpt from flashattn `csrc/flash_attn/utils/utils.h:551-554` (wait)
and `:557-561` (block barrier) at commit
`8f279843ce18cb5c1c9e695267e28060d0b6273c`, showing the MACA wait and
block barrier that replace the CuTe functions:

```cpp
template <int M = 0>
__forceinline__ __device__ void cp_async_wait() {
    __builtin_mxc_arrive_gvmcnt(M);
}

// barrier_ex(2) == barrier_inst()
template <int N = 2>
__forceinline__ __device__ void sync_threads() {
    __builtin_mxc_arrive_bsmcnt(0);
    __builtin_mxc_barrier_ex(N);
}
```

## Kernels that use it

- mcTlass multistage/pipelined GEMM with `CacheOperation::Builtin`.
- flashattn forward/split xcore kernels using
  `MACA_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>` and the `flash::cp_async_wait`
  wrapper; some of its backward xcore kernels call the no-op
  `cute::cp_async_wait`, while hdim128 backward kernels use the wrapper (see the
  vendor-pin observation).
- mcoplib `dsv3_fused_a_gemm`, Marlin W4A16 and QServe W4A8 (raw PTX or
  `__pipeline_*`, source-reported, not mcTlass Builtin).
- FlashMLA carries the same bundled CuTe header; its MLA kernels use explicit
  copy atoms and `LDS_TRANS` rather than the flashattn wait wrapper, so do not
  assume the same barrier scheme applies.

## Success and failure cases

Successes (source-reported):

- The C500 guide's Marlin W4A16 and dsv3 cases use multi-stage async pipelines
  and report large gains; these are the guide's numbers, not re-measured here.
- flashattn's builtin-backed path is the one shipped in the xcore kernels,
  including the `cp_async_wait<1>` overlap used while Q is consumed.

Failures and traps:

- Assuming `cp.async.wait_group` is active: in the MACA branch it is compiled
  out, so a kernel that issues no `_vmov_cp_async` and relies on wait-group
  synchronization has no producer and no wait.
- Waiting too early removes overlap; waiting too late reads incomplete data.
- A barrier per tiny copy, or a barrier scope wider than the consumers, creates
  pipeline bubbles.
- Predicting a stage with a swizzle or padding that the transfer did not use
  produces wrong data.
- Reusing a stage before all consumers have read it is a race that may pass
  small tests and fail at scale.
- The exact arrive/barrier counts are ABI- and kernel-specific. Treat literals
  copied from another kernel as unverified until a cycle trace or correctness
  campaign covers the new shape.

## Version dependencies

`_vmov_cp_async` is a compiler builtin ABI, not a header-only helper. The public
mcTlass snapshot (`3d125cdd`, branch 2.20.2) is a historical Base snapshot; the
bundled consumer copies and the installed MACA 3.8.2.6 headers are the
compile-time truth. **The installed SDK 3.8.2.6 does not contain
`_vmov_cp_async`**: its `CacheOperation::Builtin` path uses
`__builtin_mxc_ldg_b{32,64,128}_bsm[_predicator]`, and the SDK's own
`/opt/maca/include/cute` tree (71 files / 40,863 lines) implements
`MACA_CP_ASYNC_CACHEGLOBAL` as a synchronous store
(`cute/arch/copy_sm80.hpp:115-137`, body `:129-132`). Use `_vmov_cp_async` only
when building against a consumer/bundled header that declares it. `MACA_CP_ASYNC_ACTIVATED` and the `__MACA_ARCH__` gates can
change between SDKs, and the vendored bundles are not byte-identical: FlashMLA
`csrc/mctlass` is 546 headers / 548 files (+`.gitignore` and 1 repository metadata file),
flashattn `csrc/mctlass` 546/546, and McFlashInfer `3rdparty/mcTlass` 546/547
(+`.gitignore`). Re-check the header manifest and compile a representative kernel
after any SDK or bundle change. C550 is family-inherited from the C500 path; no C550 run.

The vendored CuTe trees are separate pins and must not be read as public 2.20.2
or SDK 3.8.2.6: **flashattn `csrc/mctlass` @ repo `8f27984` / content
`b04811c`** has a 215-line `cute/arch/copy_sm80.hpp` with a `1500 || 1600`
XCORE gate; **FlashMLA `csrc/mctlass` @ repo `b246af19` / content `82c9f1b`**
has a 201-line copy of the same header with a 1500-only gate and is 64/71
byte-identical to the flashattn cute tree; **McFlashInfer `3rdparty/mcTlass` @
repo `4d23f89` / content `4d23f89`** has a 193-line copy, is 61/71
byte-identical to FlashMLA's cute tree, and is older/trimmed. The only semantic
difference between the FlashMLA and flashattn cute trees is the 1500/1600 XCORE
gate; the cp.async atom text is otherwise the same modulo comments.

## Evidence

- `repo-mctlass-readme-mx` (commit `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`):
  public snapshot identity; use `sdk-maca-3-8-2-6` for compile-time truth.
- `sdk-maca-3-8-2-6`: MACA 3.8.2.6, mxcc 1.0.0, 653 mctlass/mctlassEx headers in
  the manifest (zero `cute/` paths). The SDK also ships `/opt/maca/include/cute`
  (71 files / 40,863 lines): `mctlass/maca_kernel_utils.hpp:6-7` defines
  `arrive_gvmcnt(count) = __builtin_mxc_arrive(64 + count)` and
  `arrive_bsmcnt(count) = __builtin_mxc_arrive(4096 + 128 * count)`;
  `mctlass/arch/memory_sm80.h:188-225,461-495` shows the live
  `ldg_b{32,64,128}_bsm_predicator` fallback; `cute/arch/copy_sm80.hpp:115-137`
  is the SDK's synchronous `MACA_CP_ASYNC_CACHEGLOBAL`.
- `doc-metax-gemm-optimization`: GEMM/shared-memory optimization background
  (source-reported); it does not document the arrive/barrier ABI.
- `doc-metax-kernel-optimization`: occupancy and bank-conflict checklist
  (source-reported); not an async-copy API reference.
- `doc-mcoplib-c500-optimization-guide`: raw PTX case studies (source-reported;
  separate from the mcTlass builtin path).
- `repo-mcflashinfer-readme` (repo `4d23f89`): `3rdparty/mcTlass` is 546 headers
  / 547 files (+`.gitignore`); its CuTe copy is 61/71 byte-identical to
  FlashMLA's and is older/trimmed.
- `repo-flashattn-kernel-traits` (repo `8f279843`, vendored `csrc/mctlass`
  content `b04811c`): `MACA_CP_ASYNC_CACHEGLOBAL` consumer and xcore guards.
- `repo-flashmla-kernel-traits` (repo `b246af19`, vendored `csrc/mctlass`
  content `82c9f1b`): bundled CuTe copy/LDS-transpose surface.

## Source-repo supplement

The handwritten GEMM templates and raw notes add predicated-load forms, `cp_async_fenc()` as an empty placeholder, and synchronous `ptx.h` CP_ASYNC stubs; see `technique-maca-async-copy-predicator-and-template-stubs`. Those are template/placeholder evidence, not additional hardware async-copy results.
