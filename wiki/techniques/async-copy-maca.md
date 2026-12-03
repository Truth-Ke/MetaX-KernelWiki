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
sources:
  - repo-mctlass-readme-mx
  - sdk-maca-3-8-2-6
  - doc-metax-gemm-optimization
  - doc-metax-kernel-optimization
  - doc-mcoplib-c500-optimization-guide
  - repo-flashattn-kernel-traits
  - repo-flashmla-kernel-traits
symptoms:
  - pipeline-stalls
  - shared-memory-pressure
  - runtime-error
  - low-throughput
evidence_basis: "Verbatim mcTlass/flashattn headers plus vendor guides. No standalone compile/run of a MACA async-copy program was performed for this page."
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
| Installed SDK 3.8.2.6 Builtin | `_vmov_cp_async` is absent; use `__builtin_mxc_ldg_b{32,64,128}_bsm[_predicator]` | Same arrive/barrier builtins |

Evidence for the disable is explicit:

- Standalone mcTlass `mctlass/arch/memory_sm80.h:44-46` defines
  `MACA_CP_ASYNC_ACTIVATED 0` under `__MACA_ARCH__`, with the comment
  "mctlass not support cp_async now".
- The bundled CuTe header `cute/arch/copy_sm80.hpp:38-40` writes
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
CacheOperation::Builtin>` calls `_vmov_cp_async`; unlike the PTX `Global`
specialization it does not enforce the 16 B size with a `static_assert`, so the
caller must enforce granularity.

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

mcTlass's multistage mainloop uses the lower-level pair
`__builtin_mxc_arrive(64)` + `__builtin_mxc_barrier()` instead. The literal
counts (`64`, `64*64 + 128*10`) are opaque ABI operands; the workbench records
that `arrive_gvmcnt(N)` is implemented as `__builtin_mxc_arrive(64 + N)`, but
that mapping is source-reported, not language documentation.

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

- Prefer the bundled CuTe `MACA_CP_ASYNC_CACHEGLOBAL` atom only if you also
  provide the wait/barrier chain; the atom intentionally leaves it out.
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
| C600U | xcore1500 consumer code; 128 KiB shared cap | Do not reuse C500 stage counts |
| C550 | Family-inherited from the C500 xcore1000 async-copy path; no C550 run | Use as a starting point; verify wait/barrier counts on C550 |

Good fits: GEMM and attention mainloops with at least two stages, 16 B-aligned
global rows, and a shared tile that is read by MMA. Poor fits: single-stage
kernels, transposes with a complex shared permutation, and tiny transfers where
the arrive/barrier overhead dominates.

## Code example

Verbatim excerpt from mcTlass `include/mctlass/arch/memory_sm80.h:44-53` and
`:414-450` at commit `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`, split into two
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
verbatim fragment, same file `:414-449`:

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
the PTX block is dead code and the builtin call is the transfer. Note that the
16 B `static_assert` lives inside the dead branch.

Verbatim excerpt from flashattn `csrc/flash_attn/utils/utils.h:550-561` at
commit `8f279843ce18cb5c1c9e695267e28060d0b6273c`, showing the MACA wait and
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
- flashattn forward/split/backward xcore kernels using
  `MACA_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>` and the `flash::cp_async_wait`
  wrapper.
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
`__builtin_mxc_ldg_b{32,64,128}_bsm[_predicator]`. Use `_vmov_cp_async` only
when building against the public/bundled header that declares it. `MACA_CP_ASYNC_ACTIVATED` and the `__MACA_ARCH__` gates can
change between SDKs, and the 546-header / 548-file consumer bundles are not byte-identical
to each other. Re-check the header manifest and compile a representative kernel
after any SDK or bundle change. C550 is family-inherited from the C500 path; no C550 run.

## Evidence

- `repo-mctlass-readme-mx` (commit `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d`):
  public snapshot identity; use `sdk-maca-3-8-2-6` for compile-time truth.
- `sdk-maca-3-8-2-6`: MACA 3.8.2.6, mxcc 1.0.0, 653 mctlass/mctlassEx headers.
- `doc-metax-gemm-optimization`: `arrive_gvmcnt(N)` mapping,
  `ldg_b128_bsm_predicator` argument order, barrier builtins.
- `doc-metax-kernel-optimization`: async-copy checklist, wait placement,
  barrier scope, validation matrix.
- `doc-mcoplib-c500-optimization-guide`: raw PTX case studies (source-reported;
  separate from the mcTlass builtin path).
- `repo-flashattn-kernel-traits`: `MACA_CP_ASYNC_CACHEGLOBAL` consumer and
  xcore guards.
- `repo-flashmla-kernel-traits`: bundled CuTe copy/LDS-transpose surface.
