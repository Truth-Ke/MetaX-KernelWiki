---
id: technique-maca-async-copy-predicator-and-template-stubs
title: MACA predicator loads and template placeholders (empty fence, sync CP_ASYNC stub)
type: technique
chips: [c500]
tags: [maca, async-copy, async-dma, builtin, shared-memory, barrier, double-buffering, software-pipeline, optimization-guide]
confidence: source-reported
reproducibility: snippet
prerequisites:
  - "You are auditing a handwritten MACA GEMM template rather than assuming its CP_ASYNC macros perform hardware async copies."
  - "The real async copy path in `technique-async-copy-maca` has been read first."
related:
  - technique-async-copy-maca
  - technique-double-buffering
  - technique-software-pipeline
  - technique-maca-builtin-bf16-gemm-templates
sources:
  - doc-maca-vs-a100-mma-notes
  - doc-gemm-builtin-handwritten-templates
evidence_basis: "Static Markdown and template source excerpts from metax_kernelopt_wiki/raw/maca_vs_a100_mma.md and the 64_64_64/vLLM template trees; no SDK builtin header lookup, compile, or device run."
---

# MACA predicator loads and template placeholders

Supplement to `technique-async-copy-maca`. The raw notes and handwritten
templates show predicator load parameter forms and several placeholders that
must not be read as evidence of hardware asynchronous copy.

## 10-argument predicator

The raw page lists `__builtin_mxc_ldg_b128_bsm_predicator` with 10 parameters
(by comment name): `dst, src, offset, cache_op, evict_op, volatile, bypass,
pred_val, pred_limit, pred_cmp`. Its example passes `offset=0`,
`cache_op=true`, `evict_op=true`, `volatile=false`, `bypass=true`,
`pred_val=ldg_k+stage*kTileK`, `pred_limit=k_head`, `pred_cmp=MACA_ICMP_SLT`.

Handwritten `tmp_cute_ori.cuh` uses both forms:

| Site | Form | Predicate arguments |
|---|---|---|
| A load (`:80-84`) | integer compare | `row_a[stage][i]`, `M`, `MACA_ICMP_SLT` |
| B load (`:86-91`) | boolean expression | `(b_offs_n < col_limit)`, `1`, `MACA_ICMP_EQ` |
| A last tile (`:174-180`) | boolean && mask | `(ldg_k < k_head) && (row_a < M)`, `1`, `MACA_ICMP_EQ` |
| B last tile (`:185-189`) | integer compare | `ldg_k`, `k_head`, `MACA_ICMP_SLT` |

Parameter semantics and `MACA_ICMP_*` enum values are only from raw comments
and template usage; the SDK builtin header was not rechecked and nothing was
compiled.

## Empty `cp_async_fenc` and raw-table misread

Both `kernel_utils.h` copies define:

```cpp
#define cp_async_fenc() asm(";--------------");
```

This is an empty asm placeholder. The `LDS`/`STS` macros call it before and
after the `reinterpret_cast` assignment, and `LDS_OFS` in `tmp_cute_ori.cuh`
inserts the same asm. The raw page copies the same macros correctly, but its
correspondence table claims `cp_async_fenc()` maps to
`fence.proxy.async` and "ensures memory order". It does not: an empty asm
placeholder provides no memory barrier. Do not use that table to argue the
templates have an async proxy fence.

## Arrive counts and template macros

- `kernel_utils.h:15`: `arrive_gvmcnt(count)` -> `__builtin_mxc_arrive(64 + count)` (no `arrive_bsmcnt` here).
- `tmp_cute_ori.cuh:63-64`: `arrive_gvmcnt(count)` -> `__builtin_mxc_arrive(64 + count)`;
  `arrive_bsmcnt(count)` -> `__builtin_mxc_arrive(4096 + 128 * count)`.
- `tmp_cute_ori.cuh:66-69`: `ARRIVE_GVM_BSM_BARRIER(gvmcnt,bsmcnt)` calls
  `arrive_gvmcnt(gvmcnt)`, `arrive_bsmcnt(bsmcnt)`, then
  `__builtin_mxc_barrier_inst()`.
- `tmp_cute_ori.cuh:76-77`: `MMA_STAGE_MNKx2` calls
  `__builtin_mxc_mma_16x16x16bf16(a[m][k][i], b[n][k][i], accum[m][n])`
  (A-first); `kernel_utils.h:22-23` `MMA_STAGE_MNK` calls `(b[stage][n][k],
  a[stage][m][k], accum[m][n])` (B-first). This is the same unresolved operand
  order conflict recorded in `api-mctlass-arch-mma`; no numerical test is
  recorded.
- `kernel_utils.h:17-20`: `CVT_F32X2_TO_BF16X2` rounds with
  `(((x >> 16) & 1) + x + 0x7fff)` then `__builtin_mxc_byte_perm(...,
  0x03020706)`.
- Raw `:137-142` records `arrive_gvmcnt(count) = __builtin_mxc_arrive(64 +
  count)` and example count `(kStages-1)*(kLdgNumA+kLdgNumB)+kStages*kLdgScaleBNum`.

All macros are static template/document text; nothing was compiled.

## Raw Example 2 and pseudocode warnings

Raw `:400-431` "async data load + double buffering" example: preloads
`kStages` stages; main loop calls `__syncthreadshared()`; loads the next tile
with `__builtin_mxc_ldg_b128_bsm` into the same stage slot
`bsm_ldgA + stage * kSizeA` (with `...` omitted arguments); performs the
current tile MMA; only then calls `arrive_gvmcnt((kStages-1)*kLdgNum)` plus
`__builtin_mxc_barrier_inst()`; advances `a_ptr += kTileK`. Writing the next
tile into the same stage used by current compute while waiting after compute
is not a correct runnable double-buffer pipeline. Raw `:150-153` also uses
`__syncthreadshared()`, while `:176` equates it with `__syncthreads()`; verify
the actual compiler intrinsic name.

## `ptx.h` synchronous stub and `tmp_ori` double buffer

`ptx.h` (identical in testgen and `vllm_e2e`):

- `#define __cvta_generic_to_shared(ptr) (ptr)` degrades to a plain pointer.
- `CP_ASYNC_CG`/`CP_ASYNC_CA` are synchronous int4 assignments:
  `do { int4* d = (int4*)dst; const int4* s = (const int4*)src; *d = *s; } while(0)`.
- `CP_ASYNC_COMMIT_GROUP()`, `CP_ASYNC_WAIT_GROUP(N)`, `CP_ASYNC_WAIT_ALL()`
  are empty macros.
- `LDMATRIX_X1/X2/X4` and `HMMA16816` remain PTX asm strings requiring hardware
  support.

`tmp_ori.cuh:100-134` defines `load_global_a_safe_bf16` and
`load_global_b_safe_bf16` as synchronous scalar/int4 writes to shared memory.
The prologue and main loop call them; commit/wait macros are empty and
synchronization relies on `__syncthreads()`. The template's "double buffering"
is therefore a structural placeholder, not a hardware async copy. Do not infer
MACA async-copy behavior or performance from it.

## Open questions

Predicator parameter meanings (`cache_op`, `evict_op`, `volatile`, `bypass`),
the full `MACA_ICMP_*` enum, the real `__syncthreadshared` vs
`__syncthreads` intrinsic, whether the stub templates compile/run, and the
specific C5xx target are unresolved; all need SDK/compiler verification. The
source context is C500; C550/C600U were not verified.
