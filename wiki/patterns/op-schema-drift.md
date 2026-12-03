---
id: pattern-op-schema-drift
title: "Operator schema drift between wheel, HEAD and framework"
type: pattern
chips: [c500, c550]
tags: [maca, metax, moe, quantization, attention, runtime-error, debugging, version]
symptoms:
  - runtime-error
  - numerical-mismatch
candidate_techniques:
  - technique-fine-grained-quantization
related:
  - kernel-moe
  - kernel-quantization
  - kernel-paged-attention
  - pattern-silent-no-launch
sources:
  - commit-mcoplib-39511c53f37e
  - commit-mcoplib-f325795aac1e
  - commit-mcoplib-2205956f0ae1
  - commit-mcoplib-6bc236b5d939
confidence: source-reported
version_sensitive: vs-mcoplib-0.4.10-runtime
---

# Operator schema drift between wheel, HEAD and framework

The installed wheel, the pinned source HEAD and the framework caller can expose
different operator signatures or namespaces. A call that worked on one stack
fails with `AttributeError`/arity errors, or silently dispatches a different
kernel.

## Symptom

- `expected at most N arguments but received M` or a missing `torch.ops.*`.
- `AttributeError: '_C' has no attribute ...` when the op is registered in
  `_moe_C` or `sgl_kernel`.
- A build/link failure from a header declaration that lacks a default the
  definition has (undefined symbol).
- Numerics change after an op is re-registered with a new default/format.

## Confirmed cases

| Case | Mechanism | Evidence |
|---|---|---|
| `gptq_gemm` | Installed wheel exposes the 11-arg schema (with `b_g_idx`, `group_size`, `perm_space`, `temp_space`, `dtype_bf16`); HEAD `39511c53` registers 7 args with `use_v2_format` | `commit-mcoplib-39511c53f37e`; `vs-mcoplib-0.4.10-runtime` |
| `fp32_router_gemm` | Lives in `_C` (stable fragment, `torch_bindings.cpp:996`), while MoE ops live in `_moe_C`; a caller that assumes `_moe_C` gets no attribute. At HEAD it is **not** in `_moe_C` | `commit-mcoplib-39511c53f37e` |
| `router_gemm_bf16_fp32` | Removed in `ee58aea`; old callers get `AttributeError` | `commit-mcoplib-f325795aac1e` |
| `moe_align_block_size` | `ignore_invalid_expert` added; installed wheel lacks it, so `-1` routes are counted as expert 0 | `commit-mcoplib-f325795aac1e` |
| Undefined symbol | Header declaration lacked `float eps=1e-06` that the definition has; importing the SGLang extension fails | `commit-mcoplib-2205956f0ae1` |
| Build include drift | Wrong/duplicate quant include paths in `cache_kernels_fused.cu` | `commit-mcoplib-6bc236b5d939` |

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-fine-grained-quantization` | Keep the quant op/format contract explicit across versions |

## Detection

1. Print the live schemas before calling: `torch.ops._C.<op>.default._schema`
   (and `_moe_C`/`sgl_kernel` namespaces). Compare arity and argument names
   with the pinned source page.
2. Check the wheel's `GIT_COMMIT` and build version; the wheel may be older or
   newer than the pinned HEAD.
3. Assert the namespace, not just the op name.
4. For build/link errors, compare the header declaration (defaults, types) with
   the definition and the caller.
5. Record the exact schema in the experiment page when a lab is promoted.

## Stop condition

A schema/namespace mismatch is not a kernel bug. Resolve the binding first; do
not "fix" numerics when the wrong op was called.
