---
id: repo-sglang-mctlass
title: SGLang mcTlassEx consumer surface
repo: MetaX-MACA/sglang
repo_sha: 5e6ce8f91a491df888b9fe07d4339f534c1bfd5e
url: https://github.com/MetaX-MACA/sglang/blob/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e/python/sglang/kernels/aot/python/sgl_kernel/cutlass_mm.py
source_category: repo-doc
chips: [c500, c550]
tags: [mctlass, mctlass-ex, scaled-gemm, moe, masked-grouped-gemm, grouped-gemm, w8a8, maca]
retrieved_at: '2026-12-03'
notes: "C550 package-scope is family-inherited (same XCORE 1.0 / xcore1000); no C550 test exists, so do not present it as verified. C600/xcore1500 code is compiled but untested."
---

Pinned SGLang evidence at `MetaX-MACA/sglang` branch `release/v0.5.22-cr1`,
commit `5e6ce8f9`. This is the serving-framework consumer; it calls the Python
`mctlassEx` package, not the Base templates.

## Reachability by file (pin `5e6ce8f9`, all 13 slice files read)

Slice: 13 files / 14,319 lines, every line read at the pin. "Live" means
reachable from a production entry point; "dead" means imported or defined but
with no working call site at this commit. Paths are relative to the
`python/sglang/` tree root unless marked `test/`.

| File | Lines | Role | Reachability | Evidence |
|---|---|---|---|---|
| `kernels/aot/README.md` | 178 | docs | n/a | `:32-37` documents BF16-only W8A8 and the unread `ENABLE_MCTLASS_FUSED_MOE` switch; installs mctlassEx and mcoplib separately (`:43`). |
| `kernels/aot/python/sgl_kernel/cutlass_mm.py` | 94 | runtime consumer (`sgl_kernel` AOT wrapper) | live | MACA W8A8 rejects non-BF16 output (`:9-12`); 2-D uses `mctlass_w8a8_scaled_mm_azp` with 9 args including the stream (`:38-52`); 3-D uses `ScaledGEMM` and loops per group when bias is present (`:54-63`); empty output returns before import (`:36-37`). |
| `kernels/aot/tests/test_int8_gemm.py` | 117 | test | live (manual) | metax route at `:6-9`; FP16 skipped `:50-51`; FP16 rejection `:101-113`. |
| `kernels/ops/moe/ep_moe_kernels.py` | 3400 | runtime consumer + import trap | live W4A8/INT8 grouped; dead masked helper | both wheels imported unconditionally `:30-31`; env read `:33-35`; W4A8 grouped `:3041-3073`; INT8 grouped gated `:3083-3097`; `m_grouped_gemm_nt_masked` `:2841-2868` has no call site; mcoplib SiLU `:3384-3400`. |
| `kernels/ops/moe/fused_moe_triton_kernels.py` | 1874 | runtime consumer | live (default on MACA) | `FusedMoeGEMM` instantiated at import `:57-62`; dispatch `:978-1150`; `mctlass_output_supported` computed at `:855-867` and never read. |
| `srt/environ.py` | 2146 | env registry | n/a | `SGLANG_USE_MCOPLIB` `:1009`; `ENABLE_MACA_SGLANG_FUSED_MOE_MCTLASS_W4A16` `:1011` has no production reader. |
| `srt/layers/deep_gemm_wrapper/entrypoint.py` | 458 | runtime (indirect backend selector) | selector live/unverified; direct masked branches dead | `backend_name` selector `:56-60`; clamp 7-arg call `:168-187` and SBO `MaskedGroupedGEMM` `:194-213` are reached only from a runner that is never dispatched. |
| `srt/layers/moe/moe_runner/deep_gemm.py` | 2336 | runtime consumer | live masked W4A8; dead mx path | dispatch `:403-441`; live `MaskedGroupedGEMM` `:496-616`; `_run_masked_gemm_mx` `:1269-1348` never dispatched; clamp call commented `:1328-1330`. |
| `srt/layers/moe/moe_runner/triton_utils/fused_moe.py` | 1463 | runtime consumer | live | own `FusedMoeGEMM` `:163-170`; `get_kernel_m` in seven modes `:706-847`; overwrites both stage `BLOCK_SIZE_M` before `moe_align_block_size` `:849-851`. |
| `srt/models/deepseek_common/attention_forward_methods/forward_mla.py` | 1062 | runtime consumer | live for int8 `w_vc` | import-time `ScaledGEMM` on MACA `:101-106`; int8 branch `:914-934`. |
| `test/manual/kernels/test_maca_fp8_moe.py` | 119 | test | live (manual GPU) | the only test that queries kernel-M and compares mctlass vs Triton across output modes (block/tensor/strided/bias/rectangular) `:30-115`. |
| `test/manual/test_deepseek_shared_expert_streams.py` | 178 | textual | n/a | docstring `:1-5` sets `ENABLE_MCTLASS_FUSED_MOE`, which has no production reader. |
| `test/manual/test_maca_merge_contracts.py` | 894 | test (CPU AST) | partly stale | output-semantics test `:359-405` executes only the flag assignment, never the dispatch; MXFP4 test `:509-553` cannot pass at this SHA (it requires `mul_weight` on both e2m1 queries and a `down_m != stage1_config['BLOCK_SIZE_M']` branch, neither of which exists in the source). |

Two consequences of the dead guard: every quantized dispatch passes bias
positionally as `None`, so bias is dropped, and C is flattened with
`C.view(-1, C.size(-1)).contiguous()`, so non-contiguous or fused-output C
writes into a copy (or the view raises). The guard's intended exclusions are
therefore not enforced.

## Import-time wheel requirements

- `kernels/ops/moe/ep_moe_kernels.py:30-31` imports `MaskedGroupedGEMM`,
  `ContinuousGroupedGEMM` and `mcoplib` unconditionally at module load, with no
  platform gate. The module is imported at module scope by token dispatchers,
  MoE layers and models (for example `srt/layers/moe/token_dispatcher/deepep.py:45`,
  `srt/layers/moe/ep_moe/layer.py:8`, `srt/layers/moe/cutlass_w4a8_moe.py:25`,
  `srt/models/longcat_flash.py:44`), plus generic DeepGEMM pre/post-permute
  paths (`srt/layers/moe/moe_runner/deep_gemm.py:1363,1628`), so those import
  chains require both wheels.
- `kernels/ops/moe/fused_moe_triton_kernels.py:57-62` and
  `srt/layers/moe/moe_runner/triton_utils/fused_moe.py:163-170` each create a
  module-level `FusedMoeGEMM` when `is_maca` and the env is non-zero. The env is
  read with `os.getenv` at import, not through `envs`, so a runtime change has no
  effect; when both modules load, two wheel handles exist.
- `srt/models/deepseek_common/attention_forward_methods/forward_mla.py:101-106`
  imports `ScaledGEMM` and `scaled_int8_quant` at module import on MACA (under
  `_is_cuda`), so importing a DeepSeek MLA model module requires mctlassEx even
  when no int8 weights are used.

## Switches

| Switch | Status | Evidence |
|---|---|---|
| `ENABLE_MCTLASS_FUSED_MOE_PYTHON_API` | real; read at import in two modules, default 1 on MACA | `fused_moe_triton_kernels.py:57-62`; `triton_utils/fused_moe.py:163-170` |
| `ENABLE_MACA_SGLANG_GROUPED_GEMM_MCTLASS_INT8` | real; parsed at import, default 1 on every platform; gates only the INT8 grouped branch | `ep_moe_kernels.py:33-35`, `:3083-3097` |
| `ENABLE_MCTLASS_FUSED_MOE` | no production reader; README and one test docstring only | `kernels/aot/README.md:36`; `test/manual/test_deepseek_shared_expert_streams.py:3` |
| `ENABLE_MACA_SGLANG_FUSED_MOE_MCTLASS_W4A16` | no production reader; registry entry plus a test stub only | `srt/environ.py:1011`; `test/manual/test_maca_merge_contracts.py:452` |

## Limits

No SGLang kernel was run; every status above is source-read. The deployed
mctlassEx wheel is not pinned in-tree. The local lab wheel
`0.1.1+metax3.8.2.2torch2.10` accepts only int8/int8, int8/quint4x2,
bf16/bf16 and bf16/quint4x2 A/B combinations in `FusedMoeGEMM.__call__`
(`FusedMoeGEMM.py:81-84`), so the SGLang FP8 and MXFP4-W4A8 dispatch branches
may return `None` silently on that wheel; runtime impact is inferred until the
deployed wheel is identified.
