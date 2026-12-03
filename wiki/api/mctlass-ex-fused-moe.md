---
id: api-mctlass-ex-fused-moe
title: MCTlassEx fused MoE GEMM
type: api
api_kind: ex-api
api_name: mctlassMoeGemm / FusedMoeGEMM
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTlassEx feature family verified on SDK 3.8.2.6; vLLM-MetaX consumer pin 0.1.1+metax3.10.1.3torch2.13; verify the exact package per SDK"
chips: [c500, c550]
dtypes: [bf16, int8, int4, fp4, fp8-e4m3, uint8]
languages: [mctlass-cpp, python]
tags: [mctlass, mctlass-ex, moe, w4a16, w8a8, int8, fp4, quantization, kernel-selection, api-contract]
confidence: verified
evidence_basis: "Installed SDK 3.8.2.6 mctlassEx wrapper, mctlass_moe_gemm.h, the closed libmctlassEx.so symbol table, and mcoplib consumer paths are the primary evidence; dtype dispatch and selectors were read line-by-line. No numeric run."
reproducibility: snippet
constraints:
  - "W4A16: pack_factor=2, group_size>=32 and a power of two, K%32==0, N%2==0. In Python this requires is_blockwise=True and an explicit group_size."
  - "BF16 MoE: K%8==0, N%4==0 and mul_weight=true (mctlassEx 0.1.1 selector). mul_routed_weight=False is rejected by the C++ selector."
  - "INT8 MoE: K%16==0 and N%2==0. The selector also keys on M_per_group=ceil(M/num_experts) and exact K values (128/192/256/384/768)."
  - "Activation/weight/output layout for MoE is TNT (A row-major, B column-major, C row-major); the C++ selector rejects every other layout triple."
  - "num_tokens_post_padded and expert_ids define the valid computation blocks; -1 expert IDs are only allowed in padding or when filter_expert handling is enabled. filter_expert exists only in the C API descriptor, not in the SDK frontend header."
  - "Kernel-M selection and kernel execution are separate calls; the execution path re-runs selection from the Arguments, so for the vLLM-MetaX consumer the query result is advisory. In SGLang's Triton runner the queried kernel-M is written into both stage configs before `moe_align_block_size`, so there it is load-bearing for routing metadata."
  - "Consumer reachability (SGLang `5e6ce8f9`): live in the Triton MoE runner (`fused_moe_triton_kernels.py:978-1150`) and its kernel-M query (`triton_utils/fused_moe.py:706-847`). `mctlass_output_supported` (`fused_moe_triton_kernels.py:855-867`) is computed but never read: bias is dropped and non-contiguous or fused-output C is copied via `C.view(...).contiguous()` (or the view raises)."
  - "Python dtype gating is wider than the SDK header: int8xquint4x2 and bf16xbf16 with mul_routed_weight=False pass Python but have no reachable mctlassMoeGemm::operator() branch."
  - "Consumer reachability (vLLM-MetaX `02de88f4`): W4A8 is dispatched as int8 A x quint4x2 B through FusedMoeGEMM (`fused_moe.py:1003-1044`); the 3.8.2.6 header has no int8+4-bit branch, so header-level reachability is unverified on the consumer wheel."
  - "Consumer MXFP4: `cutlass_moe_mm_mxfp4_w4a16` passes `is_scale_ue8m0=True`, `is_b_e2m1fp4x2=True`, `group_size=32`, with b_scales `[E,K/32,N]` N-major (`_python_api_ops.py:1277-1407`); the generic dispatch has no `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE` gate (`fused_moe.py:1062-1076`)."
  - "Consumer BF16: the functional path passes `mul_routed_weight=apply_router_weight_on_input` (usually False) at stage 1 (`fused_moe.py:2324`), which the 0.1.1 header selector would reject; re-verify on the pinned 3.10.1.3 wheel."
  - "Consumer wheel: `mctlassEx==0.1.1+metax3.10.1.3torch2.13` with `torch==2.13.0+metax3.10.1.3` (`requirements/maca_private.txt:25,9`); the import is suppressed at `_python_api_ops.py:21-32`."
related: [kernel-moe, kernel-grouped-gemm, kernel-quantization, api-mctlass-ex-masked-grouped-gemm, api-mctlass-ex-linear-combination-scale, kernel-mctlass-integration, technique-fine-grained-quantization, lang-mctlass]
sources: [sdk-maca-3-8-2-6, repo-mcoplib-readme, doc-mcoplib-moe-w4a16, commit-mcoplib-f325795aac1e, repo-vllm-metax-python-api-ops, repo-vllm-metax-fused-moe-utils, repo-vllm-metax-release-notes, repo-sglang-mctlass, repo-mctlass-readme-mx]
version_sensitive: vs-mctlassex-0.1.1
notes: "C550 package-scope is family-inherited (same XCORE 1.0 / xcore1000); no C550 test exists, so do not present it as verified. C600/xcore1500 code is compiled but untested."
---

# MCTlassEx fused MoE GEMM

Two API surfaces, one feature family:

- C++ frontend `mctlassMoeGemm` in
  `/opt/maca/include/mctlass/frontend_op/mctlass_moe_gemm.h`.
- Python `mctlassEx.FusedMoeGEMM` in
  `/opt/conda/lib/python3.12/site-packages/mctlassEx/FusedMoeGEMM.py`.

They are **MCTlassEx**, not mcTlass Base. Do not document them as a Base example.
The public snapshot `3d125cdd` contains neither file (nor
`maca_fuse_moe_params.h`, `maca_gemm_moe.h`, or `MacaLinearCombinationMoe`);
the installed SDK is the only readable source and the public README
(`repo-mctlass-readme-mx`) is lineage only.
The Python wrapper does not call `mctlassMoeGemm::operator()` directly: it calls
the closed C API `mctlassExFuseMoeGemmBasic` / `mctlassExFuseMoeGemmGetBlocksizeM`
(`mctlassEx.h:333-354`), whose implementation lives in the 126 MB
`/opt/maca/lib/libmctlassEx.so`. The header below is the published contract and
the only readable implementation; the binary instantiates a much larger kernel
set (see "Binary evidence").

## Line-level map

| Symbol | Path:line | Tree | Role |
|---|---|---|---|
| `FusedMoeGEMM` | `/opt/conda/lib/python3.12/site-packages/mctlassEx/FusedMoeGEMM.py:5` | wheel | class |
| `__init__` | `FusedMoeGEMM.py:7-8` | wheel | creates internal handle wrapper |
| `_update_config` | `FusedMoeGEMM.py:10-19` | wheel | creates `self.config`; defaults `mul_weight=False`, `is_blockwise=False`, `zp_b=None` |
| `check_shape` | `FusedMoeGEMM.py:21-23` | wheel | TODO, always `True` |
| helpers | `FusedMoeGEMM.py:25-36` | wheel | unused `check_device`, `get_gemm_type`, `dtype_to_string` |
| `get_kernel_m` | `FusedMoeGEMM.py:38-48` | wheel | query path; `num_valid_tokens=batch_size*topk` |
| `__call__` | `FusedMoeGEMM.py:50-88` | wheel | dispatch; no return, no `else` |
| group-size block | `FusedMoeGEMM.py:73-78` | wheel | only when `is_blockwise`; `raise "..."` is a `TypeError` |
| dtype gate | `FusedMoeGEMM.py:81-83` | wheel | 3 accepted combinations |
| pybind call | `FusedMoeGEMM.py:84-88` | wheel | 21 positional arguments, no stream |
| `mctlassMoeGemm` | `frontend_op/mctlass_moe_gemm.h:16-33` | SDK | 8 template parameters, `ArchTag_=Sm80` |
| `ElementAccumulator` | `mctlass_moe_gemm.h:46` | SDK | class typedef fixed `int32_t`; W8A8 uses it, W4A16's `run_w4a16` accumulates in float |
| `gemmDataType` / `gemmLayoutType` / `gemmKernel` | `mctlass_moe_gemm.h:49-91` | SDK | dtype, 8-layout, 15-kernel enums |
| `epilogueParams` | `mctlass_moe_gemm.h:98-112` | SDK | `scale_a,scale_b,moe_weights` |
| `moeParams` | `mctlass_moe_gemm.h:114-176` | SDK | token/expert ids, topk, mul flag, pack/group/`scale_b_quant`/`zp_b` |
| `Arguments` | `mctlass_moe_gemm.h:178-207` | SDK | `BatchedGemmCoord` carries `batch()=num_experts` |
| `is_log2` | `mctlass_moe_gemm.h:211-213` | SDK | `(n & (n-1)) == 0`; 0 and 1 are "log2" |
| `get_gemm_compute_type` | `mctlass_moe_gemm.h:215-237` | SDK | bf16+uint8→W4A16; int8/bf16/...; else unsupported |
| `get_gemm_layout_type` | `mctlass_moe_gemm.h:239-271` | SDK | 8 triples; only TNT is accepted downstream |
| i8 TNT selector | `mctlass_moe_gemm.h:273-347` | SDK | K/N align, M_per_group bands, exact-K specials |
| W4A16 selector | `mctlass_moe_gemm.h:349-379` | SDK | K%32, N%2, pack, group, M_per_group |
| BF16 selector | `mctlass_moe_gemm.h:381-401` | SDK | K%8, N%4, mul_weight |
| `gemm_kernel_selector` | `mctlass_moe_gemm.h:403-429` | SDK | TNT only for I8/W4A16/BF16 |
| `get_gemm_kernel_tile` | `mctlass_moe_gemm.h:431-483` | SDK | kernel→tile `GemmCoord` for the query |
| `gemm_kernel_mnk` | `mctlass_moe_gemm.h:545-564` | SDK | public kernel-M query; status only on NOT_SUPPORTED |
| `run_w8a8` | `mctlass_moe_gemm.h:570-2402` | SDK | 12 kernel branches × mul_weight × is_log2(topk) |
| `run_w4a16` | `mctlass_moe_gemm.h:2404-2730` | SDK | 2 kernels × mul_weight × is_log2(topk) |
| `run_bf16` | `mctlass_moe_gemm.h:2732-2828` | SDK | 1 kernel; mul_weight=true only |
| `operator()` | `mctlass_moe_gemm.h:2830-2862` | SDK | selector + compile-time dtype dispatch |
| `MacaGemmMoe` kernel | `gemm/kernel/maca_gemm_moe.h:26-255` | SDK | passes `MoeParams` to MMA and epilogue |
| `MoeParams` | `maca_fuse_moe_params.h:3-131` | SDK | 12 fields incl. `topk_bits`, `group_size_bits`, `moe_weights_ptr`, `output` |
| `MacaGemmMoeAdapter` | `gemm/device/maca_gemm_moe_adapter.h:12-101` | SDK | initialize/run; workspace is dispatched to `MacaBaseMoe` |
| `MacaBaseMoe::get_grid_shape` | `gemm/device/maca_base_moe.h:101-115` | SDK | `grid=(min(grid_m,group_bidx), ceil(N/tileN), ceil(grid_m/grid_x))` |
| `MacaBaseMoe::run` | `gemm/device/maca_base_moe.h:181-187` | SDK | launches `Kernel<BaseKernel><<<grid,block,0,stream>>>` |
| `gemmMoeConfig` | `frontend_op/gemm_config.h:232-317` | SDK | `MacaDefaultGemmMoe` + `MacaGemmMoeAdapter` |
| C API FuseMoe desc | `mctlassEx.h:168-178` | SDK | weights/token/expert/num_tokens/EM/topk/mul/filter attributes |
| C API calls | `mctlassEx.h:333-354` | SDK | `GetBlocksizeM` and `Basic` |
| Python→C ABI | `mctlassExIn.cpython-312-x86_64-linux-gnu.so`, symbols `mctlass_fuse_moe_gemm_basic`, `mctlass_fuse_moe_get_kernel_m_basic` | binary | pybind wrappers; embedded build path `/workspace/library/mcTlassEx/python_ex/src/mctlassEx_python_interface.h` |

## Python dispatch and config

`_update_config` (`:10-19`) creates `self.config` itself (unlike
`ScaledGEMM._update_config`), copies kwargs, then defaults `mul_weight=False`,
`is_blockwise=False`, `zp_b=None`. It does **not** default `group_size` or
`filter_expert`; `group_size` is checked by membership and `filter_expert` uses
`.get("filter_expert", False)` at `:71`.

`get_kernel_m` (`:38-48`):

```python
num_valid_tokens = batch_size * topk
group_size = None
if self.config["is_blockwise"]:
    if "group_size" in self.config:
        group_size = self.config['group_size']
    else:
        raise "group_size must be configured in blockwise mode."
return self._mctlass_op.mctlass_fuse_moe_get_kernel_m_basic(
    A, B, C, num_experts, batch_size, N, K, num_valid_tokens, topk,
    group_size, self.config["mul_weight"])
```

The `raise "string"` statement raises `TypeError: exceptions must derive from
BaseException`, not a useful configuration error. The ABI signature is
`(A, B, C, long num_experts, int batch_size, int N, int K, int num_valid_tokens,
long topk, optional<int> group_size, bool mul_weight) -> int`; the C++ side
returns `kernel_size` from `gemm_kernel_mnk` and drops the `Status` except on
NOT_SUPPORTED.

`__call__` (`:50-88`) computes the same `num_valid_tokens`, calls
`_update_config(**kwargs)` at `:60` (so call-time kwargs override the query
defaults), derives dead `layout_*` strings at `:62-65`, converts dtype names at
`:67-69`, reads `filter_expert` at `:71`, and repeats the blockwise
`group_size` requirement at `:73-78`. The dtype gate is:

```python
if ((type_b == "int8" or type_b == "quint4x2") and type_a == "int8" and type_c == "bfloat16") or\
   (type_a == "bfloat16" and type_b == "bfloat16" and type_c == "bfloat16") or\
   (type_b == "quint4x2" and type_a == "bfloat16" and type_c == "bfloat16"):
```

Accepted: A int8 × B {int8,quint4x2} × C bf16; A bf16 × B bf16 × C bf16; A bf16
× B quint4x2 × C bf16. Everything else returns `None` silently (no `else`, no
return at `:88`). Note that `quint4x2` with A int8 is accepted although the
shipped header's `get_gemm_compute_type` has no int8+4-bit branch and
`operator()` has no int8+uint4b_t branch.

The final call is `mctlass_fuse_moe_gemm_basic(A, B, C, scale_a, scale_b, bias,
topk_weights, token_ids, expert_ids, num_tokens_post_padded, num_experts,
batch_size, N, K, num_valid_tokens, EM, topk, mul_routed_weight, group_size,
filter_expert, zp_b)`. The pybind signature has three `optional<Tensor>` slots
for `scale_a`, `scale_b`, `bias`, an `optional<int>` for `group_size`, and an
`optional<Tensor>` for `zp_b`; there is **no stream parameter**, so the wrapper
uses the library/default stream. `self.config["mul_weight"]` is **not** the value
sent to the GEMM: the call passes the explicit `mul_routed_weight` argument.

## C++ template, Arguments, and device-side parameters

```cpp
template <typename ElementA_, typename LayoutA_,
          typename ElementB_, typename LayoutB_,
          typename ElementC_, typename LayoutC_,
          typename ElementCompute_, typename ArchTag_ = mctlass::arch::Sm80>
class mctlassMoeGemm;
```

`ElementAccumulator` is fixed to `int32_t` (`:46`); `ElementCompute` is a free
template parameter. That typedef is not the W4A16 execution path: `run_w4a16`
instantiates `gemmMoeConfig<..., float, ...>` with
`MacaLinearCombinationMoe<float,2,...>` (`:2404-2520`), so W4A16 accumulates in
float; only W8A8 runs int32. `epilogueParams` holds `scale_a`, `scale_b`, `moe_weights`
(fragment type `ElementCompute`). The nested `moeParams` (`:114-176`) holds
`token_ids`, `expert_ids`, `num_tokens_post_padded_ptr`, `EM`, `topk`,
`mul_weight`, and the W4A16 fields `pack_factor`, `group_size`,
`ElementA const *scale_b_quant`, `ElementB const *zp_b`. Its three constructors
zero the fields not supplied. `Arguments.problem_size` is a
`BatchedGemmCoord`; its `batch()` is the number of experts, so
`M_per_group = ceil(M / num_experts)` below is tokens-per-expert, not the
quantization group size.

The kernel-side `MoeParams` (`maca_fuse_moe_params.h:3-131`) is a different,
layout-compatible carrier. Its constructors compute `topk_bits`
(`while (num >>= 1) topk_bits++`, `:60-64`) and `group_size_bits` (`:95-99`);
it also holds `moe_weights_ptr` and `output`, used only by the fused BF16 path.
`maca_quant_scale_params.h:3-29` is the dense-scale equivalent and is not
included by `mctlass_moe_gemm.h`.

`maca_gemm_moe.h:204-254` is the actual kernel body: it calls the MMA with
`params.moe_params` and receives `num_tokens_post_padded` and `group_idx`
back, then calls the epilogue with `topk_bits`, `topk`, that padded count and
the row metadata. `can_implement` and `get_extra_workspace_size` always return
success/0 (`:193-200`).

## Type and layout gates

`get_gemm_compute_type` (`:215-237`):

- `ElementA != ElementB`: only `ElementA == maca_bfloat16 && ElementB ==
  uint8_t` → `GEMM_W4A16`; everything else unsupported. There is no
  int8+4-bit or bf16+int4 element branch.
- equal types: int8→I8, half→FP16, bf16→BF16, float→FP32, double→FP64.

`get_gemm_layout_type` (`:239-271`) produces the 8 triples; `gemm_kernel_selector`
(`:403-429`) accepts **TNT only** for I8, W4A16 and BF16 and returns
`GEMM_NOT_SUPPORTED` otherwise. There is no transpose fallback in this
frontend (unlike `mctlassGemmScale`).

## Selectors (exact conditions)

### INT8 (`gemm_i8_tnt_kernel_selector`, `:273-347`)

- Reject if `K % 16 != 0 || N % 2 != 0` (`:284-286`).
- `M_per_group = (BM + group - 1)/group`, `valid_group = min(BM, group)`
  (`:288-289`); block counts multiply `valid_group` (`:293-294`).
- `M_per_group <= 16` (`:298-320`):
  - `group==128 && 16<=BM<=32 && K==192` → `16X256X64` (`:299-300`);
  - `group==128 && BM<=8 && K==192` → `16X128X128` (`:301-302`);
  - `group==128 && BM<=8 && K==384` → `16X128X256` (`:303-304`);
  - `K<=128 || K==384` → `16X128X128` (`:305-306`);
  - `K<=256 || K==768` → `16X128X256` (`:307-308`);
  - else compare AP-util efficiencies for 16x64x256-2stage vs 16x128x256
    (`:310-318`).
- `M_per_group < 64` (`:321-326`): `K<=384`→`64X128X128`, else
  `64X128X256`.
- `M_per_group < 128` (`:327-336`): `K<=64 || K==192`→`128X128X64`;
  `K<=384`→`128X128X128`; `K<=2048`→`128X128X128_2STAGE`; else
  `128X128X256_M4`.
- else (`M_per_group >= 128`, `:337-345`): `K<=384`→`128X128X128`;
  `K<=2048`→`128X128X128_2STAGE`; else `128X128X256_M4`.

The `gemmKernel` enum also declares `GEMM_I8_TN_32X128X256`,
`GEMM_I8_TN_32X128X128` and `GEMM_I8_TN_128X128X128_64` (`:74-91`), but this
selector never returns them. `run_w8a8` has branches for the first two and no
branch for `..._128X128X128_64`.

### W4A16 (`gemm_w4a16_tnt_kernel_selector`, `:349-379`)

- Reject if `K % 32 != 0 || N % 2 != 0` (`:362-364`).
- Reject if `pack_factor != 2 || group_size < 32 || !is_log2(group_size)`
  (`:365-367`). `is_log2(0)` is true, but the `group_size < 32` check catches
  it; `group_size=32,64,128,...` pass.
- `M_per_group <= 16` → `GEMM_W4A16_TN_16x128x128` (`:373-374`); otherwise
  `GEMM_W4A16_TN_128x128x128` (`:375-376`). Only two kernels exist.

### BF16 (`gemm_bf16_tnt_kernel_selector`, `:381-401`)

- Reject if `K % 8 != 0 || N % 4 != 0 || !mul_weight` (`:393-395`).
- Exactly one kernel: `GEMM_BF16_TN_128X128X64_N4` (`:398`). The `TODO:
  Support mul weight == false` is at `:392`.

### Query and status

`gemm_kernel_mnk` (`:545-564`) runs the same selector, writes
`get_gemm_kernel_tile(kernel)` into `kernel_size`, and returns
`Status::kErrorNotSupported` only when the selector says `GEMM_NOT_SUPPORTED`.
`get_gemm_kernel_tile` (`:431-483`) maps each kernel to its block shape; the
three 128x128x128 variants all report 128x128x128, and `_M4` reports
128x128x256. The query does not pass `filter_expert`, and the execution call
re-runs selection from the Arguments, so a query result can differ only through
`pack_factor`/`group_size`/`mul_weight` or problem size differing between the
two calls.

## Execution branches

`operator()` (`:2830-2862`) selects first, logs when `MCTLASS_LOG_ENABLE=ON`,
returns `Status::kErrorNotSupported` on a miss, then dispatches by `if
constexpr`:

- bf16 A + `uint8_t` B → `run_w4a16`
- int8 A + int8 B → `run_w8a8`
- bf16 A + bf16 B → `run_bf16`
- else `Status::kErrorNotSupported`.

Every `run_*` branch is split on `args.moe_params.mul_weight` and then on
`is_log2(args.moe_params.topk)`. The latter is a **compile-time boolean**
template argument (`IsTopkLog2` in `gemmMoeConfig`, `gemm_config.h:264-312`), so
each kernel exists in log2 and non-log2 forms. `topk_bits` is computed at
runtime in `MoeParams`; the two mechanisms are separate.

### `run_w8a8` branch table (`:570-2402`)

| Kernel | Line | Block / Warp | Stages | Align A/B | Extra |
|---|---|---|---|---|---|
| `16X64X256_2STAGE` | 575 | 16,64,256 / 16,64,64 | 2 | 16/128 | 2-stage |
| `16X128X128` | 726 | 16,128,128 / 16,32,128 | 1 | 16/128 | |
| `16X128X256` | 878 | 16,128,256 / 16,32,256 | 1 | 16/128 | |
| `32X128X256` | 1029 | 32,128,256 / 32,32,256 | 1 | 16/128 | never selected |
| `32X128X128` | 1180 | 32,128,128 / 32,32,128 | 1 | 16/128 | never selected |
| `16X256X64` | 1331 | 16,256,64 / 16,64,64 | 1 | 16/128 | |
| `64X128X256` | 1482 | 64,128,256 / 64,32,256 | 1 | 16/128 | |
| `64X128X128` | 1633 | 64,128,128 / 64,32,128 | 1 | 16/128 | |
| `128X128X128_2STAGE` | 1784 | 128,128,128 / 32,128,128 | 2 | 16/128 | 2-stage |
| `128X128X128` | 1937 | 128,128,128 / 32,128,128 | 1 | 16/128 | |
| `128X128X256_M4` | 2089 | 128,128,256 / 32,128,256 | 1 | 16/128 | `StagesM=4` |
| `128X128X64` | 2246 | 128,128,64 / 32,128,64 | 1 | 16/128 | |
| else | 2398 | — | — | — | `kErrorNotSupported` |

All W8A8 branches use `MacaLinearCombinationMoe<int32_t, 2, ElementCompute,
ElementOutput[, true]>` in the mul-weight variants and the no-bool form
otherwise. `scale_a`, `scale_b`, `moe_weights` come from `epilogueParams`;
`token_ids/expert_ids/num_tokens_post_padded/EM/topk/mul_weight` go into
`moeParams`. The six-argument `moeParams` brace-init means W8A8 **ignores**
`pack_factor`, `group_size`, `scale_b_quant` and `zp_b` even though Python
passes them.

### `run_w4a16` (`:2404-2730`)

Only `GEMM_W4A16_TN_16x128x128` (`:2408`) and `GEMM_W4A16_TN_128x128x128`
(`:2567`) are handled; else `kErrorNotSupported` (`:2726-2728`). Both build
`gemmMoeConfig<maca_bfloat16, LayoutA, ElementB, LayoutB, ElementC, LayoutC,
float, ArchTag, Block, Warp, 16x16x16, MacaLinearCombinationMoe<float,2,
ElementCompute,ElementOutput[,true]>, 1, 32, 128, IsTopkLog2>` and pass the
10-field `MoeParams` (including `pack_factor`, `group_size`,
`scale_b_quant`, `zp_b`). Tiles: 16x128x128 with warp 16x32x128; 128x128x128
with warp 128x32x128. `AlignmentA=32`, `AlignmentB=128`, one stage.

### `run_bf16` (`:2732-2828`)

Only `GEMM_BF16_TN_128X128X64_N4`, only when `mul_weight` is true. Block
128x128x64, warp 32x128x64, `Stages=1`, `AlignmentA=32`, `AlignmentB=128`.
It passes the 8-field `MoeParams` variant whose extra fields are
`reinterpret_cast<const void*>(moe_weights)` and
`reinterpret_cast<void*>(ptr_C)` (`:2776-2777`, `:2818-2819`), i.e. the fused
MMA+epilogue path writes/weights from those pointers. If `mul_weight` is false
the code executes `assert("GEMM_BF16_TN_128X128X64_N4 Not Supported
mul_weight==false!")` (`:2824`) — a non-null string literal is always true and
`assert` is compiled out under `NDEBUG`, so this is a silent success/no-launch,
not a check. In practice the selector already rejected `mul_weight=false` at
`:393`, so `operator()` returns an error before `run_bf16`.

## Kernel tile geometry contradicts the header

The header's `run_w4a16` uses `ElementB` from the class template. The shipped
binary's MoE kernels use:
`mctlass::gemm::threadblock::MacaMoeMmaMultistage<GemmShape<...>,
GemmShape<...>, __maca_bfloat16, RowMajor, integer_subbyte<4,true> (int4b_t),
ColumnMajor, int, RowMajor, ...>` for W4A16, and `unsigned char` for another
W4A16 family, plus int8 and bf16. The Python `quint4x2` dtype is an unsigned
nibble container, while `integer_subbyte<4,true>` in this SDK is `int4b_t`
(`integer_subbyte.h:170`; `uint4b_t` is `<4,false>` at `:173`). Verify nibble
values ≥8 if you rely on the int4b_t family.

## Binary evidence (closed `libmctlassEx.so`)

- `mctlassMoeGemm` instantiations: five dtype pairs (int8×int8, int8×uint4b_t,
  bf16×uint8, bf16×uint4b_t, bf16×bf16), each for Sm80 and Sm86; all
  `RowMajor, ColumnMajor, RowMajor`, `ElementCompute=float`.
- Device `MacaGemmMoe` kernels exist for tile shapes including
  128x128x128/128x128x256/128x128x64, 128x64x256/384, 64x128x256/128, 16x128x128,
  32x128x128/256, with `MacaLinearCombinationMoe<float,2,float,bf16,
  ScaleBiasKind 111 (ScaleAvBvBias), MUL_WEIGHTS=false|true>`, Sm80 and Sm86.
  This is a much larger set than the 15-entry header enum and includes the
  `int4b_t` B family that the header's `operator()` rejects.
- The binary's MoE epilogue is a **different** `MacaLinearCombinationMoe`
  signature from the shipped header: it carries a `ScaleBiasKind` (111) and a
  separate MUL_WEIGHTS flag, while `epilogue/thread/maca_linear_combination_moe.h`
  in the SDK has only 5 template parameters and no ScaleBiasKind. Treat the
  shipped header as an older/parallel source, not the exact binary source.
- `MacaGemmMoeAdapter` -> `MacaBaseMoe` uses `workspace=0`
  (`maca_base_moe.h:96-98`) and `get_extra_workspace_size` is 0
  (`maca_gemm_moe.h:200`). There is no split-K workspace in this path.

## Grid and "split" semantics

`MacaBaseMoe::get_grid_shape` (`:101-115`):

```cpp
int grid_m     = (EM + kTileM - 1) / kTileM;
int group_bidx = max(1, min(8, (M / batch + kTileM - 1) / kTileM));
int grid_x     = min(grid_m, group_bidx);
int grid_z     = (grid_m + grid_x - 1) / grid_x;
int grid_y     = (N + kTileN - 1) / kTileN;
return dim3(grid_x, grid_y, grid_z);
```

Here `batch` is `num_experts`, so `M/batch` is tokens per expert. The
z-dimension distributes M tiles, not K; there is no K split. `EM` (the padded
max GEMM M) determines `grid_m`. Python passes `EM` as an explicit argument; a
wrong `EM` changes the grid and can drop or overrun blocks.

`MacaBaseMoe::run` launches with dynamic shared memory 0 and the user stream
(`:181-187`).

## filter_expert, zp_b, group_size, mul_weight

- `filter_expert` exists in the Python call and the C API descriptor
  (`MCTLASS_EX_FUSE_MOE_DESC_FILTER_EXPERT = 7`, `mctlassEx.h:176`), but the
  shipped `mctlassMoeGemm::moeParams` has no such field and no branch reads it.
  The header cannot implement `-1` expert IDs; the closed C API/kernel does.
  Do not claim header-level support.
- `zp_b` is passed by Python for every accepted dtype, but only the 10-field
  `MoeParams` used by `run_w4a16` carries it; W8A8 and BF16 use the shorter
  constructors and zero it.
- `group_size` affects the W4A16 selector only. `group_size` is not the
  per-expert group (`problem_size.batch()`); in mcoplib the quantization group
  is hardcoded to 64 while the selector's `group` is the expert count.
- `mul_routed_weight` (the call argument) is what the kernel applies; the
  config default `mul_weight=False` only feeds `get_kernel_m`. A query with
  `mul_weight=False` followed by an execution with `mul_routed_weight=True`
  can select different kernels (BF16: query fails, execution succeeds; W8A8:
  different epilogue template).
- The epilogue `moe_weights` is `topk_weights` in the Python call; the
  weight shape is `(batch_size, topk)` fp32. `token_ids`/`expert_ids`/
  `num_tokens_post_padded` are int32.

## Invariants

1. Layout is TNT for all three dtypes: A row-major `(M,K)`, B column-major
   `(num_experts,N,K)` with stride `(N*K,1,K)`, C row-major
   `(batch_size*topk,N)`. The Python gate does not check strides; the C API
   builds descriptors, and the header selector accepts only TNT.
2. Int8: `K%16==0`, `N%2==0`. W4A16: `K%32==0`, `N%2==0`, pack 2,
   `group_size>=32` and power of two (Python must pass `is_blockwise=True` and
   an explicit `group_size`). BF16: `K%8==0`, `N%4==0`, `mul_routed_weight=True`.
3. A is int8 or bf16; B is int8/quint4x2/bf16 per the gate; C is bf16.
   `scale_a` is per-token fp32, `scale_b` per-expert-column fp32; the docstring
   also documents group-wise `(batch,K/128)` and `(num_experts,K/128,N)` forms,
   but the shipped header's W4A16 epilogue uses `scale_b_quant` through the
   executor, not `epilogueParams.scale_b`.
4. `expert_ids` range is `[0,num_experts)` except padding/-1 with
   `filter_expert`; `num_tokens_post_padded` is a single int32 device scalar;
   `EM` must be the padded max M.
5. `topk` must be a positive power of two for the log2 template path to be the
   semantically intended one; `is_log2(0)` and `is_log2(1)` both return true.
6. Do not expect the Python query's kernel-M to be honored: execution re-runs
   the selector.
7. `bias` may be None; when present its dtype must equal C and its size must
   match B's N/expert dims (pybind checks).

## Failure modes

| Symptom | Cause | Evidence |
|---|---|---|
| `None`, no kernel | dtype gate miss; no `else`/return | `FusedMoeGEMM.py:81-88` |
| `TypeError: exceptions must derive from BaseException` | blockwise without `group_size` | `FusedMoeGEMM.py:46`, `:78` |
| C++ status ignored by Python | pybind returns/throws per closed wrapper; Python does not inspect any status | `FusedMoeGEMM.py:84-88` |
| int8×quint4x2 passes Python, header rejects | `get_gemm_compute_type` has no int8+4-bit branch; `operator()` has no int8+uint4b_t branch | `mctlass_moe_gemm.h:215-237`, `:2830-2862` |
| bf16×bf16 with `mul_routed_weight=False` passes Python, header rejects | BF16 selector requires `mul_weight` | `mctlass_moe_gemm.h:393` |
| Wrong output / dropped blocks | wrong `EM`, `num_tokens_post_padded`, or expert_id padding semantics | `maca_base_moe.h:101-115`; C API contract |
| Silent no-op | `run_bf16` mul_weight=false hits `assert("string")` which is always true | `mctlass_moe_gemm.h:2824` |
| `check_shape` never raises | TODO `return True` | `FusedMoeGEMM.py:21-23`, `:56-57` |
| Query/execution mismatch | two independent selector runs; config vs call argument `mul_weight` | `FusedMoeGEMM.py:38-48`, `:84-88`; `mctlass_moe_gemm.h:545-564`, `:2830-2840` |
| Non-TNT rejected | selector only TNT | `mctlass_moe_gemm.h:403-429` |
| `filter_expert` has no header implementation | field absent from `moeParams` | `mctlass_moe_gemm.h:114-176`; `mctlassEx.h:176` |

The pybind dtype checks embedded in the wrapper (binary strings, no shipped
source line) require A int8 or bf16; B int8 or `kQUInt4x2`; C bf16; A/B/C
3-dimensional; A/C unit last stride and B unit stride in one axis; A last dim
equals B's K (or `2*K/2` for packed 4-bit); `topk_weights`, `token_ids`,
`expert_ids` and `num_tokens_post_padded` present as tensors. The C API also
documents group-wise `a_scales (batch,K/128)` and `b_scales
(num_experts,K/128,N)`.

## C550/C600 boundary

- Python has no arch check in this class.
- The C API entry `mctlassExFuseMoeGemmBasic` uses the same raw-MACA gate as
  ScaledGEMM: `get_arch()` maps `major*100+minor` 1000-1099→0,
  1500-1599→1 except 1520→2, 1600-1699→3, 1700-1799→4, else 5. Enum 0 runs
  `GemmFuseMoeDispatch<0>` (Sm80), enums 1/2 run `<1>` (Sm86), enum ≥3 returns
  `MCTLASS_EX_STATUS_NOT_SUPPORTED` (5). C500/C550 are the xcore1000 family;
  xcore1500/1520 is the C600 family; xcore1600+ is rejected.
- The package ships only `mctlassEx_xcore1000.mcfb` and
  `mctlassEx_xcore1500.mcfb` device fatbins. There is no C550-specific target
  and no C600 lab on this page.
- Device kernels are instantiated for Sm80 and Sm86 in the binary.

## Split-K and SBO

- The MoE frontend exposes **no split-K slice count**. `Arguments` has no
  `split_k_slices`, `MacaBaseMoe` reports zero workspace, and the z-dimension
  splits M tiles (`maca_base_moe.h:106-114`).
- `SplitKSerial` is `true` when `DefaultMoeGemm` is instantiated
  (`maca_default_gemm_moe.h:185`) and is threaded into the intermediate
  `kernel::MacaGemm` type (`maca_default_moe_gemm.h:215`). But
  `MacaDefaultGemmMoe` discards that kernel and reuses only
  `DefaultGemmKernel::Mma` and `::Epilogue` in `kernel::MacaGemmMoe`
  (`maca_default_gemm_moe.h:194-196`), whose `operator()` has no serial
  reduction/workspace path. Treat `SplitKSerial=true` as dead in this
  composition.
- SBO is not exposed here. `MCTLASS_EX_DESC_SINGLE_BATCH_OVERLAP = 16` is a
  descriptor attribute for the masked-grouped API; no MoE Python argument or
  `moeParams` field maps to it.

## MACA vs public/CUTLASS boundary

- `frontend_op/mctlass_moe_gemm.h`, `maca_fuse_moe_params.h`,
  `maca_quant_scale_params.h`, `gemm/kernel/maca_default_gemm_moe.h`,
  `gemm/kernel/maca_gemm_moe.h`, `gemm/device/maca_base_moe.h`,
  `gemm/device/maca_gemm_moe_adapter.h` and
  `epilogue/thread/maca_linear_combination_moe.h` are all absent from public
  commit `3d125cdd` (`git cat-file -e` returns absent). They are SDK
  extensions, not upstream CUTLASS files.
- What is inherited: the CUTLASS-style `GemmUniversalMode`, `GemmCoord`/
  `BatchedGemmCoord`, `Status`, `LayoutA/B/C` tag vocabulary, `GemmShape`,
  `MoeParams` brace-initialization style, and the `kernel::MacaGemm`
  reduction skeleton referenced through `DefaultMoeGemm`.
- What is MACA-specific: `MacaMoeMmaMultistage`, `MacaMoeGemmEpilogueDirectStore`,
  device-side padding/token routing (`num_tokens_post_padded`, `group_idx`,
  `topk_bits`), `MacaBaseMoe` grid shape, and the `filter_expert` descriptor.
  None of these are in the public tree.
- Header vs binary: the shipped `maca_linear_combination_moe.h` is a 5-parameter
  holder with no `ScaleBiasKind`; the binary's kernels instantiate a
  7-parameter form with `ScaleBiasKind 111` and a MUL_WEIGHTS flag. Do not use
  the header's functor signature to reason about the produced kernel; use the
  binary symbol table or a profiler symbol.

## Consumer reachability (vLLM-MetaX, pinned `02de88f4`)

Two surfaces exist at this pin and must not be merged: the Python wheel
`mctlassEx` (the only import site is `_python_api_ops.py:21-32`, under
`contextlib.suppress(ImportError)`) and an SDK C++ copy of
`mctlassMoeGemm`, which no vLLM code calls. All MoE traffic below goes through
the wheel.

| Consumer entry | API surface | Gate | Reachability / caveat | Locator |
|---|---|---|---|---|
| INT8 W8A8 MoE | `FusedMoeGEMM` via `cutlass_moe_mm_w8a8` | env switch | Triton fallback when env=0 | `fused_moe.py:986-1002` |
| W4A8 MoE, per-channel | `FusedMoeGEMM`, int8 x `quint4x2` | env mandatory | env=0 raises; no Triton W4A8 fallback | `fused_moe.py:922-926,1003-1022` |
| W4A8 MoE, block/group | `FusedMoeGEMM`, group32 iff `group_size==32` | env mandatory | same; packed int32 viewed as `quint4x2` | `fused_moe.py:1023-1044`; `_python_api_ops.py:544-742` |
| FP8 MoE | `FusedMoeGEMM` | env switch | FP8 oracle can pick DeepGEMM first, bypassing this branch | `fused_moe.py:1045-1061` |
| MXFP4 W4A16 | `FusedMoeGEMM` via `cutlass_moe_mm_mxfp4_w4a16` | **no env gate** in generic dispatch | N-major scales `[E,K/32,N]`; reachable where `supports_fp8()` holds (ISA>=16); MiniMax M3 gates at construction | `fused_moe.py:1062-1076`; `oracle/mxfp4.py:115-141`; `triton_moe.py:160-168`; `minimax_m3_mxfp4.py:40-52` |
| W4A16 MoE | `FusedMoeGEMM` via `cutlass_moe_mm_w4a16` | env + bf16 + block shape | Triton wna16 fallback | `fused_moe.py:1268-1292`; `triton_moe.py:907-1018` |
| BF16 MoE | `FusedMoeGEMM` via `cutlass_moe_mm_bf16` | env switch | `mul_routed_weight` passed through; stage 1 usually False | `fused_moe.py:1077-1104,2324` |

Consequences:

- **W4A8 is Python-reachable but header-unproven.** The consumer gate accepts
  int8 A x `quint4x2` B (`fused_moe.py:1003-1044`; wrapper
  `_python_api_ops.py:1091-1160`), while the shipped 3.8.2.6 header's
  `get_gemm_compute_type` has no int8+4-bit branch. The closed C API may have
  a separate executor; this is unverified, not a documented capability.
- **MXFP4 bypasses the env switch.** `fused_moe.py:1062-1076` has no
  `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE` check; the generic MXFP4 path always
  calls the wheel. `oracle/mxfp4.py:115-141` pre-transposes the block scales to
  N-major once at load, and the wrapper asserts `b_scales.dim()==3`,
  `[E,K/group_size,N]` and N-contiguity (`_python_api_ops.py:1331-1341`).
- **Opt-out is not a uniform fallback.** W4A8 raises with env=0
  (`fused_moe.py:922-926`), MXFP4 ignores the switch, and W8A8/FP8/BF16 fall
  back to Triton only inside their supported envelope.
- **Kernel-M is advisory for this consumer, and its token count is not
  consistent across schemes.** `utils.py:99-216` queries
  `FusedMoeGEMM.get_kernel_m` per scheme and writes one `BLOCK_SIZE_M` into both
  stages; execution re-runs the selector. W4A8 blockwise queries with
  `num_valid_tokens=M` (`utils.py:137`, where `num_tokens=M` from
  `fused_moe.py:2182`) but executes with `M*topk` (`fused_moe.py:966`, passed
  at `:1038`). W4A16 and W4A8 per-channel callers pass `M*topk`
  (`utils.py:125,169`) into wrappers that accept and then drop the parameter
  (`_python_api_ops.py:1096,1106-1115` and `:1213,1220-1230`); the W4A8
  blockwise wrapper does forward it (`_python_api_ops.py:544-569`, `:566`).
  Every call site checks only `kernel_m > 0` (`utils.py:114,141,155,173,187,212`;
  the last two are the MXFP4-W4A16 and BF16 queries). The
  local 3.8.2.2 wheel recomputes `num_valid_tokens=batch_size*topk` in
  `get_kernel_m` (`FusedMoeGEMM.py:38-48`) and ignores the argument, so the
  mismatch may be inert there; the pinned 3.10.1.3 wheel was not installed, so
  its behavior is unverified. Impact inferred and wheel-dependent. This is the
  vLLM-MetaX contract; SGLang's Triton runner instead uses the query result to
  build routing metadata (see below).
- **The consumer pin differs from the API lab.** The wheel is
  `0.1.1+metax3.10.1.3torch2.13`
  (`requirements/maca_private.txt:25`), while this page's header/binary
  evidence is 3.8.2.6 / 0.1.1. Re-check the BF16 `mul_weight=true` rule, the
  W4A8 int8xquint4x2 branch and the MXFP4 kwargs on that wheel before treating
  them as supported.

## Consumer call contract (SGLang, pinned `5e6ce8f9`)

SGLang has two `FusedMoeGEMM` call sites: the Triton MoE runner executes expert
GEMMs (`fused_moe_triton_kernels.py:978-1150`) and
`triton_utils/fused_moe.py:706-847` queries kernel-M. The fixed positional
contract is the clearest published example of the Python ABI:

```text
gemm(M, N, K, E, EM, top_k, A, B, C, A_scale, B_scale, None,
     topk_weights, sorted_ids, expert_ids, num_tokens_post_padded,
     mul_routed_weight, filter_expert=True)
```

- INT8 W8A8 passes a contiguous `C.view(-1, N)` (`:981-982`).
- FP8 W8A8 adds `use_fp8=True`; blockwise mode transposes
  `A_scale.T.contiguous()` and `B_scale.transpose(1,2).contiguous()` and passes
  `is_blockwise, group_size, is_scale_a_1d=True, is_scale_b_1d=False,
  scale_a_layout="m-major", scale_b_layout="n-major"` (`:983-1019`).
- INT4 W4A8 views the weight as `torch.quint4x2` and keeps the same 17
  positional arguments, but passes `C` directly (not the flattened copy) and
  omits the `filter_expert` keyword (`:1020-1041`).
- INT4 W4A16 asserts only `block_shape[1] > 0`, requires `B_zp is None`, and
  hardcodes `group_size=32` (`:1042-1049`), so a caller with a different block
  shape is not rejected.
- MXFP4 W4A8 passes a float8 A, `A_scale.T`, weight `quint4x2`, `scale_b`,
  `is_blockwise=True, group_size=128, filter_expert, use_fp8=True,
  is_scale_a_1d=True, is_scale_b_1d=False`, m/n-major scale layouts,
  `scale_t`, `is_b_e2m1fp4x2=True, use_hier_scale=True` (`:1050-1083`).
- MXFP4 W4A16 asserts bf16 A and passes `group_size=32, use_fp8=True,
  is_scale_a_1d=True, is_scale_b_1d=True, scale_b_layout="n-major",
  is_scale_ue8m0=True, is_b_e2m1fp4x2=True, filter_expert` (`:1084-1114`).
- BF16 requires bf16 A, no quantization/fusion flags, `bias is None` and
  `filter_expert` (`:1115-1148`); otherwise the branch asserts.

**The output-flavor guard is dead.** `mctlass_output_supported` is computed at
`:855-867` and never read; the dispatch at `:978` is not gated. Every quantized
branch passes bias positionally as `None`, and C is flattened with
`C.view(-1, C.size(-1)).contiguous()`. Bias is therefore dropped, and writes to
a non-contiguous or fused-output C land in a throwaway copy (or the `.view`
raises); INT4 W4A8 passes C directly. The manual test
`test_maca_fp8_moe.py:30-115` exercises exactly the strided and bias modes that
the dead guard claims to exclude. Source impact verified; runtime impact
inferred.

**Kernel-M is load-bearing here, not advisory.**
`triton_utils/fused_moe.py:706-847` calls `get_kernel_m` in seven modes (int8,
fp8, int4_w4a8, int4_w4a16, fp4 w4a8, fp4 w4a16, bf16), then overwrites both
`stage1_config["BLOCK_SIZE_M"]` and `stage2_config["BLOCK_SIZE_M"]` (for
example `:722-723` for int8 through `:846-847` for bf16).
`moe_align_block_size` is called with the overridden stage-1 tile at
`:849-851`. The source comment at `:751-756` states that a stale config makes
the kernel read past `expert_ids`/`sorted_token_ids`, so the query result
defines the routing metadata, not just a tuning hint. The BF16 query is
`get_kernel_m(hidden, w1, cache1, E, M, N, K, topk)`; fp8 builds an
`empty_strided` fp8 carrier and deletes it afterward (`:724-757`).

**Wheel caveat (inferred/open).** The local lab wheel
`0.1.1+metax3.8.2.2torch2.10` gates `FusedMoeGEMM.__call__` on A/B/C dtype
only (`FusedMoeGEMM.py:81-84`): A int8 or bf16, B int8/quint4x2/bf16, C bf16.
There is no fp8-A branch and the FP4 kwargs are not dispatched by this wheel,
so SGLang's `use_fp8_w8a8` and MXFP4-W4A8 calls fall through and return `None`
silently. Do not treat those branches as supported until the deployed wheel is
identified and checked; SGLang does not pin a mctlassEx version in-tree.

## Verify serving activation

A vendor SGLang checkout can keep the `triton` MoE runner and route
eligible expert GEMMs to the mctlassEx Python API. Where the checkout
supports `ENABLE_MCTLASS_FUSED_MOE_PYTHON_API`, check its effective
value, the loaded package version, and the call site's dtype, bias,
routing and fusion conditions. Check the launch call as well as the
kernel-M selector.

For BF16 serving on C500, a device event containing
`mctlass::gemm::kernel::MacaGemmMoe` identifies an active mctlass MoE
kernel. Capture and compare warm prefill and decode by TP rank. Check
that the alternative path ran in the reference and record the mctlass
symbols in the candidate. A matched serving benchmark with correctness
and memory measurements determines whether enabling the backend helps.

If greedy sequences diverge, repeat the same requests within each arm.
Replay their shared token prefix at the first differing position and
compare the next-token rankings. Isolate speculative decoding as a
separate variable. This shows whether to investigate numerical rank
changes in the expert kernel or the serving path that verifies draft
tokens. Keep the original serving correctness gate for promotion.

## Python defects to know

- `ContinuousGroupedGEMM` has a separate `self.config` initialization bug; not this
  page, but the same package.
- The package has no fake implementation and no custom-op registration; consumers
  call the class directly.
- `mctlassExHandleWrapper` (legacy ABI) and `mctlassExInternalHandleWrapper` coexist;
  the legacy wrapper lacks `filter_expert`/`zp_b` and some newer entry points.
- `raise "..."` in `get_kernel_m`/`__call__` is not an exception class.
- `_update_config` resets `self.config` on every `get_kernel_m`/`__call__`
  invocation, so config does not persist across calls.
- **Build reality:** mcoplib HEAD does not build `moe_fused_w4a16_cuda.cu`. At
  `04c43a8`, `setup.py:632-636` registered `mcoplib.sgl_moe_fused_w4a16` (and
  the contiguous INT8 extension), and `CMakeLists.txt:608-636` defined the
  target inside `BUILD_SGLANG_SUBMODULE`. Unlike `sgl_kernel`
  (`CMakeLists.txt:565,569`), that target added neither `$MACA_PATH/include`
  nor the `mctlassEx` link, so it may never have compiled. Commit `f325795`
  (2026-10-08) removed both target names; at HEAD `setup.py`/`CMakeLists.txt`
  contain no "mctlass" string. Treat this path as source-reported/unbuilt, not
  a working local API.

## mcoplib source/manual boundary (HEAD `39511c53`)

- **Status handling changed.** `op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu:41-46`
  converts a non-success `gemm_kernel_mnk` status into `TORCH_CHECK(false, ...)`
  (commit `ef4153a`, 2026-07-10; diff re-read; the root `04c43a8` had the
  printf guard). The op-100 manual page still says a miss prints an error and
  the return depends on `kernel_size.m()` (`:544`); that text is stale.
- **`group` is the expert/batch count, not a K split.** The same manual page
  defines `group` as a K split at `:530` and as the BatchedGemm batch/expert
  count at `:540`; the source passes `BatchedGemmCoord(num_valid_tokens, N, K,
  group)` at `:37` and `num_experts` at `:90`, so the batch/expert reading is
  correct.
- **Manual math uses the opposite axis labels.** Page `:521-525` labels token
  rows `N` and the output feature dim `M`, opposite to the parameter text at
  `:537` (`num_valid_tokens` is the GEMM M dim).
- **Unbuilt at HEAD.** Both mcoplib mcTlass extension targets
  (`sgl_grouped_gemm_mctlass_int8`, `sgl_moe_fused_w4a16`) were removed by
  `f325795` (commit attribution source-reported); `39511c53` retains the sources
  but has no target, `$MACA_PATH/include` or `mctlassEx` link (re-read at HEAD). The manual page and the C500
  statistics row (`benchmark/statistics/mcoplib_ops_performance_C500.csv:56`)
  still advertise the op.

Manual page path: `docs/mcoplib Operator Manual (Web Version)/operators/100-mctlass_moe_w4a16_gemm_kernel_mnk.html`.
Source: `op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu`.

## Code locators

- Header: `/opt/maca/include/mctlass/frontend_op/mctlass_moe_gemm.h:34` (class),
  `:284-286` (INT8 K/N), `:362-367` (W4A16 K/N/pack/group), `:393-395` (BF16),
  `:403-429` (TNT-only), `:545-564` (`gemm_kernel_mnk`), `:570-2402` (`run_w8a8`),
  `:2404-2730` (`run_w4a16`), `:2732-2828` (`run_bf16`), `:2830-2862`
  (`operator()`).
- Kernel: `/opt/maca/include/mctlass/gemm/kernel/maca_gemm_moe.h:26-255`;
  `gemm/kernel/maca_default_gemm_moe.h:139-197`;
  `gemm/device/maca_base_moe.h:101-115`.
- Python: `/opt/conda/lib/python3.12/site-packages/mctlassEx/FusedMoeGEMM.py:50`
  (`__call__`), `:38` (`get_kernel_m`), `:81-88` (dispatch).
- C API: `/opt/maca/include/mctlassEx/mctlassEx.h:168-178`, `:333-354`.
- mcoplib consumer:
  `https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/op/sglang/csrc/moe/moe_fused_w4a16_cuda.cu`
- vLLM-MetaX consumer:
  `https://github.com/MetaX-MACA/vLLM-metax/blob/02de88f4cbfa8904c411b3835b37b363afebe405/vllm_metax/model_executor/layers/quantization/_python_api_ops.py`

## Verbatim anchor

`FusedMoeGEMM.py:81-88`:

```python
        if ((type_b == "int8" or type_b == "quint4x2") and type_a == "int8" and type_c == "bfloat16") or\
           (type_a == "bfloat16" and type_b == "bfloat16" and type_c == "bfloat16") or\
           (type_b == "quint4x2" and type_a == "bfloat16" and type_c == "bfloat16"):
            self._mctlass_op.mctlass_fuse_moe_gemm_basic(A, B, C, scale_a, scale_b, bias,
                                                  topk_weights, token_ids, expert_ids, num_tokens_post_padded,
                                                  num_experts, batch_size, N, K, num_valid_tokens,
                                                  EM, topk, mul_routed_weight, group_size, filter_expert,
                                                  self.config["zp_b"])
```

## Evidence

- `sdk-maca-3-8-2-6` — installed header and package versions.
- `doc-mcoplib-moe-w4a16` — real template instantiation and hardcoded pack/group;
  mcoplib HEAD `39511c53` `moe_fused_w4a16_cuda.cu:37-47` and the op-100 manual
  page `:521-544` (group/return text contradicts the source).
- `repo-vllm-metax-python-api-ops` — consumer constraints.
- `repo-sglang-mctlass` — second runtime consumer: the fixed 17-argument call
  and its quant/BF16/MXFP4 branches, plus the second call site that queries
  `get_kernel_m` and rewrites both stage tiles. FP8 scale transposes, quint4x2
  views, the INT4-W4A16 group-size mismatch, and the dead
  `mctlass_output_supported` guard.
- `repo-vllm-metax-release-notes` — pinned notes record 0.24.0 (mctlassEx W4A16
  BF16 path) and 0.29.0 (`filter_expert`); they do not contain a 3.7/3.8/3.10
  feature map. An announcement is not shape-level validation.
- `repo-mctlass-readme-mx` — public README lineage only; the public tree has no
  `frontend_op` or `maca_*moe*` headers.
- Binary evidence: `/opt/maca/lib/libmctlassEx.so` (symbol table,
  `get_arch`/`mctlassExFuseMoeGemmBasic` disassembly) and the two device
  fatbins `/opt/maca/lib/mctlassEx_xcore1000.mcfb`,
  `mctlassEx_xcore1500.mcfb`. Read-only scan; no source line exists for these.

## Related

`kernel-moe`, `api-mctlass-ex-scaled-gemm`, `api-mctlass-ex-masked-grouped-gemm`,
`technique-fine-grained-quantization`, `pattern-moe-expert-imbalance`.
