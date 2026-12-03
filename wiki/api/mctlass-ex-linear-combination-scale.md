---
id: api-mctlass-ex-linear-combination-scale
title: MacaLinearCombinationScale epilogue
type: api
api_kind: ex-api
api_name: mctlass::epilogue::thread::MacaLinearCombinationScale
sdk_versions: ["3.8.2.6"]
sdk_range: "MCTLASS 2.10.0 SDK header in installed MACA 3.8.2.6; other SDK versions unverified"
chips: [c500, c550]
dtypes: [int8, fp8, bf16, fp32]
languages: [mctlass-cpp]
tags: [mctlass, mctlass-ex, epilogue, quantization, per-token-quantization, w8a8, api-contract]
confidence: verified
evidence_basis: "MacaLinearCombinationScale, ScaleType::ScaleBiasKind, LinearCombinationScaleConfig and all 34 Maca direct-store kernels that call it were read line-by-line in the installed SDK. Dead NormalScale and per-kernel overload selection are header-verified. No runtime test."
reproducibility: snippet
constraints:
  - "Template parameters are ElementAccumulator, Count, ElementCompute, ElementBias, FuseScale, NormalScale, Round. NormalScale is declared at :34 and never read anywhere in the SDK."
  - "Count is the width of one output store. Every frontend instantiation uses Count=4 (int32 accumulator, bf16/fp32 output); the 16x128/32x128 i8 kernels rebuild their own functor with Count=2."
  - "FuseScale is a 4-digit decimal code. Ones digit = A (0 per-tensor, 1 per-row, other = neither), tens = B (0 per-tensor, 1 per-column, other = neither), hundreds = bias (non-zero = yes), thousands = 1 azp_with_adj / 2 azp_adj*azp."
  - "scale_a is [m] or [1], scale_b is [n] or [1], bias is [n], azp_adj is [n], azp is [m] (per-token mode) or unused (azp mode)."
  - "NoScaleAsBs (-1) is the only pass-through: it returns the converted accumulator and drops scale, bias and azp. Every other code applies both scales and bias in the full overload."
  - "The functor has no is_source_needed()/set_k_partition(); the direct-store kernels fetch the Params pointers directly."
related: [api-mctlass-ex-scaled-gemm, api-mctlass-ex-masked-grouped-gemm, technique-epilogue-fusion, technique-fine-grained-quantization, api-mctlass-epilogue]
sources: [sdk-maca-3-8-2-6, doc-mcoplib-gemm-tn-configure, repo-mctlass-readme-mx]
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# MacaLinearCombinationScale epilogue

This is the quantized epilogue used by the MACA `frontend_op` scale kernels
(`mctlassGemmScale`, `mctlassContiguousGroupedGemm`, masked grouped, MoE). It is an SDK
extension, not upstream CUTLASS `LinearCombination`, and it is absent from public
commit `3d125cdd`.

The functor is a pure value operator: it owns no iterator, no source predicate and no
K-partition logic. `is_source_needed`/`set_k_partition` do not exist on it. The
direct-store kernels read its `Params` members (`scale_a_`, `scale_b_`, `bias_`,
`azp_adj_`, `azp_`) and call the appropriate `operator()` overload explicitly.

## Line-level map

| Symbol | Path:line (SDK) | Role |
|---|---|---|
| `MacaLinearCombinationScale` | `epilogue/thread/maca_linear_combination_scale.h:26-37` | template + class |
| `ElementOutput` alias | `:39` | dead (TODO); equals `ElementAccumulator_` |
| `kCount` / `kScale` / `fuse_num` | `:44-46` | compile-time state |
| kind decode | `:48-55` | 7 bools from decimal digits |
| `no_fuse` | `:57` | only `NoScaleAsBs` |
| `FragmentOutput` / `FragmentBias` | `:59-60` | `Array<ElementBias,kCount>` |
| `Params` | `:67-99` | 5 typed pointers + 4 ctors |
| members | `:101-105` | pointer fields, with azp/azp_adj role comments |
| `Params` ctor | `:107-114` | copies all five pointers |
| `void*` ctor (3 args) | `:116-123` | reinterpret scale_a, scale_b, bias; azp null |
| `void*` ctor (5 args) | `:125-133` | reinterpret all five |
| default ctor | `:135-142` | all null |
| full overload (fragment `scale_n`) | `:144-192` | azp handling + per-channel B + scalar A + bias |
| full overload (scalar `scale_n`) | `:194-241` | same math, loses per-column B |
| short overload (fragment `scale_n`, `scale_m`) | `:243-272` | two multiplies; **no bias/azp** |
| short overload (scalar `scale_n`, `scale_m`) | `:274-303` | precomputes `scale_mn`; **no bias/azp** |
| `ScaleType::ScaleBiasKind` | `epilogue/thread/scale_type.h:63-87` | enum values 0..2111 and -1 |
| `ScaleType::ScaleBlockwiseKind` | `:90-94` | 0 / 10, unused by this functor |
| `LinearCombinationScaleConfig` | `frontend_op/epilogue_output_op_config.h:6-27` | wraps the functor, Count default 4 |
| `MacaLinearCombinationMoe` | `epilogue/thread/maca_linear_combination_moe.h:27-99` | separate MoE param holder |
| `NumericLoading` | `mctlass/functional.h:3222-3387` | not used by this functor; used by base `LinearCombination` overlay |

## Mechanism

### Template

```cpp
template <
  typename ElementAccumulator_,                     // MMA output (int32_t or float)
  int Count,                                        // elements per store
  typename ElementCompute_ = ElementAccumulator_,   // scale type
  typename ElementBias_    = ElementAccumulator_,   // bias + output type
  ScaleType::ScaleBiasKind FuseScale = ScaleType::NoScaleAsBs,
  ScaleType::Kind NormalScale = ScaleType::Default, // DEAD
  FloatRoundStyle Round = FloatRoundStyle::round_to_nearest
>
class MacaLinearCombinationScale;
```
Verified at `:26-37`. `NormalScale` occurs exactly once in the whole SDK epilogue tree
(`:34`); `epilogue_output_op_config.h:16` and the two frontend headers declare their own
`NormalScale` with `// (not use now)` and never forward it (`:25-26` forwards only
`ElementAccumulator, kCount, ElementCompute, ElementOutput, kScale`). Passing
`NormalScale=OnlyAlphaScaling` or `Nothing` has **no effect**.

`ElementOutput` (`:39`) is `ElementAccumulator_`, not `ElementBias_`; the header marks
it `// TODO`. Do not use it to infer the GEMM output dtype. The real output type is
`ElementBias` / `FragmentOutput = Array<ElementBias, kCount>` (`:42`, `:59`).

`ElementCompute` is the scale type, `ElementBias` is bias **and** output type. All
frontend scale instantiations pass `ElementCompute` from the Python/dispatch layer and
`ElementOutput = ElementC_`.

### FuseScale encoding

`fuse_num = static_cast<int>(FuseScale)` (`:46`). Decoding (`:48-55`):

```cpp
static const bool is_a_pertensor  = (fuse_num % 10 == 0);
static const bool is_b_pertensor  = !((fuse_num / 10) % 10);
static const bool is_a_perchannel = (fuse_num % 10 == 1);
static const bool is_b_perchannel = ((fuse_num / 10) % 10 == 1);
static const bool if_bias         = (fuse_num / 100) % 10;
static const bool is_azp          = (((fuse_num / 1000) % 10) == 1);
static const bool is_azp_pertorken= (((fuse_num / 1000) % 10) == 2);
```

The enum (`scale_type.h:63-87`) assigns:

| Code | Name | Meaning |
|---|---|---|
| -1 | `NoScaleAsBs` | pass-through (convert accumulator only) |
| 0 | `ScaleAsBs` | A[1] B[1] |
| 1 | `ScaleAvBs` | A[m] B[1] |
| 10 | `ScaleAsBv` | A[1] B[n] |
| 11 | `ScaleAvBv` | A[m] B[n] |
| 100/101/110/111 | `...Bias` | + bias[n] |
| 122 | `ScaleOnlyBias` | comment says C + bias[n] |
| 222 | `ScaleBiasPerGroup` | comment says C + bias[n] |
| 1100/1101/1110/1111 | `...BiasAzp` | `scale*(C - azp_with_adj) + bias` |
| 2100/2101/2110/2111 | `...BiasAzpPerTorken` | `scale*(C - azp*azp_adj) + bias` |

The spelling `is_azp_pertorken` is in the SDK header; keep it when grepping.

The two "comment says C + bias" codes 122/222 do **not** decode as
"no A scale, no B scale, bias". Their digits are 2, so
`is_a_pertensor=false`, `is_a_perchannel=false`, `is_b_pertensor=false`,
`is_b_perchannel=false`, `if_bias=true`. What that means depends on the kernel that
consumes the functor:

- The functor itself, in every non-`no_fuse` overload, always computes
  `scale_m * (scale_n * C) + bias`. `no_fuse` is true only for `NoScaleAsBs`
  (`:57`, early returns at `:153-157`, `:203-207`, `:249-253`, `:280-284`). So the
  functor does apply both scales if the caller passes them.
- `a16_tn_16x64x128` branches on `is_a_perchannel`/`is_b_perchannel`; for 122/222 both
  are false and it falls to `output_op(accum, 1, 1, v_bias, ...)` (`:331-336`),
  i.e. C + bias, matching the enum comment.
- All int8 direct-store and contiguous kernels branch on `!is_a_pertensor` /
  `!is_b_pertensor`; for 122/222 these are true, so they load per-row `scale_a` and
  per-column `scale_b` and pass them to the functor (`i8_tn_128x128x256.h:239-278`,
  `i8_tn_16x128x256.h:228-274`, contiguous `i8_tn_128x128x256.h:202-231`). Null scale
  pointers fault; unit scales are required.

So the same code 122/222 means "C+bias" in the a16 kernel and "scaled C+bias" in the
int8 kernels. No in-tree caller uses 122/222 (both are latent).

`is_a_pertensor`/`is_b_pertensor` are true only for digit 0. Digits 2..9 select
"neither per-tensor nor per-channel"; the functor does not care, but each kernel's
loading logic does, and the kernels above treat "not per-tensor" as "per-row/column".

### Arithmetic

Full overload (`:159-191`), all integer azp math done **before** float conversion:

```
acc' = acc - azp_adj                         // is_azp
acc' = acc - azp * azp_adj                   // is_azp_pertorken (azp is a scalar arg)
acc' = acc                                   // otherwise
out  = convert_bias( scale_m * (scale_n * convert_compute(acc')) + convert_compute(bias) )
```

`scale_n` is the B-side (per-column or scalar), `scale_m` is the A-side (per-row or
scalar). In the full overload `scale_n` is a `FragmentCompute` and `scale_m` an
`ElementCompute` (`:145-151`). In the scalar-`scale_n` overload (`:195-201`) the
per-column B scale is lost. The short overloads (`:243-272`, `:274-303`) never add bias
or azp; the scalar/scalar one precomputes `scale_mn = scale_n * scale_m` (`:295`),
whereas the fragment/scalar one multiplies twice (`:265-266`), which is not
bit-identical for non-associative rounding.

Bias is converted through `NumericArrayConverter<ElementCompute, ElementBias, kCount,
Round> bias_converter` (`:174`, `:177`); the output goes through
`NumericArrayConverter<ElementBias, ElementCompute, kCount, Round>` (`:189-191`). So
`ElementCompute` controls the scale/bias arithmetic precision and `ElementBias` the
store type.

### Params and the two construction paths

Typed `Params` (`:67-99`) has five constructors: default, (scale_a, scale_b),
(scale_a, scale_b, bias), and the full five-pointer form. These are type-checked: the
arguments must be `ElementCompute const*`, `ElementBias const*`,
`ElementAccumulator const*`. The `void*` constructors (`:116-133`) `reinterpret_cast`
all five pointers with only `const_cast`, so mixing a `float*` scale with an `int32_t*`
azp is a **silent reinterpretation**, not a compile error. The 3-arg `void*` form
leaves `azp_adj_`/`azp_` null (`:121-122`).

A live example of the `void*` path: `maca_epilogue_direct_store_i8_tn_16x128x256.h:226`
constructs `InnerOutputOp inner_output_op(scale_a, scale_b, bias, azp_adj, azp)` from
`void*` members. `MacaLinearCombinationMoe` has the analogous 3-arg `void*` ctor
(`maca_linear_combination_moe.h:79-84`) plus a buggy 1-arg form (`:86-91`) that stores
`moe_weights_` from itself instead of the `moe_weights` parameter — the passed pointer
is discarded.

## Where it is instantiated (verified)

Every frontend scale path uses `LinearCombinationScaleConfig<Accum, ElementCompute,
ElementOutput, 4, kScale>` -> `MacaLinearCombinationScale<Accum, 4, ElementCompute,
ElementOutput, kScale>` (`epilogue_output_op_config.h:18-27`).

| Caller | Accum | Count | FuseScale default | Notes |
|---|---|---|---|---|
| `mctlassGemmScale` | int32_t (i8) / float (fp32, w8a16) | 4 | `NoScaleAsBs` (`mctlass_gemm_scale.h:36`) | one instantiation per kernel enum, e.g. `:877`, `:1127`, `:1912` |
| `mctlassContiguousGroupedGemm` | int32_t (i8) / float (w8a16) | 4 | `ScaleAvBv` (`mctlass_contiguous_grouped_gemm.h:34`) | "only support scale_a and scale_b" (`:33`); w8a16 dispatch passes bias too (`:577-597`) |
| masked grouped | int32_t | 4 | config-dependent | `maca_masked_group_epilogue_direct_store_i8_tn_128x128x256.h:59-70` |
| MoE | — | — | — | uses `MacaLinearCombinationMoe<int32_t,2,...>`, not this functor (`mctlass_moe_gemm.h:580` etc.) |

Which overload each kernel uses, and what it silently drops:

| Kernel | Overload | Drops |
|---|---|---|
| `maca_epilogue_direct_store_i8_tn_*` and `maca_epilogue_direct_store_a16_*` | 6-arg full, frag `scale_n` | nothing (all five terms) |
| `maca_group_epilogue_direct_store_fp16_and_bf16_*` | not this functor | uses base `LinearCombination` `FragmentSource` |
| `maca_contiguous_group_epilogue_i8_tn_128x128x256` | 3-arg, frag `scale_n` | **bias and azp** (never loaded) |
| `maca_contiguous_group_epilogue_i8_tn_m16m32m64x128x256` | 3-arg, frag `scale_n`; ctor `(scale_a, scale_b, nullptr, nullptr, nullptr)` (`:184`) | **bias and azp** |
| `maca_contiguous_group_epilogue_w8a16_tt_128x128x64` | none | **all scales and azp**; only `bias_` is read (`:109-136`) |
| `maca_masked_group_epilogue_direct_store_i8_tn_128x128x256` | 6-arg full | nothing, but `scale_a` uses a packed layout `(row)*(lda/4)+K/4` (`:157-164`) |
| `maca_epilogue_direct_store_i8_tn_16x128x256` / `32x128x256` | 6-arg full on `InnerOutputOp<...,2,...>` | nothing; Count halved vs config |

Consequences: `ScaleAvBvBiasAzp*` codes are only honoured by the ungrouped direct-store
kernels and the masked kernel. In contiguous-grouped i8 they compile but bias/azp are
never added; in w8a16 every scale is ignored.

## Invariants

1. `FuseScale` is compile-time only. It must be chosen together with the kernel shape:
   the same functor instantiated with a code the selected kernel does not implement
   compiles and produces silently different math.
2. The full overload is the only one that adds bias and azp. Never call a 3-arg overload
   when the FuseScale has a hundreds/thousands digit.
3. `azp`/`azp_adj` are `ElementAccumulator` (int32) values subtracted from the integer
   accumulator before conversion; they are not float scales. The typed Params rejects a
   mismatch; the `void*` ctors reinterpret silently.
4. `scale_a` is [m] or [1]; `scale_b` is [n] or [1]. Direct-store indexing:
   a16 `bidz*M + row` / `bidz*N + col` (`:190-204`, `:167-178`); i8_128
   `batch*M + row` / `batch*N + col` (`:202-216`, `:179-190`); contiguous i8
   `m_start + row` / `batch_B*N + col` (`:160-176`); masked packed layout above.
   Bias and `azp_adj` are indexed by column only (no batch term) in the ungrouped
   kernels; the w8a16 contiguous kernel indexes bias with `batch_B*N`.
5. `Count` must equal the number of `ElementBias` elements in one store vector.
   Frontends fix it at 4; `MacaEpilogueNormalDirectStore` asserts nothing, so a
   mismatched `StoreVector`/`FragmentOutput` pair writes the wrong column span.
6. `NoScaleAsBs` also ignores bias and azp, so a caller that passes only a bias
   pointer with `NoScaleAsBs` gets a pure type conversion.

## Failure modes

- **Wrong FuseScale**: wrong math with no error (compile-time state). 122/222 are
  kernel-dependent (see above).
- **Null scale pointers**: the functor dereferences `scale_n`/`scale_m` whenever
  `!no_fuse`; kernels load them from `scale_a_`/`scale_b_` without a null check.
  Device fault or garbage.
- **Null bias with `if_bias=false`**: kernels call `v_bias.clear()` and the functor
  still adds the zero fragment (`:186`), so a null bias is safe there. The w8a16
  contiguous kernel is the exception: it reads `bias_` whenever `!no_fuse`, even for
  codes without a bias digit.
- **Short overload + bias/azp code**: compiles, silently omits the terms.
- **`void*` construction**: type confusion is silent.
- **`ElementOutput` alias**: equals the accumulator, not the store type; using it to
  size a host-side output buffer is wrong.
- **`NormalScale`**: dead in this SDK; do not branch on it.
- **Count/acc vector mismatch**: the i8 16x128/32x128 kernels rebuild the functor with
  Count=2 while the config says 4; any code that assumes `OutputOp::kCount==4` for
  those kernels is wrong.
- **Ungrouped vs grouped bias indexing**: bias has no batch index in the ungrouped
  kernels and a `batch_B*N` index in w8a16 contiguous. Passing a per-batch bias to the
  former or a single-vector bias to the latter reads the wrong rows.

## MACA vs public/CUTLASS boundary

- The functor, `ScaleBiasKind`, `ScaleBlockwiseKind`, `LinearCombinationScaleConfig` and
  all `Maca*` direct-store kernels are **SDK-only**; public `3d125cdd` has none of them.
- It is MACA-specific end to end: the kernels use
  `__NATIVE_VECTOR__`, `__builtin_mxc_ldg_b*_predicator`,
  `__builtin_mxc_stg_b*_predicator`, `__builtin_mxc_arrive`, `cp_async_fenc/wait`, and
  64-lane (`tid/64`) wave indexing. There is no CUTLASS equivalent with the same
  semantics.
- `MacaLinearCombinationMoe` (`maca_linear_combination_moe.h`) is a second, separate
  parameter holder for the MoE epilogue; it has no `operator()` at all. It is not a
  scale functor and must not be substituted for one.
- Verified by header reading only: the predicator builtins' exact predication and the
  `cp_async_zfill` destination semantics (see below).

## Open risk (header-only, unverified)

In the contiguous and masked int8 kernels the per-row `scale_a` copy uses
`arch::maca_cp_async_zfill<sizeof(ElementCompute)>(fuse_smem + wave * 64, src + row,
pred)` (`maca_contiguous_group_epilogue_i8_tn_128x128x256.h:138-143`;
`maca_masked_group_epilogue_direct_store_i8_tn_128x128x256.h:158-164`) while the
read-back uses `fuse_smem + wave*64 + (lane/16)*16 + perm(i)`
(`:178-185`, `:200-206`). The destination address does not include `lane`, so either
`maca_cp_async_zfill` adds the executing lane internally or 64 lanes race on one SMEM
word. `arch/maca_memory.h:277-305` shows a plain `__builtin_mxc_ldg_b32_bsm_predicator`
with the given `D`; its lane behaviour is not documented in the headers. Do not rely on
this path without a runtime check.

## Evidence locators

- `/opt/maca/include/mctlass/epilogue/thread/maca_linear_combination_scale.h` (full
  file, 312 lines): template `:26-37`, decode `:48-57`, Params `:67-142`, overloads
  `:144-303`.
- `/opt/maca/include/mctlass/epilogue/thread/scale_type.h:48-95`.
- `/opt/maca/include/mctlass/frontend_op/epilogue_output_op_config.h:6-27`.
- `/opt/maca/include/mctlass/frontend_op/mctlass_contiguous_grouped_gemm.h:33-35`,
  `:90-104`, `:380-410`, `:554-598`.
- `/opt/maca/include/mctlass/frontend_op/mctlass_gemm_scale.h:36-37`, `:877-878`.
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_epilogue_direct_store/maca_epilogue_direct_store_a16_tn_16x64x128.h:76-83`,
  `:124-204`, `:255-336`.
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_epilogue_direct_store/maca_epilogue_direct_store_i8_tn_16x128x256.h:63-73`,
  `:133-216`, `:226-285`.
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_contiguous_group_epilogue/maca_contiguous_group_epilogue_i8_tn_128x128x256.h:113-234`.
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_contiguous_group_epilogue/maca_contiguous_group_epilogue_w8a16_tt_128x128x64.h:106-162`.
- `/opt/maca/include/mctlass/epilogue/threadblock/maca_masked_group_epilogue_direct_store/maca_masked_group_epilogue_direct_store_i8_tn_128x128x256.h:112-298`.
- `/opt/maca/include/mctlass/arch/maca_memory.h:274-357` (`maca_cp_async_zfill`).
- `/opt/maca/include/mctlass/epilogue/thread/maca_linear_combination_moe.h:79-91`.

## Verbatim anchor

`maca_linear_combination_scale.h:48-58`:

```cpp
    // fuse type
    static const bool is_a_pertensor = (fuse_num % 10 == 0);
    static const bool is_b_pertensor = !((fuse_num / 10) % 10);
    static const bool is_a_perchannel = (fuse_num % 10 == 1);
    static const bool is_b_perchannel = ((fuse_num / 10) % 10 == 1);
    static const bool if_bias = (fuse_num / 100) % 10;
    static const bool is_azp = (((fuse_num / 1000) % 10) == 1);
    static const bool is_azp_pertorken = (((fuse_num / 1000) % 10) == 2);

    static const bool no_fuse = (kScale == mctlass::epilogue::thread::ScaleType::NoScaleAsBs);
```

## Related

`api-mctlass-ex-scaled-gemm`, `api-mctlass-ex-masked-grouped-gemm`,
`technique-epilogue-fusion`, `technique-fine-grained-quantization`,
`api-mctlass-epilogue`.
