---
id: kernel-flash-attention
title: FlashAttention-2 forward and backward on MACA
type: kernel
chips: [c500, c550, unknown]
tags:
  - maca
  - metax
  - attention
  - flash-attention
  - prefill
  - decode
  - split-k
  - varlen
  - causal
  - gqa
  - kv-cache
  - online-softmax
  - software-pipeline
  - async-copy
  - swizzling
  - benchmark-suite
  - test
confidence: source-reported
reproducibility: snippet
kernel_types: [attention, flash-attention, prefill]
languages: [cuda-cpp]
dtypes: [fp16, bf16, fp8-e4m3]
related: [kernel-flashmla, kernel-paged-attention, kernel-kv-cache, kernel-rope, kernel-mctlass-integration, pattern-attention-merge-empty-state, pattern-strided-layout-misread]
sources:
  - repo-flashattn-readme
  - repo-flashattn-kernel-traits
  - repo-mcflashinfer-readme
  - commit-flashattn-b04811c0e4c5
  - commit-mcflashinfer-4d23f89fab84
  - exp-c500-device-query
version_sensitive: vs-flashattn-2.25.2-branch
variants:
  - variant_id: fa-flashattn-fwd-xcore1000
    repository: flashattn
    source_commit: 8f279843ce18cb5c1c9e695267e28060d0b6273c
    code_path: csrc/flash_attn/flash_kernel/fwd_kernel/xcore1000/flash_fwd_kernel.h
    code_sha256: 45be2ec018e1afd4b05557fc80686a91748564658ebbcddf11d25a82c147017c
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "q [B, S_q, H_q, D], k/v [B, S_k, H_kv, D] with H_q % H_kv == 0"
        - "dispatch-supported xcore1000 fwd full-kernel set: D in {32, 64, 96, 128, 160, 192, 256, 512}; qk=192/v=128 is the only asymmetric q/v pair wired"
        - "split-KV full-kernel set is the same minus the 192/128 asymmetric pair; bwd set excludes 512"
        - "causal or non-causal; local window, alibi, attn_mask, softcap, dropout, rotary, sink features are template switches"
        - "C550 builds through the xcore1000 image (CMake maps any non-C600 single project to xcore1000); no C550-specific kernel, test or benchmark"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test suite in the flashattn snapshot"
      notes: "Kernels are real and generated per head dim, but README-referenced tests/test_flash_attn.py is absent."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "flash_attn/utils/benchmark.py is a helper module only; no runnable benchmark script"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Use only with an external correctness harness; no in-repo test or benchmark pins this variant."
  - variant_id: fa-flashattn-fwd-xcore1500
    repository: flashattn
    source_commit: 8f279843ce18cb5c1c9e695267e28060d0b6273c
    code_path: csrc/flash_attn/flash_kernel/fwd_kernel/xcore1500/flash_fwd_kernel.h
    code_sha256: f275f4f0e20a6f810b03252d700bac803cd7b64dbb4dd215cdb6ba0963246aaa
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [unknown]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "same fwd contract as xcore1000"
        - "dispatch-supported xcore1500 fwd full-kernel set: D in {32, 64, 96, 128, 160, 192, 256}, plus qk=192/v=128; no D=512"
        - "split-KV set is the same minus the 192/128 asymmetric pair; bwd keeps it"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test suite in the flashattn snapshot"
      notes: "Architecture is selected at compile time: __MACA_ARCH__ is a preprocessor value. Multi-arch builds dispatch via ARCH_SWITCH_ALL; single-project builds define XCORE1000/XCORE1500, force the arch and ignore params.arch without a device check."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "C600/xcore1500 path; the repository calls xcore1500 C600, not C600U. Treat the chip label as unresolved."
  - variant_id: fa-flashattn-splitkv
    repository: flashattn
    source_commit: 8f279843ce18cb5c1c9e695267e28060d0b6273c
    code_path: csrc/flash_attn/flash_global/flash_fwd_split_global.h
    code_sha256: ad60e2900f1d3c527dd7b217f01ce04b28db2ce855a77f7ad6f8d6b22fe4dba6
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "Split, Append_KV, and Is_page_attn are template flags"
        - "xcore1500 split files exist but the C600/C600U SKU mapping is unresolved"
        - "partial out/LSE are combined by flash_fwd_splitkv_combine_kernel"
        - "xcore1000 split full-kernel set D in {32, 64, 96, 128, 160, 192, 256, 512}; xcore1500 same minus 512; neither wires the 192/128 asymmetric pair"
        - "xcore1500 D=512 is rejected at dispatch (prints and returns without launching)"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test suite; the combine kernel is exercised only through the missing upstream test"
      notes: "varlen and paged KV are handled by this path."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Choose only for long sequences where split-KV is required; unverified."
  - variant_id: fa-flashattn-bwd-xcore1000
    repository: flashattn
    source_commit: 8f279843ce18cb5c1c9e695267e28060d0b6273c
    code_path: csrc/flash_attn/flash_global/flash_bwd_global.h
    code_sha256: c908cb331e590563a4e0b82f04c406fc162e9556668cf814c482cfd69ac6adb7
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "bwd computes dq, dk, dv for the fwd contract"
        - "dispatch-supported xcore1000 bwd full-kernel set: D in {32, 64, 96, 128, 160, 192, 256}, plus qk=192/v=128; no D=512"
        - "Is_deterministic and Is_balance are template switches"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test suite in the flashattn snapshot"
      notes: "Preprocess, dot-do-o, clear, and convert kernels are separate launches."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Training path; unverified."
  - variant_id: fa-flashattn-bwd-xcore1500
    repository: flashattn
    source_commit: 8f279843ce18cb5c1c9e695267e28060d0b6273c
    code_path: csrc/flash_attn/flash_kernel/bwd_kernel/xcore1500/flash_bwd_kernel.h
    code_sha256: fc72e0236966135b0bc2c5b515e1b84fbf8d60f083154895e59a8bc2210af482
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [unknown]
      dtypes: [fp16, bf16]
      shape_constraints:
        - "dispatch-supported xcore1500 bwd full-kernel set: D in {32, 64, 96, 128, 160, 192, 256}, plus qk=192/v=128; no D=512"
    correctness:
      status: unverified
      test_sources: []
      tolerance: "no test suite in the flashattn snapshot"
      notes: "Compile-time architecture selection (__MACA_ARCH__); single-project XCORE1500 builds force this path and ignore params.arch without a device check."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "none"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "C600/xcore1500 training path; unverified."
  - variant_id: fa-mcflashinfer-prefill
    repository: mcflashinfer
    source_commit: 4d23f89fab846c48f40dc096a90fcb2b3ea3e006
    code_path: include/flashinfer/attention/prefill.cuh
    code_sha256: 707d703efaab19449af2aa6599bf62e709143b5b775c19a37d789a59716be5c3
    backend: maca
    language: cuda-cpp
    applicability:
      chips: [c500, c550]
      dtypes: [fp16, bf16, fp8-e4m3]
      shape_constraints:
        - "BatchPrefillWithRaggedKVCacheKernel and BatchPrefillWithPagedKVCacheKernel"
        - "Page sizes 1 and 16 in tests; head_dim {64,128,256}; kv heads {4,8,32} short or {1,2,8} long"
        - "FP8 E4M3 KV is supported by the test matrix; query dtype fp16/bf16"
        - "C550: fp8-e4m3 KV is not verified; use fp16/bf16 on C550 until a C550 correctness run"
    correctness:
      status: partial
      test_sources:
        - src/test_batch_prefill.cu
      tolerance: "atol=rtol=1e-3 in the GoogleTest reference comparison"
      notes: "GoogleTest source exists but the fork has no CMake target; tests are source-only and were not run."
    performance:
      status: unmeasured
      claims: []
      benchmark_source: "src/bench_batch_prefill.cu (nvbench, source-only)"
    selection:
      status: experimental
      preferred_for: []
      supersedes: []
      notes: "Only for a McFlashInfer AOT stack; the README explicitly warns against JIT."
correctness_status: unverified
benchmark_status: unmeasured
hardware_validation: source-reported
performance_claims: []
---

# FlashAttention-2 forward and backward on MACA

## Operator Contract

FlashAttention computes, per query block,

```text
S = Q K^T * softmax_scale + bias/mask
P = softmax(S)                 (online, block by block)
O = P V
LSE = logsumexp(S)            (optional / internal)
```

The forward contract for the flashattn fork follows FlashAttention-2:

| Argument | Shape / meaning |
|---|---|
| `q` | `[B, S_q, H_q, D]` |
| `k`, `v` | `[B, S_k, H_kv, D]`, `H_q % H_kv == 0` |
| `out` | `[B, S_q, H_q, D]` |
| `softmax_scale` | scale applied to `QK^T` |
| `causal`, `window_size_left/right` | mask mode |
| `alibi_slopes`, `attn_mask`, `softcap` | optional bias/mask/soft-cap |
| `dropout_p`, `return_softmax` | forward options |
| `deterministic`, `balance` | backward reduction options |

`head_size_v < head_size_q` is accepted by the API, but only qk=192/v=128 has
a dedicated dispatch path (`flash_fwd_dispatch_template.h:471-491`). Any other
asymmetric pair dispatches a V tile sized to Q (e.g. q=128/v=64), which can
read/write out of bounds or produce wrong results. Treat D_q == D_v as the
supported contract except for 192/128.

The forward and backward are separate entry points. Split-KV adds
`num_splits`, partial `out`/`lse` buffers, and a combine kernel. Varlen uses
`cu_seqlens`; paged KV uses block tables and a page size. The flashattn
traits file also contains int8-KV dequant copy atoms; there is no FP8 KV path
in this fork.

McFlashInfer's prefill contract is FlashInfer's own: `q [qo_len, H_q, D]`,
`k/v` either ragged `[nnz_k, H_kv, D]` or paged
`[num_pages, page_size, H_kv, D]`, `page_size`, `kv_layout` (NHD or HND),
`pos_encoding_mode`, and optional custom mask. Its tests cover FP16, BF16, and
FP8 E4M3/E5M2 KV.

## Implementations (cross-repo)

- **flashattn** (`MetaX-MACA/flashattn`, branch `2.25.2`, code/README version
  2.6.3): a FlashAttention-2 fork with xcore1000/xcore1500 forward, split-KV,
  and backward kernels, plus a C API (`mha_fwd`, `mha_varlen_fwd`, `mha_bwd`,
  `mha_varlen_bwd`, `mha_fwd_kvcache`, library `mcFlashAttn` 2.0.0). The same
  tree contains FasterTransformer MMHA decode, LayerNorm, fused dense, fused
  softmax, cross-entropy, and rotary auxiliary ops.
- **McFlashInfer** (`MetaX-MACA/McFlashInfer`, FlashInfer 0.2.6): its own
  `BatchPrefillWithRaggedKVCacheKernel` and
  `BatchPrefillWithPagedKVCacheKernel`, plus single prefill/decode, cascade,
  page, norm, RoPE, sampling, and MLA. This is not an FA fork; it shares only
  the vendored mcTlass substrate.
- **TileOPs-Metax** has GQA dense/varlen/paged attention kernels
  (`GQADenseFwdOp`, `GQAVarlenFwdOp`, `GQAPagedFwdOp`). They are TileLang
  attention, not the FlashAttention C++ API; the paged entry is covered on
  `kernel-paged-attention`.

**FlashMLA is a different operator** (MLA decode with matrix absorption,
`hdim_qk=576`, `hdim_vo=512`, no backward). It must not be counted as a
FlashAttention variant; see `kernel-flashmla`.

## Variants

| Variant | Repository | Commit | Path | Correctness | Selection |
|---|---|---|---|---|---|
| `fa-flashattn-fwd-xcore1000` | flashattn | `8f279843ce18cb5c1c9e695267e28060d0b6273c` | `.../fwd_kernel/xcore1000/flash_fwd_kernel.h` | unverified | experimental |
| `fa-flashattn-fwd-xcore1500` | flashattn | `8f279843ce18cb5c1c9e695267e28060d0b6273c` | `.../fwd_kernel/xcore1500/flash_fwd_kernel.h` | unverified | experimental |
| `fa-flashattn-splitkv` | flashattn | `8f279843ce18cb5c1c9e695267e28060d0b6273c` | `csrc/flash_attn/flash_global/flash_fwd_split_global.h` | unverified | experimental |
| `fa-flashattn-bwd-xcore1000` | flashattn | `8f279843ce18cb5c1c9e695267e28060d0b6273c` | `csrc/flash_attn/flash_global/flash_bwd_global.h` | unverified | experimental |
| `fa-flashattn-bwd-xcore1500` | flashattn | `8f279843ce18cb5c1c9e695267e28060d0b6273c` | `.../bwd_kernel/xcore1500/flash_bwd_kernel.h` | unverified | experimental |
| `fa-mcflashinfer-prefill` | mcflashinfer | `4d23f89fab846c48f40dc096a90fcb2b3ea3e006` | `include/flashinfer/attention/prefill.cuh` | partial | experimental |

Commit URLs:
`https://github.com/MetaX-MACA/flashattn/commit/8f279843ce18cb5c1c9e695267e28060d0b6273c`,
`https://github.com/MetaX-MACA/McFlashInfer/commit/4d23f89fab846c48f40dc096a90fcb2b3ea3e006`.

The two aggregate bwd rows above are entry points, not one kernel: xcore1000
selects seven per-head-dim families and xcore1500 six. The per-tile map,
generated-only tiles and dead variants are in "MACA Implementation".

## MACA Implementation

The flashattn build requires `MACA_PATH`, uses
`${MACA_PATH}/tools/cu-bridge/bin/cucc`, adds `-x maca`, defines `USE_MACA`,
and compiles `--offload-arch=xcore1000` / `xcore1500` static kernel libraries.
Architecture selection is an `if constexpr` on the `Arch` template parameter,
with a preprocessor guard inside each branch. Excerpt (template parameters
abbreviated; the two-level structure is preserved):

```cpp
// csrc/flash_attn/flash_global/flash_fwd_global.h @ 8f279843 (excerpt)
template <..., Arch arch = Arch::xcore1000>
__global__ void flash_fwd_kernel(mcFlashAttn::Flash_fwd_params params,
                                 const int num_m_block, const int block_type) {
  if constexpr (arch == Arch::xcore1000) {
    #if defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1000)
    flash::xcore1000::compute_attn<Kernel_traits, ...>(params, num_m_block, block_type);
    #endif
  } else if constexpr (arch == Arch::xcore1500) {
    #if defined(__MACA_ARCH__) && (__MACA_ARCH__ == 1500)
    flash::xcore1500::compute_attn<Kernel_traits, ...>(params, num_m_block, block_type);
    #endif
  }
}
```

Both the template branch and the preprocessor guard must match; selecting
`Arch::xcore1500` in a `__MACA_ARCH__ == 1000` compilation produces an empty
`__global__` body. This is reachable because `flash_fwd_global.h:5-21` and
`flash_bwd_global.h:5-20` include both arch kernel trees; only CMake's
per-target `--offload-arch` (`CMakeLists.txt:176-190`) keeps a wrongly
compiled TU from instantiating an empty kernel (silent no-launch).

`kernel_traits.h` supplies `MACA_16x16x16_F32F16F16F32`,
`MACA_16x16x32_F32F16F16F32` (and BF16 equivalents), `MACA_LDS_TRANS_4X16`
copy atoms, `MACA_CP_ASYNC_CACHEGLOBAL` loads, and int8 dequant copy atoms.
At `8f279843` the generator's checked-in full-kernel set is 442 translation
units (284 xcore1000 + 158 xcore1500; 426,608 lines) containing 25,056
explicit global-kernel instantiations: fwd 10,168 (x1000 6,888 / x1500 3,280),
split 9,344 (5,952 / 3,392) and bwd 5,544 (3,432 / 2,112). The audit's
normalized trait/dtype/arch tuple parse found no duplicates. Forward
full-kernel names follow
`flash_fwd_hdimqk{H}_hdimv{V}_m{M}n{N}_{warps}wave_{IQR}_{SQK}_{dtype}_{flag}_sm80.cpp`;
bwd full-kernel names omit the IQR/SQK pair, split full-kernel names add the
scenario tokens (`causal`, `Is_local`, `dropout`), and launch-wrapper names
omit `{warps}wave`. Every full-kernel TU has exactly four includes
(`flash_parameter.h`, `flash_{fwd,fwd_split,bwd}_global.h`,
`kernel_traits.h`, `<mctlass/numeric_types.h>`) followed by one or more
`template __global__ void flash_*_kernel<...>` definitions (e.g.
`tools/generator/full_kernels/xcore1000/fwd/flash_fwd_hdimqk128_hdimv128_m128n32_4wave_True_True_bf16_dropout_sm80.cpp:5-25`).
Coverage must be read from the generated full-kernel set, not from the
dedicated per-hdim headers:

- xcore1000 fwd and split: D in {32, 64, 96, 128, 160, 192, 256, 512};
  fwd additionally wires qk=192/v=128. Split excludes the asymmetric pair.
- xcore1000 bwd: D in {32, 64, 96, 128, 160, 192, 256} plus qk=192/v=128;
  no 512.
- xcore1500 fwd, split and bwd: D in {32, 64, 96, 128, 160, 192, 256}; fwd
  and bwd add qk=192/v=128; no 512.

The dedicated headers (`flash_fwd_kernel_hdim64.h`, `flash_fwd_kernel_k32.h`,
...) cover subsets of these tiles; a missing dedicated header does not mean the
dimension is unsupported. The bwd path is a sequence of preprocess, dot-do-o,
clear, main dq/dk/dv, and convert kernels.

### Generated wrappers and dispatch coverage (`8f279843`)

`tools/generator/run_flash_template` holds 148 launch-wrapper TUs (x1000 fwd
42 / split 28 / bwd 26; x1500 20 / 16 / 16). Each wrapper TU sees only the
kernel declarations in `flash_attn_global.h:5-12` and explicitly instantiates one
`Xcore{1000,1500}::run_flash_{fwd,splitkv_fwd,bwd}_template<...>` (e.g.
`run_flash_template/xcore1000/fwd/flash_fwd_hdimqk128_hdimv128_m128n64_fp16_True_True_sm80.cpp:12-21`);
the kernel bodies come from the full-kernel TUs, so the two generated sets
must match at link. The default dispatch in `flash_fwd_dispatch_template.h` /
`flash_bwd_dispatch_template.h` references about 100 concrete specializations:
38 dense fwd, 32 split and 30-32 bwd. The audit reports 100 live / 48
unreferenced; a direct call-site re-count gives 102 / 46, because one x1500
bwd tile counted as extra (two dtype TUs) is in fact referenced. The
unreferenced wrappers are overwhelmingly x1000: representative extras are
x1000 fwd 128/m128n64, 128/m128n32 and 96/m64n64; split 128/m64n32,
256/m64n32 and 64/m16n16; bwd 128/32x128, 96/16x64 and 64/16x128. The
`__USE_128_32x32` bwd arm
(`flash_bwd_dispatch_template.h:172-179`) instantiates the 128/32x32 tile for
both dtypes, but no generated wrapper or full-kernel TU exists for it and
`setup.py:202` leaves the macro commented out, so enabling it fails at link;
the x1000 kernel hub also has no 32x32 branch
(`xcore1000/flash_bwd_kernel.h:759-763`).

### Kernel map (header-derived, `8f279843`)

The 26 backward/shared files and 27 forward/split files audited here are
attention kernels, not mcTlass GEMM consumers: no `mctlass::gemm`,
`mctlass::arch`, `mctlass::epilogue`, `mctlass::layout`, `device::Gemm` or
`GemmGrouped` appears. Direct `mctlass::` use is limited to
`mctlass::half_t`/`bfloat16_t`
(`kernel_traits/kernel_traits.h:15,25,31,36,61,73,510`;
`bwd_kernel/xcore1000/flash_bwd_kernel_hdim128_32x128.h:66,85`;
`feature/dropout.h:56`), dtype conversion through `CONVERT_TENSOR_TYPE`
(`utils/utils.h:496-500`), `mctlass::fast_tanh` (`utils.h:1917`), and the
traits-supplied CuTe atoms/copy traits (`kernel_traits.h:24-47`). The
vendored `csrc/mctlass` is a CuTe-era bundle (546 files, 475 mctlass + 71
cute paths, the same 151-file addition set as the other consumer vendors),
not public 2.20.2 and not SDK 3.8.2.6; it is wired via
`CMakeLists.txt:152` and `setup.py:221`.

**Vendored-tree identity and reachability (source-read, no runtime).** The
audited `csrc/mctlass` at `8f279843` is an SDK-2.10-lineage fork with 475
mctlass + 71 cute headers and no `version.h`; it is neither public 2.20.2 nor
SDK 3.8.2.6. In the 69-file root/arch/detail/platform slice, 61/69 files are
byte-identical to FlashMLA's `b246af1` copy; the 8 deltas are seven
comment-only files plus one behavioral change at `numeric_conversion.h:471`,
which enables `__builtin_mxc_cvt_f32tobf16_fast` for
`__MACA_ARCH__ == 1500 || 1600` (FlashMLA enables it for 1500 only). In the
55-file transform/reduction/thread/pipeline slice, 54/55 are identical to
FlashMLA (only `thread/matrix.h` differs).

Direct includes over `csrc/flash_attn` are five headers: `mctlass/mctlass.h`,
`numeric_types.h`, `array.h`, `numeric_conversion.h`, `layout/layout.h`.
`utils/utils.h:489-527`
(`convert_type` / `CONVERT_TENSOR_TYPE`) drives float->half/bf16
`NumericArrayConverter`; no `mctlass::arch::Mma`, barrier, tensor, matrix or
`uint128_t` symbol is referenced from `csrc/flash_attn`, so those vendored
defects are latent.

CMake builds both `xcore1000` and `xcore1500` (`CMakeLists.txt:176-184`), and
the converter guard is arch-dependent: xcore1000 uses software RNE
(`static_cast<bfloat16_t>(s)` -> `bfloat16_t(float)`), while xcore1500 uses the
fast builtin. Whether the two roundings agree (ties, NaN/Inf) is unverified;
no device run was made. Do not carry public/SDK line numbers into these
claims.

Backward `run_mha_bwd_dispatch<D,arch>` fixes the traits; the arch kernel
then maps D to one family:

| arch | D | traits (M,N,warps) | selected family | dispatch locator |
|---|---|---|---|---|
| xcore1000 | 32 | 32,128,4 | `flash_bwd_kernel_k32_blockN128.h` | `xcore1000/flash_bwd_kernel.h:775-776,832-833` |
| xcore1000 | 64 | 64,64,4 | `flash_bwd_kernel_hdim64_64x64_4waves.h` | `:753-757,791-795` |
| xcore1000 | 96 | 32,64,4 | `flash_bwd_kernel_hdim96_32x64_4waves.h` | `:765-767,809-811` |
| xcore1000 | 128 | 32,64,4 (32,32,2 under `__USE_128_32x32`) | `flash_bwd_kernel_hdim128_32x64.h` | `:759-761,797-799` |
| xcore1000 | 160 | 32,32,2 | `flash_bwd_kernel_k32_32x32.h` | `:777-780,837-840` |
| xcore1000 | 192 | 192/128:32,64,8; 192/192:32,32,4 | `flash_bwd_kernel_k64.h` | `:771-772,822-823` |
| xcore1000 | 256 | 32,32,8 | `flash_bwd_kernel_hdim256.h` | `:773-774,827-828` |
| xcore1500 | 32 | 32,128,4 | `flash_bwd_kernel_k32_blockN128_xcore1500.h` | `xcore1500/flash_bwd_kernel.h:60-63,97-106` |
| xcore1500 | 64 | 64,64,4 | `flash_bwd_kernel_hdim64_64x64_4waves_xcore1500.h` | `:51-55,84-87` |
| xcore1500 | 96 | 32,64,4 | `flash_bwd_kernel_hdim96_32x64_4waves_xcore1500.h` | `:64-68,107-116` |
| xcore1500 | 128 | 32,64,4 | `flash_bwd_kernel_hdim128_32x64_4waves_xcore1500.h` | `:56-59,88-96` |
| xcore1500 | 160 | 32,32,2 | `flash_bwd_kernel_k32_xcore1500.h` | `:69-74,117-122` |
| xcore1500 | 192/256 | 192/128:32,64,4; 192/192:64,64,8; 256:32,32,4 | `flash_bwd_kernel_k64_xcore1500.h` | `:75-79,123-131` |

Generated-only tiles (compiled but not selected by `run_mha_bwd`) are
64/16x128, 96/16x64, 128/32x128, 192/128 32x32 4wave and 192/192 32x64 8wave
(dispatch selects 32x64 8wave only for V=128 and 32x32 4wave for V=192). The
forward hub routes by D at
`xcore1000/flash_fwd_kernel.h:606-691`: 96 -> `k64_tail_32` (`:619-623`),
hdim192 qk192/v128 -> `k64_opt` (`:631-637`), 512 -> `k256` (`:680-685`).
The xcore1500 hubs are `xcore1500/flash_fwd_kernel.h:46-59` and
`xcore1500/flash_fwd_split_kernel.h:39-49`.

Forward tile selection (`flash_fwd_dispatch_template.h:334-544`):

| D | xcore1000 (M,N,warps) | xcore1500 (M,N,warps) |
|---|---|---|
| 32 | 128,128,4 | 128,64,4 with dropout / 128,128,4 without |
| 64 | 64,64,4 | 128,64,4 |
| 96 | 128,64,4 | 128,64,4 |
| 128 | 64,64,4 | 128,64,4 |
| 160 | 64,32,4 | 128,64,4 |
| 192 | qk/v128:128,64,8; v192:64,64,4 | qk/v128:128,64,8; v192:128,64,4 |
| 256 | 64,32,4 no-dropout / 64,64,4 dropout | 128,64,4 |
| 512 | 64,32,8 | rejected (prints and returns) |

xcore1000 split defaults to 64x64x4 (32x32x2 for hdim512) and routes by head
dim, page/dequant state and blockM in
`xcore1000/flash_fwd_split_kernel.h:696-772` (dequant, page-one, hdim256
64x32 opt, hdim96 M64/M128, k32). xcore1500 split selects 64x64x4 except
hdim128 with `seqlen_q <= 32`, which uses 16x32x1
(`flash_fwd_dispatch_template.h:190-207`), and rejects hdim512 at dispatch
(`:307-310`). The Python default uses
blockM64 for hdim128, so the blockM128 dense/split files are nominally
referenced only by the orphaned generated maps (dense entries
`tools/generator/kernel_impl_template.py:266-271`; split entries
`:306-307,316-317`; lines 330-337 are hdim256). The
`tools/generator/out/{fwd,fwd_split,bwd}_map.cpp` files include an absent
`kernel_scheduler.h` and are not referenced by any build or source glob.

McFlashInfer compiles through JIT/AOT flags `-DUSE_MACA`,
`-D__FAST_HALF_CVT__`, `-mllvm -metaxgpu-disable-bsm-offset=0`, and both
`--offload-arch=xcore1000` and `xcore1500`. `prefill.cuh` dispatches
`BatchPrefillWithRaggedKVCacheKernel` / `BatchPrefillWithPagedKVCacheKernel`
on `__MACA_ARCH__ == 1000` or `1500`; xcore1000 selects a `ctk64` or generic
ragged/paged kernel, xcore1500 its own. `prefill_utils.cuh` selects an 8x8 V
thread layout for `1500 || 1600`.

## Optimization Techniques

- **Online softmax**: block-wise max/rescale avoids materializing the full
  score matrix; the same pattern is used for fwd and bwd recomputation.
- **Split-KV**: long sequences are partitioned over key blocks; partial
  out/LSE are combined, trading extra global traffic for parallelism.
- **Per-head-dim tile tables**: hdim 64/96/128/192/256 and blockN variants
  keep shared memory and register pressure within the per-arch budget.
- **Packed MMA atoms**: 16x16x16 and 16x16x32 F16/BF16 atoms; xcore1500 adds
  LDS transpose and async-copy variants.
- **Async copy and swizzle**: `MACA_CP_ASYNC_CACHEGLOBAL` plus swizzled smem
  layouts. FlashMLA's traits document 424/242/333 patterns and the
  LDS-transpose copy atom; flashattn uses the same MACA atom/copy family, with
  the exact swizzle chosen per kernel.
- **Feature fusion**: causal/local masks, alibi, attention mask, softcap,
  dropout, rotary, and sink are template switches, so no separate mask kernel
  is launched.
- **Paged/varlen scheduling**: block tables and `cu_seqlens` are read inside
  the kernel; no host-side gather.
- **AOT for McFlashInfer**: the README warns that JIT is unstable and
  recommends `python -m flashinfer.aot` plus a wheel build.

## Hardware Applicability

**C500.** xcore1000 is the C500 image. The device query reports 104 APs, a
64-thread wave, 2048 threads/AP, and 64 KiB shared memory. flashattn's
xcore1000 tiles are built around that budget; the checked-in fwd set is the
widest of the two arches.

**C550.** C550 is codegen-only here, and the codegen artifact cannot compile
in-tree. `tools/generator/out/tuning_table_mxc550.cpp` (1,638 lines, ~1,632
`default_c550_solution_table` entries) includes a header that does not exist
(`flash_tuning_table.h`, line 2), defines a class no header declares
(`mcFlashTuningTable`, line 4), is not picked up by any build glob, and
`generate_tuning_table.py:11-19` imports an out-of-tree `tuning.FlashTuningData`
(no `tuning/` or `solution_bin/` exists in the snapshot).

The build systems disagree about C550:

- CMake maps any single non-C600 project (including C550) to the **xcore1000**
  image (`CMakeLists.txt:40-51`), so a C550 build silently gets the C500
  kernels.
- `setup.py:135-149` recognizes only C500/C600; C550 prints
  `Unknown build project` and adds **no kernel static library**.
- There is no `--offload-arch=xcore...` target, test or benchmark for C550.

So `chips: [c500, c550]` on the flashattn variants means "C550 runs the
xcore1000 image as a family-inherited path", not "a C550 kernel was built and
verified". See `pattern-arch-gated-kernel` for the silent-fallback hazard.

**C600/xcore1500.** Both repos call xcore1500 "C600"; the wiki chip id is
`c600u` for the C600 family, but the exact C600/C600U/C600UL mapping is not
documented in either repository. Treat the C600U label as the closest
available id, not as a verified SKU mapping. xcore1500 has a 128 KiB shared
memory cap (FlashMLA traits) and narrower checked-in fwd/bwd sets.

## Correctness

- **flashattn has no test suite in this snapshot.** `README_MX.md` and the
  upstream README reference `tests/test_flash_attn.py::test_flash_attn_kvcache`,
  but no `tests/` directory or `test_*.py` exists. `find -iname '*test*'`
  returns nothing. `flash_attn/utils/benchmark.py` is a helper, not a test or a
  runnable benchmark script.
- **McFlashInfer prefill** has `src/test_batch_prefill.cu`: GoogleTest,
  FP16/BF16/FP8, page 1/16, hdim 64/128/256, short/long/one-hot/zero-context,
  atol=rtol=1e-3. It is source-only: there is no CMakeLists.txt and no target
  wiring. The single-prefill test uses qo_len {1,31,63,127}, kv_len 31717, and
  atol 1e-3 (BF16 1e-2).
- **McFlashInfer MLA is not tested** (`test_mla` absent); only a benchmark
  exists. That is MLA, not this page.
- Because no test was run, page-level `correctness_status` is `unverified`,
  with the McFlashInfer prefill variant marked `partial` for having a test
  source.
- **Sink is counted once per row (source-verified).** Non-split softmax seeds
  `row_max` with `sink/softmax_scale` and adds `exp(sink)` to the denominator
  and LSE (`feature/softmax.h:185-193,494-500,544-550`); split main kernels
  set `has_sink = !Split && s_aux_ptr != nullptr`
  (`xcore1000/flash_fwd_split_kernel_k64.h:388,995`;
  `flash_fwd_split_kernel_hdim64.h:423`), and the combine adds `exp(sink)`
  once (`flash_fwd_split_combine_kernel.h:116-136`). The `exp`/`log` base and
  the `sink * log2(e) / softmax_scale_log2` seeding put sink in the
  natural-log scaled-logit domain, matching the split LSE. The unpadded-LSE/GQA
  head-index formula (`:122-130`) remains unverified.
- **Causal ALiBi is softmax-invariant in the omitted row term
  (source-verified).** The causal path adds only `alibi_slope * col_idx`
  (`feature/alibi.h:43-55`); the row-dependent part of the bias is constant
  per row and cancels in softmax. The non-causal path uses
  `abs(row + max_seqlen_k - max_seqlen_q - col_idx)` (`:56-70`).

Boundary cases to cover before trusting either path: causal boundary tiles,
local-window edges, varlen with zero-length sequences, paged last-page length,
head dims at the checked-in limits, `H_q/H_kv` ratios, dropout with a fixed
seed, softcap, alibi, and FP8 KV dequant scales (McFlashInfer only).

## Performance

No benchmark was run. The repository has no stored latency or TFLOPS results
for flashattn. McFlashInfer has nvbench sources
(`bench_batch_prefill.cu`, `bench_single_prefill.cu`) that report runtime and
global-memory reads/writes, but no CMake target. The flashattn
`benchmark_forward/backward` helpers use `torch.utils.benchmark.Timer` and
have no shape or metric CLI.

Do not cite upstream FA2 A100/H100 numbers for MACA: the README still contains
the upstream CUDA environment text, and the MACA build is a different
instruction set and toolchain.

## Variant Selection

1. **C500 forward, full feature set, external test harness**:
   `fa-flashattn-fwd-xcore1000`.
2. **C600/xcore1500 forward**: `fa-flashattn-fwd-xcore1500`, with the chip
   label caveat.
3. **Long-context decode/prefill that needs split-KV**:
   `fa-flashattn-splitkv`.
4. **Training / backward on C500 or C600**: the matching bwd variant, again
   with an external correctness harness.
5. **Already on McFlashInfer AOT and needing FlashInfer's ragged/paged prefill
   API**: `fa-mcflashinfer-prefill`, experimental.

On C500/C550 the concrete kernel is chosen by head dim, blockN and
page/dequant state, not by the variant id alone; see the kernel map above.

There is no verified preferred variant for any chip: no variant has both a
passing correctness run and a benchmark run.

## Known Issues

- **No tests in flashattn**: this is the largest evidence gap in the attention
  section. Any production use needs an external reference comparison.
- **Version axes disagree**: branch `2.25.2`, Python/README `2.6.3`, and the
  installed wheel `2.6.3+metax` are three different labels.
- **`kernel_traits_sm90.h` is dead NVIDIA code** for the xcore kernels: it
  includes `cutlass/cutlass.h`, which is not in the vendored tree.
- **`sage_attn` submodule is absent**; only `README_MX.md:70` references it
  (no CMake reference).
- **McFlashInfer tests and benchmarks are unwired** (no CMake in the fork), and
  the README says JIT is unstable; AOT is the supported path.
- **McFlashInfer keeps NVIDIA SM80/SM90 paths** (`*_sm90*`, `mla_hopper.cuh`,
  `cutlass_mla.cu`, `decode_mla_cute_sm80.cuh`, `bmm_fp8` cublasLt) that are
  not part of the xcore dispatch. Do not read them as MACA implementations.
- **No FP8 KV in flashattn**; only int8 dequant copy atoms exist. McFlashInfer
  prefill does test FP8 KV.
- **xcore1500 hdim 512 prints to stderr and returns without launching**, in
  both dense fwd (`flash_fwd_dispatch_template.h:541-544`) and split-KV
  (`:307-310`), while the API accepts `head_size<=512`; `out`/`lse` stay
  uninitialized. Check the return path, not just the launch. See
  `pattern-silent-no-launch` and `pattern-arch-gated-kernel`.
- **Split-KV `num_splits=0` is not a heuristic at `8f279843`**: `run_mha_fwd`
  selects the split kernel for `params.num_splits > 1 || force_split_kernel`
  (`flash_run/run_mha_fwd.cpp:10-14`), while the Python doc says 0 means
  "heuristic" (`flash_attn/flash_attn_interface.py:1617-1619`). The dense
  Python API passes 0 (`flash_api/flash_api_fwd.cpp:228,245`), and two
  hardcoded dense shapes set `force_split_kernel` while `num_splits` stays 0
  (`:228-234`). In the main `mha_fwd_kvcache` overload the caller's
  `num_splits` is stored and split is forced for `k_`/`cache_batch_idx`/paged
  KV (`flash_api/flash_api_fwd_kvcache.cpp:281-282`); the dequant overload
  (`:303-324`) accepts `num_splits` but never stores it, so the memset default
  0 reaches its forced-split launch (`:447,588`;
  `flash_api/flash_parameter_utils.cpp:40`). Because `force_split_kernel`
  overrides the `num_splits<=1` test, the split branch is selected, and
  `flash_fwd_splitkv_compute_grid_dim` sets grid y to 0 for block_type 2
  (`flash_run/flash_performance_mode.cpp:169-214`). MACA zero-grid semantics
  are unverified, and whether production exercises this path is unknown.
- **Split-KV `num_splits>1` has no accumulator allocation in the Python
  path**: `malloc_accum_by_numsplits`, `compute_params_numsplits` and
  `update_params_numsplits` have no call sites
  (`flash_api/flash_splitkv.cpp:66,121,167`), and `set_params_splitkv` is
  definition-only in the C API
  (`capi/src/flash_parameter_utils.cpp:305`); `set_params_fprop` memsets the
  params struct (`flash_api/flash_parameter_utils.cpp:40`). The Split kernel
  therefore writes null `oaccum_ptr`/`softmax_lseaccum_ptr`
  (`fwd_kernel/xcore1000/flash_fwd_split_kernel.h:90-93`;
  `fwd_kernel/xcore1500/flash_fwd_split_kernel_k32_xcore1500.h:73-76` and
  `..._k64_xcore1500.h:80-83`). Only a C-API kvcache path supplies caller
  buffers (`capi/src/flash_set_fwd_kvcache_parameter.cpp:199-200`); the dense
  C-API `set_params_splitkv` would reject `num_splits>1` if called
  (`capi/src/flash_parameter_utils.cpp:317-327`). Source-read; runtime
  consequence pending.
- **xcore1500 split-KV append+rotary never loads Q**: with
  `Append_KV && rotary_dim != 0`, the Q copy/rotary branch is commented out in
  `fwd_kernel/xcore1500/flash_fwd_split_kernel_k64_xcore1500.h:338-369` and
  its duplicate decode kernel (`:1008-1041`); the k32 file comments out K-new
  rotary (`:300-318`) and the Q rotary copy (`:368-378`, branch at `:340`)
  while still building cos/sin (`:345-367`). The API accepts rotary only with
  `k_` and head_dim 64/128
  (`flash_api/flash_api_fwd_kvcache.cpp:222-247`), and `k_` forces split, so
  xcore1500 hdim64/128 append+rotary is reachable and runs with Q
  uninitialized/unrotated (K is rotated correctly for hdim64/128 via the k64
  file). The xcore1000 counterparts are active
  (`fwd_kernel/xcore1000/flash_fwd_split_kernel_k32.h:285,293,351,356`;
  `..._k64.h:286,294,351,356`; `..._hdim64.h:288,296,357,362`;
  `..._hdim128_kBlockMsmall.h:286,294,355,360`); the map-only hdim128
  kBlockM128 file has no rotary copy at all (`:275-326`). Source-verified;
  runtime unverified.
- **Single-project builds force the arch and ignore `params.arch`**:
  `-DXCORE1000`/`-DXCORE1500` select `ARCH_SWITCH_XCORE1000/1500`
  (`static_switch.h:285-290, 307-317`); there is no device-architecture check.
  A C550 build therefore runs xcore1000 kernels even if the caller requested
  another arch.
- **Asymmetric q/v is only wired for 192/128**: other `head_size_v <
  head_size_q` pairs are accepted by the API and dispatch a V tile of Q width.
- **Several bwd variants are compiled but unreachable**: `hdim64_64x64_8waves.h`
  is included and never called (`xcore1000/flash_bwd_kernel.h:23`),
  `hdim128_QdO_ldg4x4.h` has no include, and 128/32x128, 96/16x64,
  192/128 32x32 4wave plus 192/192 32x64 8wave are generated but not selected
  by `run_mha_bwd`. A 128/32x32 build selected with
  `__USE_128_32x32` (`flash_bwd_dispatch_template.h:172-178`) falls through the
  xcore1000 128 branch with no kernel call (`xcore1000/flash_bwd_kernel.h:759-763`).
- **hdim256 disables attn-mask merge by type error**:
  `flash_bwd_kernel_hdim256.h:72` declares
  `constexpr bool attn_mask_elem_num_per_thread = kBlockM*kBlockN/kNThreads`;
  a bool converts to 1, so `1 % 4 != 0` and `merge_attn_mask_ldg` is always
  false. The scalar attn-mask path is the only live one.
- **clear-dKV and convert-dKV are dead launch wrappers**:
  `flash_bwd_preprocess_kernel.h:147,276` define them and
  `flash_bwd_launch_template.h:26-38` wraps them, but no host path launches
  either. `convert_dKV` also indexes dV with the Q head dim, so it is unsafe
  for the 192/128 asymmetric pair if re-enabled.
- **hdim512 dense-fwd dropout flips the sign of dropped P entries**: in
  `fwd_kernel/xcore1000/flash_fwd_kernel_k256.h` the masking loop applies
  dropout with `encode=false` (`:356`), but the non-masking loop applies
  `encode=true` (`:495`) immediately before `gemm_rs` (`:498`); only the
  `Return_softmax` copy at `:488` should sign-encode. Dropped entries become
  `-p`, so hdim512 + dropout is wrong whenever the non-masking loop runs.
  Other fwd families use `encode=false` (`flash_fwd_kernel_k64.h:346,438,520`;
  `flash_fwd_kernel_hdim64.h:362`). Reachable: the API accepts head_dim<=512
  (`flash_api/flash_api_fwd.cpp:65`) and the fwd hub routes D=512 to k256
  (`xcore1000/flash_fwd_kernel.h:680-685`). High-confidence source bug; no
  runtime test in-tree.
- **dropout's `apply_dropout` is dead and the `AtomLayoutNS==8` arm is
  latent**: `Dropout::apply_dropout` (`feature/dropout.h:25-90`) has no call
  sites; its 16-bit fast path declares `uint32_t mask` (`:68`) and uses it
  (`:70`) with the only writing asm commented out (`:69`). The malformed
  `AtomLayoutNS==8` arm of `mc_apply_dropout` (`:225-249`, tests `wave_col==4`
  twice and leaves `wave_col==2` unhandled) is not reachable from shipped
  traits: the largest `AtomLayoutNS` is 4 (x1000 bwd 128/32x128, 8 warps /
  AtomLayoutMSdP 2), and default-live tiles use 1-2. Neither is a live fwd
  bug.
- **local-window + attn_mask is accepted but ignored**: the API rejects
  causal+mask (`flash_api/flash_parameter_utils.cpp:339`) but not local+mask;
  both launch macros enable `Has_attn_mask` only for
  `!Is_causal && !Is_local && !Has_alibi`
  (`flash_dispatch/flash_fwd_launch_template.h:61`,
  `flash_dispatch/flash_bwd_launch_template.h:79`). A local-window call with a
  bias tensor runs with the bias branch compiled out.
- **The forward generic kernel is unreachable**: every D in the default
  `HDIM_CONFIG` has an earlier branch in `compute_attn`
  (`fwd_kernel/xcore1000/flash_fwd_kernel.h:606-685`); the final
  `compute_attn_1rowblock` else at `:686-690` is never instantiated by the
  shipped head-dim switch.
- **Page routing is not uniform**: the hdim96 split files have no
  `Is_page_attn` template and switch on `block_table != nullptr`
  (`flash_fwd_split_kernel_hdim96_kBlockM128.h:114-123`); the page_size==1
  k64 page-one kernel is selected only for `!Append_KV` and hdim128
  (`flash_fwd_split_kernel.h:708-722`); k64 page-one supports all page sizes
  while the generic k64 path requires multiples of 4
  (`flash_fwd_split_kernel_k64.h:22,619`).
- **xcore1500 split hdim128 has a 16x32x1 decode path for `seqlen_q<=32`**
  (`flash_fwd_dispatch_template.h:190-207` ->
  `xcore1500/flash_fwd_split_kernel_k64_xcore1500.h:697`), a duplicate
  ~670-line kernel. The `Rowblock_Parallel_Num==2` second call is asymmetric:
  k32 reverses m, k64 reverses the head but not m
  (`xcore1500/flash_fwd_kernel.h:48-57`); intent is undocumented.

- **The C550 tuning table is not merely uncompiled; it cannot compile**:
  `tuning_table_mxc550.cpp` includes an absent header and declares an absent
  class, and `generate_tuning_table.py` imports an out-of-tree package. Do not
  read it as a built or benchmarked C550 path.
- **Do not conflate with FlashMLA**: FlashMLA is decode-only MLA with a
  different head-dim contract and no backward.

## Sources

- `repo-flashattn-readme` — README/README_MX, build modes, branch/version
  caveats, absent tests and sage submodule.
- `repo-flashattn-kernel-traits` — 1171-line traits file, 16x64x16 atom,
  dequant atoms, xcore guards, per-head-dim tile tables.
- `repo-mcflashinfer-readme` — AOT/JIT guidance, vendored mcTlass, unwired
  tests.
- `commit-flashattn-b04811c0e4c5` — "Add more functions and refactorings" on
  branch 2.25.2.
- `commit-mcflashinfer-4d23f89fab84` — the single squashed McFlashInfer MACA
  port commit (snapshot head).
- `exp-c500-device-query` — C500 runtime properties.
- `sdk-maca-3-8-2-6` — compile-time environment; C550 tuning table exists but no runtime proof.
