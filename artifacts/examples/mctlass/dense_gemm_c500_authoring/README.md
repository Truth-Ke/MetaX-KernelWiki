# Dense FP16/BF16 GEMM on C500 with SDK mcTlass

A complete, compile-verified dense GEMM example for MetaX C500, built only
against the installed SDK headers (`/opt/maca/include/mctlass`, MCTLASS 2.10.0
inside MACA 3.8.2.6). It computes

```text
C[M,N] = A[M,K] @ B[K,N]        (alpha=1, beta=0, FP32 accumulate)
```

with A row-major, B stored as `(N,K)` row-major (logical `(K,N)` column-major),
and C row-major. A single `problem_count = 1` group is used, so this is a dense
GEMM expressed through the grouped device API.

## Verdict

`mctlass::gemm::device::MacaGemmGrouped` with one problem **executes and is
numerically correct on C500** for both FP16 and BF16:

| run | max_abs | rmse | exit |
|---|---|---|---|
| `fp16 256 256 256` | 1.52215e-05 | 4.73522e-06 | 0 |
| `bf16 256 256 256` | 0.000112534 | 3.74205e-05 | 0 |
| `fp16 160 192 160` | 1.42232e-05 | 3.84831e-06 | 0 |
| `bf16 128 128 128` | 8.01086e-05 | 2.45454e-05 | 0 |

The selected specialization is
`threadblock::MacaGroupMmaMultistage<128x128x128, 64x64x128, RowMajor,
ColumnMajor, half|bfloat16>` plus
`epilogue::threadblock::MacaGroupGemmEpilogueDirectStore<128x128x128,
half|bfloat16, RowMajor>`. The example compile-time-asserts
`Gemm::GemmKernel::Mma::MacaSpecialTag == true`, which fails if a template
change drops the instantiation back to the empty primary template.

## Files

| File | Role |
|---|---|
| `dense_gemm_c500.cu` | The example. Host launcher, explicit template arguments, workspace/status checks, CPU reference. |
| `results.txt` | Exact build/run output, environment, boundary probes, probe failure. |
| `compile.log` | Full stderr of the successful build (warning diagnostics only). |
| `probe_dense_universal_fail.cu` | Minimal reproducer for the non-instantiable dense `device::MacaGemmUniversal`. Expected to fail compilation. |
| `probe_dense_universal_compile.log` | Full compiler stderr for that probe (3 errors). |

## Why this API (and not the dense wrappers)

All paths below were checked in the installed SDK, not the public 2.20.2 tree.

### `device::Gemm` (generic) — no-op on MACA

The previous lab `exp-c500-mctlass-base-gemm-mismatch` compiled
`device::Gemm<half,...,LinearCombination<half,8,float,float>>` and got a partial
result (`max_abs 0.0554119`, `C[1,1]` wrong) while `can_implement` and the launch
both returned `kSuccess`. The warp-level MMA used by that path is empty:

- `gemm/warp/maca_mma_tensor_op.h:247-249` — `MacaMmaTensorOp::operator()`
  has an empty body.

So `device::Gemm` is not a correctness reference for this SDK.

### `device::MacaGemmUniversal` (dense) — does not compile

`kernel::MacaGemmUniversal` assumes the MACA direct-store epilogue, but the
dense `DefaultMacaGemm` supplies the classic CUTLASS epilogue. Instantiating a
launch produces exactly three errors (`probe_dense_universal_compile.log`):

```text
/opt/maca/include/mctlass/gemm/kernel/maca_gemm_universal.h:74:52:
  error: no member named 'kMacaEpilogueReduceTag' in '...::Epilogue<...>'
/opt/maca/include/mctlass/gemm/kernel/maca_gemm_universal.h:465:28:
  error: reference to __host__ variable 'kAccumVecSize' in __device__ function
/opt/maca/include/mctlass/gemm/kernel/maca_gemm_universal.h:478:18:
  error: no matching constructor for initialization of 'Epilogue'
```

`probe_dense_universal_fail.cu` reproduces this with the same explicit template
arguments as the working example. The example therefore does not use it.

### Dense `MacaMmaMultistage` — empty primary for FP16/BF16

`DefaultMacaGemm` selects `MacaMmaMultistage`
(`gemm/kernel/maca_default_gemm.h:175,199`; `gemm/threadblock/maca_default_mma.h:162`).
The primary template's `operator()` is empty
(`gemm/threadblock/maca_mma_multistage.h:120-123`) and `MacaSpecialTag` is
hard-coded `false` (`:79`). Every partial specialization in
`gemm/threadblock/maca_mma_multistage/` is INT8/W4A16/W8A16; there is no dense
FP16/BF16 specialization. A dense FP16/BF16 build would silently compute
nothing.

### `MacaGemmGrouped` — the specialization that executes

The grouped family *does* have FP16/BF16 specializations:

- `gemm/threadblock/maca_group_mma_multistage/maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h:57-75`
  matches `BlockShape 128x128x128`, `LayoutA RowMajor`, `LayoutB ColumnMajor`,
  and `ElementA == ElementB` in `{half_t, bfloat16_t}`; `operator()` is at
  `:133`.
- `epilogue/threadblock/maca_group_epilogue_direct_store/maca_group_epilogue_direct_store_fp16_and_bf16_tn_128x128x128.h:32-52`
  matches the same shape/type/layout conditions; `operator()` is at `:97`.
- `gemm/threadblock/maca_default_group_mma.h:162-164` wires
  `DefaulMacaGroupMma` to `MacaGroupMmaMultistage`.
- `gemm/kernel/maca_default_gemm_grouped.h:205` wraps it in
  `kernel::MacaGemmGrouped`.
- `gemm/device/maca_gemm_grouped.h:91,137` is the device wrapper used here.

The SDK's own frontend makes the same choice: for
`LayoutA=RowMajor, LayoutB=ColumnMajor, LayoutC=RowMajor` and FP16/BF16,
`frontend_op/mctlass_splitk_parallel_gemm.h:331-361` selects
`GEMM_*_TN_128X128X128`, and the non-split-K branch (`:527-661`) builds
`GemmGroupConfig<..., 128x128x128, 64x64x128, 16x16x16, Stages=2, align 4/4,
OutputBits=64>` whose `GemmGroup` is `device::MacaGemmGrouped`
(`frontend_op/gemm_group_config.h:144-169`). This example expands that exact
configuration explicitly instead of hiding it behind the frontend class.

## Instantiation

Every argument is spelled out in `dense_gemm_c500.cu`:

```cpp
template <typename Element>
using DenseGemm = mctlass::gemm::device::MacaGemmGrouped<
    Element, mctlass::layout::RowMajor,      // A (M,K)
    Element, mctlass::layout::ColumnMajor,   // B logical (K,N)
    Element, mctlass::layout::RowMajor,      // C (M,N)
    float,                                   // FP32 accumulate
    mctlass::arch::OpClassTensorOp,
    mctlass::arch::Sm80,
    mctlass::gemm::GemmShape<128, 128, 128>, // CTA
    mctlass::gemm::GemmShape<64, 64, 128>,   // warp
    mctlass::gemm::GemmShape<16, 16, 16>,    // MMA
    mctlass::epilogue::thread::LinearCombination<Element, 4, float, float>,
    mctlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    2,   // Stages
    4,   // AlignmentA (elements)
    4>;  // AlignmentB (elements)
```

Runtime contract:

| Item | Value |
|---|---|
| `Element` | `mctlass::half_t` or `mctlass::bfloat16_t` (A, B, C identical) |
| `Gemm::Arguments` | `problem_sizes(device)`, `problem_count=1`, `threadblock_count=1`, epilogue `(alpha,beta)`, device pointer arrays A/B/C/D, lda..ldd device arrays, `host_problem_sizes` |
| Layout | A row-major `(M,K)`; B `(N,K)` row-major == logical `(K,N)` column-major; C/D row-major `(M,N)` |
| Workspace | 0 bytes (`device/maca_gemm_grouped_base.h:140`); the example still queries and allocates if nonzero |
| Grid | `grid_x = ceil(N/128)`, `grid_y = ceil(M/128)`, `grid_z = 1` from `host_problem_sizes[0]` (`maca_gemm_grouped_base.h:286-287`), launched in `run()` at `:331-345` |
| Threads | 256 = 4 x 64-lane waves (`maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h:178`) |
| Shared memory | 64 KiB static per CTA (`:202`), no dynamic smem |
| `can_implement` | always `kSuccess` (`gemm/kernel/maca_gemm_grouped.h:300-306`); it validates nothing |
| `threadblock_count` | stored but unused by the launch |
| `lda/ldb/ldc/ldd` | pointers stored but not read by this specialization; strides come from the problem size |

## Build and run

Verified with `mxcc 1.0.0 (890c70f3aa)`, MACA 3.8.2.6, KMD 2.15.9, on C500
physical GPU 2 (`CUDA_VISIBLE_DEVICES=2`, which renumbers it to logical 0;
`pciBusID` 0x0e), 2026-12-03.

```bash
cd artifacts/examples/mctlass/dense_gemm_c500_authoring

mxcc -x maca -std=c++17 -O2 -Wno-macro-redefined -I/opt/maca/include \
  dense_gemm_c500.cu -o dense_gemm_c500 \
  --maca-path=/opt/maca -lmcruntime

CUDA_VISIBLE_DEVICES=2 ./dense_gemm_c500 fp16 256 256 256
CUDA_VISIBLE_DEVICES=2 ./dense_gemm_c500 bf16 256 256 256
```

The visibility filter selects physical GPU 2 and renumbers it to logical 0.
This example does not call `mcSetDevice`; `mcGetDevice()` would report 0 while
`mcGetDeviceProperties().pciBusID` is 0x0e. See
`artifacts/experiments/c500-device-selection` for the mapping.

`-Wno-macro-redefined` only silences the 142 macro-redefinition warnings from
the umbrella `maca_group_mma_multistage_kernel.h`. The remaining stderr has 22
warning lines (`-Wmaca-compat`, `-Wsometimes-uninitialized`, `-Wreturn-type`);
the compiler's own summary line is `6 warnings generated when compiling for
host`. Without the flag the build also succeeds. `-O0`, `-O2` and `-O3` were not all re-verified for this file; `-O2`
is the recorded command. (The older `device::Gemm` lab needed `-O0` because its
constructor segfaulted at `-O2`; that path is not used here.)

Expected output (exact observed, FP16):

```text
dtype=fp16 M=256 N=256 K=256 sizeof(Element)=2 sizeof(Gemm)=160
tile=128x128x128 warp=64x64x128 instr=16x16x16 stages=2 alignA=4 alignB=4 threads=256
workspace=0 can_implement=0
initialize=0
run=0
sync=0 (no error)
max_abs=1.52215e-05 rmse=4.73522e-06 C[0]=-0.008202 C[1,1]=0.023209 C[last]=-0.006401
result=PASS
```

Exit codes: `0` pass, `1` MACA call failure, `2` initialize failure, `3` run
failure, `4` numeric fail, `5` device synchronize failure, `6` rejected shape
(`N%4!=0` or `K%8!=0`).

## Shape invariants (unchecked by the kernel)

`can_implement()` returns `kSuccess` unconditionally, so these are the caller's
responsibility. They were measured during authoring on the same kernel with the
pre-check removed:

| Constraint | Evidence |
|---|---|
| `N % 4 == 0` | The epilogue stores 4-element (64-bit) vectors and gates the store on the first column (`colC < col_limit`). `N=134` gave `max_abs 0.0486` (wrong tail, still under a 0.05 threshold); `N=127` produced a GPU memory-violation trap. `N=132` was accurate (`1.49e-05`). |
| `K % 8 == 0` | The mainloop issues 8-element (128-bit) loads per thread; the predicate covers the vector's first element. `K=132` gave `max_abs 0.0216`; `K=127` produced a memory-violation trap. `K=136` was accurate (`7.0e-06`). |
| `M` | No tile-multiple requirement; partial rows are clamped. `M=130` was accurate (`1.49e-05`). |
| tile / layouts / dtype | Must match the compile-time specialization exactly; any other choice selects the empty primary template and the example's `static_assert` fails to compile. |

The example now rejects `N%4!=0` / `K%8!=0` with exit 6 before touching the
device. Do not remove that guard without re-testing tails.

## Optimization rationale

- **128x128x128 CTA, 64x64x128 warp, 16x16x16 MMA**: this is the only
  BF16/FP16 specialization in the group MMA family. The kernel body hard-codes
  `kTileM=kTileN=kTileK=128`, a 4-deep `kStage` software pipeline, and a 2x2
  warp grid of 64x64 tiles (`maca_group_mma_multistage_bf16_and_fp16_tn_128x128x128.h:175-196`).
  Changing the template tile does not create a new working kernel; it drops to
  the empty primary and fails the assertion.
- **256 threads / 64-lane waves**: `kWaveSize=64`, four waves. Each thread
  holds `accum[4][4]` of `INT4` (64 FP32 accumulator values) plus `a`/`b`
  fragments of 64 mtregs each (`:322-324`) — a high register budget, which is
  why the CTA is 256 threads rather than 512.
- **64 KiB static shared memory**: `(128*128 + 128*128) * sizeof(Element)` at
  `:202`; no dynamic shared memory and no `mcFuncSetAttribute` path. This limits
  blocks per PEU; no occupancy claim is made here.
- **B column-major**: the kernel builds `tB` as `(N,K)` with stride `(K,1)`
  (`:307`), i.e. the MMA consumes B as `(N,K)` row-major. Declaring
  `LayoutB=ColumnMajor` matches that storage and avoids a transpose.
- **Epilogue `LinearCombination<Element,4,float,float>`**: `kCount=4` gives
  64-bit stores, matching `OutputBits=64` in the SDK frontend's
  `GemmGroupConfig`. `alpha=1, beta=0` means C is not accumulated; C and D may
  alias (the example passes the same device pointer).
- **No split-K**: this group kernel computes the full K per CTA. The SDK
  frontend's split-K branch is only for the separate `128x128x64` FP16 kernel
  (`mctlass_splitk_parallel_gemm.h:459-526`), not for the `128x128x128` group
  path. For M/128 x N/128 grids smaller than one C500 wave, split-K or a
  different tiling would be needed; not measured here.
- **`Stages=2`, `AlignmentA/B=4`**: copied from the SDK frontend config for
  this path. The specialized body ignores the iterator access type for its
  global loads (it hard-codes 128-bit `ldg`), so these knobs are not proven to
  change code generation; treat them as required-to-match, not as tuned knobs.

This is a correctness lab, not a benchmark. No latency or throughput was
measured, and none should be inferred from the numbers above.

## Failure modes

| Symptom | Cause |
|---|---|
| `static assertion failed ... MacaSpecialTag` | Tile/layout/dtype no longer matches the 128x128x128 TN specialization. |
| `unsupported shape ... N%4==0 and K%8==0` (exit 6) | Shape pre-check rejected a tail-unsafe problem. |
| GPU memory-violation trap, `sync=700` | Removing the shape guard and using `N%4!=0` or `K%8!=0`. |
| Silent large error with `can_implement=0` | Tail shape or a dense wrapper that selected the empty primary; `kSuccess` is not a correctness signal. |
| Dense `MacaGemmUniversal` compile error | Expected; see `probe_dense_universal_compile.log`. |

## Evidence limits

- One C500 host, MACA 3.8.2.6, MCTLASS 2.10.0 headers, KMD 2.15.9, 2026-12-03.
- FP16 and BF16 with `LinearCombination`, alpha=1/beta=0 only.
- Single group (`problem_count=1`); multi-group scheduling, batched pointers,
  bias/scale epilogues, and split-K are not tested.
- C550 and C600U are untested and not claimed.
- The crash/degraded-tail observations above come from the same kernel
  template with the shape pre-check removed; the shipped source rejects those
  shapes before launch.

## Provenance

`PROVENANCE.yaml` records the origin, license, mode and SHA256 of every file in
this bundle. The compile-time truth is the installed SDK at
`/opt/maca/include/mctlass`; the public `MetaX-MACA/mcTlass` tree at
`3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` is lineage/background only.
