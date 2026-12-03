---
id: pattern-silent-no-launch
title: "Silent no-launch and no-op paths"
type: pattern
chips: [c500, c550, c600u]
tags: [maca, metax, attention, gemm, moe, runtime-error, numerical-mismatch, debugging, profiling, test]
symptoms:
  - numerical-mismatch
  - runtime-error
  - low-throughput
candidate_techniques:
  - technique-persistent-kernels
  - technique-split-k
  - technique-async-copy-maca
related:
  - kernel-flashmla
  - kernel-flash-attention
  - kernel-dense-gemm
  - kernel-moe
  - pattern-silent-wrong-answer
  - pattern-arch-gated-kernel
sources:
  - commit-flashattn-b04811c0e4c5
  - commit-flashmla-d4d889febbf6
  - commit-mcflashinfer-4d23f89fab84
  - commit-tileops-metax-955cdbc1adf5
  - exp-c500-mctlass-base-gemm-mismatch
confidence: source-reported
version_sensitive: vs-mctlass-2.20.2-xcore1
---

# Silent no-launch and no-op paths

The call returns, often after allocating and even copying inputs, but no kernel
runs or the selected kernel is empty. Output is stale/uninitialized, or the
"success" is a no-op specialization. This pattern is about detecting that state;
for wrong numbers that did run, see `pattern-silent-wrong-answer`.

## Symptom

- Latency is near zero or unchanged from the baseline while results are wrong.
- Profiler shows no kernel with the expected name, or a different kernel.
- The output buffer is untouched (sentinel values survive).
- A `can_implement`/`Status` says success, but the selected template is empty.

## Confirmed cases

| Case | Mechanism | Evidence |
|---|---|---|
| Generic Base `device::Gemm` | Empty `MacaMmaTensorOp::operator()` and no-op primary `MacaMmaMultistage`; compiles, launches, produces incomplete output | `exp-c500-mctlass-base-gemm-mismatch`; `api-mctlass-device-gemm` |
| xcore1500 hdim 512 | The `<512, xcore1500>` dense (`flash_fwd_dispatch_template.h:541-544`) and split (`:307-310`) specializations print to `cerr` and return without launching; out/lse stay uninitialized. Only `head_size==512` takes this path; the API accepts up to 512 | `commit-flashattn-b04811c0e4c5`; `wiki/kernels/flash-attention.md` |
| McFlashInfer `static_assert("string")` | A string literal is not a valid `static_assert` message in the MACA path; the intended guard is a no-op at ~10 sites | `commit-mcflashinfer-4d23f89fab84`; `wiki/kernels/flash-attention.md` |
| mctlassEx unsupported dtype | Python wrapper falls through and returns `None` without launching for an unsupported dtype/layout combination | `api-mctlass-ex-scaled-gemm`; `api-mctlass-ex-fused-moe` |
| TileOPs Hopper path on MACA | Warp-specialized `GEMMFwdOp` refuses with "MACA codegen does not lower this kernel's mbarrier init"; only `gemm_maca` is registered | `commit-tileops-metax-955cdbc1adf5`; `wiki/kernels/dense-gemm.md` |
| Arch-gated kernels | `supported_archs=[89]`/`[90]` kernels are selected away on arch 80; the call may fall back or no-op | `commit-tileops-metax-955cdbc1adf5`; `pattern-arch-gated-kernel` |

## Candidate occurrences (source-read, runtime not verified)

| Case | Mechanism | Evidence |
|---|---|---|
| flashattn forced split with `num_splits=0` | `mha_fwd_kvcache` forces the split kernel for `k_`/`cache_batch_idx`/paged KV while copying the caller's `num_splits` (default 0); the dequant overload never stores its `num_splits`, so the memset default 0 reaches its forced-split launch. `force_split_kernel` overrides the `num_splits<=1` test, selecting the split branch; the launcher passes `num_splits=0` to `flash_fwd_splitkv_compute_grid_dim`, whose block_type=2 case sets grid y=0. MACA zero-grid semantics are unverified: empty launch, error, or no-op | `wiki/kernels/flash-attention.md` (pin `8f279843`); `technique-split-k` |

Source-read only; no device run. When `num_splits>1`, the same Python path
also lacks `oaccum`/`softmax_lseaccum` allocation (null pointers written by
the split kernel), a second source-read failure documented in
`kernel-flash-attention` Known Issues.

## Candidate techniques

| Technique | Effect |
|---|---|
| `technique-persistent-kernels` | Keep work on the device instead of a conditional host return |
| `technique-split-k` | Provide a launchable path for long K |
| `technique-async-copy-maca` | Match the copy path to the target instead of compiling it out |

## Detection

1. Fill the output with a sentinel (NaN/0xDEAD) before the call; a correct
   kernel must overwrite every element the contract covers.
2. Capture the profiler/kernel name and launch count, not just wall time.
3. Check the return value **and** stderr: several paths log and return without
   an error status.
4. For Python wrappers, assert the result is not `None` and that a kernel name
   appears in a trace; do not rely on the absence of an exception.
5. For a new template, inspect the selected specialization: empty `operator()`,
   missing `static_assert` message, or a no-op primary template means "did not
   run", not "ran fast".
6. On MACA, confirm the kernel is not gated to SM89/SM90/C600 in
   `supported_archs` or an `arch == 89` branch.

## Stop condition

A launch without a numeric check is not evidence. A `Status::kSuccess` with an
untouched sentinel is a failure.
