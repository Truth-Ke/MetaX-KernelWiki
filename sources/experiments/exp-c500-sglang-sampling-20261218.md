---
id: exp-c500-sglang-sampling-20261218
title: C500 installed SGLang SamplingParams CPU and sampling-op device run (2026-12-18)
chip: c500
maca_version: "3.10.1.11"
compiler_version: "mxcc 1.0.0 (a4e493749b)"
torch_version: "2.10.0+metax3.10.1.3"
driver_version: "KMD 2.15.9"
command: "CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 python3 repro_sampling_params_cpu.py && python3 repro_sampling_op_device.py"
date: "2026-12-18"
results:
  - metric: sampling_params_cpu_cases_passed
    unit: count
    statistic: unknown
    value: 37
    notes: "37/37 installed-SGLang CPU/Python-only behavior cases; no torch tensor or device kernel"
  - metric: sampling_op_device_cases_passed
    unit: count
    statistic: unknown
    value: 5
    notes: "5/5 top_p/top_k renorm cases on cuda:0 MetaX C500; float32 [3,16]; atol=rtol=1e-5; row-sum error <=1.19e-7"
artifact_dir: artifacts/experiments/c500-sglang-sampling-20261218
related_kernels: [kernel-sampling]
---

# C500 installed SGLang SamplingParams CPU and sampling-op device run (2026-12-18)

Installed-package observation on one MetaX C500 GPU 0 (seed `20261218`):
SGLang `0.5.19+512ddff883.maca3.10.1.13`, `sglang_kernel
0.4.6.post1+maca3.10.1.13.torch2.10.0`, FlashInfer
`0.2.6+metax3.10.1.3torch2.10`, and mcoplib import banner
`0.4.13+g7419a0a.maca3.9.0.31.torch2.10` (runtime MACA 3.10.1.11 versus wheel
build MACA 3.9.0.31 warning). Environment recorded MACA `3.10.1.11`, mxcc
`1.0.0 (a4e493749b)`, torch `2.10.0+metax3.10.1.3`, and KMD `2.15.9`.

## SamplingParams (CPU/Python only)

37/37 behavior cases passed on `SamplingParams` (a msgspec struct with no torch
tensor or device kernel). Recorded behavior includes greedy normalization of
`temperature=0` to `temperature=1.0, top_k=1`; invalid `top_p`/limit values
raising `ValueError`; and the stop/regex count and byte limits. See
`raw-output.txt` for the exact case table.

## Sampling renorm ops (device)

`top_p_renorm_probs` and `top_k_renorm_probs` on `cuda:0` with float32 input
shape `[3,16]` generated on CPU and compared against a CPU FP32 PyTorch
reference passed 5/5 cases at `atol=rtol=1e-5`, zero-mask exact, and row-sum
absolute error `<= 1.19e-7`.

## Evidence boundary

The package version embeds only short commit `512ddff883`; the full 40-hex
source commit is unknown. Results bind only to the recorded file/binary
SHA256 values for this single-C500 environment. No server startup, model
forward, KV-cache path, `sampling_from_probs`/min-p, other shapes or platforms,
or performance was tested; no source-level equivalence is claimed.

## Artifacts and reproduction

The verbatim evidence bundle is under
`artifacts/experiments/c500-sglang-sampling-20261218/`: `raw-output.txt`
(SHA256 `4644bf4e...3f17cd9`), `repro_sampling_params_cpu.py`,
`repro_sampling_op_device.py`, and `README.md`. The recorded observation YAML
in the upstream MetaX-Knowledge bundle is
`obs-c500-sglang-sampling-20261218.yaml` (verification status complete).
