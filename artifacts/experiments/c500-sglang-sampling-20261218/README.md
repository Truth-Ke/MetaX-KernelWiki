# C500 installed SGLang SamplingParams / sampling-op evidence (2026-12-18)

Short test of installed SGLang in an existing container on one idle MetaX C500 GPU
(GPU 0); no server started, no downloads/installs, no persistent files written.
CPU vs device paths are kept separate:

- `repro_sampling_params_cpu.py` — CPU/Python-only `SamplingParams` (msgspec struct):
  greedy normalization plus invalid `top_p`, temperature, `top_k`, `min_p`, penalties,
  token limits, `beam_width`, `logit_bias`, grammar conflicts, and `normalize(None)`
  stop/regex count & byte-length limits (37 cases). No torch tensor or device kernel
  is created; one GPU is visible only because importing installed `sglang` calls
  `torch.cuda.get_device_name(0)`.
- `repro_sampling_op_device.py` — device kernels on `cuda:0` via
  `sglang.kernels.ops.sampling.top_p_renorm_probs` / `top_k_renorm_probs` (AOT target
  `sgl_kernel.sampling`), with a CPU FP32 PyTorch reference computed from CPU copies
  (5 cases, atol=rtol=1e-5). Device output is copied back to CPU for comparison.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 python3 - < repro_sampling_params_cpu.py
CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 python3 - < repro_sampling_op_device.py
```

Both scripts print JSON lines and a `SUMMARY`; exit code is 0 only when all cases pass.

## Files

- `repro_sampling_params_cpu.py`, `repro_sampling_op_device.py` — exact runnable repro.
- `raw-output.txt` — sanitized environment excerpt (mx-smi, mxcc, package versions,
  file/binary SHA256) and exact stdout of both repro scripts. Host/IP/SSH user/container
  name, PCI bus-id, timestamps and SSH transport warnings were removed.
- `sources/observations/obs-c500-sglang-sampling-20261218.yaml` — structured observation
  with the raw-output SHA256.
