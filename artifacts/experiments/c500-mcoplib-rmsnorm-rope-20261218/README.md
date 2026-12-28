# C500 mcoplib RMSNorm / RoPE BF16 correctness evidence (2026-12-18)

Single idle MetaX C500 GPU (GPU 0), existing container environment, no installs or
persistent files written. Tests exercise installed `mcoplib` direct ops:

- `mcoplib.op.rms_norm` (BF16 input/weight, `eps=1e-6`, `rms_div=False`)
- `mcoplib.op.rotary_embedding` (BF16 packed QKV, NeoX rotate-half, FP32 cos/sin)

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 python3 - < repro.py
```

The script uses seed `20261218`, small bounded shapes, FP32 PyTorch references,
and no benchmarking. Per-case pass condition: `torch.allclose(out.float(), ref_fp32,
atol=1e-2, rtol=1e-2)`, cosine similarity >= `0.9999`, and
`max|out - bf16(ref_fp32)| <= 1e-2`. It prints one JSON line per case and a
`SUMMARY` line; exit code is 0 only when all cases pass.

## Files

- `repro.py` — exact runnable reproduction script (stdin-piped; no container writes).
- `raw-output.txt` — sanitized raw environment excerpt (mx-smi, mxcc, package
  versions, binary SHA256) and exact repro stdout. Host/IP/SSH user/container
  name, PCI bus-id, timestamps and SSH transport warnings were removed.
- `sources/observations/obs-c500-mcoplib-rmsnorm-rope-20261218.yaml` — structured
  observation with the raw-output SHA256.
