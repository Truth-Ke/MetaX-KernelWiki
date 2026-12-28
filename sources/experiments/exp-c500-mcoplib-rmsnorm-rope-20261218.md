---
id: exp-c500-mcoplib-rmsnorm-rope-20261218
title: C500 installed mcoplib RMSNorm and RoPE BF16 correctness (2026-12-18)
chip: c500
maca_version: "3.10.1.11"
compiler_version: "mxcc 1.0.0 (a4e493749b)"
torch_version: "2.10.0+metax3.10.1.3"
driver_version: "KMD 2.15.9"
command: "CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 python3 repro.py"
date: "2026-12-18"
results:
  - metric: rmsnorm_bf16_shapes_passed
    unit: count
    statistic: unknown
    value: 3
    notes: "3/3 shapes [1,4096], [4,4096], [3,3584]; atol=rtol=1e-2, cos>=0.9999, max|out-bf16(ref)|=0.0"
  - metric: rope_bf16_configs_passed
    unit: count
    statistic: unknown
    value: 3
    notes: "3/3 packed NeoX configs; atol=rtol=1e-2, cos>=0.999998, max|out-bf16(ref)|<=3.15e-9"
artifact_dir: artifacts/experiments/c500-mcoplib-rmsnorm-rope-20261218
related_kernels: [kernel-rmsnorm, kernel-rope]
related_techniques: [technique-vectorized-loads, technique-wave-reduction, technique-occupancy-tuning]
---

# C500 installed mcoplib RMSNorm and RoPE BF16 correctness (2026-12-18)

Exact installed-binary observation on one MetaX C500 GPU 0 (seed `20261218`,
`CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0`). The run uses the installed
`mcoplib 0.4.13+g7419a0a.maca3.9.0.31.torch2.10` package (op binary SHA256
`e645d538015ca6f108f4ae52c90b1d32dbbaa7d3d808ae82bdbc2aadb0641e23`), runtime
MACA `3.10.1.11`, torch `2.10.0+metax3.10.1.3`, and mxcc `1.0.0 (a4e493749b)`.

## RMSNorm

`mcoplib.op.rms_norm(out, input, weight, eps=1e-6, after_res=None,
residual=None, rms_div=False)` with BF16 input/weight/out passed 3/3 shapes
`[1,4096]`, `[4,4096]`, and `[3,3584]` against the FP32 PyTorch reference
`y = x_fp32 * rsqrt(mean(x_fp32^2, dim=-1) + eps) * w_fp32` at
`atol=rtol=1e-2`, `cos>=0.9999`, and `max|out - bf16(ref)| = 0.0`.

## RoPE

`mcoplib.op.rotary_embedding(packed_qkv, accum_q_lens, accum_q_lens,
cache_lens, cos, sin, q_head_num, kv_head_num, rope_offset)` with BF16 packed
QKV passed 3/3 packed NeoX configs against the FP32 rotate-half reference:
(q=4, kv=2, head_dim=128, rope_dim=128, batch=2, cache_len=16, q_len=4;
q=8, kv=4, head_dim=128, rope_dim=128, cache_len=32, q_len=1;
q=4, kv=2, head_dim=128, rope_dim=64, cache_len=16, q_len=3). Tolerance
`atol=rtol=1e-2`, `cos>=0.999998`, `max|out - bf16(ref)| <= 3.15e-9`.

## Evidence boundary

The installed wheel reports only the short build commit `7419a0a`; the full
40-hex source commit is unknown. Results bind only to the recorded binary hash
and these inputs. Runtime MACA `3.10.1.11` versus wheel build MACA `3.9.0.31`
prints a compatibility warning. These are installed-binary observations, not
runs of the pinned `39511c53` source variants (`kernel-rmsnorm`,
`kernel-rope`), and they do not cover fused-add/residual, `fused_rope.cu`, vLLM
`_C`, interleaved RoPE, other dtypes/shapes, C550/C600U, or performance.

## Artifacts and reproduction

The verbatim evidence bundle is under
`artifacts/experiments/c500-mcoplib-rmsnorm-rope-20261218/`:
`raw-output.txt` (SHA256 `3c2880fc...08c049`), `repro.py`, and `README.md`.
The recorded observation YAML in the upstream MetaX-Knowledge bundle is
`obs-c500-mcoplib-rmsnorm-rope-20261218.yaml` (verification status complete).
