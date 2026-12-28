#!/usr/bin/env python3
"""Repro: MetaX C500 installed mcoplib BF16 RMSNorm / RoPE vs FP32 PyTorch reference.

Run inside a MACA container with the tested packages, one visible GPU, no file writes:

  CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 python3 - < repro.py

Deterministic: seed=20261218, BF16 inputs/weights, FP32 reference math.
Tolerance per case: torch.allclose(out.float(), ref_fp32, atol=1e-2, rtol=1e-2)
and cosine similarity >= 0.9999; output matches BF16-rounded reference within 1e-2.
No timing/benchmark is performed.
"""

import hashlib
import json
import os
import sys

import torch
import torch.nn.functional as F
import mcoplib
import mcoplib.op as mop

SEED = 20261218
EPS_RMS = 1e-6
ATOL = 1e-2
RTOL = 1e-2
COS_MIN = 0.9999


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reset_seed():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def compare(out_bf16, ref_fp32):
    of = out_bf16.float()
    ref_bf16 = ref_fp32.to(torch.bfloat16)
    diff = (of - ref_fp32).abs()
    denom = ref_fp32.abs().clamp_min(1e-3)
    cos = F.cosine_similarity(of.flatten(), ref_fp32.flatten(), dim=0).item()
    max_abs_bf16 = (of - ref_bf16.float()).abs().max().item()
    allclose_tol = bool(torch.allclose(of, ref_fp32, atol=ATOL, rtol=RTOL))
    passed = allclose_tol and cos >= COS_MIN and max_abs_bf16 <= ATOL
    return {
        "max_abs_vs_fp32_ref": diff.max().item(),
        "mean_abs_vs_fp32_ref": diff.mean().item(),
        "max_rel_vs_fp32_ref_floor1e-3": (diff / denom).max().item(),
        "max_abs_vs_bf16_ref": max_abs_bf16,
        "cos_sim_vs_fp32_ref": cos,
        "strict_equal_out_vs_bf16_ref": bool(torch.equal(out_bf16, ref_bf16)),
        "allclose_vs_fp32_ref": allclose_tol,
        "passed": passed,
    }


def rms_norm_reference_fp32(x, w, eps):
    xf = x.float()
    wf = w.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * wf


def build_rope_table(rows, rope_dim, head_dim, device):
    """Same table convention as mcoplib unit_test/test_op_rotary_embedding.py."""
    half = rope_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / head_dim))
    pos = torch.arange(rows, dtype=torch.float32)
    angles = pos.unsqueeze(1) * inv_freq.unsqueeze(0)
    cos = torch.zeros(rows, rope_dim, dtype=torch.float32)
    sin = torch.zeros(rows, rope_dim, dtype=torch.float32)
    cos[:, :half] = torch.cos(angles)
    sin[:, :half] = torch.sin(angles)
    return cos.to(device).contiguous(), sin.to(device).contiguous()


def rotary_reference_fp32(packed_qkv, accum_q_lens, cache_lens, cos, sin, rope_offset):
    """NeoX rotate-half reference; returns FP32 result before BF16 rounding."""
    num_tokens = packed_qkv.shape[0]
    rope_dim = cos.size(-1)
    half = rope_dim // 2
    out = packed_qkv.clone().float()
    accum = accum_q_lens.to(device=packed_qkv.device)
    cache = cache_lens.to(device=packed_qkv.device)
    slice_idx = torch.arange(num_tokens, device=packed_qkv.device, dtype=accum.dtype)
    bins = torch.searchsorted(accum, slice_idx, right=True) - 1
    cache_idx = (cache[bins] + (slice_idx - accum[bins])).long()
    c = cos[cache_idx][:, :half].unsqueeze(1)
    s = sin[cache_idx][:, :half].unsqueeze(1)
    x = out[:, :, rope_offset:rope_offset + half].clone()
    y = out[:, :, rope_offset + half:rope_offset + rope_dim].clone()
    out[:, :, rope_offset:rope_offset + half] = x * c - y * s
    out[:, :, rope_offset + half:rope_offset + rope_dim] = y * c + x * s
    return out


def main():
    assert torch.cuda.is_available(), "CUDA/MACA device not available"
    assert torch.cuda.device_count() == 1, "expected exactly one visible GPU"
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "MACA_VISIBLE_DEVICES": os.environ.get("MACA_VISIBLE_DEVICES"),
        "mcoplib_file": mcoplib.__file__,
        "op_module_file": getattr(mop, "__file__", None),
        "seed": SEED,
    }
    try:
        import importlib.metadata as md
        env["mcoplib_dist"] = md.version("mcoplib")
        env["torch_dist"] = md.version("torch")
    except Exception as exc:  # pragma: no cover
        env["dist_error"] = f"{type(exc).__name__}: {exc}"
    op_path = getattr(mop, "__file__", None)
    if op_path and os.path.isfile(op_path):
        env["op_binary_sha256"] = sha256_file(op_path)
    print("ENV " + json.dumps(env, sort_keys=True))

    all_passed = True

    # ---- Case 1: mcoplib.op.rms_norm BF16 vs FP32 reference ----
    # Signature: rms_norm(out, input, weight, eps, after_res, residual, rms_div).
    # rms_div=False is the textbook RMSNorm convention (matches pinned
    # unit_test/test_reshape_and_cache_new.py call and this run's FP32 reference).
    reset_seed()
    rms_shapes = [(1, 4096), (4, 4096), (3, 3584)]
    for shape in rms_shapes:
        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(shape[-1], dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x)
        mop.rms_norm(out, x, w, EPS_RMS, None, None, False)
        torch.cuda.synchronize()
        ref_fp32 = rms_norm_reference_fp32(x, w, EPS_RMS)
        rec = {
            "op": "mcoplib.op.rms_norm",
            "shape": list(shape),
            "input_dtype": str(x.dtype),
            "weight_dtype": str(w.dtype),
            "out_dtype": str(out.dtype),
            "eps": EPS_RMS,
            "rms_div": False,
        }
        rec.update(compare(out, ref_fp32))
        all_passed = all_passed and rec["passed"]
        print("RMSNORM_CASE " + json.dumps(rec, sort_keys=True))

    # ---- Case 2: mcoplib.op.rotary_embedding BF16 vs FP32 reference ----
    # In-place NeoX RoPE on packed [tokens, q+kv heads, head_dim] BF16 tensor.
    rope_cases = [
        dict(q=4, kv=2, head_dim=128, rope_dim=128, rope_offset=0, batch=2, cache_len=16, q_len=4),
        dict(q=8, kv=4, head_dim=128, rope_dim=128, rope_offset=0, batch=2, cache_len=32, q_len=1),
        dict(q=4, kv=2, head_dim=128, rope_dim=64, rope_offset=0, batch=2, cache_len=16, q_len=3),
    ]
    for c in rope_cases:
        reset_seed()
        total_heads = c["q"] + c["kv"]
        num_tokens = c["batch"] * c["q_len"]
        packed = (torch.randn(num_tokens, total_heads, c["head_dim"], dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()
        accum = torch.arange(0, (c["batch"] + 1) * c["q_len"], c["q_len"], dtype=torch.int32, device="cuda")
        cache_lens = torch.full((c["batch"],), c["cache_len"], dtype=torch.int32, device="cuda")
        cos, sin = build_rope_table(c["cache_len"] + c["q_len"], c["rope_dim"], c["head_dim"], "cuda")
        ref_fp32 = rotary_reference_fp32(packed.clone(), accum, cache_lens, cos, sin, c["rope_offset"])
        work = packed.clone()
        mop.rotary_embedding(work, accum, accum, cache_lens, cos, sin, c["q"], c["kv"], c["rope_offset"])
        torch.cuda.synchronize()
        rec = {
            "op": "mcoplib.op.rotary_embedding",
            "config": c,
            "packed_shape": list(work.shape),
            "dtype": str(work.dtype),
        }
        rec.update(compare(work, ref_fp32))
        all_passed = all_passed and rec["passed"]
        print("ROPE_CASE " + json.dumps(rec, sort_keys=True))

    print("SUMMARY " + json.dumps({"all_passed": all_passed, "atol": ATOL, "rtol": RTOL, "cos_min": COS_MIN, "seed": SEED}, sort_keys=True))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
