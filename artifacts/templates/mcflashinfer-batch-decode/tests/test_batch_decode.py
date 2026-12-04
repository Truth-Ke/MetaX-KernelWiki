#!/usr/bin/env python3
"""Correctness and negative tests for the fixed-config paged decode template.

Run from anywhere:
    CUDA_VISIBLE_DEVICES=6 python3 tests/test_batch_decode.py

Positive case: compare the extension output with reference.py.
Default negative case: K/V caches with different strides are rejected by the
binding's host-side TORCH_CHECK ("k/v strides must be identical"), fast and
without poisoning the device context.
Optional negative case (``--gpu-fault``): an INT32_MAX page id must fault with
a MACA illegal-address error. It runs in a subprocess because the GPU fault
disables the runtime for the rest of that process. It takes roughly 45 s on
C500, so it is not part of the default run.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path

# Default to the C500 used to validate this template; an explicit value wins.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402  (must come after CUDA_VISIBLE_DEVICES)

from reference import BatchDecodeConfig, build_inputs, reference_decode  # noqa: E402
from runtime import (  # noqa: E402
    allocate_workspaces,
    load_op,
    plan_decode,
    run_decode,
)

# bf16 output with O(1) values: one ulp near 1.0 is 2^-7 = 0.0078125, so 0.01
# covers output rounding plus FP32 accumulation-order differences.
OUT_ATOL = 0.01
# The kernel returns base-2 lse; after scaling by ln(2) it should match the
# natural-log reference closely.
LSE_ATOL = 0.01
NEGATIVE_ENV = "MCFLASHINFER_TEMPLATE_NEGATIVE_CHILD"


def positive_case() -> dict:
    cfg = BatchDecodeConfig()
    device = "cuda"
    inputs = build_inputs(cfg, device=device)
    op = load_op()
    workspaces = allocate_workspaces(device)
    plan = plan_decode(op, inputs, cfg, workspaces)

    out = torch.empty_like(inputs["q"])
    lse = torch.empty(
        (cfg.batch_size, cfg.num_qo_heads), dtype=torch.float32, device=device
    )
    run_decode(op, inputs, cfg, plan, workspaces, out=out, lse=lse)
    torch.cuda.synchronize()

    ref, ref_lse = reference_decode(
        inputs["q"],
        inputs["k_cache"],
        inputs["v_cache"],
        inputs["kv_indptr"],
        inputs["kv_indices"],
        inputs["kv_last_page_len"],
        inputs["sm_scale"],
        cfg.page_size,
    )
    diff = (out.float() - ref.float()).abs()
    lse_diff = (lse * math.log(2.0) - ref_lse).abs()
    result = {
        "shape": {
            "batch": cfg.batch_size,
            "qo_heads": cfg.num_qo_heads,
            "kv_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
            "page_size": cfg.page_size,
            "seq_lens": list(cfg.seq_lens),
            "dtype": str(cfg.dtype),
        },
        "device": torch.cuda.get_device_name(0),
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "lse_max_abs": lse_diff.max().item(),
        "has_nan": bool(torch.isnan(out).any().item()),
        "has_inf": bool(torch.isinf(out).any().item()),
    }

    assert not result["has_nan"], "kernel output contains NaN"
    assert not result["has_inf"], "kernel output contains Inf"
    assert result["max_abs"] <= OUT_ATOL, (
        f"max_abs {result['max_abs']:.6g} exceeds {OUT_ATOL}"
    )
    assert result["lse_max_abs"] <= LSE_ATOL, (
        f"lse max_abs {result['lse_max_abs']:.6g} exceeds {LSE_ATOL}"
    )
    return result


def host_rejection_case() -> dict:
    """K/V views with different strides must be rejected before launch."""
    cfg = BatchDecodeConfig()
    inputs = build_inputs(cfg, device="cuda")
    num_pages, page_size, num_kv_heads, head_dim = inputs["k_cache"].shape
    # Same logical shape, different physical strides.
    wide = torch.randn(
        (num_pages, page_size, num_kv_heads, 2 * head_dim),
        dtype=torch.float32,
        device="cuda",
    ).to(cfg.dtype)
    inputs = dict(inputs)
    inputs["v_cache"] = wide[..., :head_dim]
    assert inputs["v_cache"].shape == inputs["k_cache"].shape
    assert inputs["v_cache"].stride() != inputs["k_cache"].stride()

    op = load_op()
    workspaces = allocate_workspaces("cuda")
    plan = plan_decode(op, inputs, cfg, workspaces)
    try:
        run_decode(op, inputs, cfg, plan, workspaces)
    except RuntimeError as exc:
        message = str(exc)
        assert "k/v strides must be identical" in message, message
        return {"input": "v_cache with non-matching strides", "error": message}
    raise AssertionError("mismatched K/V strides were not rejected")


def gpu_fault_case() -> dict:
    """Subprocess: an extreme page id must fault, not silently compute."""
    env = dict(os.environ)
    env[NEGATIVE_ENV] = "1"
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = proc.stdout + proc.stderr
    matched = re.search(
        r"illegal memory access|AcceleratorError|RuntimeError|mcErrorIllegalAddress",
        output,
        flags=re.IGNORECASE,
    )
    assert proc.returncode != 0, (
        "invalid page id unexpectedly completed; negative control is not effective"
    )
    assert matched, f"child failed without a recognized GPU error:\n{output[-2000:]}"
    error_line = next(
        (line for line in output.splitlines() if matched.group(0).lower() in line.lower()),
        matched.group(0),
    )
    return {
        "input": "kv_indices[0] = INT32_MAX",
        "returncode": proc.returncode,
        "error": error_line.strip(),
    }


def negative_child() -> None:
    cfg = BatchDecodeConfig()
    inputs = build_inputs(cfg, device="cuda")
    # Largest int32 page id: far outside the allocated page table, so the
    # gather address is unmapped and MACA reports an illegal address.
    inputs["kv_indices"][0] = torch.iinfo(torch.int32).max
    op = load_op()
    workspaces = allocate_workspaces("cuda")
    plan = plan_decode(op, inputs, cfg, workspaces)
    run_decode(op, inputs, cfg, plan, workspaces)
    torch.cuda.synchronize()


def main() -> int:
    if os.environ.get(NEGATIVE_ENV) == "1":
        negative_child()
        return 0

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpu-fault",
        action="store_true",
        help="also run the invalid-page-id GPU fault control (~45 s)",
    )
    args = parser.parse_args()

    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    positive = positive_case()
    print(
        "positive: max_abs={max_abs:.6g} mean_abs={mean_abs:.6g} "
        "lse_max_abs={lse_max_abs:.6g} nan={has_nan} inf={has_inf}".format(**positive)
    )
    print(f"positive shape: {positive['shape']}")
    host = host_rejection_case()
    print(f"negative(host): {host['error']}")
    if args.gpu_fault:
        fault = gpu_fault_case()
        print(f"negative(gpu): {fault['error']} (exit {fault['returncode']})")
    print("PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
