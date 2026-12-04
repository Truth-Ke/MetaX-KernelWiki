"""Benchmark the standalone mcoplib MoE-gate template.

The timer uses a burst of calls between one event pair so the ~10 us event
floor on this stack does not dominate. Inputs and outputs are allocated once;
only the kernel call is timed. The reference is the torch implementation from
reference.py and includes its own allocations, so the ratio is illustrative,
not a tuned-library comparison.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "build"))

from reference import biased_grouped_topk  # noqa: E402
import mcoplib_moe_gate_template as ext  # noqa: E402


def timed(fn, burst, rep, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(rep):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(burst):
            fn()
        end.record()
        torch.cuda.synchronize()
        values.append(start.elapsed_time(end) / burst)
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--topk-group", type=int, default=4)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--burst", type=int, default=32)
    parser.add_argument("--rep", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    torch.manual_seed(42)
    gating = torch.rand(args.tokens, args.experts, dtype=dtype, device="cuda")
    bias = torch.rand(args.experts, dtype=dtype, device="cuda")
    out_w = torch.zeros(args.tokens, args.topk, dtype=torch.float32, device="cuda")
    out_idx = torch.zeros(args.tokens, args.topk, dtype=torch.int32, device="cuda")

    def op():
        ext.fused_moe_gate_deepseek(
            gating, bias, out_w, out_idx, args.topk, True, args.groups,
            args.topk_group, None, args.scale, 0,
        )

    def ref():
        return biased_grouped_topk(
            gating, bias, args.topk, True, args.groups, args.topk_group, args.scale
        )

    op()
    torch.cuda.synchronize()
    ref_w, ref_idx = ref()
    assert torch.equal(out_idx.sort(dim=1).values, ref_idx.sort(dim=1).values)
    torch.testing.assert_close(
        out_w.sort(dim=1).values, ref_w.sort(dim=1).values, atol=1e-3, rtol=1e-3
    )

    op_stats = timed(op, args.burst, args.rep, args.warmup)
    aa_stats = timed(op, args.burst, args.rep, args.warmup)
    ref_stats = timed(ref, args.burst, args.rep, args.warmup)

    result = {
        "operator": "fused_moe_gate_deepseek",
        "shape": {
            "tokens": args.tokens,
            "experts": args.experts,
            "topk": args.topk,
            "num_expert_group": args.groups,
            "topk_group": args.topk_group,
        },
        "dtype": args.dtype,
        "scale": args.scale,
        "burst": args.burst,
        "rep": args.rep,
        "op": op_stats,
        "aa": aa_stats,
        "reference": ref_stats,
        "speedup_median": ref_stats["median_ms"] / op_stats["median_ms"],
        "device": torch.cuda.get_device_name(0),
        "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
