#!/usr/bin/env python3
"""Event-timed benchmark for the fixed-config paged decode template.

Protocol: 10 untimed warm-up runs, then 20 repetitions of a 32-run burst.
Each repetition times the same burst twice (A and A/A) so run-to-run noise is
visible. Plan is executed once before timing and excluded. JSON goes to
stdout; a human summary goes to stderr. ``--json PATH`` also writes the file.

Run:
    CUDA_VISIBLE_DEVICES=6 python3 bench/bench_batch_decode.py
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402  (must come after CUDA_VISIBLE_DEVICES)

from reference import BatchDecodeConfig, build_inputs, reference_decode  # noqa: E402
from runtime import (  # noqa: E402
    allocate_workspaces,
    load_op,
    plan_decode,
    run_args,
)


def time_burst(op, args: tuple, runs: int, start, end) -> float:
    """Milliseconds per run for one burst on the current stream."""
    start.record()
    for _ in range(runs):
        op.run(*args)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / runs


def summarize(samples):
    return {
        "median": statistics.median(samples),
        "mean": statistics.fmean(samples),
        "min": min(samples),
        "max": max(samples),
        "samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--burst", type=int, default=32)
    parser.add_argument("--rep", type=int, default=20)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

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
    call_args = run_args(inputs, cfg, plan, workspaces, out, lse)

    # One correctness run before timing, so a broken kernel is not benchmarked.
    op.run(*call_args)
    torch.cuda.synchronize()
    ref, _ = reference_decode(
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

    for _ in range(args.warmup):
        op.run(*call_args)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    a_ms, aa_ms = [], []
    for _ in range(args.rep):
        a_ms.append(time_burst(op, call_args, args.burst, start, end))
        aa_ms.append(time_burst(op, call_args, args.burst, start, end))

    a_stats = summarize(a_ms)
    aa_stats = summarize(aa_ms)
    result = {
        "module": "mcflashinfer_batch_decode_template",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "torch_version": torch.__version__,
        "shape": {
            "batch": cfg.batch_size,
            "qo_heads": cfg.num_qo_heads,
            "kv_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
            "page_size": cfg.page_size,
            "seq_lens": list(cfg.seq_lens),
            "dtype": str(cfg.dtype),
            "kv_layout": "NHD",
        },
        "sm_scale": cfg.sm_scale,
        "protocol": {"warmup": args.warmup, "burst": args.burst, "rep": args.rep},
        "correctness": {
            "max_abs": diff.max().item(),
            "mean_abs": diff.mean().item(),
            "has_nan": bool(torch.isnan(out).any().item()),
        },
        "timing_ms_per_run": {
            "A": a_stats,
            "AA": aa_stats,
            "aa_delta_median_pct": 100.0
            * (aa_stats["median"] - a_stats["median"])
            / a_stats["median"],
        },
    }

    text = json.dumps(result, indent=2)
    print(text)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")

    print(
        "device={device} shape=B{batch}/Hq{qo_heads}/Hkv{kv_heads}/D{head_dim}"
        "/P{page_size} A median={amed:.6f} ms min={amin:.6f} max={amax:.6f} | "
        "A/A median={aamed:.6f} ms delta={delta:+.2f}% | max_abs={maxabs:.6g}".format(
            device=result["device"],
            amed=a_stats["median"],
            amin=a_stats["min"],
            amax=a_stats["max"],
            aamed=aa_stats["median"],
            delta=result["timing_ms_per_run"]["aa_delta_median_pct"],
            maxabs=result["correctness"]["max_abs"],
            **result["shape"],
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
