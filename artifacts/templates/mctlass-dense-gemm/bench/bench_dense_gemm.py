#!/usr/bin/env python3
"""Benchmark the mcTlass dense GEMM template on the caller's logical GPU 0.

Runs FP16 and BF16 at 4096x4096x4096 with 100 timed iterations (5 warm-up
calls inside the binary) and writes a JSON report to stdout; ``--json PATH``
also writes it to a file. Progress goes to stderr, so stdout stays valid JSON.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "build" / "dense_gemm"

M, N, K = 4096, 4096, 4096
BENCH_ITERS = 100
DTYPES = ("fp16", "bf16")

BENCH_RE = re.compile(r"bench_iters=(\d+) bench_total_ms=([0-9.]+) bench_ms=([0-9.]+) gflops=([0-9.]+)")


def run_bench(dtype):
    proc = subprocess.run(
        [str(BINARY), dtype, str(M), str(N), str(K), str(BENCH_ITERS)],
        capture_output=True,
        text=True,
    )
    match = BENCH_RE.search(proc.stdout)
    if proc.returncode != 0 or match is None:
        raise RuntimeError(
            f"{dtype} benchmark failed (exit {proc.returncode})\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return {
        "bench_iters": int(match.group(1)),
        "bench_total_ms": float(match.group(2)),
        "bench_ms": float(match.group(3)),
        "gflops": float(match.group(4)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="also write the report to this path")
    args = parser.parse_args()

    if not BINARY.is_file():
        print(f"missing {BINARY}; run build.sh first", file=sys.stderr)
        return 2

    results = {}
    for dtype in DTYPES:
        print(f"bench {dtype} {M}x{N}x{K} iters={BENCH_ITERS}", file=sys.stderr)
        results[dtype] = run_bench(dtype)

    report = {
        "chip": "c500",
        "device": "logical 0",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "maca_visible_devices": os.environ.get("MACA_VISIBLE_DEVICES"),
        "shape": {"M": M, "N": N, "K": K},
        "bench_iters": BENCH_ITERS,
        "warmup_iters": 5,
        "results": results,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
