#!/usr/bin/env python3
"""Correctness tests for the mcTlass dense GEMM template.

Runs the built binary on C500 physical GPU 5 (CUDA_VISIBLE_DEVICES=5, which
renumbers it to logical 0). Requires ``build.sh`` to have produced
``build/dense_gemm``.

Plain Python: no pytest dependency. Exit 0 means every case passed.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "build" / "dense_gemm"

POSITIVE_SHAPES = [
    ("fp16", 128, 128, 128),
    ("fp16", 160, 192, 160),
    ("fp16", 256, 256, 256),
    ("bf16", 128, 128, 128),
    ("bf16", 160, 192, 160),
    ("bf16", 256, 256, 256),
]

# Rejected before any device work; the kernel needs N%4==0 and K%8==0.
NEGATIVE_SHAPES = [
    ("fp16", 128, 134, 128),
    ("bf16", 128, 128, 132),
]


def run_case(dtype, m, n, k):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "5"
    return subprocess.run(
        [str(BINARY), dtype, str(m), str(n), str(k)],
        capture_output=True,
        text=True,
        env=env,
    )


def main():
    if not BINARY.is_file():
        print(f"missing {BINARY}; run build.sh first", file=sys.stderr)
        return 2

    failures = 0
    for dtype, m, n, k in POSITIVE_SHAPES:
        proc = run_case(dtype, m, n, k)
        ok = proc.returncode == 0 and "result=PASS" in proc.stdout
        print(f"[{'PASS' if ok else 'FAIL'}] {dtype} {m}x{n}x{k} exit={proc.returncode}")
        if not ok:
            failures += 1
            print(proc.stdout, end="")
            print(proc.stderr, end="", file=sys.stderr)

    for dtype, m, n, k in NEGATIVE_SHAPES:
        proc = run_case(dtype, m, n, k)
        documented = "N%4==0" in proc.stderr and "K%8==0" in proc.stderr
        ok = proc.returncode != 0 and documented
        print(
            f"[{'PASS' if ok else 'FAIL'}] reject {dtype} {m}x{n}x{k} "
            f"exit={proc.returncode} documented_error={documented}"
        )
        if not ok:
            failures += 1
            print(proc.stdout, end="")
            print(proc.stderr, end="", file=sys.stderr)

    total = len(POSITIVE_SHAPES) + len(NEGATIVE_SHAPES)
    print(f"tests={total} failures={failures}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
