#!/usr/bin/env python3
"""Run a compile/benchmark command and preserve its full evidence bundle.

Example:
    collect-compile-artifacts.py --name mctlass-gemm-512 \
      --cmd "bash artifacts/examples/mctlass/gemm_512/run.sh" \
      --artifact-root artifacts/compile
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import write_if_changed  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--artifact-root", default="artifacts/compile")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    out = WIKI_ROOT / args.artifact_root / args.name
    out.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now().isoformat(timespec="seconds")
    proc = subprocess.run(args.cmd, shell=True, capture_output=True, text=True,
                          timeout=args.timeout, cwd=str(WIKI_ROOT))
    finished = dt.datetime.now().isoformat(timespec="seconds")
    (out / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (out / "stderr.txt").write_text(proc.stderr, encoding="utf-8")
    env = {
        "MACA_PATH": os.environ.get("MACA_PATH", ""),
        "PATH": os.environ.get("PATH", ""),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
    }
    meta = (
        f"name: {args.name}\n"
        f"command: {args.cmd!r}\n"
        f"started_at: '{started}'\n"
        f"finished_at: '{finished}'\n"
        f"exit_code: {proc.returncode}\n"
        "environment:\n"
        + "".join(f"  {k}: {v!r}\n" for k, v in env.items())
    )
    write_if_changed(out / "meta.yaml", meta)
    print(f"exit={proc.returncode} artifacts={out}")
    sys.exit(0 if proc.returncode == 0 else 1)


if __name__ == "__main__":
    main()
