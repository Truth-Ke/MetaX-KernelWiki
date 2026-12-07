#!/usr/bin/env python3
"""Generate deterministic FP32 inputs and the independent float64 reference.

The reference is numpy's scatter-add (np.add.at) in float64 over the exact FP32
values written to disk. It shares no helper with the device path.
"""
import argparse
import json
import math
import zlib
from pathlib import Path

import numpy as np

WORKLOADS = [
    ("main", 65536, 128, 8192),
    ("guard_t1", 1, 128, 8192),
    ("guard_dup", 65536, 64, 1),
    ("guard_sparse", 100000, 32, 100000),
    ("guard_d7", 4096, 7, 37),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    meta = {"seed": args.seed, "workloads": []}
    lines = []
    for name, T, D, C in WORKLOADS:
        wdir = outdir / name
        wdir.mkdir(parents=True, exist_ok=True)
        # Keep the largest expected partial sum O(1): values scale with the
        # average rows-per-destination, so guard_dup (T/C = 65536) does not
        # produce a 65k-term FP32 sum far above the atol/rtol band.
        scale = 1.0 / math.sqrt(max(1.0, T / float(C)))
        rng = np.random.default_rng(args.seed + zlib.crc32(name.encode()))
        src = rng.uniform(-scale, scale, size=(T, D)).astype(np.float32)
        idx = rng.integers(0, C, size=T, dtype=np.int64).astype(np.int32)
        ref = np.zeros((C, D), dtype=np.float64)
        np.add.at(ref, idx.astype(np.int64), src.astype(np.float64))
        src.tofile(wdir / "src.f32")
        idx.tofile(wdir / "idx.i32")
        ref.tofile(wdir / "ref.f64")
        meta["workloads"].append(
            {"name": name, "T": T, "D": D, "C": C, "scale": scale,
             "src_sha256": _sha(wdir / "src.f32"),
             "idx_sha256": _sha(wdir / "idx.i32"),
             "ref_sha256": _sha(wdir / "ref.f64")})
        lines.append(f"{name} {T} {D} {C}")
        print(f"generated {name}: T={T} D={D} C={C} scale={scale:.6f}")
    (outdir / "workloads.tsv").write_text("\n".join(lines) + "\n")
    (outdir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
