#!/usr/bin/env python3
"""Generate deterministic raw bf16 payloads for the swiglu correctness matrix.

numpy has no bf16 dtype, so inputs are stored as little-endian uint16 bf16
payload bits and both the device kernel and the numpy reference consume the
same bytes. Values are drawn as float32 and rounded to bf16 with
round-to-nearest-even; the structured corner values at the front of each
tensor exercise exact zeros, sign changes and large magnitudes.
"""

import argparse
import json
import os
import sys
import zlib

import numpy as np

WORKLOADS = [
    ("main", 8192, 4096),
    ("guard_t1", 1, 4096),
    ("guard_h7168", 512, 7168),
    ("guard_h37", 33, 37),
    ("guard_t65536", 65536, 1024),
]

CORNERS = np.array(
    [0.0, -0.0, 1e-3, -1e-3, 0.5, -0.5, 1.0, -1.0,
     2.0, -2.0, 5.0, -5.0, 8.0, -8.0, 3.14159, -3.14159],
    dtype=np.float32,
)


def f32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    """Round float32 to bf16 with RNE, returned as uint16 payload bits."""
    u = values.astype(np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> np.uint64(16)) & np.uint64(1)
    rounded = (u + np.uint64(0x7FFF) + lsb) >> np.uint64(16)
    return rounded.astype(np.uint16)


def make_case(name: str, rows: int, cols: int, out_dir: str):
    numel = rows * cols
    seed = zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    gate = np.clip(rng.standard_normal(numel, dtype=np.float32), -8.0, 8.0)
    up = np.clip(rng.standard_normal(numel, dtype=np.float32), -8.0, 8.0)
    gate[: CORNERS.size] = CORNERS
    up[: CORNERS.size] = CORNERS[::-1].copy()
    gate_bits = f32_to_bf16_bits(gate)
    up_bits = f32_to_bf16_bits(up)
    gate_path = os.path.join(out_dir, f"{name}_gate.bin")
    up_path = os.path.join(out_dir, f"{name}_up.bin")
    gate_bits.tofile(gate_path)
    up_bits.tofile(up_path)
    return {
        "name": name,
        "T": rows,
        "H": cols,
        "numel": numel,
        "seed": seed,
        "gate": gate_path,
        "up": up_path,
        "dtype": "bf16-uint16-bits",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cases", default=",".join(w[0] for w in WORKLOADS))
    args = parser.parse_args()

    wanted = [c for c in args.cases.split(",") if c]
    known = {w[0]: w for w in WORKLOADS}
    os.makedirs(args.out_dir, exist_ok=True)

    cases = []
    for name in wanted:
        if name not in known:
            print(f"unknown case {name}", file=sys.stderr)
            return 2
        _, rows, cols = known[name]
        cases.append(make_case(name, rows, cols, args.out_dir))

    manifest = {
        "convention": "little-endian uint16 bf16 payload bits, RNE from float32",
        "cases": cases,
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    with open(os.path.join(args.out_dir, "cases.tsv"), "w") as handle:
        for case in cases:
            handle.write(
                "{name}\t{T}\t{H}\t{numel}\t{gate}\t{up}\n".format(**case))
    for case in cases:
        print(f"{case['name']}: numel={case['numel']} gate={case['gate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
