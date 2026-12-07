#!/usr/bin/env python3
"""Compare runner outputs against the independent float64 reference.

Writes runs/<run_id>/correctness.json with the frozen hashes, per-workload
metrics for candidate and baseline, negative-case rejection evidence, and the
input/repeat invariants. Exits non-zero when the candidate matrix fails.
"""
import argparse
import hashlib
import json
import os
import math
import sys
from pathlib import Path

import numpy as np

ATOL = 1e-2
RTOL = 1e-2
TOLERANCE_BASIS = ("fp32 scatter-add with unspecified add order against a float64 "
                   "reference: atol=1e-2, rtol=1e-2. Freeze before candidate timing.")
NEGATIVES = ["last_wins", "idx_plus1", "no_zero"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    diff = actual - expected
    absdiff = np.abs(diff)
    denom = np.maximum(np.abs(expected), 0.0)
    max_abs = float(np.max(absdiff)) if diff.size else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(denom > 0, absdiff / denom, np.where(absdiff > 0, np.inf, 0.0))
    max_rel = float(np.max(rel)) if rel.size else 0.0
    rmse = float(math.sqrt(float(np.mean(diff * diff)))) if diff.size else 0.0
    na = float(np.linalg.norm(actual.ravel()))
    ne = float(np.linalg.norm(expected.ravel()))
    if na > 0 and ne > 0:
        cosine = float(np.dot(actual.ravel(), expected.ravel()) / (na * ne))
    else:
        cosine = 1.0 if na == ne == 0 else 0.0
    non_finite = int(np.sum(~np.isfinite(actual)))
    margin = float(np.max(absdiff / (ATOL + RTOL * np.abs(expected)))) if diff.size else 0.0
    if not math.isfinite(margin):
        margin = float("inf")
    return {
        "max_abs": max_abs,
        "max_rel": max_rel,
        "rmse": rmse,
        "cosine": cosine,
        "normalized_margin": margin,
        "non_finite": non_finite,
    }


def load_f32(path, C, D):
    return np.fromfile(path, dtype=np.float32).reshape(C, D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--candidate-file", required=True)
    ap.add_argument("--environment", required=True)
    ap.add_argument("--dispatch", required=True)
    ap.add_argument("--inputs-unchanged", required=True, choices=["0", "1"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = Path(args.data)
    run_dir = Path(args.run_dir)
    build = Path(args.build_dir)
    meta = json.loads((data / "meta.json").read_text())
    candidate_id = Path(args.candidate_file).read_text().split()[0]
    source_sha = Path(build / "source.sha256").read_text().strip()
    binary_sha = Path(build / "binary.sha256").read_text().strip()

    dispatch = {}
    dpath = Path(args.dispatch)
    if dpath.is_file():
        for line in dpath.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[0] == "DISPATCH":
                dispatch[parts[1]] = {"path": parts[2], "launches": int(parts[3])}

    env = json.loads(Path(args.environment).read_text())
    sel = env.get("selected_device") or {}
    device = {
        "visibility": sel.get("visibility", "CUDA_VISIBLE_DEVICES=" + os.environ.get("CUDA_VISIBLE_DEVICES", "0")),
        "pci_bus_id": sel.get("pci_bus_id", "unknown"),
        "runtime_pci_bus_id": None,
    }
    runtime_log = run_dir / "runtime_pci.txt"
    if runtime_log.is_file():
        tokens = runtime_log.read_text().split()
        if tokens:
            device["runtime_pci_bus_id"] = tokens[0]

    workloads = []
    baseline_workloads = []
    overall_pass = True
    for w in meta["workloads"]:
        name, C, D = w["name"], w["C"], w["D"]
        ref = np.fromfile(data / name / "ref.f64", dtype=np.float64).reshape(C, D)
        cand = load_f32(run_dir / f"out_cand_{name}.f32", C, D)
        base = load_f32(run_dir / f"out_base_{name}.f32", C, D)
        cm = metrics(cand, ref)
        bm = metrics(base, ref)
        cpass = cm["normalized_margin"] <= 1.0 and cm["non_finite"] == 0
        bpass = bm["normalized_margin"] <= 1.0 and bm["non_finite"] == 0
        entry = {"name": name, "T": w["T"], "D": D, "C": C, "pass": cpass}
        entry.update(cm)
        entry.update(dispatch.get(name, {}))
        workloads.append(entry)
        bentry = {"name": name, "pass": bpass}
        bentry.update(bm)
        baseline_workloads.append(bentry)
        if not cpass or not bpass:
            overall_pass = False
        print(f"{name}: candidate margin={cm['normalized_margin']:.6g} "
              f"max_abs={cm['max_abs']:.6g} non_finite={cm['non_finite']} "
              f"pass={cpass}; baseline margin={bm['normalized_margin']:.6g} "
              f"pass={bpass}")

    # Negative cases, judged at main scale.
    main = next(w for w in meta["workloads"] if w["name"] == "main")
    main_ref = np.fromfile(data / "main" / "ref.f64", dtype=np.float64).reshape(
        main["C"], main["D"])
    negatives = []
    for neg in NEGATIVES:
        path = run_dir / f"neg_{neg}.f32"
        if not path.is_file():
            negatives.append({"name": neg, "rejected": False,
                              "evidence": "runner output missing"})
            overall_pass = False
            continue
        out = load_f32(path, main["C"], main["D"])
        nm = metrics(out, main_ref)
        rejected = nm["normalized_margin"] > 1.0
        negatives.append({
            "name": neg,
            "rejected": bool(rejected),
            "evidence": (f"normalized_margin={nm['normalized_margin']:.6g} "
                         f"max_abs={nm['max_abs']:.6g} "
                         f"non_finite={nm['non_finite']}"),
            "normalized_margin": nm["normalized_margin"],
            "max_abs": nm["max_abs"],
        })
        if not rejected:
            overall_pass = False
        print(f"negative {neg}: rejected={rejected} "
              f"margin={nm['normalized_margin']:.6g}")

    # Invariants.
    inv_inputs = {"name": "inputs_unchanged",
                  "pass": args.inputs_unchanged == "1"}
    repeat_path = run_dir / "out_cand_main_repeat.f32"
    repeat_ok = False
    repeat_evidence = "repeat output missing"
    if repeat_path.is_file():
        a = load_f32(run_dir / "out_cand_main.f32", main["C"], main["D"])
        b = load_f32(repeat_path, main["C"], main["D"])
        rm = metrics(a, b)
        # Repeat calls must agree within the frozen tolerance (order is
        # unspecified); the comparison is tolerance-based, not bitwise.
        repeat_ok = rm["normalized_margin"] <= 1.0 and rm["non_finite"] == 0
        repeat_evidence = (f"margin={rm['normalized_margin']:.6g} "
                           f"max_abs={rm['max_abs']:.6g}")
    invariants = [
        inv_inputs,
        {"name": "repeat_calls_within_tolerance", "pass": bool(repeat_ok),
         "evidence": repeat_evidence},
    ]
    if not inv_inputs["pass"] or not repeat_ok:
        overall_pass = False

    doc = {
        "run_id": args.run_id,
        "candidate_id": candidate_id,
        "tolerance_basis": TOLERANCE_BASIS,
        "tolerances": {"atol": ATOL, "rtol": RTOL},
        "source_sha256": source_sha,
        "binary_sha256": binary_sha,
        "pass": bool(overall_pass),
        "workloads": workloads,
        "baseline_workloads": baseline_workloads,
        "negatives": negatives,
        "invariants": invariants,
        "device": device,
    }
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"correctness pass={overall_pass} -> {args.out}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
