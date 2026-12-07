#!/usr/bin/env python3
"""Independent numpy float64 reference for swiglu-bf16.

Compares the raw uint16 bf16 payloads written by the kernel runner against a
float64 implementation of
    y = silu(float(gate)) * float(up),  silu(x) = x / (1 + exp(-x))
using the frozen tolerances. The gate metric is the normalized margin
max |actual - expected| / (atol + rtol * |expected|); a case passes when the
margin is <= 1 and the output has no non-finite values. Negative kernels must
exceed the tolerance (margin > 1) to be rejected.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

CHUNK_ELEMS = 1 << 22


def iter_bits(path: str, chunk: int = CHUNK_ELEMS):
    with open(path, "rb") as handle:
        while True:
            raw = handle.read(chunk * 2)
            if not raw:
                return
            yield np.frombuffer(raw, dtype=np.uint16)


def unpack(bits: np.ndarray) -> np.ndarray:
    """bf16 payload bits -> exact float64 values."""
    return ((bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
            .astype(np.float64))


class Accum:
    def __init__(self):
        self.n = 0
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.max_margin = 0.0
        self.sse = 0.0
        self.dot = 0.0
        self.sum_a2 = 0.0
        self.sum_r2 = 0.0
        self.non_finite = 0

    def add(self, actual: np.ndarray, expected: np.ndarray, atol: float,
            rtol: float):
        self.n += actual.size
        diff = np.abs(actual - expected)
        finite_a = np.isfinite(actual)
        finite_e = np.isfinite(expected)
        self.non_finite += int(actual.size - np.count_nonzero(finite_a))
        self.non_finite += int(actual.size - np.count_nonzero(finite_e))
        use = finite_a & finite_e
        if not np.any(use):
            return
        diff = diff[use]
        expected = expected[use]
        actual = actual[use]
        self.max_abs = max(self.max_abs, float(diff.max()))
        margin = diff / (atol + rtol * np.abs(expected))
        self.max_margin = max(self.max_margin, float(margin.max()))
        rel_mask = np.abs(expected) > 1e-3
        if np.any(rel_mask):
            self.max_rel = max(
                self.max_rel, float((diff[rel_mask] / np.abs(expected[rel_mask])).max()))
        self.sse += float(np.dot(diff, diff))
        self.dot += float(np.dot(actual, expected))
        self.sum_a2 += float(np.dot(actual, actual))
        self.sum_r2 += float(np.dot(expected, expected))

    def result(self) -> dict:
        rmse = math.sqrt(self.sse / self.n) if self.n else 0.0
        if self.sum_a2 > 0.0 and self.sum_r2 > 0.0:
            cosine = self.dot / math.sqrt(self.sum_a2 * self.sum_r2)
        else:
            cosine = 0.0
        return {
            "max_abs": self.max_abs,
            "max_rel": self.max_rel,
            "rmse": rmse,
            "cosine": cosine,
            "normalized_margin": self.max_margin,
            "non_finite": self.non_finite,
            "elements": self.n,
        }


def compare(gate_path: str, up_path: str, pred_paths: dict, atol: float,
            rtol: float) -> dict:
    accums = {name: Accum() for name in pred_paths}
    gate_iter = iter_bits(gate_path)
    up_iter = iter_bits(up_path)
    pred_iters = {name: iter_bits(path) for name, path in pred_paths.items()}
    for g_bits in gate_iter:
        u_bits = next(up_iter)
        gate = unpack(g_bits)
        up = unpack(u_bits)
        expected = gate / (1.0 + np.exp(-gate)) * up
        for name, it in pred_iters.items():
            p_bits = next(it)
            accums[name].add(unpack(p_bits), expected, atol, rtol)
    return {name: acc.result() for name, acc in accums.items()}


def read_tsv(path: str):
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            name, t, h, numel, gate, up = line.split("\t")
            rows.append({"name": name, "T": int(t), "H": int(h),
                         "numel": int(numel), "gate": gate, "up": up})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--candidate-variant", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--binary-sha256", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--atol", type=float, default=0.01)
    parser.add_argument("--rtol", type=float, default=0.01)
    parser.add_argument("--tolerance-basis", required=True)
    parser.add_argument("--negatives", default="neg_sigmoid,neg_mul,neg_swap")
    args = parser.parse_args()

    cases = read_tsv(os.path.join(args.data_dir, "cases.tsv"))
    neg_names = [n for n in args.negatives.split(",") if n]
    report = {}
    workloads = []
    baseline_workloads = []
    negatives = []
    overall_pass = True
    invariant_inputs = True
    invariant_repeat = True
    saw_candidate_repeat = False

    for case in cases:
        name = case["name"]
        report_path = os.path.join(args.pred_dir, f"{name}_report.json")
        with open(report_path) as handle:
            run_report = json.load(handle)
        report[name] = run_report

        variants = {args.candidate_variant: os.path.join(
            args.pred_dir, f"{name}_{args.candidate_variant}.bin")}
        if "baseline" not in variants:
            variants["baseline"] = os.path.join(
                args.pred_dir, f"{name}_baseline.bin")
        if name == "main":
            for neg in neg_names:
                path = os.path.join(args.pred_dir, f"{name}_{neg}.bin")
                if os.path.exists(path):
                    variants[neg] = path
        metrics = compare(case["gate"], case["up"], variants, args.atol,
                          args.rtol)

        cand = metrics[args.candidate_variant]
        cand_pass = (cand["normalized_margin"] <= 1.0
                     and cand["non_finite"] == 0)
        workloads.append({
            "name": name,
            "pass": cand_pass,
            "max_abs": cand["max_abs"],
            "max_rel": cand["max_rel"],
            "rmse": cand["rmse"],
            "cosine": cand["cosine"],
            "normalized_margin": cand["normalized_margin"],
            "non_finite": cand["non_finite"],
            "elements": cand["elements"],
        })
        if not cand_pass:
            overall_pass = False

        if "baseline" in metrics:
            base = metrics["baseline"]
            base_pass = (base["normalized_margin"] <= 1.0
                         and base["non_finite"] == 0)
            baseline_workloads.append({
                "name": name,
                "pass": base_pass,
                "max_abs": base["max_abs"],
                "max_rel": base["max_rel"],
                "rmse": base["rmse"],
                "cosine": base["cosine"],
                "normalized_margin": base["normalized_margin"],
                "non_finite": base["non_finite"],
                "elements": base["elements"],
            })
            if not base_pass:
                overall_pass = False

        if name == "main":
            for neg in neg_names:
                if neg not in metrics:
                    negatives.append({"name": neg, "rejected": False,
                                      "evidence": "missing negative output"})
                    overall_pass = False
                    continue
                m = metrics[neg]
                rejected = m["normalized_margin"] > 1.0
                negatives.append({
                    "name": neg,
                    "rejected": rejected,
                    "evidence": ("normalized_margin=%.3f max_abs=%.6g "
                                 "non_finite=%d"
                                 % (m["normalized_margin"], m["max_abs"],
                                    m["non_finite"])),
                })
                if not rejected:
                    overall_pass = False

        for variant_name, variant_report in run_report["variants"].items():
            is_checked = (variant_name in (args.candidate_variant, "baseline"))
            if not variant_report.get("inputs_unchanged", False):
                invariant_inputs = False
            if is_checked:
                saw_candidate_repeat = True
                if not variant_report.get("repeat_equal", False):
                    invariant_repeat = False

    if not invariant_inputs:
        overall_pass = False
    if saw_candidate_repeat and not invariant_repeat:
        overall_pass = False

    with open(args.probe) as handle:
        probe = json.load(handle)
    selected = probe.get("selected_device") or {}
    device = {
        "visibility": selected.get("visibility", "CUDA_VISIBLE_DEVICES=" + os.environ.get("CUDA_VISIBLE_DEVICES", "0")),
        "pci_bus_id": selected.get("pci_bus_id", "unknown"),
        "runtime": next(iter(report.values()))["device"] if report else {},
    }

    payload = {
        "run_id": args.run_id,
        "candidate_id": args.candidate_id,
        "candidate_variant": args.candidate_variant,
        "tolerance_basis": args.tolerance_basis,
        "source_sha256": args.source_sha256,
        "binary_sha256": args.binary_sha256,
        "pass": overall_pass,
        "workloads": workloads,
        "baseline_workloads": baseline_workloads,
        "negatives": negatives,
        "invariants": [
            {"name": "inputs_unchanged", "pass": invariant_inputs},
            {"name": "repeat_calls_bit_equal", "pass":
             invariant_repeat if saw_candidate_repeat else False},
        ],
        "device": device,
        "tolerances": {"atol": args.atol, "rtol": args.rtol},
        "reference": "independent numpy float64 silu(gate)*up over the same "
                     "uint16 bf16 payloads; bf16 RNE only in input generation",
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print(json.dumps({"pass": overall_pass,
                      "workloads": [{w["name"]: round(w["normalized_margin"], 4)}
                                    for w in workloads],
                      "negatives": {n["name"]: n["rejected"]
                                    for n in negatives}}))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
