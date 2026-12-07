#!/usr/bin/env python3
"""Assemble runs/<run_id>/benchmark.json from the runner's raw ABBA results.

Enforces the frozen contract before writing: every workload valid, measured
A/A at or below its declared threshold, every window at or above the frozen
floor, both timed-region XCORE samples in the boost class and within 10%.
Appends the formal rows to benchmark.csv when asked.
"""

import argparse
import json
import os
import sys

CLOCK_SPREAD_LIMIT_PCT = 10.0


def read_tsv(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            name, numel, aa, floor = line.split("\t")
            rows.append({"name": name, "numel": int(numel),
                         "aa": float(aa), "floor": float(floor)})
    return rows


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def read_clock(path):
    with open(path) as handle:
        snapshot = json.load(handle)
    device = snapshot.get("selected_device")
    if not isinstance(device, dict) or "xcore_mhz" not in device:
        raise SystemExit(f"{path}: no selected_device xcore_mhz")
    return snapshot, float(device["xcore_mhz"]), device


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--binary-sha256", required=True)
    parser.add_argument("--correctness-run", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--workloads-tsv", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()

    with open(args.probe) as handle:
        probe = json.load(handle)
    selected = probe.get("selected_device") or {}
    visibility = selected.get("visibility", "CUDA_VISIBLE_DEVICES=" + os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    pci_bus_id = selected.get("pci_bus_id", "unknown")

    workloads = []
    csv_rows = []
    clock_snapshots = {}
    problems = []

    for spec in read_tsv(args.workloads_tsv):
        name = spec["name"]
        raw_path = os.path.join(args.raw_dir, f"raw_{name}.json")
        if not os.path.exists(raw_path):
            problems.append(f"{name}: missing {raw_path}")
            continue
        with open(raw_path) as handle:
            raw = json.load(handle)
        if raw.get("case") != name:
            problems.append(f"{name}: raw case name mismatch")
        if raw.get("valid") is not True:
            problems.append(f"{name}: runner marked the window invalid")
        if int(raw.get("burst", 0)) < 1:
            problems.append(f"{name}: missing shared burst")
        if float(raw.get("aa_measured_pct", 999.0)) > spec["aa"]:
            problems.append(
                f"{name}: measured A/A {raw.get('aa_measured_pct')} exceeds "
                f"declared {spec['aa']}")
        if int(raw.get("burst", 0)) < max(int(raw.get("burst_candidate_min", 0)),
                                         int(raw.get("burst_baseline_min", 0))):
            problems.append(f"{name}: shared burst below a per-arm minimum")

        for key in ("samples", "baseline_samples", "window_ms",
                    "baseline_window_ms"):
            values = raw.get(key)
            if not isinstance(values, list) or not values:
                problems.append(f"{name}: missing {key}")
                continue
            if not all(isinstance(v, (int, float)) and v > 0 for v in values):
                problems.append(f"{name}: {key} has non-positive values")
            elif key.endswith("window_ms") and min(values) < spec["floor"]:
                problems.append(
                    f"{name}: {key} window {min(values):.4f} ms below floor "
                    f"{spec['floor']} ms")

        before_path = os.path.join(args.raw_dir, f"clock_before_{name}.json")
        after_path = os.path.join(args.raw_dir, f"clock_after_{name}.json")
        if not os.path.exists(before_path) or not os.path.exists(after_path):
            problems.append(f"{name}: missing clock snapshots")
            continue
        before_snapshot, before_mhz, before_device = read_clock(before_path)
        after_snapshot, after_mhz, after_device = read_clock(after_path)
        clock_snapshots[name] = {
            "before": before_snapshot,
            "after": after_snapshot,
        }
        spread = abs(after_mhz - before_mhz) / max(before_mhz, after_mhz) * 100.0
        if before_mhz < 900 or after_mhz < 900:
            problems.append(
                f"{name}: clock not in boost ({before_mhz} -> {after_mhz} MHz)")
        if spread > CLOCK_SPREAD_LIMIT_PCT:
            problems.append(
                f"{name}: clock spread {spread:.2f}% exceeds "
                f"{CLOCK_SPREAD_LIMIT_PCT:.0f}%")

        samples = [float(v) for v in raw["samples"]]
        baseline_samples = [float(v) for v in raw["baseline_samples"]]
        med = median(samples)
        base_med = median(baseline_samples)
        speedup = base_med / med
        workloads.append({
            "name": name,
            "median_ms": med,
            "min_ms": min(samples),
            "max_ms": max(samples),
            "samples": samples,
            "baseline_median_ms": base_med,
            "baseline_min_ms": min(baseline_samples),
            "baseline_max_ms": max(baseline_samples),
            "baseline_samples": baseline_samples,
            "aa_measured_pct": float(raw["aa_measured_pct"]),
            "aa_threshold_pct": spec["aa"],
            "speedup": speedup,
            "burst": int(raw["burst"]),
            "burst_candidate_min": int(raw["burst_candidate_min"]),
            "burst_baseline_min": int(raw["burst_baseline_min"]),
            "kernel_launches_per_call": {"candidate": 1, "baseline": 1},
            "clock_before_mhz": before_mhz,
            "clock_after_mhz": after_mhz,
            "clock_spread_pct": spread,
            "window_ms": [float(v) for v in raw["window_ms"]],
            "baseline_window_ms": [float(v) for v in raw["baseline_window_ms"]],
            "candidate_variant": raw.get("variant"),
            "baseline_variant": raw.get("baseline_variant"),
            "groups": raw.get("groups"),
            "attempts": raw.get("attempts"),
            "warmup_ms": raw.get("warmup_ms"),
            "numel": spec["numel"],
            "pci_bus_id": before_device.get("pci_bus_id"),
        })
        csv_rows.append({
            "run_id": args.run_id,
            "candidate_id": args.candidate_id,
            "workload": name,
            "baseline_class": "simt-reference",
            "median_ms": f"{med:.9f}",
            "min_ms": f"{min(samples):.9f}",
            "max_ms": f"{max(samples):.9f}",
            "aa_measured_pct": f"{float(raw['aa_measured_pct']):.4f}",
            "aa_threshold_pct": f"{spec['aa']:.4f}",
            "speedup": f"{speedup:.6f}",
            "notes": f"variant={raw.get('variant')};burst={raw['burst']}",
        })

    if problems:
        for problem in problems:
            print(f"benchmark evidence: {problem}", file=sys.stderr)
        return 5

    payload = {
        "run_id": args.run_id,
        "candidate_id": args.candidate_id,
        "unit": "ms",
        "baseline_class": "simt-reference",
        "comparison": "same source/build/binary/environment/workload; both "
                      "arms in one binary, one process, ABBA windows and one "
                      "shared burst; one XCORE boost-class region",
        "source_sha256": args.source_sha256,
        "binary_sha256": args.binary_sha256,
        "correctness_run": args.correctness_run,
        "correctness_binary_sha256": args.binary_sha256,
        "workloads": workloads,
        "device": {
            "visibility": visibility,
            "pci_bus_id": pci_bus_id,
            "runtime_pci_bus_id": (workloads[0]["pci_bus_id"]
                                   if workloads else None),
        },
        "clock": clock_snapshots,
        "valid": True,
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    if args.csv:
        header = ("run_id,candidate_id,workload,baseline_class,median_ms,"
                  "min_ms,max_ms,aa_measured_pct,aa_threshold_pct,speedup,"
                  "notes\n")
        exists = os.path.exists(args.csv) and os.path.getsize(args.csv) > 0
        with open(args.csv, "a") as handle:
            if not exists:
                handle.write(header)
            for row in csv_rows:
                handle.write(",".join(str(row[key]) for key in (
                    "run_id", "candidate_id", "workload", "baseline_class",
                    "median_ms", "min_ms", "max_ms", "aa_measured_pct",
                    "aa_threshold_pct", "speedup", "notes")) + "\n")

    print(json.dumps({"pass": True, "workloads": [
        {"name": w["name"], "median_ms": round(w["median_ms"], 6),
         "baseline_median_ms": round(w["baseline_median_ms"], 6),
         "speedup": round(w["speedup"], 4),
         "aa_measured_pct": round(w["aa_measured_pct"], 4),
         "clock_mhz": [round(w["clock_before_mhz"], 1),
                       round(w["clock_after_mhz"], 1)]}
        for w in workloads]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
