#!/usr/bin/env python3
"""Assemble runs/<run_id>/benchmark.json from the runner's raw ABBA evidence.

Validates the frozen contract points (shared burst >= per-arm minima, window
floor, A/A gate, boost-class clock samples), computes per-call medians and the
speedup, appends formal rows to benchmark.csv, and records the regression
decision inputs. Exits non-zero when the measurement is invalid.
"""
import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

AA_THRESHOLD_DEFAULT = 3.0
WINDOW_FLOOR_DEFAULT = 2.0
GUARD_REGRESSION_PCT = 5.0
MAIN_TARGET_SPEEDUP = 1.03
BASELINE_CLASS = "simt-reference"


def parse_raw(path):
    workloads = []
    cur = None
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            key = parts[0]
            if key == "WORKLOAD":
                if cur is not None:
                    workloads.append(cur)
                cur = {"name": parts[1], "T": int(parts[2]), "D": int(parts[3]),
                       "C": int(parts[4])}
            elif cur is None:
                continue
            elif key == "PATH":
                cur["path"] = parts[1]
                cur["launches_candidate"] = int(parts[2])
                cur["launches_baseline"] = int(parts[3])
            elif key == "BURST_MIN_CAND":
                cur["burst_candidate_min"] = int(parts[1])
            elif key == "BURST_MIN_BASE":
                cur["burst_baseline_min"] = int(parts[1])
            elif key == "BURST":
                cur["burst"] = int(parts[1])
            elif key == "CLOCK_BEFORE":
                cur["clock_before_mhz"] = float(parts[1])
            elif key == "CLOCK_AFTER":
                cur["clock_after_mhz"] = float(parts[1])
            elif key == "ATTEMPTS":
                cur["attempts"] = int(parts[1])
            elif key in ("CAND_WINDOWS", "CAND_SAMPLES", "BASE_WINDOWS",
                         "BASE_SAMPLES"):
                cur[key.lower()] = [float(v) for v in parts[1:]]
            elif key == "AA_CAND_PCT":
                cur["aa_candidate_pct"] = float(parts[1])
            elif key == "AA_BASE_PCT":
                cur["aa_baseline_pct"] = float(parts[1])
            elif key == "AA_MEASURED_PCT":
                cur["aa_measured_pct"] = float(parts[1])
            elif key == "STATUS":
                cur["status"] = parts[1]
                cur["reason"] = parts[2] if len(parts) > 2 else "-"
            elif key == "END":
                workloads.append(cur)
                cur = None
    if cur is not None:
        workloads.append(cur)
    return workloads


def clock_state(mhz):
    if mhz <= 500:
        return "idle"
    if mhz >= 900:
        return "boost"
    return "intermediate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--environment", required=True)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--correctness", required=True)
    ap.add_argument("--candidate-file", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--aa-threshold", type=float, default=AA_THRESHOLD_DEFAULT)
    ap.add_argument("--window-floor", type=float, default=WINDOW_FLOOR_DEFAULT)
    ap.add_argument("--clock-pre", default=None)
    ap.add_argument("--clock-post", default=None)
    args = ap.parse_args()

    build = Path(args.build_dir)
    source_sha = Path(build / "source.sha256").read_text().strip()
    binary_sha = Path(build / "binary.sha256").read_text().strip()
    candidate_id = Path(args.candidate_file).read_text().split()[0]
    env = json.loads(Path(args.environment).read_text())
    sel = env.get("selected_device") or {}
    device = {
        "visibility": sel.get("visibility", "CUDA_VISIBLE_DEVICES=" + os.environ.get("CUDA_VISIBLE_DEVICES", "0")),
        "pci_bus_id": sel.get("pci_bus_id", "unknown"),
    }
    correctness = json.loads(Path(args.correctness).read_text())

    raw = parse_raw(args.raw)
    problems = []
    workloads = []
    csv_rows = []
    for w in raw:
        label = w["name"]
        samples = w.get("cand_samples", [])
        base_samples = w.get("base_samples", [])
        windows = w.get("cand_windows", [])
        base_windows = w.get("base_windows", [])
        if w.get("status") != "ok":
            problems.append(f"{label}: runner status {w.get('status')}: "
                            f"{w.get('reason')}")
        if not samples or not base_samples:
            problems.append(f"{label}: missing samples")
            continue
        if not windows or not base_windows:
            problems.append(f"{label}: missing windows")
            continue
        burst = int(w["burst"])
        min_cand = int(w["burst_candidate_min"])
        min_base = int(w["burst_baseline_min"])
        if burst < max(min_cand, min_base):
            problems.append(f"{label}: burst {burst} below max minima "
                            f"{max(min_cand, min_base)}")
        if min(windows) < args.window_floor:
            problems.append(f"{label}: candidate window {min(windows):.4f} ms "
                            f"below floor {args.window_floor}")
        if min(base_windows) < args.window_floor:
            problems.append(f"{label}: baseline window {min(base_windows):.4f} ms "
                            f"below floor {args.window_floor}")
        aa = float(w.get("aa_measured_pct", -1.0))
        if aa < 0:
            problems.append(f"{label}: missing A/A measurement")
        elif aa > args.aa_threshold:
            problems.append(f"{label}: measured A/A {aa:.4f}% exceeds the "
                            f"declared {args.aa_threshold}%")
        cb = float(w.get("clock_before_mhz", -1.0))
        ca = float(w.get("clock_after_mhz", -1.0))
        if clock_state(cb) != "boost" or clock_state(ca) != "boost":
            problems.append(f"{label}: clock not boost ({cb} -> {ca} MHz)")
        else:
            spread = abs(ca - cb) / max(cb, ca) * 100.0
            if spread > 10.0:
                problems.append(f"{label}: clock spread {spread:.2f}% > 10%")

        cand_med = statistics.median(samples)
        base_med = statistics.median(base_samples)
        speedup = base_med / cand_med
        target = 1.03 if label == "main" else None
        regression_pct = (cand_med / base_med - 1.0) * 100.0
        regression_ok = None
        if label.startswith("guard"):
            regression_ok = cand_med <= base_med * (1.0 + GUARD_REGRESSION_PCT / 100.0)
            if not regression_ok:
                print(f"WARNING: {label} candidate median {cand_med:.6f} ms "
                      f"regresses {regression_pct:.2f}% over baseline "
                      f"{base_med:.6f} ms (threshold "
                      f"{GUARD_REGRESSION_PCT:.1f}%)")
        if label == "main" and speedup < MAIN_TARGET_SPEEDUP:
            print(f"WARNING: main speedup {speedup:.4f} is below the "
                  f"{MAIN_TARGET_SPEEDUP:.2f} target")

        entry = {
            "name": label,
            "T": w["T"], "D": w["D"], "C": w["C"],
            "path": w.get("path"),
            "median_ms": cand_med,
            "min_ms": min(samples),
            "max_ms": max(samples),
            "samples": samples,
            "window_ms": windows,
            "baseline_median_ms": base_med,
            "baseline_min_ms": min(base_samples),
            "baseline_max_ms": max(base_samples),
            "baseline_samples": base_samples,
            "baseline_window_ms": base_windows,
            "aa_measured_pct": aa,
            "aa_candidate_pct": w.get("aa_candidate_pct"),
            "aa_baseline_pct": w.get("aa_baseline_pct"),
            "aa_threshold_pct": args.aa_threshold,
            "speedup": speedup,
            "burst": burst,
            "burst_candidate_min": min_cand,
            "burst_baseline_min": min_base,
            "kernel_launches_per_call": {
                "candidate": int(w.get("launches_candidate", 0)),
                "baseline": int(w.get("launches_baseline", 2)),
            },
            "clock_before_mhz": cb,
            "clock_after_mhz": ca,
            "clock_state": clock_state(cb),
            "attempts": int(w.get("attempts", 1)),
            "regression_pct": regression_pct,
            "regression_ok": regression_ok,
            "valid": True,
        }
        if target is not None:
            entry["target_speedup"] = target
            entry["target_met"] = speedup >= target
        workloads.append(entry)
        csv_rows.append([
            args.run_id, candidate_id, label, BASELINE_CLASS,
            f"{cand_med:.9f}", f"{min(samples):.9f}", f"{max(samples):.9f}",
            f"{aa:.4f}", f"{args.aa_threshold:.4f}", f"{speedup:.6f}",
            f"path={w.get('path')}; launches={entry['kernel_launches_per_call']}; "
            f"burst={burst}; attempts={entry['attempts']}",
        ])

    doc = {
        "run_id": args.run_id,
        "candidate_id": candidate_id,
        "unit": "ms",
        "baseline_class": BASELINE_CLASS,
        "comparison": ("same source/build/binary/environment/workload; both arms "
                       "in one process with one shared burst and one XCORE clock "
                       "state; in-process ABBA groups"),
        "source_sha256": source_sha,
        "binary_sha256": binary_sha,
        "correctness_run": args.run_id,
        "correctness_binary_sha256": correctness.get("binary_sha256"),
        "device": device,
        "workloads": workloads,
        "aa_threshold_pct": args.aa_threshold,
        "window_floor_ms": args.window_floor,
        "valid": len(problems) == 0 and bool(workloads),
    }
    if args.clock_pre or args.clock_post:
        doc["clock"] = {
            "source": ("per-workload timed-region samples are mx-smi --show-clock "
                       "read in-process after warm-up and immediately after the "
                       "last timed window; pre/post are auxiliary kda.py clock "
                       "snapshots outside the timed region"),
            "pre": _load_optional(args.clock_pre),
            "post": _load_optional(args.clock_post),
        }

    problems.extend(_independent_checks(doc, correctness, binary_sha))
    doc["problems"] = problems
    doc["valid"] = len(problems) == 0
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    for p in problems:
        print(f"problem: {p}", file=sys.stderr)
    if problems:
        print(f"benchmark evidence INVALID ({len(problems)} problems)")
        return 1

    # Formal CSV rows: run_001+ only. Development runs (run_dev*) are exempt
    # evidence and must never enter benchmark.csv.
    if args.run_id.startswith("run_dev"):
        print(f"development run {args.run_id}: benchmark.csv not modified")
    else:
        csv_path = Path(args.csv)
        new_file = not csv_path.is_file() or csv_path.stat().st_size == 0
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["run_id", "candidate_id", "workload",
                                 "baseline_class", "median_ms", "min_ms", "max_ms",
                                 "aa_measured_pct", "aa_threshold_pct", "speedup",
                                 "notes"])
            writer.writerows(csv_rows)
    print(f"benchmark valid -> {args.out}")
    for w in workloads:
        print(f"  {w['name']}: cand {w['median_ms']:.6f} ms vs base "
              f"{w['baseline_median_ms']:.6f} ms speedup={w['speedup']:.4f} "
              f"aa={w['aa_measured_pct']:.4f}% burst={w['burst']}")
    return 0


def _load_optional(path):
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _independent_checks(doc, correctness, binary_sha):
    problems = []
    if not correctness.get("pass"):
        problems.append("correctness.json does not pass")
    csha = str(correctness.get("binary_sha256", "")).removeprefix("sha256:")
    bsha = str(doc.get("binary_sha256", "")).removeprefix("sha256:")
    if csha != bsha:
        problems.append("correctness binary differs from the benchmark binary")
    if doc.get("correctness_binary_sha256") != doc.get("binary_sha256"):
        problems.append("correctness_binary_sha256 does not match binary_sha256")
    if not doc.get("workloads"):
        problems.append("no workloads recorded")
    names = {w["name"] for w in doc.get("workloads", [])}
    for required in ("main", "guard_t1", "guard_dup", "guard_sparse", "guard_d7"):
        if required not in names:
            problems.append(f"missing workload {required}")
    for w in doc.get("workloads", []):
        if not (w["min_ms"] <= w["median_ms"] <= w["max_ms"]):
            problems.append(f"{w['name']}: min<=median<=max violated")
        if w["baseline_min_ms"] > w["baseline_median_ms"] or \
                w["baseline_median_ms"] > w["baseline_max_ms"]:
            problems.append(f"{w['name']}: baseline ordering violated")
        if abs(w["speedup"] - w["baseline_median_ms"] / w["median_ms"]) > \
                0.01 * (w["baseline_median_ms"] / w["median_ms"]):
            problems.append(f"{w['name']}: speedup mismatch")
    return problems


if __name__ == "__main__":
    sys.exit(main())
