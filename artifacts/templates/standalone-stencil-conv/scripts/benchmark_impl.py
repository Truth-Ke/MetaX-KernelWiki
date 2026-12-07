#!/usr/bin/env python3
"""Merge per-workload bench JSON into benchmark.json, enforce the frozen
gates, and append formal rows to benchmark.csv."""

import csv
import json
import os
import re
import sys

WORKLOADS = ["main", "guard_n1c3", "guard_hw37", "guard_hw7", "guard_k128"]

# Frozen in docs/plan.md before the baseline. Never widened after seeing a
# candidate.
AA_THRESHOLD_PCT = {
    "main": 3.0,
    "guard_n1c3": 3.0,
    "guard_hw37": 3.0,
    "guard_hw7": 5.0,
    "guard_k128": 3.0,
}
GUARD_REGRESSION_PCT = {
    "guard_n1c3": 5.0,
    "guard_hw37": 5.0,
    "guard_hw7": 10.0,
    "guard_k128": 5.0,
}
WINDOW_FLOOR_MS = 4.0
MAIN_TARGET_SPEEDUP = 1.03
SHA256_RE = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check_workload(name, d, problems):
    def bad(msg):
        problems.append(f"{name}: {msg}")

    if d.get("valid") is False:
        bad("marked valid=false")
    if d.get("name") != name:
        bad(f"name mismatch: {d.get('name')}")
    for key in ("median_ms", "min_ms", "max_ms", "baseline_median_ms",
                "baseline_min_ms", "baseline_max_ms", "speedup",
                "aa_measured_pct"):
        if not (is_num(d.get(key)) and d[key] > 0):
            bad(f"{key} must be a positive number")
    if not isinstance(d.get("aa_threshold_pct"), (int, float)):
        bad("aa_threshold_pct missing")
    for key in ("samples", "baseline_samples"):
        v = d.get(key)
        if not isinstance(v, list) or not v or not all(is_num(x) and x > 0 for x in v):
            bad(f"{key} must be a non-empty list of positive numbers")
    for key in ("window_ms", "baseline_window_ms"):
        v = d.get(key)
        if not isinstance(v, list) or not v or not all(is_num(x) and x > 0 for x in v):
            bad(f"{key} must be a non-empty list of positive numbers")
        elif min(v) < WINDOW_FLOOR_MS:
            bad(f"{key} minimum {min(v):.4f} ms below frozen floor "
                f"{WINDOW_FLOOR_MS} ms")
    # median consistency
    for arm, m, mn, mx in (
        ("candidate", d.get("median_ms"), d.get("min_ms"), d.get("max_ms")),
        ("baseline", d.get("baseline_median_ms"), d.get("baseline_min_ms"),
         d.get("baseline_max_ms")),
    ):
        if is_num(m) and is_num(mn) and is_num(mx) and not (mn <= m <= mx):
            bad(f"{arm}: min <= median <= max violated")
    # burst
    burst = d.get("burst")
    if not (isinstance(burst, int) and not isinstance(burst, bool) and burst > 0):
        bad("burst must be a positive integer")
    minima = []
    for key in ("burst_candidate_min", "burst_baseline_min"):
        v = d.get(key)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            minima.append(v)
        else:
            bad(f"{key} must be a positive integer")
    if minima and isinstance(burst, int) and burst < max(minima):
        bad(f"burst {burst} below max(per-arm minima) {max(minima)}")
    # launches per call
    lap = d.get("kernel_launches_per_call")
    if not (isinstance(lap, dict) and set(lap) == {"candidate", "baseline"}
            and lap["candidate"] == 1 and lap["baseline"] == 1):
        bad(f"kernel_launches_per_call must be candidate=1 baseline=1, got {lap}")
    # clock
    cb, ca = d.get("clock_before_mhz"), d.get("clock_after_mhz")
    if not (is_num(cb) and is_num(ca) and cb > 0 and ca > 0):
        bad("clock_before_mhz / clock_after_mhz must be positive")
    else:
        if cb < 900 or ca < 900:
            bad(f"timed region not in boost class: {cb} -> {ca} MHz")
        spread = abs(ca - cb) / max(cb, ca) * 100.0
        if spread > 10.0:
            bad(f"clock spread {spread:.2f}% exceeds 10% ({cb} -> {ca} MHz)")
    # A/A gate
    thr = AA_THRESHOLD_PCT[name]
    if d.get("aa_threshold_pct") != thr:
        bad(f"aa_threshold_pct {d.get('aa_threshold_pct')} != frozen {thr}")
    if is_num(d.get("aa_measured_pct")) and d["aa_measured_pct"] > thr:
        bad(f"measured A/A {d['aa_measured_pct']:.3f}% exceeds frozen "
            f"{thr:.3f}%; re-time, do not widen the gate")
    # speedup consistency
    if all(is_num(d.get(k)) and d[k] > 0
           for k in ("median_ms", "baseline_median_ms", "speedup")):
        expected = d["baseline_median_ms"] / d["median_ms"]
        if abs(d["speedup"] - expected) > 0.01 * expected:
            bad(f"speedup {d['speedup']} != baseline/median {expected}")


def main():
    if len(sys.argv) != 4:
        print("usage: benchmark_impl.py <run_id> <candidate_id> <baseline_class>",
              file=sys.stderr)
        return 2
    run_id, candidate_id, baseline_class = sys.argv[1:4]
    root = os.getcwd()
    build_dir = os.path.join(root, "runs", run_id, "build")
    log_dir = os.path.join(root, "runs", run_id, "benchmark_log")

    with open(os.path.join(build_dir, "source.sha256")) as h:
        source_sha = h.read().strip()
    with open(os.path.join(build_dir, "binary.sha256")) as h:
        binary_sha = h.read().strip()
    if not SHA256_RE.match(source_sha) or not SHA256_RE.match(binary_sha):
        print("build hashes are not 64 lowercase hex", file=sys.stderr)
        return 5

    with open(os.path.join(root, "runs", run_id, "correctness.json")) as h:
        correctness = json.load(h)
    corr_sha = str(correctness.get("binary_sha256", "")).removeprefix("sha256:")
    if not correctness.get("pass"):
        print("correctness.json does not pass", file=sys.stderr)
        return 5
    if corr_sha != binary_sha.removeprefix("sha256:"):
        print(f"correctness binary {corr_sha} != build binary {binary_sha}",
              file=sys.stderr)
        return 5
    if str(correctness.get("source_sha256", "")).removeprefix("sha256:") != \
            source_sha.removeprefix("sha256:"):
        print("correctness source hash does not match the build", file=sys.stderr)
        return 5

    visibility, pci_bus = "unknown", "unknown"
    env_path = os.path.join(root, "runs", "run_000", "environment.json")
    if os.path.isfile(env_path):
        with open(env_path) as h:
            env = json.load(h)
        selected = env.get("selected_device") or {}
        visibility = selected.get("visibility") or "unknown"
        pci_bus = selected.get("pci_bus_id") or "unknown"

    problems = []
    workloads = []
    performance = {}
    for name in WORKLOADS:
        path = os.path.join(log_dir, f"bench_{name}.json")
        if not os.path.isfile(path):
            problems.append(f"{name}: missing {path}")
            continue
        with open(path) as h:
            d = json.load(h)
        d["aa_threshold_pct"] = AA_THRESHOLD_PCT[name]
        check_workload(name, d, problems)
        speedup = d.get("speedup", 0.0)
        entry = {"speedup": speedup,
                 "gate": "main_speedup>1.03" if name == "main"
                 else f"guard_max_regression<={GUARD_REGRESSION_PCT[name]}%"}
        if name == "main":
            entry["met"] = bool(speedup > MAIN_TARGET_SPEEDUP)
        else:
            limit = GUARD_REGRESSION_PCT[name]
            ok = speedup > 0 and (1.0 / speedup) <= (1.0 + limit / 100.0)
            entry["met"] = bool(ok)
            entry["max_allowed_slowdown_pct"] = limit
        performance[name] = entry
        workloads.append(d)

    if problems:
        print("benchmark evidence problems:", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        return 5

    main_met = performance.get("main", {}).get("met", False)
    guards_met = all(performance[n]["met"] for n in GUARD_REGRESSION_PCT)
    doc = {
        "run_id": run_id,
        "candidate_id": candidate_id,
        "unit": "ms",
        "baseline_class": baseline_class,
        "comparison": "same source/build/binary/environment/workload; "
                      "both arms in one process, one XCORE clock state, "
                      "one shared burst per workload",
        "source_sha256": source_sha,
        "binary_sha256": binary_sha,
        "correctness_run": run_id,
        "correctness_binary_sha256": corr_sha,
        "workloads": workloads,
        "performance": performance,
        "acceptance": {"main_speedup_target": MAIN_TARGET_SPEEDUP,
                       "main_met": main_met, "guards_met": guards_met,
                       "met": bool(main_met and guards_met)},
        "device": {"visibility": visibility, "pci_bus_id": pci_bus},
    }
    out = os.path.join(root, "runs", run_id, "benchmark.json")
    with open(out, "w") as h:
        json.dump(doc, h, indent=2)
        h.write("\n")

    # Formal runs only: keep one CSV row per (run_id, workload).
    if not run_id.startswith("run_dev"):
        csv_path = os.path.join(root, "benchmark.csv")
        rows = []
        if os.path.isfile(csv_path):
            with open(csv_path, newline="") as h:
                rows = [r for r in csv.DictReader(h) if r.get("run_id") != run_id]
        fields = ["run_id", "candidate_id", "workload", "baseline_class",
                  "median_ms", "min_ms", "max_ms", "aa_measured_pct",
                  "aa_threshold_pct", "speedup", "notes"]
        with open(csv_path, "w", newline="") as h:
            writer = csv.DictWriter(h, fieldnames=fields)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in fields})
            for d in workloads:
                notes = (f"burst={d['burst']};variant={d.get('variant_candidate')};"
                         f"clock={d['clock_before_mhz']:.0f}-"
                         f"{d['clock_after_mhz']:.0f}MHz;"
                         f"gate={'met' if performance[d['name']]['met'] else 'not_met'};"
                         f"baseline_class={baseline_class}")
                writer.writerow({
                    "run_id": run_id,
                    "candidate_id": candidate_id,
                    "workload": d["name"],
                    "baseline_class": baseline_class,
                    "median_ms": f"{d['median_ms']:.6f}",
                    "min_ms": f"{d['min_ms']:.6f}",
                    "max_ms": f"{d['max_ms']:.6f}",
                    "aa_measured_pct": f"{d['aa_measured_pct']:.4f}",
                    "aa_threshold_pct": f"{d['aa_threshold_pct']:.2f}",
                    "speedup": f"{d['speedup']:.4f}",
                    "notes": notes,
                })

    print(f"wrote {out}")
    for d in workloads:
        perf = performance[d["name"]]
        print(f"  {d['name']:12s} cand={d['median_ms']:.6f} ms "
              f"base={d['baseline_median_ms']:.6f} ms "
              f"speedup={d['speedup']:.3f} "
              f"aa={d['aa_measured_pct']:.2f}%/{d['aa_threshold_pct']:.1f}% "
              f"burst={d['burst']}(min {d['burst_candidate_min']}/"
              f"{d['burst_baseline_min']}) "
              f"clock={d['clock_before_mhz']:.0f}->{d['clock_after_mhz']:.0f} "
              f"gate={'met' if perf['met'] else 'NOT met'}")
    print(f"acceptance: main_met={main_met} guards_met={guards_met}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
