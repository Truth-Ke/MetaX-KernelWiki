#!/usr/bin/env python3
"""Benchmark stage driver for attention_decode_gqa.

For each workload it starts the runner's bench mode, which warms both arms
with the measured workload and then waits. The driver samples the XCORE clock
with kda.py clock while the runner keeps the workload warm, lets the runner
calibrate one burst per arm, samples the clock again after calibration while
still warm, then opens the ABBA timed windows with one shared burst, and
finally samples the clock once more while the runner keeps warming. A measured
A/A above the frozen threshold or a clock spread above 10% re-times the
workload with a doubled shared burst (the per-arm minima stay at their
calibration values); thresholds are never widened.

Writes runs/<run_id>/benchmark.json and appends formal rows to benchmark.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
KDA = Path(os.environ["KDA_PATH"])

BASELINE_CLASS = "simt-reference"
COMPARISON = ("same source/build/binary/environment/workload; baseline and "
              "candidate kernels in one binary, interleaved ABBA windows in "
              "one process; one shared burst per workload")
CLOCK_POLICY = ("sample after warm-up before the first timed window and while "
                "warm after the last; both boost (>=900 MHz) and within 10%")

# name, S, Hq, Hkv, D, A/A threshold, regression threshold
WORKLOADS = [
    ("main", 4096, 32, 8, 128, 3.0, 3.0),
    ("guard_s1", 1, 32, 8, 128, 5.0, 5.0),
    ("guard_s37", 37, 32, 8, 128, 5.0, 5.0),
    ("guard_d64", 1024, 16, 4, 64, 5.0, 5.0),
    ("guard_s16384", 16384, 32, 8, 128, 5.0, 5.0),
]

WINDOW_FLOOR_MS = 2.0
MIN_GROUPS = 6
MAX_ATTEMPTS = 3


def ensure_visibility() -> str:
    vis = (os.environ.get("CUDA_VISIBLE_DEVICES")
           or os.environ.get("MACA_VISIBLE_DEVICES") or "4")
    os.environ["CUDA_VISIBLE_DEVICES"] = vis
    os.environ["MACA_VISIBLE_DEVICES"] = vis
    return vis


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_hash(path: Path, name: str) -> str:
    value = path.read_text().strip()
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise SystemExit(f"{name} is not 64 lowercase hex: {value!r}")
    return value


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def sample_clock(log_dir: Path, tag: str) -> dict:
    out = log_dir / f"clock_{tag}.json"
    cmd = [sys.executable, str(KDA / "scripts" / "kda.py"), "clock",
           "--platform", "metax", "--output", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"kda.py clock failed: {proc.stderr.strip()}")
    snap = json.loads(out.read_text())
    dev = snap.get("selected_device")
    if dev is None:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        for entry in snap.get("devices", []):
            if entry.get("index") == vis or entry.get("pci_bus_id") == vis:
                dev = entry
                break
    if dev is None:
        raise RuntimeError(f"clock snapshot has no selected device for tag {tag}")
    mhz = dev.get("xcore_mhz")
    state = dev.get("xcore_state")
    if not isinstance(mhz, (int, float)):
        raise RuntimeError(f"clock snapshot missing xcore_mhz: {tag}")
    if state is None:
        state = "boost" if mhz >= 900 else ("idle" if mhz <= 500 else "intermediate")
    return {"tag": tag, "path": str(out), "xcore_mhz": float(mhz),
            "xcore_state": state, "timestamp": snap.get("timestamp"),
            "pci_bus_id": dev.get("pci_bus_id")}


def wait_boost(log_dir: Path, tag: str, proc: subprocess.Popen,
               timeout_s: float = 60.0) -> dict:
    """Samples the clock until the XCORE class is boost; the runner keeps the
    measured workload running while this loop sleeps."""
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"runner exited {proc.returncode} while waiting for boost")
        last = sample_clock(log_dir, tag)
        if last["xcore_state"] == "boost":
            return last
        time.sleep(0.5)
    raise RuntimeError(f"XCORE never reached boost for {tag}: {last}")


def wait_state(path: Path, want: str, proc: subprocess.Popen,
               timeout_s: float) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"runner exited {proc.returncode} before state {want}")
        if path.exists():
            try:
                doc = json.loads(path.read_text())
            except json.JSONDecodeError:
                doc = None
            if doc is not None:
                if doc.get("state") == "error":
                    raise RuntimeError(f"runner error state: {doc}")
                if doc.get("state") == want:
                    return doc
        time.sleep(0.02)
    raise TimeoutError(f"runner did not reach state {want} within {timeout_s}s")


def run_attempt(runner: Path, run_dir: Path, name: str, S: int, Hq: int,
                Hkv: int, D: int, variant: str, attempt: int,
                log_dir: Path, aa_threshold: float) -> dict:
    bdir = log_dir / "ctl" / f"{name}_attempt{attempt}"
    shutil.rmtree(bdir, ignore_errors=True)
    bdir.mkdir(parents=True, exist_ok=True)
    raw_path = log_dir / f"raw_{name}_attempt{attempt}.json"
    runner_log = log_dir / f"runner_{name}_attempt{attempt}.log"

    cmd = [str(runner), "bench", "--variant", variant,
           "--S", str(S), "--Hq", str(Hq), "--Hkv", str(Hkv), "--D", str(D),
           "--control", str(bdir), "--out", str(raw_path),
           "--workload", name, "--groups", str(MIN_GROUPS),
           "--floor-ms", str(WINDOW_FLOOR_MS)]
    with open(runner_log, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                env=dict(os.environ))
        try:
            wait_state(bdir / "state.json", "warm", proc, 300.0)
            wait_boost(log_dir, f"{name}_pre_attempt{attempt}", proc, 60.0)
            atomic_write(bdir / "calibrate", "{}\n")
            cal = wait_state(bdir / "state.json", "calibrated", proc, 300.0)
            bc = int(cal["burst_candidate_min"])
            bb = int(cal["burst_baseline_min"])
            if bc <= 0 or bb <= 0:
                raise RuntimeError(f"invalid calibration: {cal}")
            # Doubling the shared burst on a retry re-times both arms; the
            # per-arm minima stay at their calibration values.
            burst = max(bc, bb) * (2 ** (attempt - 1))
            clock_before = wait_boost(log_dir,
                                      f"{name}_before_attempt{attempt}",
                                      proc, 60.0)
            atomic_write(bdir / "go.json", json.dumps({"burst": burst}) + "\n")
            wait_state(bdir / "state.json", "measured", proc, 300.0)
            clock_after = wait_boost(log_dir,
                                     f"{name}_after_attempt{attempt}",
                                     proc, 60.0)
        finally:
            atomic_write(bdir / "exit", "{}\n")
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"runner bench exited {proc.returncode}; see {runner_log}")
    raw = json.loads(raw_path.read_text())
    if int(raw.get("burst", -1)) != burst:
        raise RuntimeError(f"runner timed with burst {raw.get('burst')}, expected {burst}")

    c_calls, b_calls = [], []
    c_windows, b_windows = [], []
    aa_c, aa_b = [], []
    for gr in raw["groups"]:
        cc = [float(x) for x in gr["candidate_per_call_ms"]]
        bbv = [float(x) for x in gr["baseline_per_call_ms"]]
        cw = [float(x) for x in gr["candidate_window_ms"]]
        bw = [float(x) for x in gr["baseline_window_ms"]]
        c_calls.extend(cc)
        b_calls.extend(bbv)
        c_windows.extend(cw)
        b_windows.extend(bw)
        aa_c.append(abs(cc[0] - cc[1]) / ((cc[0] + cc[1]) / 2.0) * 100.0)
        aa_b.append(abs(bbv[0] - bbv[1]) / ((bbv[0] + bbv[1]) / 2.0) * 100.0)
    if len(c_calls) < MIN_GROUPS * 2 or len(b_calls) < MIN_GROUPS * 2:
        raise RuntimeError("insufficient windows")
    aa_measured = max(statistics.median(aa_c), statistics.median(aa_b))
    c_med = statistics.median(c_calls)
    b_med = statistics.median(b_calls)
    speedup = b_med / c_med
    spread = abs(clock_after["xcore_mhz"] - clock_before["xcore_mhz"]) / max(
        clock_after["xcore_mhz"], clock_before["xcore_mhz"]) * 100.0

    result = {
        "name": name,
        "S": S, "Hq": Hq, "Hkv": Hkv, "D": D,
        "median_ms": c_med,
        "min_ms": min(c_calls),
        "max_ms": max(c_calls),
        "samples": c_calls,
        "baseline_median_ms": b_med,
        "baseline_min_ms": min(b_calls),
        "baseline_max_ms": max(b_calls),
        "baseline_samples": b_calls,
        "window_ms": c_windows,
        "baseline_window_ms": b_windows,
        "aa_measured_pct": aa_measured,
        "aa_threshold_pct": aa_threshold,
        "speedup": speedup,
        "burst": burst,
        "burst_candidate_min": bc,
        "burst_baseline_min": bb,
        "kernel_launches_per_call": {
            "candidate": int(raw.get("candidate_launches", 1)),
            "baseline": int(raw.get("baseline_launches", 1)),
        },
        "n_splits": int(raw.get("n_splits", 1)),
        "clock_before_mhz": clock_before["xcore_mhz"],
        "clock_after_mhz": clock_after["xcore_mhz"],
        "clock_before_state": clock_before["xcore_state"],
        "clock_after_state": clock_after["xcore_state"],
        "clock_spread_pct": spread,
        "attempt": attempt,
        "valid": True,
    }
    result["_raw"] = raw
    return result


def self_check(doc: dict) -> None:
    problems = []
    for key in ("run_id", "candidate_id", "unit", "baseline_class",
                "comparison", "source_sha256", "binary_sha256",
                "correctness_run", "correctness_binary_sha256"):
        if not isinstance(doc.get(key), str) or not doc[key].strip():
            problems.append(f"{key}: missing")
    if doc.get("unit") != "ms":
        problems.append("unit != ms")
    hexre = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")
    for key in ("source_sha256", "binary_sha256", "correctness_binary_sha256"):
        if not hexre.match(str(doc.get(key, ""))):
            problems.append(f"{key}: not 64 hex")
    if doc.get("binary_sha256") != doc.get("correctness_binary_sha256"):
        problems.append("correctness_binary_sha256 != binary_sha256")
    dev = doc.get("device") or {}
    if not re.match(r"^(?:CUDA|MACA)_VISIBLE_DEVICES=\S+$",
                    str(dev.get("visibility", ""))):
        problems.append("device.visibility invalid")
    if not dev.get("pci_bus_id"):
        problems.append("device.pci_bus_id missing")
    wls = doc.get("workloads") or []
    if not wls:
        problems.append("no workloads")
    names = set()
    for w in wls:
        label = w.get("name", "?")
        if label in names:
            problems.append(f"{label}: duplicate")
        names.add(label)
        if w.get("valid") is False:
            problems.append(f"{label}: valid=false")
        for key in ("median_ms", "min_ms", "max_ms", "baseline_median_ms",
                    "baseline_min_ms", "baseline_max_ms"):
            v = w.get(key)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
                problems.append(f"{label}.{key}: not positive")
        if all(isinstance(w.get(k), (int, float)) and w.get(k) > 0 for k in
               ("median_ms", "min_ms", "max_ms", "baseline_median_ms",
                "baseline_min_ms", "baseline_max_ms")):
            if not (w["min_ms"] <= w["median_ms"] <= w["max_ms"]):
                problems.append(f"{label}: candidate min/median/max violated")
            if not (w["baseline_min_ms"] <= w["baseline_median_ms"] <=
                    w["baseline_max_ms"]):
                problems.append(f"{label}: baseline min/median/max violated")
            if abs(w["speedup"] - w["baseline_median_ms"] / w["median_ms"]) > \
                    0.01 * (w["baseline_median_ms"] / w["median_ms"]):
                problems.append(f"{label}: speedup mismatch")
        for key in ("samples", "baseline_samples"):
            samples = w.get(key)
            if not samples or not all(isinstance(x, (int, float)) and x > 0
                                      for x in samples):
                problems.append(f"{label}.{key}: invalid")
        aa = w.get("aa_measured_pct")
        thr = w.get("aa_threshold_pct")
        if not isinstance(aa, (int, float)) or aa < 0:
            problems.append(f"{label}.aa_measured_pct invalid")
        if not isinstance(thr, (int, float)) or thr <= 0:
            problems.append(f"{label}.aa_threshold_pct invalid")
        elif aa > thr:
            problems.append(f"{label}: measured A/A above threshold")
        burst = w.get("burst")
        if not isinstance(burst, int) or isinstance(burst, bool) or burst <= 0:
            problems.append(f"{label}.burst invalid")
        else:
            minima = [w.get(k) for k in ("burst_candidate_min",
                                         "burst_baseline_min")]
            if all(isinstance(x, int) and x > 0 for x in minima) and burst < max(minima):
                problems.append(f"{label}: burst below per-arm minima")
        launches = w.get("kernel_launches_per_call")
        if isinstance(launches, dict):
            if not launches or not all(isinstance(v, int) and v > 0
                                       for v in launches.values()):
                problems.append(f"{label}.kernel_launches_per_call invalid")
        elif not (isinstance(launches, int) and launches > 0):
            problems.append(f"{label}.kernel_launches_per_call invalid")
        cb, ca = w.get("clock_before_mhz"), w.get("clock_after_mhz")
        if not (isinstance(cb, (int, float)) and isinstance(ca, (int, float))):
            problems.append(f"{label}: clock samples missing")
        else:
            if cb < 900 or ca < 900:
                problems.append(f"{label}: clock not in boost class")
            if abs(ca - cb) / max(cb, ca) * 100.0 > 10.0:
                problems.append(f"{label}: clock spread > 10%")
        for key in ("window_ms", "baseline_window_ms"):
            wins = w.get(key)
            if wins is not None:
                if not wins or min(wins) < 0.2:
                    problems.append(f"{label}.{key}: below 0.2 ms")
    if doc.get("valid") is False:
        problems.append("document marked valid=false")
    if problems:
        raise SystemExit("benchmark self-check failed:\n  " + "\n  ".join(problems))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ns = ap.parse_args()
    run_id = ns.run_id
    run_dir = WORKSPACE / "runs" / run_id
    log_dir = run_dir / "benchmark_log"
    log_dir.mkdir(parents=True, exist_ok=True)
    ensure_visibility()

    build_bin = read_hash(run_dir / "build" / "binary.sha256", "binary_sha256")
    source_sha = read_hash(run_dir / "build" / "source.sha256", "source_sha256")
    runner = run_dir / "build" / "runner"
    if not runner.is_file():
        raise SystemExit("missing build/runner")
    if sha256_file(runner) != build_bin:
        raise SystemExit("build/runner changed since the build stage")

    corr = json.loads((run_dir / "correctness.json").read_text())
    if corr.get("pass") is not True:
        raise SystemExit("correctness.json does not pass")
    corr_bin = str(corr.get("binary_sha256", "")).removeprefix("sha256:")
    if corr_bin != build_bin:
        raise SystemExit("correctness binary hash does not match build/binary.sha256")
    corr_src = str(corr.get("source_sha256", "")).removeprefix("sha256:")
    if corr_src != source_sha:
        raise SystemExit("correctness source hash does not match build/source.sha256")

    cand_line = (run_dir / "candidate.txt").read_text().split()
    candidate_id, candidate_variant = cand_line[0], cand_line[1]
    variant = {"simt_reference": "baseline"}.get(candidate_variant,
                                                 candidate_variant)

    env = json.loads((WORKSPACE / "runs" / "run_000" / "environment.json").read_text())
    sel = env.get("selected_device") or {}
    device = {
        "visibility": sel.get("visibility",
                              f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"),
        "pci_bus_id": sel.get("pci_bus_id", ""),
        "uuid": sel.get("uuid"),
    }

    workload_rows = []
    runtime_pci = None
    t_all = time.time()
    for (name, S, Hq, Hkv, D, aa_thr, reg_thr) in WORKLOADS:
        accepted = None
        errors = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            res = run_attempt(runner, run_dir, name, S, Hq, Hkv, D, variant,
                              attempt, log_dir, aa_thr)
            if runtime_pci is None:
                runtime_pci = res["_raw"].get("runtime_pci_bus_id")
            problems = []
            if res["aa_measured_pct"] > aa_thr:
                problems.append(
                    f"A/A {res['aa_measured_pct']:.3f}% > {aa_thr:.3f}%")
            if res["clock_spread_pct"] > 10.0:
                problems.append(f"clock spread {res['clock_spread_pct']:.2f}% > 10%")
            if min(res["window_ms"]) < WINDOW_FLOOR_MS or \
                    min(res["baseline_window_ms"]) < WINDOW_FLOOR_MS:
                problems.append(
                    f"window below the frozen {WINDOW_FLOOR_MS} ms floor")
            print(f"[bench] {name} attempt {attempt}: "
                  f"cand={res['median_ms']*1000:.2f}us "
                  f"base={res['baseline_median_ms']*1000:.2f}us "
                  f"speedup={res['speedup']:.4f} "
                  f"aa={res['aa_measured_pct']:.3f}% (gate {aa_thr}%) "
                  f"burst={res['burst']} clock={res['clock_before_mhz']:.0f}/"
                  f"{res['clock_after_mhz']:.0f}MHz")
            if problems:
                errors.append("; ".join(problems))
                print(f"[bench] {name} attempt {attempt} rejected: {errors[-1]}")
                continue
            accepted = res
            break
        if accepted is None:
            raise SystemExit(f"benchmark invalid for {name}: {errors}")
        accepted.pop("_raw", None)
        accepted["regression_threshold_pct"] = reg_thr
        accepted["regression_ok"] = (accepted["median_ms"] <=
                                     accepted["baseline_median_ms"] *
                                     (1.0 + reg_thr / 100.0))
        workload_rows.append(accepted)

    main_row = workload_rows[0]
    guard_rows = workload_rows[1:]
    main_target_met = main_row["speedup"] > (1.0 + main_row["aa_threshold_pct"] / 100.0)
    guard_regressions = [w["name"] for w in guard_rows if not w["regression_ok"]]
    if candidate_variant == "simt_reference":
        recommended = "baseline"
    elif main_target_met and not guard_regressions:
        recommended = "keep"
    elif all(w["name"] in guard_regressions for w in guard_rows):
        recommended = "reject"
    else:
        recommended = "revise"

    doc = {
        "run_id": run_id,
        "candidate_id": candidate_id,
        "candidate_variant": candidate_variant,
        "unit": "ms",
        "baseline_class": BASELINE_CLASS,
        "comparison": COMPARISON,
        "source_sha256": source_sha,
        "binary_sha256": build_bin,
        "correctness_run": run_id,
        "correctness_binary_sha256": corr_bin,
        "workloads": workload_rows,
        "device": dict(device, runtime_pci_bus_id=runtime_pci),
        "clock_policy": CLOCK_POLICY,
        "window_floor_ms": WINDOW_FLOOR_MS,
        "abba_groups": MIN_GROUPS,
        "decision": {
            "main_target_met": bool(main_target_met),
            "main_speedup": main_row["speedup"],
            "guard_regressions": guard_regressions,
            "recommended": recommended,
        },
        "duration_s": round(time.time() - t_all, 2),
    }
    out_path = run_dir / "benchmark.json"
    atomic_write(out_path, json.dumps(doc, indent=2) + "\n")
    self_check(json.loads(out_path.read_text()))

    if not run_id.startswith("run_dev"):
        csv_path = WORKSPACE / "benchmark.csv"
        header = ("run_id,candidate_id,workload,baseline_class,median_ms,"
                  "min_ms,max_ms,aa_measured_pct,aa_threshold_pct,speedup,notes\n")
        if not csv_path.exists():
            csv_path.write_text(header)
        elif csv_path.read_text().splitlines()[0] != header.strip():
            raise SystemExit("benchmark.csv header mismatch")
        with open(csv_path, "a") as f:
            for w in workload_rows:
                note = (f"burst={w['burst']};burst_minima="
                        f"{w['burst_candidate_min']}/{w['burst_baseline_min']};"
                        f"launches={w['kernel_launches_per_call']};"
                        f"clock={w['clock_before_mhz']:.0f}-"
                        f"{w['clock_after_mhz']:.0f}MHz;"
                        f"attempt={w['attempt']}")
                f.write(f"{run_id},{candidate_id},{w['name']},{BASELINE_CLASS},"
                        f"{w['median_ms']:.6f},{w['min_ms']:.6f},"
                        f"{w['max_ms']:.6f},{w['aa_measured_pct']:.4f},"
                        f"{w['aa_threshold_pct']:.1f},{w['speedup']:.6f},"
                        f"{note}\n")
        print(f"[bench] appended {len(workload_rows)} rows to benchmark.csv")

    print(f"[bench] wrote {out_path}; recommended={recommended}; "
          f"main_target_met={main_target_met}; "
          f"guard_regressions={guard_regressions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
