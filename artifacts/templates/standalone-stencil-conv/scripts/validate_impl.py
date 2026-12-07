#!/usr/bin/env python3
"""Independent numpy float64 correctness matrix for conv2d-3x3-fp32.

Generates seeded inputs, builds the float64 reference with a matmul
formulation that shares no code with the device runner, invokes one runner
process per workload (candidate twice + baseline, device-side invariant
checks), and writes runs/<run_id>/correctness.json.
"""

import json
import os
import subprocess
import sys

import numpy as np

WORKLOADS = [
    ("main", 8, 64, 128, 128, 64),
    ("guard_n1c3", 1, 3, 224, 224, 16),
    ("guard_hw37", 2, 32, 37, 37, 32),
    ("guard_hw7", 4, 16, 7, 7, 16),
    ("guard_k128", 2, 128, 56, 56, 128),
]
ATOL = 1e-3
RTOL = 1e-3
TOLERANCE_BASIS = (
    "fp32 direct convolution with a different summation order: "
    "atol=1e-3, rtol=1e-3. Freeze before candidate timing."
)


def load_pad(x):
    """Zero-pad x by one on every side, float64."""
    n, c, h, w = x.shape
    xp = np.zeros((n, c, h + 2, w + 2), dtype=np.float64)
    xp[:, :, 1:h + 1, 1:w + 1] = x
    return xp


def accumulate(xp, weight):
    """Cross-correlation over a padded canvas: out[n,k,h,w] =
    sum_{c,kh,kw} xp[n,c,h+kh,w+kw] * weight[k,c,kh,kw]."""
    n, c, hp, wp = xp.shape
    h, w = hp - 2, wp - 2
    k = weight.shape[0]
    ref = np.zeros((n, k, h, w), dtype=np.float64)
    for kh in range(3):
        for kw in range(3):
            a = np.ascontiguousarray(
                xp[:, :, kh:kh + h, kw:kw + w].transpose(0, 2, 3, 1)
            ).reshape(n * h * w, c)
            b = weight[:, :, kh, kw].astype(np.float64)
            ref += (a @ b.T).reshape(n, h, w, k).transpose(0, 3, 1, 2)
    return ref


def reference(x, weight, bias):
    ref = accumulate(load_pad(x), weight)
    ref += bias[None, :, None, None]
    return ref


def metrics(y, ref):
    y64 = y.astype(np.float64)
    non_finite = int(np.size(y64) - np.isfinite(y64).sum())
    yf = np.nan_to_num(y64, nan=0.0, posinf=0.0, neginf=0.0)
    diff = np.abs(yf - ref)
    denom = ATOL + RTOL * np.abs(ref)
    margin = float(np.max(diff / denom)) if diff.size else 0.0
    max_abs = float(np.max(diff)) if diff.size else 0.0
    rel = diff / np.maximum(np.abs(ref), 1e-30)
    max_rel = float(np.max(rel)) if rel.size else 0.0
    rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
    yflat = yf.reshape(-1)
    rflat = ref.reshape(-1)
    nrm = float(np.linalg.norm(yflat) * np.linalg.norm(rflat))
    cosine = float(np.dot(yflat, rflat) / nrm) if nrm > 0.0 else 0.0
    return {
        "max_abs": max_abs,
        "max_rel": max_rel,
        "rmse": rmse,
        "cosine": cosine,
        "normalized_margin": margin,
        "non_finite": non_finite,
    }


def passed(m):
    return m["normalized_margin"] <= 1.0 and m["non_finite"] == 0


def main():
    if len(sys.argv) != 2:
        print("usage: validate_impl.py <run_id>", file=sys.stderr)
        return 2
    run_id = sys.argv[1]
    root = os.getcwd()
    build_dir = os.path.join(root, "runs", run_id, "build")
    runner = os.path.join(build_dir, "runner")
    with open(os.path.join(build_dir, "source.sha256")) as h:
        source_sha = h.read().strip()
    with open(os.path.join(build_dir, "binary.sha256")) as h:
        binary_sha = h.read().strip()

    candidate_id = "unknown"
    cand_path = os.path.join(root, "runs", run_id, "candidate.txt")
    if os.path.isfile(cand_path):
        with open(cand_path) as h:
            candidate_id = h.read().split()[0]

    visibility, pci_bus = "unknown", "unknown"
    env_path = os.path.join(root, "runs", "run_000", "environment.json")
    if os.path.isfile(env_path):
        with open(env_path) as h:
            env = json.load(h)
        selected = env.get("selected_device") or {}
        visibility = selected.get("visibility") or "unknown"
        pci_bus = selected.get("pci_bus_id") or "unknown"
    if visibility == "unknown":
        if os.environ.get("CUDA_VISIBLE_DEVICES"):
            visibility = "CUDA_VISIBLE_DEVICES=" + os.environ["CUDA_VISIBLE_DEVICES"]
        else:
            visibility = ("MACA_VISIBLE_DEVICES="
                          + os.environ.get("MACA_VISIBLE_DEVICES", "0"))

    work_root = os.path.join(root, "runs", run_id, "correctness_work")
    os.makedirs(work_root, exist_ok=True)

    workloads = []
    baseline_workloads = []
    all_inputs_unchanged = True
    repeat_main = None
    inputs_by_name = {}

    for idx, (name, n, c, h, w, k) in enumerate(WORKLOADS):
        rng = np.random.default_rng(1000 + idx)
        x = rng.standard_normal((n, c, h, w), dtype=np.float32)
        wt = rng.standard_normal((k, c, 3, 3), dtype=np.float32)
        bias = (0.5 + rng.random(k)).astype(np.float32)
        inputs_by_name[name] = (x, wt, bias)

        work = os.path.join(work_root, name)
        os.makedirs(work, exist_ok=True)
        xf = os.path.join(work, "x.bin")
        wf = os.path.join(work, "w.bin")
        bf = os.path.join(work, "b.bin")
        ycf = os.path.join(work, "y_candidate.bin")
        ybf = os.path.join(work, "y_baseline.bin")
        jf = os.path.join(work, "invariants.json")
        x.tofile(xf)
        wt.tofile(wf)
        bias.tofile(bf)

        cmd = [runner, "check", str(n), str(c), str(h), str(w), str(k),
               xf, wf, bf, ycf, ybf, jf]
        proc = subprocess.run(cmd, timeout=900, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout, proc.stderr, file=sys.stderr)
            raise SystemExit(f"runner check failed for {name} "
                             f"(exit {proc.returncode})")
        with open(jf) as fh:
            inv = json.load(fh)
        if name == "main":
            repeat_main = inv

        yc = np.fromfile(ycf, dtype=np.float32).reshape(n, k, h, w)
        yb = np.fromfile(ybf, dtype=np.float32).reshape(n, k, h, w)
        ref = reference(x, wt, bias)
        cm = metrics(yc, ref)
        bm = metrics(yb, ref)
        workloads.append({"name": name, "pass": passed(cm), **cm})
        baseline_workloads.append({"name": name, "pass": passed(bm), **bm})
        all_inputs_unchanged = all_inputs_unchanged and bool(inv["inputs_unchanged"])
        print(f"{name}: margin={cm['normalized_margin']:.3f} "
              f"max_abs={cm['max_abs']:.3e} pass={passed(cm)} "
              f"baseline_pass={passed(bm)} "
              f"inputs_unchanged={inv['inputs_unchanged']} "
              f"repeat_bit_equal={inv['repeat_bit_equal']}")
        del ref

    # Negatives at the main workload scale, judged by the same comparator.
    x, wt, bias = inputs_by_name["main"]
    n, c, h, w = x.shape
    kmain = wt.shape[0]
    ref = reference(x, wt, bias)
    xp = load_pad(x)
    xp_nopad = np.zeros_like(xp)
    xp_nopad[:, :, 0:h, 0:w] = x
    neg_refs = {
        "padding_omitted_shift": accumulate(xp_nopad, wt) + bias[None, :, None, None],
        "kernel_flipped": accumulate(xp, wt[:, :, ::-1, ::-1])
        + bias[None, :, None, None],
        "bias_omitted": ref - bias[None, :, None, None],
    }
    negatives = []
    for nname, wrong in neg_refs.items():
        wm = metrics(wrong.astype(np.float32), ref)
        rejected = wm["normalized_margin"] > 1.0
        negatives.append({
            "name": nname,
            "rejected": rejected,
            "evidence": (f"normalized_margin={wm['normalized_margin']:.3f} "
                         f"max_abs={wm['max_abs']:.3e}"),
            "normalized_margin": wm["normalized_margin"],
            "max_abs": wm["max_abs"],
        })
        print(f"negative {nname}: margin={wm['normalized_margin']:.3f} "
              f"rejected={rejected}")

    invariants = [
        {"name": "inputs_unchanged", "pass": bool(all_inputs_unchanged),
         "scope": "all workloads, device buffers"},
        {"name": "repeat_calls_bit_equal",
         "pass": bool(repeat_main["repeat_bit_equal"]) if repeat_main else False,
         "scope": "main workload, candidate called twice on identical input",
         "max_repeat_diff": repeat_main["max_repeat_diff"] if repeat_main else None},
    ]

    ok = (all(w["pass"] for w in workloads)
          and all(x["rejected"] for x in negatives)
          and all(i["pass"] for i in invariants))

    doc = {
        "run_id": run_id,
        "candidate_id": candidate_id,
        "tolerance_basis": TOLERANCE_BASIS,
        "source_sha256": source_sha,
        "binary_sha256": binary_sha,
        "pass": bool(ok),
        "workloads": workloads,
        "baseline_workloads": baseline_workloads,
        "negatives": negatives,
        "invariants": invariants,
        "device": {"visibility": visibility, "pci_bus_id": pci_bus},
    }
    out = os.path.join(root, "runs", run_id, "correctness.json")
    with open(out, "w") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    print(f"wrote {out} pass={ok}")
    return 0 if ok else 5


if __name__ == "__main__":
    raise SystemExit(main())
