"""Replay the four standalone round-10 contracts on a selected C500."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

import torch


ROW_SHAPES = [(8192, 4096), (1, 4096), (33, 37), (512, 7168), (65536, 1024)]
GEMM_SHAPES = [(4096, 4096, 4096), (1, 4096, 4096), (4096, 1, 4096),
               (512, 512, 8192), (33, 37, 4096)]


def gpu_rand(shape, scale=1, dtype=torch.float32):
    return (torch.randn(shape, device="cuda") * scale).to(dtype)


def workload(operator, shape):
    t, h = shape[:2]
    if operator == "softmax":
        x = gpu_rand(shape)
        mask = (torch.rand(shape, device="cuda") > .25).byte()
        mask[:, 0] = 1
        logits = x.masked_fill(mask == 0, -torch.inf)
        reference = logits.softmax(dim=1)
        wrong_axis = logits.softmax(dim=0).nan_to_num()
        peak = logits.max(dim=1, keepdim=True).values
        bad_denominator = (logits - peak).exp() / (x - peak).exp().sum(dim=1, keepdim=True)
        return [x, mask], [torch.empty_like(x)], [], [reference], [
            x.softmax(dim=1), wrong_axis, bad_denominator], 1e-5
    if operator == "cumprod":
        x = torch.rand(shape, device="cuda") * .01 + .995
        reference = x.cumprod(1)
        exclusive = torch.cat((torch.ones_like(x[:, :1]), reference[:, :-1]), dim=1)
        return [x], [torch.empty_like(x)], [], [reference], [
            x.cumsum(1), exclusive, x.flip(1).cumprod(1).flip(1)], 1e-3
    if operator == "gemm":
        m, n, k = shape
        a = gpu_rand((m, k), .1, torch.bfloat16)
        b = gpu_rand((k, n), .1, torch.bfloat16)
        af, bf = a.float(), b.float()
        reference = (af @ bf).bfloat16()
        short = k // 2
        # Check the swapped operand error on the square main case, and
        # use transposed storage on rectangular layouts with the same size.
        swapped = (bf @ af) if m == n == k else (af.flip(0) @
                                                  bf.flip(1))
        return [a, b], [torch.empty_like(reference)], [], [reference], [
            (af @ bf.T.contiguous().reshape(k, n)).bfloat16(),
            (af[:, :short] @ bf[:short, :]).bfloat16(), swapped.bfloat16()], .02
    x, dy, w = gpu_rand(shape, dtype=torch.bfloat16), gpu_rand(shape, dtype=torch.bfloat16), gpu_rand((h,), dtype=torch.bfloat16)
    xf, yf = x.float(), dy.float()
    inverse = (xf.square().mean(1, keepdim=True) + 1e-5).rsqrt()
    a = yf * w.float()
    dx = (a * inverse - xf * (a * xf).mean(1, keepdim=True) * inverse.pow(3)).bfloat16()
    dw = (yf * xf * inverse).sum(0)
    wrong_w = (yf * inverse - xf * (yf * xf).mean(1, keepdim=True) * inverse.pow(3)).bfloat16()
    scratch = [torch.empty(t, device="cuda"), torch.empty(((t + 127)//128, h), device="cuda")]
    return [x, dy, w], [torch.empty_like(dx), torch.empty_like(dw)], scratch, [dx, dw], [
        (a * inverse).bfloat16(), wrong_w, yf.sum(0)], .01


def margin(output, expected, tolerance):
    return float(((output.float() - expected.float()).abs() /
                  (tolerance + tolerance * expected.float().abs())).amax())


def event_ms(fn, burst):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(burst):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def clock():
    dev = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]
    query = subprocess.run(["mx-smi", "-i", dev, "--show-clock"],
                           text=True, capture_output=True, timeout=15)
    match = re.search(r"XCORE\s*:\s*(\d+) MHz", query.stdout)
    return int(match[1]) if match else None


def measure(arms):
    for arm in arms:
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            event_ms(arm, 8)
    mins = [max(1, int(3 / max(event_ms(arm, 8) / 8, .0001)) + 1) for arm in arms]
    burst = max(mins)
    event_ms(arms[0], burst)
    before = clock()
    samples = [[], []]
    for _ in range(7):
        for idx in (0, 1, 1, 0):
            samples[idx].append(event_ms(arms[idx], burst))
    after = clock()
    stats = []
    for group in samples:
        first = statistics.median(group[:7])
        second = statistics.median(group[7:])
        stats.append({"median_ms":statistics.median(group) / burst,
                      "aa_pct":100 * abs(first-second) / min(first, second),
                      "windows_ms":group})
    return {"baseline":stats[0],"candidate":stats[1],
            "speedup":stats[0]["median_ms"] / stats[1]["median_ms"],
            "clock_before_mhz":before,"clock_after_mhz":after,"burst":burst,"burst_minima":mins}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("operator", choices=("softmax","cumprod","gemm","rms"))
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--correctness-only", action="store_true")
    a = p.parse_args()
    torch.manual_seed(20261205)
    torch.backends.cuda.matmul.allow_tf32 = False
    symbol = {"softmax":"row_softmax","cumprod":"row_cumprod","gemm":"tiled_bf16_gemm","rms":"rms_backward"}[a.operator]
    function = getattr(C.CDLL(str(a.library.resolve())), symbol)
    function.restype = C.c_int
    shapes = GEMM_SHAPES if a.operator == "gemm" else ROW_SHAPES
    data = {"operator":a.operator,"device":os.environ.get("CUDA_VISIBLE_DEVICES"),
            "binary_sha256":hashlib.sha256(a.library.read_bytes()).hexdigest(),"workloads":[]}
    for i, shape in enumerate(shapes):
        inputs, outputs, scratch, refs, negatives, tolerance = workload(a.operator, shape)
        copies = [x.clone() for x in inputs]
        args = [C.c_void_p(x.data_ptr()) for x in inputs + outputs + scratch]
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        def run(baseline):
            status = function(*args, *shape, baseline, stream)
            if status:
                raise RuntimeError(f"CUDA launch returned {status}")
        def errors():
            return [margin(x, r, tolerance) for x, r in zip(outputs, refs)]
        run(1)
        baseline = errors()
        run(0)
        current = errors()
        prior = [x.clone() for x in outputs]
        run(0)
        deterministic = all(torch.equal(x, y) for x,y in zip(prior, outputs))
        immutable = all(torch.equal(x, y) for x,y in zip(inputs, copies))
        negative = [margin(x, refs[int(a.operator=="rms" and j==2)], tolerance)
                    for j,x in enumerate(negatives)] if i == 0 else []
        correct = max(baseline + current) <= 1 and deterministic and immutable and all(v > 1 for v in negative)
        row = {"shape":shape,"baseline_margin":baseline,"candidate_margin":current,
               "negative_margin":negative,"deterministic":deterministic,"immutable":immutable,"correct":correct}
        if correct and not a.correctness_only:
            row["timing"] = measure([lambda: run(1), lambda: run(0)])
        data["workloads"].append(row)
        a.output.write_text(json.dumps(data,indent=2)+"\n")
        print(shape, correct, row.get("timing", {}).get("speedup"), flush=True)
    return not all(w["correct"] for w in data["workloads"])


if __name__ == "__main__":
    raise SystemExit(main())
