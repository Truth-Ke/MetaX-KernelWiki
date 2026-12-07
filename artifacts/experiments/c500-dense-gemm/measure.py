#!/usr/bin/env python3
"""Compare installed torch.matmul with a tiled TileLang GEMM on the same GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch


def command_output(*command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=20)
    return {"command": command, "returncode": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}


def measure(operation, burst):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(burst):
        operation()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def run_shape(size, name, backends, device):
    dtype = getattr(torch, name)
    a = torch.randn((size, size), dtype=dtype, device=device) / size**0.5
    b = torch.randn((size, size), dtype=dtype, device=device) / size**0.5
    rows = torch.linspace(0, size - 1, 8).long()
    columns = rows
    reference = (a[rows].cpu().double() @ b[:, columns].cpu().double()).to(dtype)
    operations = {}
    tilelang_metadata = {}
    for backend in backends:
        if backend == "torch":
            out = torch.empty_like(a)
            operations[backend] = lambda: torch.mm(a, b, out=out)
        else:
            import tilelang
            from tilelang_gemm import matmul

            kernel = matmul(size, size, size, dtype=name)
            source = kernel.get_kernel_source()
            tilelang_metadata = {"version": getattr(tilelang, "__version__", "unknown"),
                                 "generated_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                                 "tile": [64, 64, 64], "threads": 128, "stages": 2}
            operations[backend] = lambda: kernel(a, b)

    checks = {}
    bursts = {}
    for backend, operation in operations.items():
        sampled = operation()[rows[:, None], columns].cpu()
        torch.testing.assert_close(sampled, reference, rtol=2e-2, atol=5e-4)
        checks[backend] = float((sampled.float() - reference.float()).abs().max())
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            measure(operation, 4)
        single_ms = statistics.median(measure(operation, 4) / 4 for _ in range(3))
        bursts[backend] = max(1, min(8192, int(4.0 / max(single_ms, 0.0001)) + 1))

    physical_device = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    clock_command = ["mx-smi", "--show-clock"]
    if physical_device.isdecimal():
        clock_command += ["-i", physical_device]
    clock_before = command_output(*clock_command)
    samples = {backend: [[], []] for backend in backends}
    for _ in range(7):
        for order, batch in ((backends, 0), (reversed(backends), 1)):
            for backend in order:
                samples[backend][batch].append(measure(operations[backend], bursts[backend]))
    clock_after = command_output(*clock_command)

    paths = {}
    for backend, (first, second) in samples.items():
        first_median, second_median = map(statistics.median, (first, second))
        median_ms = statistics.median(first + second) / bursts[backend]
        paths[backend] = {"sample_max_abs": checks[backend], "burst": bursts[backend],
                          "window_ms": first + second, "median_ms": median_ms,
                          "aa_percent": 100 * abs(first_median-second_median) / min(first_median, second_median),
                          "tflops": 2 * size**3 / (median_ms * 1e9)}
    return {"size": size, "dtype": name, "paths": paths, "clock_before": clock_before,
            "clock_after": clock_after, "tilelang": tilelang_metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", choices=(512, 2048, 4096, 8192),
                        default=[512, 2048, 4096, 8192])
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), nargs="+",
                        default=["bfloat16", "float16"])
    parser.add_argument("--backend", choices=("torch", "tilelang"), nargs="+",
                        default=["torch", "tilelang"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(20261205)
    device = torch.device("cuda", 0)
    root = Path(__file__).resolve().parent
    payload = {
        "command": sys.argv, "torch": torch.__version__, "device": torch.cuda.get_device_name(device),
        "visibility": {name: os.environ.get(name) for name in ("CUDA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES")},
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                          for name in ("measure.py", "tilelang_gemm.py")},
        "driver": command_output("mx-smi", "--show-version"),
        "compiler": command_output(os.environ.get("CUCC", "/opt/maca/tools/cu-bridge/bin/cucc"), "--version"),
        "results": [], "errors": [],
    }
    for name in args.dtype:
        for size in args.sizes:
            try:
                payload["results"].append(run_shape(size, name, args.backend, device))
            except (RuntimeError, AssertionError, ImportError, ValueError) as exc:
                payload["errors"].append({"size": size, "dtype": name, "error": repr(exc)})
            args.output.write_text(json.dumps(payload, indent=2) + "\n")
    return bool(payload["errors"])


if __name__ == "__main__":
    sys.exit(main())
