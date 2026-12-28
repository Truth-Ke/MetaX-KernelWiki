#!/usr/bin/env python3
"""Repro (single MetaX C500 device): installed SGLang sampling renorm ops vs CPU FP32 reference.

Run inside the tested container from stdin:

  CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 python3 - < repro_sampling_op_device.py

CPU vs device boundary:
- Input probability tensor is generated deterministically on CPU (seed=20261218), then
  one copy is moved to the single visible device (cuda:0, MetaX C500).
- Device kernels are called through the installed SGLang kernel API
  `sglang.kernels.ops.sampling.top_p_renorm_probs` / `top_k_renorm_probs` (AOT target
  `sgl_kernel.sampling`, which on this install delegates to FlashInfer when available).
- The PyTorch reference is computed on CPU from the original CPU tensor; device output
  is copied back to CPU for comparison (atol=1e-5, rtol=1e-5).
No benchmark, no timing, no persistent writes.
"""

import json
import os
import sys

import torch

ATOL = 1e-5
RTOL = 1e-5
SEED = 20261218
BATCH = 3
VOCAB = 16


def top_k_reference_cpu(probs_cpu, top_k):
    batch = probs_cpu.shape[0]
    ks = top_k if isinstance(top_k, (list, tuple)) else [int(top_k)] * batch
    result = torch.zeros_like(probs_cpu)
    for i in range(batch):
        k = int(ks[i])
        idx = torch.topk(probs_cpu[i], k).indices
        vals = probs_cpu[i, idx]
        result[i, idx] = vals / vals.sum()
    return result


def top_p_reference_cpu(probs_cpu, top_p):
    batch, vocab = probs_cpu.shape
    ps = top_p if isinstance(top_p, (list, tuple)) else [float(top_p)] * batch
    out = torch.zeros_like(probs_cpu)
    for i in range(batch):
        p = float(ps[i])
        sp, _ = torch.sort(probs_cpu[i])
        cdf = torch.cumsum(sp, dim=-1)
        cutoff = int(torch.searchsorted(cdf, torch.tensor(1.0 - p), right=False).item())
        cutoff = min(cutoff, vocab - 1)
        pivot = sp[cutoff]
        kept = torch.where(probs_cpu[i] >= pivot, probs_cpu[i], torch.zeros_like(probs_cpu[i]))
        out[i] = kept / kept.sum()
    return out


def main():
    import sglang
    import sglang.kernels.ops.sampling as osp

    assert torch.cuda.is_available(), "CUDA/MACA device not available"
    assert torch.cuda.device_count() == 1, "expected exactly one visible GPU"

    kernel_info = {}
    try:
        from sglang.kernels.selector import get_kernel
        from sglang.kernels.spec import KernelBackend

        for op in ("sampling.top_p_renorm_probs", "sampling.top_k_renorm_probs"):
            fn = get_kernel(op, KernelBackend.AOT)
            kernel_info[op] = {
                "callable_module": getattr(fn, "__module__", None),
                "callable_name": getattr(fn, "__name__", None),
            }
    except Exception as exc:  # noqa: BLE001
        kernel_info["probe_error"] = f"{type(exc).__name__}: {exc}"

    env = {
        "test_scope": "device sampling renorm ops on single MetaX C500 GPU 0; CPU FP32 PyTorch reference",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "sglang": getattr(sglang, "__version__", None),
        "sglang_sampling_ops_file": getattr(osp, "__file__", None),
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "MACA_VISIBLE_DEVICES": os.environ.get("MACA_VISIBLE_DEVICES"),
        "seed": SEED,
        "batch": BATCH,
        "vocab": VOCAB,
        "atol": ATOL,
        "rtol": RTOL,
        "kernel_info": kernel_info,
    }
    print("ENV " + json.dumps(env, sort_keys=True))

    torch.manual_seed(SEED)
    logits_cpu = torch.randn(BATCH, VOCAB, dtype=torch.float32)
    probs_cpu = torch.softmax(logits_cpu, dim=-1)
    probs_dev = probs_cpu.to("cuda").contiguous()
    torch.cuda.synchronize()

    results = []

    def record(case, op, out_dev, ref_cpu, extra=None):
        torch.cuda.synchronize()
        out_cpu = out_dev.detach().cpu()
        diff = (out_cpu - ref_cpu).abs()
        row_sums = out_cpu.sum(dim=-1)
        zero_mask_equal = bool(torch.equal(out_cpu == 0, ref_cpu == 0))
        allclose = bool(torch.allclose(out_cpu, ref_cpu, atol=ATOL, rtol=RTOL))
        rec = {
            "case": case,
            "op": op,
            "input_device": str(probs_dev.device),
            "output_device": str(out_dev.device),
            "output_dtype": str(out_dev.dtype),
            "output_shape": list(out_dev.shape),
            "reference_device": "cpu",
            "max_abs_vs_cpu_ref": diff.max().item(),
            "allclose_atol1e-5_rtol1e-5": allclose,
            "zero_mask_equal": zero_mask_equal,
            "row_sums": [round(v, 7) for v in row_sums.tolist()],
            "max_row_sum_abs_err": (row_sums - 1.0).abs().max().item(),
        }
        if extra:
            rec.update(extra)
        passed = allclose and zero_mask_equal and (row_sums - 1.0).abs().max().item() <= 1e-5
        if extra and "greedy_argmax_match" in extra:
            passed = passed and extra["greedy_argmax_match"]
        rec["passed"] = passed
        results.append(passed)
        print("DEVICE_CASE " + json.dumps(rec, sort_keys=True))

    # top_p scalar
    out = osp.top_p_renorm_probs(probs_dev, 0.8)
    record("top_p_0.8_scalar", "sglang.kernels.ops.sampling.top_p_renorm_probs", out, top_p_reference_cpu(probs_cpu, 0.8))
    # top_p per-row tensor
    top_p_t = torch.tensor([0.5, 0.8, 0.95], dtype=torch.float32, device="cuda")
    out = osp.top_p_renorm_probs(probs_dev, top_p_t)
    record("top_p_0.5_0.8_0.95_tensor", "sglang.kernels.ops.sampling.top_p_renorm_probs", out, top_p_reference_cpu(probs_cpu, [0.5, 0.8, 0.95]))
    # top_p=1.0 boundary
    out = osp.top_p_renorm_probs(probs_dev, 1.0)
    record("top_p_1.0_scalar", "sglang.kernels.ops.sampling.top_p_renorm_probs", out, top_p_reference_cpu(probs_cpu, 1.0))
    # top_k scalar
    out = osp.top_k_renorm_probs(probs_dev, 3)
    record("top_k_3_scalar", "sglang.kernels.ops.sampling.top_k_renorm_probs", out, top_k_reference_cpu(probs_cpu, 3))
    # top_k per-row tensor including k=1 (greedy-equivalent one-hot)
    top_k_t = torch.tensor([1, 3, 5], dtype=torch.int32, device="cuda")
    out = osp.top_k_renorm_probs(probs_dev, top_k_t)
    ref = top_k_reference_cpu(probs_cpu, [1, 3, 5])
    greedy_argmax = torch.argmax(probs_cpu, dim=-1).tolist()
    out_argmax = torch.argmax(out.detach().cpu(), dim=-1).tolist()
    record(
        "top_k_1_3_5_tensor",
        "sglang.kernels.ops.sampling.top_k_renorm_probs",
        out,
        ref,
        extra={
            "greedy_row0_argmax_cpu_ref": greedy_argmax[0],
            "greedy_row0_argmax_device_top_k1": out_argmax[0],
            "greedy_argmax_match": bool(greedy_argmax[0] == out_argmax[0]),
        },
    )

    all_passed = all(results)
    print("SUMMARY " + json.dumps({"cases": len(results), "passed": sum(1 for r in results if r), "all_passed": all_passed, "seed": SEED, "atol": ATOL, "rtol": RTOL}, sort_keys=True))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
