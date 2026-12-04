"""Correctness tests for the standalone mcoplib MoE-gate template.

Run after build.sh:
    python3 -m pytest tests/test_fused_moe_gate.py -q
"""

import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "build"))

from reference import biased_grouped_topk  # noqa: E402
import mcoplib_moe_gate_template as ext  # noqa: E402


CASES = [
    # tokens, experts, topk, num_expert_group, topk_group, dtype, scale
    (16, 256, 8, 8, 4, torch.bfloat16, 1.0),
    (16, 256, 8, 8, 4, torch.float16, 1.5),
    (16, 256, 8, 8, 4, torch.float32, 3.0),
    (16, 320, 8, 1, 1, torch.bfloat16, 1.0),
    (16, 384, 8, 1, 1, torch.float16, 5.5),
    (16, 448, 8, 1, 1, torch.float32, 10.5),
]


@pytest.mark.parametrize("tokens,experts,topk,groups,topk_group,dtype,scale", CASES)
def test_matches_reference(tokens, experts, topk, groups, topk_group, dtype, scale):
    torch.manual_seed(42)
    gating = torch.rand(tokens, experts, dtype=dtype, device="cuda")
    bias = torch.rand(experts, dtype=dtype, device="cuda")
    out_w = torch.zeros(tokens, topk, dtype=torch.float32, device="cuda")
    out_idx = torch.zeros(tokens, topk, dtype=torch.int32, device="cuda")

    ext.fused_moe_gate_deepseek(
        gating, bias, out_w, out_idx, topk, True, groups, topk_group, None, scale, 0
    )
    ref_w, ref_idx = biased_grouped_topk(
        gating, bias, topk, True, groups, topk_group, scale
    )

    # The kernel and the reference may emit the top-k entries in different
    # orders; compare the sorted rows, as the library unit test does.
    torch.testing.assert_close(
        out_w.sort(dim=1).values, ref_w.sort(dim=1).values, atol=1e-3, rtol=1e-3
    )
    assert torch.equal(out_idx.sort(dim=1).values, ref_idx.sort(dim=1).values)


def test_rejects_unsupported_topk():
    gating = torch.rand(4, 256, dtype=torch.bfloat16, device="cuda")
    bias = torch.rand(256, dtype=torch.bfloat16, device="cuda")
    out_w = torch.zeros(4, 7, dtype=torch.float32, device="cuda")
    out_idx = torch.zeros(4, 7, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="Expected topk"):
        ext.fused_moe_gate_deepseek(
            gating, bias, out_w, out_idx, 7, True, 8, 4, None, 1.0, 0
        )


def test_rejects_unsupported_dtype():
    gating = torch.randint(0, 10, (4, 256), dtype=torch.int32, device="cuda")
    bias = torch.rand(256, dtype=torch.float32, device="cuda")
    out_w = torch.zeros(4, 8, dtype=torch.float32, device="cuda")
    out_idx = torch.zeros(4, 8, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="not implemented"):
        ext.fused_moe_gate_deepseek(
            gating, bias, out_w, out_idx, 8, True, 8, 4, None, 1.0, 0
        )
