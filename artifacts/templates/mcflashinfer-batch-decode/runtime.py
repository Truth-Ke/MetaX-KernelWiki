"""Thin host-side driver for the fixed-config McFlashInfer decode module.

The generated pybind registers exactly two operators in the extension
namespace: ``plan`` and ``run``. This module wraps their positional calling
convention so tests, benchmarks and README snippets share one definition.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

NAME = "mcflashinfer_batch_decode_template"
ROOT = Path(__file__).resolve().parent
LIB_PATH = ROOT / "build" / f"{NAME}.so"
_OP = None

# QKVLayout::kNHD == 0
KV_LAYOUT_NHD = 0
# "no sliding window" for the decode path
WINDOW_LEFT_NONE = -1
LOGITS_SOFT_CAP_NONE = 0.0


@dataclass
class Workspaces:
    float_ws: torch.Tensor
    int_ws: torch.Tensor
    pinned_int_ws: torch.Tensor


def load_op():
    """Load the built extension and return its ``torch.ops`` namespace."""
    global _OP
    if _OP is not None:
        return _OP
    if not LIB_PATH.is_file():
        raise FileNotFoundError(
            f"{LIB_PATH} is missing; run {ROOT / 'build.sh'} first"
        )
    torch.ops.load_library(str(LIB_PATH))
    _OP = getattr(torch.ops, NAME)
    return _OP


def allocate_workspaces(
    device: str = "cuda", float_mb: int = 32, int_mb: int = 8
) -> Workspaces:
    """Match the FlashInfer wrapper's workspace sizes (8 MiB int, pinned copy)."""
    float_ws = torch.empty(float_mb * 1024 * 1024, dtype=torch.uint8, device=device)
    int_ws = torch.empty(int_mb * 1024 * 1024, dtype=torch.uint8, device=device)
    pinned_int_ws = torch.empty(
        int_mb * 1024 * 1024, dtype=torch.uint8, pin_memory=True, device="cpu"
    )
    return Workspaces(float_ws, int_ws, pinned_int_ws)


def plan_decode(
    op, inputs: Dict[str, torch.Tensor], cfg, workspaces: Workspaces
) -> torch.Tensor:
    """Run the plan phase once for a fixed batch/length distribution.

    ``indptr`` is passed from CPU because the C++ plan signature accepts a host
    tensor; the plan is reused for every ``run`` call.
    """
    empty_q = torch.empty(0, dtype=cfg.dtype, device="cpu")
    empty_kv = torch.empty(0, dtype=cfg.dtype, device="cpu")
    return op.plan(
        workspaces.float_ws,
        workspaces.int_ws,
        workspaces.pinned_int_ws,
        inputs["kv_indptr"].to("cpu"),
        cfg.batch_size,
        cfg.num_qo_heads,
        cfg.num_kv_heads,
        cfg.page_size,
        False,  # enable_cuda_graph
        WINDOW_LEFT_NONE,
        LOGITS_SOFT_CAP_NONE,
        cfg.head_dim,
        cfg.head_dim,
        empty_q,
        empty_kv,
    )


def run_args(
    inputs: Dict[str, torch.Tensor],
    cfg,
    plan_info: torch.Tensor,
    workspaces: Workspaces,
    out: torch.Tensor,
    lse: Optional[torch.Tensor] = None,
) -> tuple:
    """Positional argument tuple for ``torch.ops.<name>.run``."""
    return (
        workspaces.float_ws,
        workspaces.int_ws,
        plan_info,
        inputs["q"],
        inputs["k_cache"],
        inputs["v_cache"],
        inputs["kv_indptr"],
        inputs["kv_indices"],
        inputs["kv_last_page_len"],
        out,
        lse,
        KV_LAYOUT_NHD,
        WINDOW_LEFT_NONE,
        None,  # alibi slopes
        LOGITS_SOFT_CAP_NONE,
        inputs["sm_scale"],
        1.0,  # rope_rcp_scale, unused with PosEncodingMode::kNone
        1.0e4,  # rope_rcp_theta, unused with PosEncodingMode::kNone
    )


def run_decode(
    op,
    inputs: Dict[str, torch.Tensor],
    cfg,
    plan_info: torch.Tensor,
    workspaces: Workspaces,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run one decode step. Returns (output, lse); lse is None unless requested.

    The kernel writes lse in base-2 (``m + log2(d)``); multiply by ``ln(2)`` to
    compare against a natural-log reference.
    """
    if out is None:
        out = torch.empty_like(inputs["q"])
    if lse is not None:
        assert lse.shape == (cfg.batch_size, cfg.num_qo_heads)
        assert lse.dtype == torch.float32
    op.run(*run_args(inputs, cfg, plan_info, workspaces, out, lse))
    return out, lse
