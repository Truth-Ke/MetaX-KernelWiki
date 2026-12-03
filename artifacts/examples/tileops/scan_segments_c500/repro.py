"""C500 differential for TileOPs segmented cumsum/cumprod.

Run against two exports of TileOPs-Metax:
  73995db72b31d13ef871e34c321573471c6a86a8  (segmented scan change)
  2c3d069ab0c8b9d2c0ccea4fb268003c4905e81b  (parent)

  git archive <sha> | tar -x -C <dir>
  PYTHONPATH=<dir>/src CUDA_VISIBLE_DEVICES=2 python3 repro.py

Expected torch values are computed in the same process.
"""
import torch
from tileops._ops.reduction.cumulative import CumprodFwdOp, CumsumFwdOp


if __name__ == "__main__":
    dev = "cuda"
    NAME = "cumsum"
    x = torch.ones(2, 65536, device=dev)
    y = CumsumFwdOp(dim=-1)(x)
    print(NAME, "last:", y[0, -1].item(), "torch:", torch.cumsum(x, -1)[0, -1].item())

    NAME = "cumsum-single"
    x1 = torch.ones(2, 8192, device=dev)
    y1 = CumsumFwdOp(dim=-1)(x1)
    print(NAME, "last:", y1[0, -1].item(), "torch:", torch.cumsum(x1, -1)[0, -1].item())

    NAME = "cumprod"
    xp = torch.full((2, 16384), 1.001, device=dev)
    yp = CumprodFwdOp(dim=-1)(xp)
    print(NAME, "[0,8190]:", yp[0, 8190].item(), "torch:", torch.cumprod(xp, -1)[0, 8190].item())
