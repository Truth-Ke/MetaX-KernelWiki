"""Torch reference for paged batch-decode attention (NHD layout).

The reference mirrors what the McFlashInfer CUDA-core decode kernel computes:
gather the pages for each request, truncate to the request's sequence length,
repeat KV heads for GQA, run the softmax in FP32, and cast the output back to
the input dtype.

Fixed config used by the template:
    batch=4, num_qo_heads=8, num_kv_heads=2, head_dim=128, page_size=16,
    seq_lens=[1, 17, 33, 64], bf16, NHD.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch


@dataclass(frozen=True)
class BatchDecodeConfig:
    batch_size: int = 4
    num_qo_heads: int = 8
    num_kv_heads: int = 2
    head_dim: int = 128
    page_size: int = 16
    seq_lens: Tuple[int, ...] = (1, 17, 33, 64)
    dtype: torch.dtype = torch.bfloat16
    seed: int = 0

    @property
    def group_size(self) -> int:
        return self.num_qo_heads // self.num_kv_heads

    @property
    def sm_scale(self) -> float:
        return 1.0 / math.sqrt(self.head_dim)

    def pages_per_seq(self) -> List[int]:
        return [math.ceil(n / self.page_size) for n in self.seq_lens]


def sequence_lengths(
    kv_indptr: torch.Tensor, kv_last_page_len: torch.Tensor, page_size: int
) -> List[int]:
    """Length of every request in a paged KV cache described by CSR-style indptr."""
    indptr = kv_indptr.tolist()
    last_page_len = kv_last_page_len.tolist()
    return [
        (indptr[b + 1] - indptr[b] - 1) * page_size + last_page_len[b]
        for b in range(len(last_page_len))
    ]


def build_inputs(
    cfg: BatchDecodeConfig = BatchDecodeConfig(),
    device: str = "cuda",
    seed: int | None = None,
) -> Dict[str, torch.Tensor | float | int]:
    """Build a paged KV cache and query batch for one decode step.

    Page ids are a permutation of the allocated pages so that the kernel's
    indirection is exercised instead of relying on identity page ordering.
    """
    if seed is None:
        seed = cfg.seed
    gen = torch.Generator(device=device).manual_seed(seed)

    pages_per_seq = cfg.pages_per_seq()
    indptr_cpu = [0]
    for n in pages_per_seq:
        indptr_cpu.append(indptr_cpu[-1] + n)
    num_pages = indptr_cpu[-1]

    last_page_len_cpu = [
        n - (pages - 1) * cfg.page_size
        for n, pages in zip(cfg.seq_lens, pages_per_seq)
    ]

    kv_indptr = torch.tensor(indptr_cpu, dtype=torch.int32, device=device)
    kv_last_page_len = torch.tensor(
        last_page_len_cpu, dtype=torch.int32, device=device
    )
    # A permutation of the allocated pages: gather is non-contiguous.
    kv_indices = torch.randperm(num_pages, generator=gen, device=device).to(torch.int32)

    q = torch.randn(
        (cfg.batch_size, cfg.num_qo_heads, cfg.head_dim),
        generator=gen,
        device=device,
        dtype=torch.float32,
    ).to(cfg.dtype)
    k_cache = torch.randn(
        (num_pages, cfg.page_size, cfg.num_kv_heads, cfg.head_dim),
        generator=gen,
        device=device,
        dtype=torch.float32,
    ).to(cfg.dtype)
    v_cache = torch.randn(
        (num_pages, cfg.page_size, cfg.num_kv_heads, cfg.head_dim),
        generator=gen,
        device=device,
        dtype=torch.float32,
    ).to(cfg.dtype)

    return {
        "q": q,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "kv_indptr": kv_indptr,
        "kv_indices": kv_indices,
        "kv_last_page_len": kv_last_page_len,
        "sm_scale": cfg.sm_scale,
        "page_size": cfg.page_size,
        "seq_lens": list(cfg.seq_lens),
    }


def _gather_request(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_ids: torch.Tensor,
    seq_len: int,
    page_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return [seq_len, num_kv_heads, head_dim] K/V for one request."""
    k = k_cache.index_select(0, page_ids.long())
    v = v_cache.index_select(0, page_ids.long())
    k = k.reshape(-1, k.size(2), k.size(3))[:seq_len]
    v = v.reshape(-1, v.size(2), v.size(3))[:seq_len]
    return k, v


def reference_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: float,
    page_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Paged decode attention in FP32, returning (bf16 output, FP32 lse).

    Shapes: q [batch, num_qo_heads, head_dim]; k_cache/v_cache
    [num_pages, page_size, num_kv_heads, head_dim]. Layout is NHD.
    """
    batch_size, num_qo_heads, head_dim = q.shape
    num_kv_heads = k_cache.size(2)
    group_size = num_qo_heads // num_kv_heads
    indptr = kv_indptr.tolist()
    seq_lens = sequence_lengths(kv_indptr, kv_last_page_len, page_size)

    out = torch.empty(
        (batch_size, num_qo_heads, head_dim), dtype=torch.float32, device=q.device
    )
    lse = torch.empty(
        (batch_size, num_qo_heads), dtype=torch.float32, device=q.device
    )
    q_fp32 = q.float()

    for b in range(batch_size):
        seq_len = seq_lens[b]
        if seq_len <= 0:
            raise ValueError(f"request {b} has non-positive length {seq_len}")
        page_ids = kv_indices[indptr[b] : indptr[b + 1]]
        if page_ids.numel() != math.ceil(seq_len / page_size):
            raise ValueError(
                f"request {b} has {page_ids.numel()} pages for length {seq_len}"
            )
        k, v = _gather_request(k_cache, v_cache, page_ids, seq_len, page_size)
        # [seq, num_kv_heads, D] -> [seq, num_qo_heads, D], KV head j -> G qo heads.
        k = k.repeat_interleave(group_size, dim=1).float()
        v = v.repeat_interleave(group_size, dim=1).float()
        scores = torch.einsum("hd,shd->hs", q_fp32[b], k) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        lse[b] = torch.logsumexp(scores, dim=-1)
        out[b] = torch.einsum("hs,shd->hd", probs, v)

    return out.to(q.dtype), lse


if __name__ == "__main__":
    cfg = BatchDecodeConfig()
    inputs = build_inputs(cfg)
    out, lse = reference_decode(
        inputs["q"],
        inputs["k_cache"],
        inputs["v_cache"],
        inputs["kv_indptr"],
        inputs["kv_indices"],
        inputs["kv_last_page_len"],
        inputs["sm_scale"],
        inputs["page_size"],
    )
    print("reference out", tuple(out.shape), out.dtype)
    print("reference lse", tuple(lse.shape), lse.dtype)
    print("out abs max", out.float().abs().max().item())
