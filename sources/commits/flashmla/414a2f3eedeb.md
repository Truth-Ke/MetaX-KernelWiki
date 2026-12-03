---
id: commit-flashmla-414a2f3eedeb
repo: flashmla
sha: 414a2f3eedeb5ad3c4a6e89d8641e059519cacc9
parents: []
branch: "main"
date: '2025-02-21T14:31:27'
title: "Initial commit"
url: https://github.com/MetaX-MACA/FlashMLA/commit/414a2f3eedeb5ad3c4a6e89d8641e059519cacc9
source_category: upstream-code
chips: [unknown]
chips_disposition: reviewed-override
chips_evidence: ["reviewed: candidates/reviewed/flashmla.yaml"]
tags: ["maca"]
classification: ["new-kernel"]
inclusion_reason: "kernel-related: new-kernel"
notes: "Upstream DeepSeek FlashMLA initial import (SM90 GMMA); no MACA adaptation in this commit."
notes_source: "candidates/reviewed/flashmla.yaml"
notes_mode: reviewed
body_contract: derived
changed_paths: [".gitignore", ".gitmodules", "LICENSE", "README.md", "csrc/cutlass", "csrc/flash_api.cpp", "csrc/flash_fwd_mla_bf16_sm90.cu", "csrc/flash_fwd_mla_kernel.h", "csrc/flash_mla.h", "csrc/named_barrier.h", "csrc/softmax.h", "csrc/static_switch.h", "csrc/utils.h", "flash_mla/__init__.py", "flash_mla/flash_mla_interface.py", "setup.py", "tests/test_flash_mla.py"]
changed_files_count: 17
changed_paths_complete: true
captured_at: '2026-11-30'
---

# Initial commit

- Repository: `MetaX-MACA/FlashMLA`
- Commit: [`414a2f3eedeb`](https://github.com/MetaX-MACA/FlashMLA/commit/414a2f3eedeb5ad3c4a6e89d8641e059519cacc9) on branch `main`
- Author date: `2025-02-21T14:31:27+08:00`
- Classification: `new-kernel`
- Inclusion reason: kernel-related: new-kernel
- Chip provenance: `reviewed-override`
- Evidence note: Upstream DeepSeek FlashMLA initial import (SM90 GMMA); no MACA adaptation in this commit.

## Changed paths

17 path(s), complete list (no truncation).
- `.gitignore`
- `.gitmodules`
- `LICENSE`
- `README.md`
- `csrc/cutlass`
- `csrc/flash_api.cpp`
- `csrc/flash_fwd_mla_bf16_sm90.cu`
- `csrc/flash_fwd_mla_kernel.h`
- `csrc/flash_mla.h`
- `csrc/named_barrier.h`
- `csrc/softmax.h`
- `csrc/static_switch.h`
- `csrc/utils.h`
- `flash_mla/__init__.py`
- `flash_mla/flash_mla_interface.py`
- `setup.py`
- `tests/test_flash_mla.py`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
