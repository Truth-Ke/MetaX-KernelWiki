---
id: sdk-maca-3-8-2-6
title: MACA SDK 3.8.2.6 environment and MCTlass header manifest
source_category: official-doc
sdk_version: "3.8.2.6"
maca_version: "3.8.2.6"
compiler: mxcc
compiler_version: "1.0.0 (890c70f3aa)"
driver_version: "2.15.9"
torch_version: "2.10.0+metax3.8.2.2"
chips: [c500]
tags: [maca, metax, sdk-header, mctlass, mctlass-ex, build, version]
retrieved_at: "2026-11-30"
header_manifest: "sources/sdk/3.8.2.6/header-manifest.sha256"
package_versions:
  mctlass: "2.10.0 (SDK headers)"
  mctlassEx: "0.1.1+metax3.8.2.2torch2.10"
  tilelang: "0.1.9+maca"
  triton: "3.6.0+metax3.8.2.2"
  torch: "2.10.0+metax3.8.2.2"
notes: "Header manifest only. Proprietary SDK headers are not copied into the wiki."
---

# MACA SDK 3.8.2.6 environment

This page records the **actual compile-time environment** on the snapshot host,
not a public release note and not the historical public mcTlass repository.

## Versions

| Item | Value |
|---|---|
| MACA SDK | `3.8.2.6` |
| MACA path | `/opt/maca` |
| Compiler | `mxcc` |
| mxcc | `mxcc version 1.0.0 (890c70f3aa)` |
| Torch | `2.10.0+metax3.8.2.2` |
| Device | `name MetaX C500` |
| TileLang | `0.1.9+maca` (observed) |
| Triton | `3.6.0+metax3.8.2.2` (observed) |
| MCTlassEx package | `0.1.1+metax3.8.2.2torch2.10` |

## Header counts

| Root | Files |
|---|---:|
| `include/mctlass` | 652 |
| `include/mctlassEx` | 1 |
| total | 653 |

Module counts for `include/mctlass`:

```text
(top-level): 44
arch: 23
conv: 66
epilogue: 143
frontend_op: 9
gemm: 257
layout: 9
library: 7
platform: 1
reduction: 12
thread: 1
transform: 26
util: 54
```

## Header manifest

`header-manifest.sha256` contains `sha256  absolute_path` for every header. Use it to
detect SDK drift; do not treat the public `MetaX-MACA/mcTlass` branch as this
SDK snapshot.

## Evidence limits

- Versions were captured on the host above on 2026-11-30.
- C550 was not present on this host; C550 compile/runtime claims remain unverified.
- Public SDK release-note claims are recorded separately and are not evidence
  for this local `3.8.2.6` installation.
