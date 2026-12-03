#!/usr/bin/env python3
"""Capture the installed MACA SDK / MCTlass / MCTlassEx environment.

Records versions, compiler, package paths and a SHA256 manifest of every
mctlass/mctlassEx header. Does NOT copy proprietary SDK headers into the wiki.

Outputs:
    sources/sdk/<sdk_version>/environment.md
    sources/sdk/<sdk_version>/header-manifest.sha256
    artifacts/compile/sdk-<sdk_version>/<command>.txt
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import write_if_changed  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402


def parse_pkg_versions(raw):
    versions = {}
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            versions[parts[0]] = parts[1]
    return versions


def header_version(root):
    version_h = root / "version.h"
    if not version_h.exists():
        return "unknown"
    m = re.search(r'version\s*=\s*"([^"]+)"', version_h.read_text(encoding="utf-8", errors="replace"))
    return m.group(1) if m else "unknown"


def smi_field(raw, key):
    m = re.search(rf"^\s*{re.escape(key)}\s*:\s*(\S+)", raw, re.MULTILINE)
    return m.group(1) if m else ""


def run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except Exception as exc:
        return 99, f"{type(exc).__name__}: {exc}"


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


HEADER_SUFFIXES = {".h", ".hpp", ".hxx", ".hh", ".cuh", ".inl"}


def is_header(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in HEADER_SUFFIXES


def header_manifest(root: Path):
    rows = []
    if not root.exists():
        return rows
    for path in sorted(p for p in root.rglob("*") if is_header(p)):
        rows.append((sha256(path), str(path)))
    return rows


def module_counts(root: Path):
    counts = {}
    if not root.exists():
        return counts
    for path in root.rglob("*"):
        if not is_header(path):
            continue
        rel = path.relative_to(root)
        key = rel.parts[0] if len(rel.parts) > 1 else "(top-level)"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def main():
    ap = argparse.ArgumentParser(description="Capture MACA SDK snapshot")
    ap.add_argument("--maca-path", default=os.environ.get("MACA_PATH", "/opt/maca"))
    ap.add_argument("--out-version", help="Override SDK version used in output paths")
    args = ap.parse_args()

    maca_path = Path(args.maca_path)
    include = maca_path / "include"
    mctlass_root = include / "mctlass"
    mctlassex_root = include / "mctlassEx"

    rc_smi, smi = run(["mx-smi", "--show-version"], timeout=30)
    rc_mem, smi_mem = run(["mx-smi", "--show-memory"], timeout=30)
    rc_mxcc, mxcc = run(["mxcc", "--version"], timeout=30)
    rc_torch, torch_info = run([
        "python3", "-c",
        "import torch\n"
        "p=torch.cuda.get_device_properties(0)\n"
        "print('torch', torch.__version__)\n"
        "print('name', p.name)\n"
        "print('cc', p.major, p.minor)\n"
        "for k in ['multi_processor_count','warp_size','max_threads_per_multi_processor',\n"
        "          'max_threads_per_block','shared_memory_per_multiprocessor',\n"
        "          'shared_memory_per_block','regs_per_multiprocessor','L2_cache_size',\n"
        "          'total_memory','memory_clock_rate','memory_bus_width']:\n"
        "    print(k, getattr(p, k))",
    ], timeout=60)
    rc_pkg, pkg_info = run([
        "python3", "-c",
        "from importlib.metadata import version; "
        "mods=['mctlassEx','tilelang','triton','torch']; "
        "[print(m, version(m)) for m in mods]",
    ], timeout=60)

    version = args.out_version
    if not version:
        for line in smi.splitlines():
            if "MACA" in line and ":" in line:
                version = line.split(":", 1)[1].strip().split()[0]
                break
    version = version or "unknown"
    out_dir = WIKI_ROOT / "sources" / "sdk" / version
    artifact_dir = WIKI_ROOT / "artifacts" / "compile" / f"sdk-{version}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "mx-smi-show-version.txt").write_text(smi + "\n", encoding="utf-8")
    (artifact_dir / "mx-smi-show-memory.txt").write_text(smi_mem + "\n", encoding="utf-8")
    (artifact_dir / "mxcc-version.txt").write_text(mxcc + "\n", encoding="utf-8")
    (artifact_dir / "torch-info.txt").write_text(torch_info + "\n", encoding="utf-8")
    (artifact_dir / "package-versions.txt").write_text(pkg_info + "\n", encoding="utf-8")

    rows = header_manifest(mctlass_root) + header_manifest(mctlassex_root)
    manifest = "".join(f"{digest}  {path}\n" for digest, path in rows)
    manifest_name = "header-manifest.sha256"
    (out_dir / manifest_name).parent.mkdir(parents=True, exist_ok=True)
    (out_dir / manifest_name).write_text(manifest, encoding="utf-8")

    counts = {"mctlass": module_counts(mctlass_root), "mctlassEx": module_counts(mctlassex_root)}
    total = len(rows)
    pkgs = parse_pkg_versions(pkg_info)
    compiler_line = mxcc.splitlines()[0].strip() if mxcc else ""
    compiler_version = compiler_line.replace("mxcc version ", "", 1) or "unknown"
    torch_version = pkgs.get("torch", "")
    if not torch_version:
        m = re.search(r"torch\s+(\S+)", torch_info)
        torch_version = m.group(1) if m else "unknown"
    driver_version = smi_field(smi, "KMD") or "unknown"
    device_line = next((ln for ln in torch_info.splitlines() if ln.startswith("name ")), "")
    if "C550" in device_line or "MXC550" in device_line:
        chips = "[c550]"
    elif "C600" in device_line:
        chips = "[c600u]"
    elif "C500" in device_line:
        chips = "[c500]"
    else:
        chips = "[unknown]"
    mctlass_version = header_version(mctlass_root)
    today = date.today().isoformat()
    failed = [name for name, rc in (("mx-smi --show-version", rc_smi),
                                     ("mx-smi --show-memory", rc_mem),
                                     ("mxcc --version", rc_mxcc),
                                     ("torch device query", rc_torch),
                                     ("package versions", rc_pkg)) if rc != 0]
    if failed:
        print("WARNING: capture command(s) failed: " + ", ".join(failed), file=sys.stderr)

    def yaml_list(items):
        if not items:
            return " []"
        return "\n" + "\n".join(f"    - {x}" for x in items)

    env_text = f"""---
id: sdk-maca-{version.replace('.', '-')}
title: MACA SDK {version} environment and MCTlass header manifest
source_category: official-doc
sdk_version: "{version}"
maca_version: "{version}"
compiler: mxcc
compiler_version: "{compiler_version}"
driver_version: "{driver_version}"
torch_version: "{torch_version}"
chips: {chips}
tags: [maca, metax, sdk-header, mctlass, mctlass-ex, build, version]
retrieved_at: "{today}"
header_manifest: "sources/sdk/{version}/{manifest_name}"
package_versions:
  mctlass: "{mctlass_version} (SDK headers)"
  mctlassEx: "{pkgs.get('mctlassEx', 'unknown')}"
  tilelang: "{pkgs.get('tilelang', 'unknown')}"
  triton: "{pkgs.get('triton', 'unknown')}"
  torch: "{torch_version}"
notes: "Header manifest only. Proprietary SDK headers are not copied into the wiki."
---

# MACA SDK {version} environment

This page records the **actual compile-time environment** on the snapshot host,
not a public release note and not the historical public mcTlass repository.

## Versions

| Item | Value |
|---|---|
| MACA SDK | `{version}` |
| MACA path | `{maca_path}` |
| Compiler | `mxcc` |
| mxcc | `{mxcc.splitlines()[0] if mxcc else 'unknown'}` |
| Torch | `{torch_version}` |
| Device | `{device_line or 'unknown'}` |
| TileLang | `{pkgs.get('tilelang', 'unknown')}` (observed) |
| Triton | `{pkgs.get('triton', 'unknown')}` (observed) |
| MCTlassEx package | `{pkgs.get('mctlassEx', 'unknown')}` |

## Header counts

| Root | Files |
|---|---:|
| `include/mctlass` | {len(header_manifest(mctlass_root))} |
| `include/mctlassEx` | {len(header_manifest(mctlassex_root))} |
| total | {total} |

Module counts for `include/mctlass`:

```text
{chr(10).join(f'{k}: {v}' for k, v in counts['mctlass'].items())}
```

## Header manifest

`{manifest_name}` contains `sha256  absolute_path` for every header. Use it to
detect SDK drift; do not treat the public `MetaX-MACA/mcTlass` branch as this
SDK snapshot.

## Evidence limits

- Versions were captured on the host above on {today}.
- The capture chip is the one in the device line; another chip's values are
  family-inherited starting points, not measurements on that chip. A C550-specific
  measured claim still requires a C550 host capture.
- Public SDK release-note claims are recorded separately and are not evidence
  for this local `{version}` installation.
"""
    changed = write_if_changed(out_dir / "environment.md", env_text)
    print(f"SDK {version}: {total} headers -> {out_dir / manifest_name}")
    print(f"environment page {'updated' if changed else 'unchanged'}: {out_dir / 'environment.md'}")
    print(f"command artifacts -> {artifact_dir}")


if __name__ == "__main__":
    main()
