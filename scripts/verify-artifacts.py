#!/usr/bin/env python3
"""Verify every artifact bundle PROVENANCE.yaml and file SHA256."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_yaml  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402


def main():
    errors = 0
    bundles = 0
    files = 0
    for prov in sorted((WIKI_ROOT / "artifacts").rglob("PROVENANCE.yaml")):
        bundles += 1
        data = load_yaml(prov, {}) or {}
        for field in ("origin_url", "upstream_repo", "license", "retrieved_at",
                      "asset_mode", "source_commit", "files"):
            if field not in data:
                print(f"ERROR {prov}: missing {field}")
                errors += 1
        for f in data.get("files", []):
            files += 1
            local = prov.parent / str(f.get("local_path", ""))
            if not local.exists():
                print(f"ERROR {prov}: missing {f.get('local_path')}")
                errors += 1
                continue
            actual = hashlib.sha256(local.read_bytes()).hexdigest()
            if f.get("sha256") and actual != f["sha256"]:
                print(f"ERROR {prov}: sha256 mismatch {f.get('local_path')}")
                errors += 1
    print(f"{bundles} bundle(s), {files} file(s), {errors} error(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
