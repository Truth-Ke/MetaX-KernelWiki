#!/usr/bin/env python3
"""Generate candidates/kernel-variants.yaml from kernel page frontmatter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import iter_pages, write_if_changed  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402


def main():
    rows = []
    for page in iter_pages("wiki"):
        if page["ptype"] != "wiki-kernel":
            continue
        fm = page["fm"]
        for v in fm.get("variants") or []:
            if not isinstance(v, dict):
                continue
            app = v.get("applicability") or {}
            corr = v.get("correctness") or {}
            perf = v.get("performance") or {}
            sel = v.get("selection") or {}
            rows.append({
                "kernel_id": fm.get("id"),
                "variant_id": v.get("variant_id"),
                "repository": v.get("repository"),
                "source_commit": v.get("source_commit"),
                "code_path": v.get("code_path"),
                "code_sha256": v.get("code_sha256"),
                "backend": v.get("backend"),
                "language": v.get("language"),
                "chips": app.get("chips", []),
                "dtypes": app.get("dtypes", []),
                "correctness": corr.get("status"),
                "benchmark": perf.get("status"),
                "selection": sel.get("status"),
                "page": page["path"],
            })
    rows.sort(key=lambda r: (r["kernel_id"] or "", r["variant_id"] or ""))
    lines = [
        "# Generated from wiki/kernels/*.yaml frontmatter; do not edit.",
        f"generated_by: scripts/generate-variant-ledger.py",
        f"variant_count: {len(rows)}",
        "variants:",
    ]
    for r in rows:
        lines.append(f"  - kernel_id: {r['kernel_id']}")
        lines.append(f"    variant_id: {r['variant_id']}")
        lines.append(f"    repository: {r['repository']}")
        lines.append(f"    source_commit: {r['source_commit']}")
        lines.append(f"    code_path: {json.dumps(r['code_path'], ensure_ascii=False)}")
        lines.append(f"    code_sha256: {r['code_sha256']}")
        lines.append(f"    backend: {r['backend']}")
        lines.append(f"    language: {r['language']}")
        lines.append(f"    chips: {json.dumps(r['chips'])}")
        lines.append(f"    dtypes: {json.dumps(r['dtypes'])}")
        lines.append(f"    correctness: {r['correctness']}")
        lines.append(f"    benchmark: {r['benchmark']}")
        lines.append(f"    selection: {r['selection']}")
        lines.append(f"    page: {r['page']}")
    text = "\n".join(lines) + "\n"
    changed = write_if_changed(WIKI_ROOT / "candidates" / "kernel-variants.yaml", text)
    print(f"{len(rows)} variants -> candidates/kernel-variants.yaml"
          f"{' (updated)' if changed else ' (unchanged)'}")


if __name__ == "__main__":
    main()
