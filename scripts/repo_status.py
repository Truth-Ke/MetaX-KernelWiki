#!/usr/bin/env python3
"""Print current MetaX KernelWiki corpus status."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import iter_pages, load_repos  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="MetaX KernelWiki status")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args()

    pages = list(iter_pages("all"))
    types = Counter(p["ptype"] for p in pages)
    variants = sum(len(p["fm"].get("variants") or []) for p in pages)
    preferred = sum(
        1 for p in pages for v in (p["fm"].get("variants") or [])
        if isinstance(v, dict) and (v.get("selection") or {}).get("status") == "preferred"
    )
    sources = [p for p in pages if p["path"].startswith("sources/")]
    wiki = [p for p in pages if p["path"].startswith("wiki/")]

    ledgers = {}
    for ledger in sorted((WIKI_ROOT / "candidates" / "commit-ledgers").glob("*.jsonl")):
        ledgers[ledger.stem] = sum(1 for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip())

    artifacts = sum(1 for _ in (WIKI_ROOT / "artifacts").rglob("PROVENANCE.yaml"))
    repos = load_repos()

    payload = {
        "wiki_pages": len(wiki),
        "source_pages": len(sources),
        "page_types": dict(sorted(types.items())),
        "kernel_variants": variants,
        "preferred_variants": preferred,
        "ledger_rows": ledgers,
        "artifact_bundles": artifacts,
        "repos": {rid: cfg.get("head") for rid, cfg in sorted(repos.items())},
    }

    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    print("MetaX KernelWiki status")
    print("=======================")
    print(f"wiki pages:       {len(wiki)}")
    print(f"source pages:     {len(sources)}")
    print(f"kernel variants:  {variants} ({preferred} preferred)")
    print(f"artifact bundles: {artifacts}")
    print("\npage types:")
    for k, v in sorted(types.items()):
        print(f"  {k:24s} {v}")
    print("\ncommit ledgers:")
    total = 0
    for repo, count in ledgers.items():
        total += count
        print(f"  {repo:24s} {count}")
    print(f"  {'total':24s} {total}")
    print("\nfrozen repos:")
    for rid, cfg in sorted(repos.items()):
        print(f"  {rid:24s} {cfg.get('branch'):10s} {cfg.get('head', '')[:12]}")


if __name__ == "__main__":
    main()
