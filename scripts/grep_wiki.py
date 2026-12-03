#!/usr/bin/env python3
"""Regex text search across MetaX KernelWiki pages.

Examples:
    grep_wiki.py "rms_norm" --only sources
    grep_wiki.py "mctlass" "MacaGemm" --any
    grep_wiki.py "wave_size" --only wiki --context 2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import iter_pages  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Regex search MetaX KernelWiki")
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--only", choices=["all", "wiki", "sources"], default="all")
    ap.add_argument("--any", action="store_true", help="Match if any pattern matches (default: all)")
    ap.add_argument("--ignore-case", action="store_true", default=True)
    ap.add_argument("--case-sensitive", action="store_true")
    ap.add_argument("--context", type=int, default=0)
    ap.add_argument("--max", type=int, default=0, help="Max matching files (0 = unlimited)")
    ap.add_argument("--body-only", action="store_true",
                    help="Skip YAML frontmatter when searching")
    ap.add_argument("--json", action="store_true", dest="as_json")
    ap.add_argument("--strict", action="store_true",
                    help="Exit with status 3 when nothing matches (default: exit 0)")
    args = ap.parse_args()

    flags = 0 if args.case_sensitive else re.IGNORECASE
    regexes = []
    for pattern in args.patterns:
        try:
            regexes.append(re.compile(pattern, flags))
        except re.error as exc:
            print(f"Invalid regex {pattern!r}: {exc}", file=sys.stderr)
            sys.exit(2)

    results = []
    seen = 0
    for page in iter_pages(args.only):
        text = page["body"]
        if not args.body_only:
            try:
                text = (WIKI_ROOT / page["path"]).read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
        lines = text.splitlines()
        matches = []
        for i, line in enumerate(lines):
            hits = [r.search(line) for r in regexes]
            ok = any(hits) if args.any else all(hits)
            if ok:
                lo = max(0, i - args.context)
                hi = min(len(lines), i + args.context + 1)
                matches.append({
                    "line": i + 1,
                    "text": line,
                    "context": lines[lo:hi] if args.context else None,
                })
        if not matches:
            continue
        results.append({"path": page["path"], "id": page["fm"].get("id", ""),
                        "title": page["fm"].get("title", ""), "matches": matches[:20]})

    total_files = len(results)
    if args.max:
        results = results[:args.max]
        if total_files > len(results):
            print(f"# showing {len(results)} of {total_files} files; raise --max to see all",
                  file=sys.stderr)

    if args.as_json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        if args.strict and not results:
            sys.exit(3)
        return

    if not results:
        print("No matches.")
        if args.strict:
            sys.exit(3)
        return

    for item in results:
        print(f"## {item['path']}  [{item['id']}] {item['title']}")
        for m in item["matches"]:
            if args.context:
                print(f"  {m['line']}-: " + "\n      ".join(m["context"]))
            else:
                print(f"  {m['line']}: {m['text'].strip()}")
        print()
    print(f"# {len(results)} file(s) matched")


if __name__ == "__main__":
    main()
