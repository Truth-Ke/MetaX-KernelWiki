#!/usr/bin/env python3
"""Check relative Markdown links in the wiki.

External http(s) links are not fetched (offline-friendly). Anchor-only links and
links inside fenced code blocks are ignored.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wiki_root import WIKI_ROOT  # noqa: E402

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
FENCE_RE = re.compile(r"```.*?```", re.DOTALL)


def main():
    missing = []
    checked = 0
    # Audit reports quote example relative paths and are not retrieval content;
    # check only the three knowledge layers plus references.
    roots = [WIKI_ROOT, WIKI_ROOT / "wiki", WIKI_ROOT / "sources",
             WIKI_ROOT / "queries", WIKI_ROOT / "references"]
    seen = set()
    for base in roots:
        if not base.exists():
            continue
        for md in base.rglob("*.md"):
            if md in seen or "audit" in md.parts:
                continue
            seen.add(md)
            text = FENCE_RE.sub("", md.read_text(encoding="utf-8", errors="replace"))
            for match in LINK_RE.finditer(text):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "#", "local:")):
                    continue
                target = target.split("#", 1)[0]
                if not target or target.startswith("data:"):
                    continue
                checked += 1
                if not (md.parent / target).resolve().exists():
                    missing.append((str(md.relative_to(WIKI_ROOT)), target))
    for path, target in missing:
        print(f"BROKEN {path}: {target}")
    print(f"{checked} relative link(s), {len(missing)} broken")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
