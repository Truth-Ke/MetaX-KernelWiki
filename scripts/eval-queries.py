#!/usr/bin/env python3
"""Evaluate the small query test set (Recall@5 / MRR).

Runs query.py as a subprocess so the evaluation exercises the real CLI.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_yaml  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402


def main():
    data = load_yaml(WIKI_ROOT / "data" / "query-tests.yaml", {}) or {}
    tests = data.get("tests", [])
    hits = 0
    reciprocal = 0.0
    rows = []
    for test in tests:
        args = [sys.executable, str(WIKI_ROOT / "scripts" / "query.py"),
                test["question"], "--json", "--limit", "5"]
        for key, value in (test.get("filters") or {}).items():
            args += [f"--{key}", str(value)]
        proc = subprocess.run(args, cwd=str(WIKI_ROOT), capture_output=True, text=True)
        try:
            results = json.loads(proc.stdout)
        except json.JSONDecodeError:
            results = []
        ids = [r["frontmatter"].get("id") for r in results if isinstance(r, dict)]
        rank = next((i + 1 for i, pid in enumerate(ids) if pid in test["expected"]), None)
        if rank:
            hits += 1
            reciprocal += 1.0 / rank
        rows.append((test["id"], rank, ids[:5], test["question"]))
    n = len(tests) or 1
    print(f"tests={len(tests)} recall@5={hits / n:.3f} mrr={reciprocal / n:.3f}")
    for tid, rank, ids, question in rows:
        marker = "HIT" if rank else "MISS"
        print(f"{marker} {tid} rank={rank} q={question!r} top5={ids}")
    # The set is a baseline, not a hard gate; missing pages are reported for triage.
    return 0


if __name__ == "__main__":
    sys.exit(main())
