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
    positive_count = 0
    route_count = 0
    route_hits = 0
    for test in tests:
        args = [sys.executable, str(WIKI_ROOT / "scripts" / "query.py"),
                test["question"], "--json", "--limit", "5"]
        for key, value in (test.get("filters") or {}).items():
            for item in value if isinstance(value, list) else [value]:
                if item is True:
                    args.append(f"--{key}")
                elif item is not False:
                    args += [f"--{key}", str(item)]
        proc = subprocess.run(args, cwd=str(WIKI_ROOT), capture_output=True, text=True)
        errors = []
        try:
            results = json.loads(proc.stdout)
            if not isinstance(results, list) or any(not isinstance(r.get("frontmatter"), dict)
                                                     for r in results):
                raise ValueError("expected result objects with frontmatter")
        except (AttributeError, ValueError) as exc:
            errors.append(f"invalid query JSON: {exc}")
            results = []
        if proc.returncode != test.get("exit", 0):
            errors.append(f"exit {proc.returncode}: {proc.stderr.strip()}")
        ids = [r["frontmatter"].get("id") for r in results]
        rank = None
        if "expected" in test:
            positive_count += 1
            rank = next((i + 1 for i, pid in enumerate(ids) if pid in test["expected"]), None)
            if rank and not errors:
                hits += 1
                reciprocal += 1.0 / rank
                if rank > test.get("within", 5):
                    errors.append(f"expected result in top {test['within']}, got rank {rank}")
            else:
                errors.append("expected result absent or query failed")
        if "top" in test:
            route_count += 1
            if ids and ids[0] in test["top"]:
                route_hits += 1
            else:
                errors.append(f"expected top result in {test['top']}")
        if "contract" in test:
            top_contracts = results[0].get("contract_matches", []) if results else []
            if not any(c.get("contract_id") == test["contract"]
                       and c.get("status") == test.get("contract_status", "exact") for c in top_contracts):
                errors.append(f"expected top contract {test['contract']}")
        if test.get("empty") and ids:
            errors.append("expected an empty result")
        if "diagnostic" in test and test["diagnostic"] not in proc.stderr:
            errors.append(f"missing diagnostic {test['diagnostic']!r}")
        rows.append((test["id"], rank, ids, errors))
    n = positive_count or 1
    print(f"tests={len(tests)} recall@5={hits / n:.3f} mrr={reciprocal / n:.3f} "
          f"top1={route_hits}/{route_count}")
    for tid, rank, ids, errors in rows:
        print(f"{'FAIL' if errors else 'PASS'} {tid} rank={rank} top5={ids}")
        for error in errors:
            print(f"  {error}")
    return 1 if not tests or any(errors for _, _, _, errors in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
