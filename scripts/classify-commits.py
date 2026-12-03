#!/usr/bin/env python3
"""Turn commit ledgers into editorial review records.

Reads candidates/commit-ledgers/<repo>.jsonl and writes
candidates/reviewed/<repo>.yaml with include / defer / exclude decisions.

This is a triage aid, not the final truth: every `include` row still needs a
source page and, where useful, an artifact bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_repos, write_if_changed  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402

INTERESTING = {
    "new-kernel", "kernel-optimization", "algorithm-change",
    "hardware-adaptation", "correctness-fix", "performance-fix",
}
EXCLUDE = {"documentation", "build-compiler", "test-benchmark", "irrelevant"}


def decide(row):
    classes = set(row.get("classification") or [])
    if row.get("is_merge") and not classes & INTERESTING:
        return "exclude", "merge commit with no kernel-relevant class"
    if not row.get("kernel_related"):
        return "exclude", "no kernel source path in changed files"
    if classes & INTERESTING:
        return "include", "kernel-related: " + ", ".join(sorted(classes & INTERESTING))
    if classes == {"irrelevant"}:
        return "defer", "kernel paths present but no commit class matched"
    if classes <= EXCLUDE:
        return "defer", ("kernel source changed but only classified as: "
                         + ", ".join(sorted(classes)) + "; retained in ledger")
    return "defer", "kernel path present but no clear optimization/algorithm class"


def main():
    ap = argparse.ArgumentParser(description="Classify commit ledgers")
    ap.add_argument("--max-include", type=int, default=40,
                    help="Max include rows per repo (most recent first)")
    ap.add_argument("--repos", nargs="*")
    args = ap.parse_args()

    repos = load_repos()
    selected = args.repos or sorted(repos)
    ledger_dir = WIKI_ROOT / "candidates" / "commit-ledgers"
    out_dir = WIKI_ROOT / "candidates" / "reviewed"
    out_dir.mkdir(parents=True, exist_ok=True)

    for repo_id in selected:
        ledger = ledger_dir / f"{repo_id}.jsonl"
        if not ledger.exists():
            print(f"skip {repo_id}: no ledger")
            continue
        rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
        included = []
        counts = {"include": 0, "defer": 0, "exclude": 0}
        commit_rows = []
        for row in rows:
            decision, reason = decide(row)
            if decision == "include" and len(included) >= args.max_include:
                decision, reason = "defer", "include cap reached; keep in ledger"
            counts[decision] += 1
            if decision == "include":
                included.append(row)
            if decision != "exclude" or row.get("kernel_related"):
                commit_rows.append({
                    "sha": row["sha"],
                    "title": row["subject"],
                    "date": row["author_date"],
                    "decision": decision,
                    "reason": reason,
                    "classification": row.get("classification", []),
                    "files": (row.get("changed_paths") or [])[:12],
                })

        lines = [
            f"repo: {repo_id}",
            f"snapshot_sha: {repos[repo_id]['head']}",
            "reviewed_at: '2026-11-30'",
            f"total_commits: {len(rows)}",
            f"included: {counts['include']}",
            f"excluded: {counts['exclude']}",
            f"deferred: {counts['defer']}",
            "commits:",
        ]
        for row in commit_rows:
            lines.append(f"  - sha: {row['sha']}")
            lines.append(f"    title: {json.dumps(row['title'], ensure_ascii=False)}")
            lines.append(f"    date: '{row['date']}'")
            lines.append(f"    decision: {row['decision']}")
            lines.append(f"    reason: {json.dumps(row['reason'], ensure_ascii=False)}")
            lines.append(f"    classification: {json.dumps(row['classification'])}")
            if row["files"]:
                lines.append("    files:")
                for f in row["files"]:
                    lines.append(f"      - {json.dumps(f, ensure_ascii=False)}")
        text = "\n".join(lines) + "\n"
        changed = write_if_changed(out_dir / f"{repo_id}.yaml", text)
        print(f"{repo_id}: {len(rows)} commits, include={counts['include']} "
              f"defer={counts['defer']} exclude={counts['exclude']}"
              f"{' (updated)' if changed else ''}")


if __name__ == "__main__":
    main()
