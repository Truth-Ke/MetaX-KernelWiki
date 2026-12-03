#!/usr/bin/env python3
"""Generate Markdown source pages for commits marked `include` in reviewed ledgers.

Every page carries the full SHA, GitHub commit URL, parents, classification and the
complete changed-path list (no truncation), so an agent can trace claims without
reading the whole history. For merge commits, `changed_paths` is the first-parent
diff (the ledger records the same convention).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_repos, load_yaml, repo_commit_url, write_if_changed  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402


def yaml_str(value):
    return json.dumps(value, ensure_ascii=False)


TARGET_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])(maca|xcore\d*|c500|c550|c600|mxcc|mxgpu|cucc)(?![a-z0-9])",
    re.IGNORECASE,
)
NV_ONLY_RE = re.compile(
    r"(?<![a-z0-9])(sm89|sm90|sm100|sm_89|sm_90|hopper)(?![a-z0-9])",
    re.IGNORECASE,
)


def derive_chips(repo_id, paths, row):
    """Return (chips, disposition, evidence_paths).

    `target` means the diff itself names a MACA target. `family` means the chip
    label is a repository-family inference, not a target token. A reviewed
    `chips` override wins and is marked as such. No MACA evidence is `unknown`.
    """
    if row.get("chips"):
        evidence = row.get("chips_evidence") or [
            f"reviewed: candidates/reviewed/{repo_id}.yaml"]
        return ([str(c) for c in row["chips"]],
                row.get("chips_disposition") or "reviewed-override",
                evidence)
    hits = [str(p) for p in paths if TARGET_TOKEN_RE.search(str(p))]
    if hits:
        tokens = {match.group(1).lower()
                  for path in hits for match in TARGET_TOKEN_RE.finditer(path)}
        chips = set()
        for token in tokens:
            if token == "c600" or token.startswith(("xcore15", "xcore16")):
                chips.add("c600u")
            elif (token in ("c500", "c550", "maca", "mxcc", "mxgpu", "cucc")
                  or token.startswith("xcore10")):
                chips.update(("c500", "c550"))
        if chips:
            return sorted(chips), "target", hits[:5]
    c500_family = ("mcoplib", "tileops-metax", "mcflashinfer",
                   "flashmla", "flashattn", "mctlass")
    if repo_id in c500_family:
        if paths and all(NV_ONLY_RE.search(str(p)) for p in paths):
            return ["unknown"], "unknown", [str(p) for p in paths[:5]]
        chips = ["c500"] if repo_id == "tileops-metax" else ["c500", "c550"]
        return chips, "family", [f"repo-family: {repo_id}"]
    return ["unknown"], "unknown", []


def main():
    repos = load_repos()
    reviewed_dir = WIKI_ROOT / "candidates" / "reviewed"
    out_root = WIKI_ROOT / "sources" / "commits"
    count = 0
    expected = {}
    for review_path in sorted(reviewed_dir.glob("*.yaml")):
        review = load_yaml(review_path, {}) or {}
        repo_id = review.get("repo")
        if repo_id not in repos:
            continue
        expected[repo_id] = set()
        cfg = repos[repo_id]
        ledger_path = WIKI_ROOT / "candidates" / "commit-ledgers" / f"{repo_id}.jsonl"
        ledger = {}
        if ledger_path.exists():
            for line in ledger_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    ledger[r["sha"]] = r
        for row in review.get("commits") or []:
            if row.get("decision") != "include":
                continue
            sha = row["sha"]
            meta = ledger.get(sha, {})
            paths = list(meta.get("changed_paths") or row.get("files") or [])
            total_paths = len(paths)
            classes = row.get("classification") or []
            tags = ["maca"] if repo_id != "tilekernels-metax" else ["maca", "tilelang"]
            if "hardware-adaptation" in classes:
                tags.append("porting")
            if "kernel-optimization" in classes:
                tags.append("optimization-guide")
            if "correctness-fix" in classes:
                tags.append("debugging")
            if "test-benchmark" in classes:
                tags.append("benchmark-suite")
            chip_list, chips_disposition, chips_evidence = derive_chips(
                repo_id, paths, row)
            chips = "[" + ", ".join(chip_list) + "]"
            notes_mode = row.get("notes_mode") or (
                "reviewed" if row.get("notes") else "none")
            notes_source = row.get("notes_source") or (
                f"candidates/reviewed/{repo_id}.yaml" if row.get("notes") else None)
            body_contract = row.get("body_contract") or "derived"
            front = "\n".join([
                "---",
                f"id: commit-{repo_id}-{sha[:12]}",
                f"repo: {repo_id}",
                f"sha: {sha}",
                f"parents: {json.dumps(meta.get('parents') or [])}",
                f"branch: {json.dumps(str(cfg.get('branch')))}",
                f"date: '{str(meta.get('author_date') or row.get('date', ''))[:19]}'",
                f"title: {yaml_str(row.get('title', ''))}",
                f"url: {repo_commit_url(repo_id, sha)}",
                f"source_category: {row.get('source_category', 'upstream-code')}",
                f"chips: {chips}",
                f"chips_disposition: {chips_disposition}",
                f"chips_evidence: {json.dumps(chips_evidence, ensure_ascii=False)}",
                f"tags: {json.dumps(tags)}",
                f"classification: {json.dumps(classes)}",
                f"inclusion_reason: {yaml_str(row.get('reason', ''))}",
                *([f"notes: {yaml_str(row['notes'])}"] if row.get("notes") else []),
                *([f"notes_source: {yaml_str(notes_source)}"] if notes_source else []),
                f"notes_mode: {notes_mode}",
                f"body_contract: {body_contract}",
                f"changed_paths: {json.dumps(paths, ensure_ascii=False)}",
                f"changed_files_count: {total_paths}",
                "changed_paths_complete: true",
                f"captured_at: '2026-11-30'",
                "---",
                "",
                f"# {row.get('title', sha)}",
                "",
                f"- Repository: `{cfg.get('github')}`",
                f"- Commit: [`{sha[:12]}`]({repo_commit_url(repo_id, sha)}) on branch `{cfg.get('branch')}`",
                f"- Author date: `{row.get('date', '')}`",
                f"- Classification: `{', '.join(classes)}`",
                f"- Inclusion reason: {row.get('reason', '')}",
                f"- Chip provenance: `{chips_disposition}`",
                *([f"- Evidence note: {row['notes']}"] if row.get("notes") else []),
                "",
                "## Changed paths",
                "",
                f"{total_paths} path(s), complete list (no truncation).",
                "",
            ])
            body = front + "\n".join(f"- `{p}`" for p in paths)
            body += "\n\n## Evidence use\n\nThis page records commit-level evidence. It does not by itself\n"
            body += "prove that the change is faster or correct. Promote a kernel variant only\nafter reading the diff, tests and benchmark evidence.\n"
            out = out_root / repo_id / f"{sha[:12]}.md"
            expected.setdefault(repo_id, set()).add(out.name)
            if write_if_changed(out, body):
                count += 1
    removed = 0
    for repo_id, names in expected.items():
        for stale in (out_root / repo_id).glob("*.md"):
            if stale.name not in names:
                stale.unlink()
                removed += 1
    print(f"generated/updated {count} commit source page(s), removed {removed} stale")


if __name__ == "__main__":
    main()
