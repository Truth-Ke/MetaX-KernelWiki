#!/usr/bin/env python3
"""Generate complete commit ledgers for the frozen repository snapshots.

Every commit reachable from the pinned HEAD gets one JSONL row. This is an
index, not a wiki page: `scripts/classify-commits.py` and human/agent review
decide which rows become source pages.

Usage:
    sync-commits.py                     # all repos, with patch ids
    sync-commits.py --no-patch-id       # faster structural ledger
    sync-commits.py --repos mcoplib flashmla
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_yaml, load_repos  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402


def run(cmd, cwd=None, input_bytes=None):
    return subprocess.run(cmd, cwd=cwd, input=input_bytes, capture_output=True)


def git(repo, *args, input_bytes=None):
    proc = run(["git", "-c", "core.quotePath=false", "-C", str(repo), *args], input_bytes=input_bytes)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip()[:500])
    return proc.stdout


def patch_id(repo, sha):
    try:
        diff = git(repo, "diff-tree", "--no-commit-id", "--root", "-p", sha)
        proc = run(["git", "-C", str(repo), "patch-id", "--stable"], input_bytes=diff)
        if proc.returncode == 0:
            fields = proc.stdout.decode("utf-8", "replace").split()
            return fields[0] if fields else ""
    except Exception:
        pass
    return ""


def classify(subject, paths, is_merge):
    s = subject.lower()
    p = " ".join(paths).lower()
    classes = []
    if is_merge:
        classes.append("upstream-sync")
    if re.search(r"(^|\W)(fix|fixes|fixfor|bug|bugfix|bugfixes|debug|debugging|correct|correction|accuracy|nan|overflow)\b", s):
        classes.append("correctness-fix")
    if re.search(r"\b(perf|performance|optimi[sz]e|optimi[sz]ation|tune|speed|latency|throughput|faster)\b", s):
        classes.append("kernel-optimization")
    if re.search(r"(add|support|implement|introduce).*(^|[^a-z0-9])(kernel|attention|gemm|moe|mla)([^a-z0-9]|$)", s):
        classes.append("new-kernel")
    if re.search(r"(maca|xcore|c500|c550|c600|mxcc|mctlass)", s) or re.search(r"(maca|xcore|c500|c550|c600|mxcc|mctlass)", p):
        classes.append("hardware-adaptation")
    if re.search(r"(refactor|rename|cleanup|reorganize)", s):
        classes.append("refactor")
    if re.search(r"(test|benchmark|bench)", p) and not has_kernel_source(paths):
        classes.append("test-benchmark")
    if paths and all(re.search(r"(\.md$|docs?/|readme|license)", x.lower()) for x in paths):
        classes.append("documentation")
    if re.search(r"(^|/)(cmake|makefile|setup\.py|pyproject|build|docker|\.github|compile|mxcc|cucc)(/|\.|$)", p):
        classes.append("build-compiler")
    # Only a genuine repository initial import is treated as a new kernel when
    # no subject token matched. A generic "many headers changed" fallback
    # mislabels revert/sync/performance commits as new-kernel.
    if not classes and re.match(r"^(init|initial commit|initial import)\b", s) \
            and len(paths) >= 5 and has_kernel_source(paths):
        classes.append("new-kernel")
    return classes or ["irrelevant"]


KERNEL_HINT = re.compile(
    r"(^|/)(kernel|kernels|csrc|src|op|ops|include|triton|tilelang|mctlass|cute)/"
    r"|(kernel|gemm|attention|mla|moe|norm|rope|quant|sampl|reduction|softmax)",
    re.IGNORECASE,
)
KERNEL_EXT = {".cu", ".cuh", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".inl", ".py", ".pyx", ".ptx"}


def has_kernel_source(paths):
    """True when at least one changed file is kernel source, not test/docs."""
    for path in paths:
        low = path.lower()
        if Path(low).suffix not in KERNEL_EXT:
            continue
        if any(token in low for token in ("test", "bench", "docs/", ".github/")):
            continue
        return True
    return False


def is_kernel_related(paths):
    for path in paths:
        low = path.lower()
        if Path(low).suffix not in KERNEL_EXT:
            continue
        if any(token in low for token in ("test", "bench", "docs/", ".github/")):
            continue
        if KERNEL_HINT.search(path):
            return True
    return False


def parse_log(raw):
    blocks = raw.decode("utf-8", "replace").split("\x1e")
    for block in blocks:
        block = block.strip("\n")
        if not block:
            continue
        lines = block.splitlines()
        header = lines[0].split("\x1f")
        if len(header) != 5:
            continue
        sha, parents, author_date, committer_date, subject = header
        paths = [ln.strip() for ln in lines[1:] if ln.strip()]
        yield sha, parents, author_date, committer_date, subject, paths


def main():
    ap = argparse.ArgumentParser(description="Sync commit ledgers")
    ap.add_argument("--repos", nargs="*", help="Repository ids (default: all)")
    ap.add_argument("--no-patch-id", action="store_true", help="Skip patch-id computation")
    ap.add_argument("--reclassify-only", action="store_true",
                    help="Recompute classification/kernel_related in existing ledgers")
    ap.add_argument("--refresh-paths", action="store_true",
                    help="Recompute changed_paths with rename detection disabled")
    ap.add_argument("--out-dir", default=str(WIKI_ROOT / "candidates" / "commit-ledgers"))
    args = ap.parse_args()

    repos = load_repos()
    selected = args.repos or sorted(repos)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clone_root = Path(str((load_yaml(WIKI_ROOT / "data" / "repos.yaml", {}) or {}).get(
        "clone_root", "/mnt2/kezengxiang/inference/kerenl")))

    for repo_id in selected:
        cfg = repos.get(repo_id)
        if not cfg:
            print(f"skip unknown repo {repo_id}", file=sys.stderr)
            continue
        repo = clone_root / cfg.get("local_dir", repo_id)
        if not (repo / ".git").exists():
            print(f"skip {repo_id}: no clone at {repo}", file=sys.stderr)
            continue
        if args.reclassify_only or args.refresh_paths:
            ledger = out_dir / f"{repo_id}.jsonl"
            if not ledger.exists():
                print(f"skip {repo_id}: no ledger at {ledger}", file=sys.stderr)
                continue
            rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
            changed = 0
            for row in rows:
                if args.refresh_paths:
                    parents = [str(p) for p in (row.get("parents") or [])]
                    if row.get("is_merge") and parents:
                        listing = git(repo, "diff-tree", "--no-commit-id", "--name-only",
                                      "-r", "--no-renames", parents[0], row["sha"])
                    else:
                        listing = git(repo, "diff-tree", "--no-commit-id", "--name-only",
                                      "-r", "--root", "--no-renames", row["sha"])
                    paths = [ln.strip() for ln in listing.decode("utf-8", "replace").splitlines()
                             if ln.strip()]
                    if paths != row.get("changed_paths"):
                        changed += 1
                    row["changed_paths"] = paths
                    row["files_changed_count"] = len(paths)
                if args.reclassify_only:
                    row["classification"] = classify(row["subject"], row.get("changed_paths") or [],
                                                     row.get("is_merge", False))
                    row["kernel_related"] = is_kernel_related(row.get("changed_paths") or [])
            text = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n"
            ledger.write_text(text, encoding="utf-8")
            action = "reclassified" if args.reclassify_only else "refreshed paths"
            print(f"{repo_id}: {action} for {len(rows)} commits ({changed} path lists changed)")
            continue
        head = cfg["head"]
        try:
            git(repo, "rev-parse", "--verify", f"{head}^{{commit}}")
        except RuntimeError:
            print(f"skip {repo_id}: frozen head {head} not present", file=sys.stderr)
            continue

        fmt = "%x1e%H%x1f%P%x1f%aI%x1f%cI%x1f%s"
        raw = git(repo, "log", "--topo-order", "--no-renames", f"--format={fmt}", "--name-only", head)
        rows = []
        for sha, parents, adate, cdate, subject, paths in parse_log(raw):
            is_merge = len(parents.split()) > 1
            if is_merge:
                plist = parents.split()
                if plist:
                    listing = git(repo, "diff-tree", "--no-commit-id", "--name-only",
                                  "-r", "--no-renames", plist[0], sha)
                    paths = [ln.strip() for ln in listing.decode("utf-8", "replace").splitlines()
                             if ln.strip()]
            rows.append({
                "repo": repo_id,
                "sha": sha,
                "parents": parents.split(),
                "author_date": adate,
                "committer_date": cdate,
                "subject": subject,
                "changed_paths": paths,
                "files_changed_count": len(paths),
                "patch_id": "" if (args.no_patch_id or is_merge) else patch_id(repo, sha),
                "is_merge": is_merge,
                "classification": classify(subject, paths, is_merge),
                "disposition": "pending",
                "kernel_related": is_kernel_related(paths),
            })

        out = out_dir / f"{repo_id}.jsonl"
        text = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n"
        out.write_text(text, encoding="utf-8")
        kernel_rows = sum(1 for r in rows if r["kernel_related"])
        print(f"{repo_id}: {len(rows)} commits ({kernel_rows} kernel-related) -> {out}")


if __name__ == "__main__":
    main()
