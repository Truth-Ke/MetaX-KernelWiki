#!/usr/bin/env python3
"""Freeze and report repository snapshots.

Without --update this script only verifies that local HEADs match data/repos.yaml.
With --update it rewrites each repo's head/head_date from the local clone; use
that only when intentionally advancing the wiki snapshot.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_yaml, load_repos  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402


def git(repo, *args):
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip()[:300])
    return p.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="Advance frozen heads to local HEAD")
    args = ap.parse_args()

    repos = load_repos()
    root = Path(str((load_yaml(WIKI_ROOT / "data" / "repos.yaml", {}) or {}).get(
        "clone_root", "/mnt2/kezengxiang/inference/kerenl")))
    ok = True
    for repo_id, cfg in sorted(repos.items()):
        local = root / cfg.get("local_dir", repo_id)
        if not (local / ".git").exists():
            print(f"MISSING {repo_id}: {local}")
            ok = False
            continue
        head = git(local, "rev-parse", "HEAD")
        date = git(local, "log", "-1", "--format=%cI")
        match = head == str(cfg.get("head", ""))
        print(f"{repo_id:24s} frozen={cfg.get('head','')[:12]} local={head[:12]} "
              f"{'OK' if match else 'DRIFT'}")
        if args.update:
            cfg["head"] = head
            cfg["head_date"] = date
        ok = ok and (match or args.update)

    if args.update:
        # keep a human-readable snapshot manifest; repos.yaml remains the source of truth
        lines = ["snapshot_date: '2026-11-30'", "repos:"]
        for repo_id, cfg in sorted(repos.items()):
            lines.append(f"  {repo_id}: {cfg['head']}")
        (WIKI_ROOT / "data" / "snapshot-manifest.yaml").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")
        print("updated data/snapshot-manifest.yaml (repos.yaml not rewritten by this script)")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
