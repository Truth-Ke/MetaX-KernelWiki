#!/usr/bin/env python3
"""Read exact kernel source from a pinned repository snapshot.

The wiki never copies whole repositories; this tool resolves a variant's
`repository`, `source_commit` and `code_path`, reads the file from the local
frozen clone, and verifies the commit and (when present) the recorded SHA256.

Examples:
    get_code.py --kernel kernel-rmsnorm
    get_code.py --kernel kernel-rmsnorm --variant rmsnorm-mcoplib-vllm --lines 1:120
    get_code.py --repo mcoplib --commit 39511c53f37e309128284b5fd0097cbe3ee721de \
        --path kernel/rms_norm_vllm.cuh --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    iter_pages,
    load_yaml,
    repo_commit_url,
    repo_file_url,
    repo_local_path,
)
from _wiki_root import WIKI_ROOT  # noqa: E402


def find_kernel_page(kernel_id: str):
    for page in iter_pages("wiki"):
        if str(page["fm"].get("id", "")) == kernel_id:
            return page
    return None


def run_git(repo: Path, *args, binary=False):
    cmd = ["git", "-C", str(repo), *args]
    proc = subprocess.run(cmd, capture_output=True, text=False if binary else True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace") if binary else proc.stderr
        raise RuntimeError(f"git {' '.join(args)} failed: {err.strip()[:500]}")
    return proc.stdout


SELECTION_RANK = {"preferred": 0, "supported": 1, "experimental": 2,
                  "deprecated": 3, "unknown": 4}


def selection_status(variant):
    return (variant.get("selection") or {}).get("status", "unknown")


def variant_statuses(variant):
    app = variant.get("applicability") or {}
    return {
        "selection": selection_status(variant),
        "chips": list(app.get("chips") or []),
        "correctness": (variant.get("correctness") or {}).get("status"),
        "benchmark": (variant.get("performance") or {}).get("status"),
    }


def resolve_variant(kernel_page, variant_id=None, chip=None):
    variants = [v for v in (kernel_page["fm"].get("variants") or []) if isinstance(v, dict)]
    if not variants:
        raise SystemExit(f"Kernel page {kernel_page['fm'].get('id')} has no variants.")
    if variant_id:
        for v in variants:
            if v.get("variant_id") == variant_id:
                return v
        raise SystemExit(f"Variant {variant_id!r} not found. Available: "
                         + ", ".join(v.get("variant_id", "?") for v in variants))
    pool = variants
    if chip:
        pool = [v for v in variants
                if chip in ((v.get("applicability") or {}).get("chips") or [])]
        if not pool:
            raise SystemExit(f"No variant of {kernel_page['fm'].get('id')} lists chip {chip!r}. "
                             "Use --variant to pick one explicitly.")
    # Prefer a live, supported variant over an unbuilt experimental one that
    # happens to appear first on the page. Stable sort keeps page order within
    # a status rank.
    pool = sorted(pool, key=lambda v: SELECTION_RANK.get(selection_status(v), 5))
    chosen = pool[0]
    if selection_status(chosen) != "preferred":
        print("# no preferred variant; candidates ranked by selection status:",
              file=sys.stderr)
        for v in pool:
            st = variant_statuses(v)
            print(f"#   {v.get('variant_id', '?')} "
                  f"selection={st['selection']} "
                  f"correctness={st['correctness'] or 'unknown'} "
                  f"benchmark={st['benchmark'] or 'unknown'}",
                  file=sys.stderr)
    return chosen


def parse_lines(spec: str):
    if not spec:
        return None
    if ":" in spec:
        a, b = spec.split(":", 1)
    elif "-" in spec:
        a, b = spec.split("-", 1)
    else:
        a, b = spec, spec
    start = int(a) if a.strip() else 1
    end = int(b) if b.strip() else None
    return start, end


def print_header(repo_id, full_sha, clean_path, actual_sha, code_sha256,
                 sha_match, variant, chip=None, variant_id=None, stream=None):
    """Print the provenance header the trace-code stop gate reads.

    Kept separate from the body so `--output` can still emit it (to stderr,
    leaving stdout free for --json).
    """
    stream = stream or sys.stdout
    print(f"# {repo_id} @ {full_sha}", file=stream)
    if variant is not None:
        st = variant_statuses(variant)
        chips = ", ".join(str(c) for c in st["chips"]) or "-"
        selected = (f" (selected by --chip {chip})"
                    if chip and not variant_id else "")
        print(f"# variant: {variant.get('variant_id', '?')}{selected}", file=stream)
        print(f"# selection: {st['selection']}", file=stream)
        print(f"# chips: {chips}", file=stream)
        print(f"# correctness: {st['correctness'] or 'unknown'}", file=stream)
        print(f"# benchmark: {st['benchmark'] or 'unknown'}", file=stream)
    print(f"# commit: {repo_commit_url(str(repo_id), full_sha)}", file=stream)
    print(f"# file:   {repo_file_url(str(repo_id), full_sha, clean_path)}",
          file=stream)
    print(f"# path: {clean_path}", file=stream)
    if not code_sha256:
        sha_status = " (no recorded hash; not verified)"
    elif sha_match:
        sha_status = " (matches wiki)"
    else:
        sha_status = " (MISMATCH; not verified)"
    print(f"# sha256: {actual_sha}{sha_status}", file=stream)
    if code_sha256 and not sha_match:
        print(f"# WARNING: wiki records {code_sha256}", file=stream)


def print_hash_mismatch(actual_sha, code_sha256, stream=None):
    """Report a recorded-hash mismatch explicitly before exiting 3."""
    stream = stream or sys.stderr
    print(f"# HASH MISMATCH: recorded code_sha256 {code_sha256} "
          f"does not match file at commit; actual {actual_sha}", file=stream)


def read_template(args):
    page = next((p for p in iter_pages("wiki:template") if p["fm"].get("id") == args.template), None)
    if not page:
        raise ValueError(f"Template not found: {args.template}")
    base = (WIKI_ROOT / page["fm"]["template_path"]).resolve()
    if not base.is_relative_to((WIKI_ROOT / "artifacts/templates").resolve()):
        raise ValueError("Template path is outside artifacts/templates")
    provenance = load_yaml(base / "PROVENANCE.yaml", {})
    entries = {f["local_path"]: f["sha256"] for f in provenance.get("files", [])}
    if not entries:
        raise ValueError("Template has no pinned file manifest")
    result = {"template": args.template, "tree": str(base.relative_to(WIKI_ROOT)),
              "source_commit": provenance.get("source_commit")}
    if args.path:
        path = (base / args.path).resolve()
        if args.path not in entries or not path.is_relative_to(base):
            raise ValueError(f"File is not declared in template provenance: {args.path}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entries[args.path]:
            raise ValueError(f"Template source hash mismatch: {args.path}")
        content = data.decode("utf-8")
        if args.lines:
            start, end = parse_lines(args.lines)
            content = "".join(content.splitlines(keepends=True)[start - 1:end])
        if args.output:
            Path(args.output).write_text(content, encoding="utf-8")
        result.update(path=args.path, sha256=entries[args.path], source=content)
    else:
        result["files"] = sorted(entries)
    if args.as_json:
        print(json.dumps(result, indent=2))
    elif args.path and not args.output:
        sys.stdout.write(result["source"])
    elif not args.path:
        print("\n".join(f"{result['tree']}/{name}" for name in result["files"]))


def main():
    ap = argparse.ArgumentParser(description="Read pinned kernel source")
    ap.add_argument("--kernel", help="Kernel page id, e.g. kernel-rmsnorm")
    ap.add_argument("--template", help="Template page id; list pinned files or read --path")
    ap.add_argument("--variant", help="Variant id (default: highest-ranked by selection status)")
    ap.add_argument("--chip", help="With --kernel and no --variant, restrict to "
                                   "variants whose applicability lists this chip, e.g. c550")
    ap.add_argument("--repo", help="Repository id (alternative to --kernel)")
    ap.add_argument("--commit", help="Commit SHA (alternative to --kernel)")
    ap.add_argument("--path", help="Repository-relative code path")
    ap.add_argument("--lines", help="Line range, e.g. 1:120 or 40-80")
    ap.add_argument("--list-variants", action="store_true")
    ap.add_argument("--json", action="store_true", dest="as_json")
    ap.add_argument("--output", help="Write source body to this file")
    args = ap.parse_args()
    if args.template:
        try:
            read_template(args)
        except (ValueError, OSError) as exc:
            ap.error(str(exc))
        return

    code_sha256 = None
    if args.kernel:
        page = find_kernel_page(args.kernel)
        if page is None:
            print(f"Kernel page not found: {args.kernel}", file=sys.stderr)
            sys.exit(1)
        variants = [v for v in (page["fm"].get("variants") or []) if isinstance(v, dict)]
        if args.list_variants:
            for v in variants:
                app = v.get("applicability") or {}
                print(f"{v.get('variant_id')}\t{v.get('repository')}\t{v.get('source_commit')}\t"
                      f"{v.get('code_path')}\tchips={app.get('chips')}")
            return
        variant = resolve_variant(page, args.variant, args.chip)
        repo_id = variant.get("repository")
        commit = variant.get("source_commit")
        code_path = variant.get("code_path")
        code_sha256 = variant.get("code_sha256")
    else:
        if not (args.repo and args.commit and args.path):
            ap.error("Provide --kernel, or all of --repo --commit --path")
        repo_id, commit, code_path = args.repo, args.commit, args.path
        variant = None

    repo = repo_local_path(str(repo_id))
    if repo is None or not (repo / ".git").exists():
        print(f"Local clone not found for repo {repo_id}: {repo}", file=sys.stderr)
        sys.exit(1)

    try:
        full_sha = run_git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").strip()
    except RuntimeError as exc:
        print(f"Commit {commit} is not present in local clone {repo}.\n{exc}", file=sys.stderr)
        sys.exit(1)

    clean_path = str(code_path).lstrip("/")
    if ".." in Path(clean_path).parts:
        print(f"Refusing suspicious code path: {code_path}", file=sys.stderr)
        sys.exit(1)

    try:
        raw = run_git(repo, "show", f"{full_sha}:{clean_path}", binary=True)
    except RuntimeError as exc:
        print(f"File {clean_path} does not exist at {full_sha}.\n{exc}", file=sys.stderr)
        sys.exit(1)

    actual_sha = hashlib.sha256(raw).hexdigest()
    hash_checked = bool(code_sha256)
    sha_match = True
    if code_sha256:
        sha_match = (actual_sha == code_sha256)
    else:
        print("WARNING: no recorded code_sha256 for this file; the hash was not verified.",
              file=sys.stderr)

    text = raw.decode("utf-8", "replace")
    line_spec = parse_lines(args.lines)
    if line_spec:
        lines = text.splitlines()
        start, end = line_spec
        text = "\n".join(lines[start - 1:end if end else None])

    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        # The body goes to the file, but the provenance evidence must stay
        # visible: emit the same header to stderr (stdout stays free for --json).
        print_header(str(repo_id), full_sha, clean_path, actual_sha,
                     code_sha256, sha_match, variant, chip=args.chip,
                     variant_id=args.variant, stream=sys.stderr)
        print(f"wrote {len(text)} bytes to {args.output}")

    if args.as_json:
        payload = {
            "kernel": args.kernel,
            "variant": variant,
            "repository": repo_id,
            "requested_commit": commit,
            "resolved_commit": full_sha,
            "code_path": clean_path,
            "commit_url": repo_commit_url(str(repo_id), full_sha),
            "file_url": repo_file_url(str(repo_id), full_sha, clean_path),
            "sha256": actual_sha,
            "expected_sha256": code_sha256,
            "hash_checked": hash_checked,
            "sha256_match": sha_match,
            "bytes": len(raw),
            "source": text,
        }
        if variant is not None:
            st = variant_statuses(variant)
            payload.update({
                "variant_id": variant.get("variant_id"),
                "selection_status": st["selection"],
                "chips": st["chips"],
                "correctness_status": st["correctness"],
                "benchmark_status": st["benchmark"],
            })
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        if not sha_match:
            print_hash_mismatch(actual_sha, code_sha256)
            sys.exit(3)
        return

    if not args.output:
        print_header(str(repo_id), full_sha, clean_path, actual_sha,
                     code_sha256, sha_match, variant, chip=args.chip,
                     variant_id=args.variant)
        print("---")
        print(text)
    if not sha_match:
        print_hash_mismatch(actual_sha, code_sha256)
        sys.exit(3)


if __name__ == "__main__":
    main()
