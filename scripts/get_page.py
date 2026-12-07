#!/usr/bin/env python3
"""Fetch one MetaX KernelWiki page by id or path.

Examples:
    get_page.py kernel-rmsnorm
    get_page.py kernel-rmsnorm --follow-sources
    get_page.py kernel-rmsnorm --list-sources
    get_page.py exp-c500-mcoplib-rms-norm --include-artifacts
    get_page.py wiki/kernels/rmsnorm.md --body-only
    get_page.py exp-c500-device-query --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import iter_pages, load_frontmatter, load_yaml, rel  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402

ARTIFACT_MAX_BYTES = 200 * 1024


def find_page(target: str):
    target = target.strip()
    direct = Path(target)
    if direct.is_file() and direct.resolve().is_relative_to(WIKI_ROOT.resolve()):
        fm, body = load_frontmatter(direct)
        if fm is not None:
            return {"path": rel(direct.resolve()), "fm": fm, "body": body or ""}
        # Generated indices and other plain Markdown files have no frontmatter.
        return {"path": rel(direct.resolve()), "fm": {},
                "body": direct.read_text(encoding="utf-8", errors="replace")}
    if not target.endswith(".md") and (WIKI_ROOT / target).is_file():
        p = WIKI_ROOT / target
        fm, body = load_frontmatter(p)
        if fm is not None:
            return {"path": rel(p), "fm": fm, "body": body or ""}

    for p in iter_pages("all"):
        if str(p["fm"].get("id", "")) == target:
            return p
    # suffix match on path
    for p in iter_pages("all"):
        if p["path"].endswith(target):
            return p
    return None


def source_pages(ids):
    wanted = set(ids)
    out = []
    for p in iter_pages("sources"):
        if str(p["fm"].get("id", "")) in wanted:
            out.append(p)
    return out


def list_source_entries(page):
    """Resolve the page's source IDs, preserving reference order."""
    wanted = []
    for sid in page["fm"].get("sources") or []:
        sid = str(sid)
        if sid not in wanted:
            wanted.append(sid)
    by_id = {str(p["fm"].get("id", "")): p for p in iter_pages("sources")}
    entries = []
    for sid in wanted:
        src = by_id.get(sid)
        if src is None:
            entries.append({"id": sid, "resolved": False, "title": "", "path": ""})
        else:
            entries.append({
                "id": sid,
                "resolved": True,
                "title": src["fm"].get("title") or src["path"],
                "path": src["path"],
            })
    return entries


def load_artifact_bundle(value):
    """Read a page's artifact_dir, with PROVENANCE.yaml first."""
    if not value:
        return {"dir": None, "entries": [], "skipped": 0,
                "provenance": False,
                "error": "no artifact_dir declared for this page"}
    rel_dir = str(value).strip().lstrip("/")
    root = WIKI_ROOT.resolve()
    artifacts_root = (root / "artifacts").resolve()
    base = (root / rel_dir).resolve()
    if not base.is_relative_to(artifacts_root) or not base.is_dir():
        return {"dir": rel_dir, "entries": [], "skipped": 0,
                "provenance": False,
                "error": f"artifact_dir not found under artifacts/: {rel_dir}"}

    metadata = {}
    prov_path = base / "PROVENANCE.yaml"
    prov_text = None
    prov_size = 0
    if prov_path.is_file() and not prov_path.is_symlink():
        with prov_path.open("rb") as fh:
            data = fh.read(ARTIFACT_MAX_BYTES)
        prov_size = prov_path.stat().st_size
        prov_text = data.decode("utf-8", "replace")
        prov = load_yaml(prov_path, {}) or {}
        if isinstance(prov, dict):
            for item in prov.get("files") or []:
                if isinstance(item, dict) and item.get("local_path"):
                    metadata[str(item["local_path"])] = item

    entries = []
    if prov_text is not None:
        entries.append({
            "path": "PROVENANCE.yaml", "role": "provenance", "mode": "",
            "sha256": "", "size": prov_size,
            "truncated": prov_size > ARTIFACT_MAX_BYTES, "source": prov_text,
        })

    skipped = 0
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.name == "PROVENANCE.yaml":
            continue
        relative = path.relative_to(base)
        if "__pycache__" in path.parts or any(p.startswith(".") for p in relative.parts):
            continue
        if path.is_symlink():
            skipped += 1
            continue
        try:
            size = path.stat().st_size
            with path.open("rb") as fh:
                data = fh.read(ARTIFACT_MAX_BYTES)
        except OSError:
            skipped += 1
            continue
        if b"\x00" in data:  # binary
            skipped += 1
            continue
        info = metadata.get(str(relative), {})
        entries.append({
            "path": str(relative),
            "role": info.get("role", ""),
            "mode": info.get("mode", ""),
            "sha256": info.get("sha256", ""),
            "size": size,
            "truncated": size > len(data),
            "source": data.decode("utf-8", "replace"),
        })
    return {"dir": rel_dir, "entries": entries, "skipped": skipped,
            "provenance": prov_text is not None, "error": None}


def print_artifact_bundle(bundle):
    print("\n## Artifacts")
    if bundle["error"]:
        print()
        print(f"_{bundle['error']}._")
        return
    print()
    print(f"Bundle: `{bundle['dir']}`")
    print()
    if not bundle["provenance"]:
        print("_No PROVENANCE.yaml in this bundle; role/mode are unavailable._")
        print()
    for entry in bundle["entries"]:
        details = []
        if entry["role"]:
            details.append(f"role: {entry['role']}")
        if entry["mode"]:
            details.append(f"mode: {entry['mode']}")
        details.append(f"{entry['size']} bytes")
        if entry["truncated"]:
            details.append(f"truncated at {ARTIFACT_MAX_BYTES // 1024} KiB")
        print(f"### {entry['path']}  [{', '.join(details)}]")
        print()
        print(entry["source"].rstrip())
        print()
    if bundle["skipped"]:
        print(f"_{bundle['skipped']} binary/symlink file(s) skipped._")


def headings(body):
    fence = None
    for index, line in enumerate(body.splitlines()):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if marker:
            marks, rest = marker.groups()
            if fence is None:
                fence = marks
            elif marks[0] == fence[0] and len(marks) >= len(fence) and not rest.strip():
                fence = None
            continue
        if fence is None and (match := re.match(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)):
            yield index, len(match[1]), match[2]


def read_excerpt(page, args):
    body = page["body"]
    fm = page["fm"]
    outline = list(headings(body))
    metadata = {key: fm[key] for key in ("id", "title", "type", "chips", "chip", "sdk_versions",
                                         "confidence", "hardware_validation", "sources") if key in fm}
    if args.section:
        matches = [i for i, heading in enumerate(outline) if heading[2].casefold() == args.section.casefold()]
        if len(matches) != 1:
            raise ValueError(f"Expected one section named {args.section!r}; found {len(matches)}")
        position = matches[0]
        start, level, _ = outline[position]
        end = next((offset for offset, depth, _ in outline[position + 1:] if depth <= level), None)
        body = "\n".join(body.splitlines()[start:end])
    elif args.summary:
        paragraphs = re.split(r"\n\s*\n", body.strip())
        lead = next((p for p in paragraphs if p and not p.lstrip().startswith(("#", "```", "<!--", "|"))), "")
        body = str(fm.get("summary") or lead[:480])
        sections = [name for _, level, name in outline if level >= 2][:14]
        if sections:
            body += "\n\nSections: " + " | ".join(sections)
    if args.frontmatter_only:
        body = ""
    elif args.body_only:
        metadata = {}

    def render(content, truncated):
        if args.as_json:
            return json.dumps({"path": page["path"], "frontmatter": metadata,
                               "body": content, "truncated": truncated}, ensure_ascii=False, default=str)
        header = "\n".join(f"{key}: {value}" for key, value in metadata.items())
        return "\n\n".join(part for part in (header, content) if part)

    limit = args.max_chars if args.max_chars is not None else (2000 if args.summary else None)
    text = render(body.rstrip(), False) + "\n"
    if limit is None or len(text) <= limit:
        return text
    if not args.as_json:
        marker = "\n[Truncated; use --section.]\n"
        return text[:max(0, limit - len(marker))] + marker[:limit]
    base = render("", True) + "\n"
    if len(base) > limit:
        metadata.clear()
        base = render("", True) + "\n"
        if len(base) > limit:
            if limit < len('{"truncated":true}\n'):
                raise ValueError("--max-chars too small for the JSON truncation marker")
            return '{"truncated":true}\n'
    low, high = 0, min(len(body), limit)
    while low < high:
        middle = (low + high + 1) // 2
        if len(render(body[:middle], True)) + 1 <= limit:
            low = middle
        else:
            high = middle - 1
    return render(body[:low], True) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Fetch a MetaX KernelWiki page")
    ap.add_argument("target", help="Page id or path")
    views = ap.add_mutually_exclusive_group()
    views.add_argument("--summary", action="store_true", help="Read a short overview and section list")
    views.add_argument("--section", help="Read one named Markdown section")
    ap.add_argument("--max-chars", type=int, help="Limit the total excerpt size")
    ap.add_argument("--follow-sources", action="store_true",
                    help="Show source pages referenced by the page")
    ap.add_argument("--list-sources", action="store_true",
                    help="List the page's source IDs with resolved titles/paths, then exit")
    ap.add_argument("--include-artifacts", action="store_true",
                    help="Print the page's artifact_dir or template_path bundle (PROVENANCE.yaml first, "
                         "text files capped at 200 KiB)")
    ap.add_argument("--sources-full", action="store_true",
                    help="With --follow-sources, print full source bodies")
    ap.add_argument("--body-only", action="store_true")
    ap.add_argument("--frontmatter-only", action="store_true")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args()
    excerpt = args.summary or args.section or args.max_chars is not None
    if args.max_chars is not None and args.max_chars < 1:
        ap.error("--max-chars must be positive")
    if excerpt and (args.follow_sources or args.list_sources or args.include_artifacts or args.sources_full):
        ap.error("Excerpt options read one page; use source or artifact options separately")

    page = find_page(args.target)
    if page is None:
        print(f"No page found with id or path: {args.target}", file=sys.stderr)
        sys.exit(1)

    if excerpt:
        try:
            sys.stdout.write(read_excerpt(page, args))
        except ValueError as exc:
            ap.error(str(exc))
        return

    artifact_bundle = None
    if args.include_artifacts:
        fm = page["fm"]
        artifact_bundle = load_artifact_bundle(fm.get("artifact_dir") or fm.get("template_path"))

    if args.list_sources:
        entries = list_source_entries(page)
        if args.as_json:
            print(json.dumps({"path": page["path"],
                              "id": page["fm"].get("id", ""),
                              "sources": entries},
                             ensure_ascii=False, indent=2, default=str))
            return
        print(f"# Sources for {page['fm'].get('id', page['path'])} "
              f"({len(entries)} referenced)")
        for entry in entries:
            if entry["resolved"]:
                print(f"- `{entry['id']}`: {entry['title']} (`{entry['path']}`)")
            else:
                print(f"- `{entry['id']}`: [unresolved; no matching source page]")
        return

    sources = []
    if args.follow_sources:
        sources = source_pages(page["fm"].get("sources") or [])

    if args.as_json:
        payload = {"path": page["path"], "frontmatter": page["fm"], "body": page["body"]}
        if args.follow_sources:
            payload["source_pages"] = [
                {"path": s["path"], "frontmatter": s["fm"], "body": s["body"]}
                for s in sources
            ]
        if args.include_artifacts:
            payload["artifact_dir"] = artifact_bundle["dir"]
            payload["artifacts"] = artifact_bundle["entries"]
            payload["artifact_skipped"] = artifact_bundle["skipped"]
            payload["artifact_provenance"] = artifact_bundle["provenance"]
            if artifact_bundle["error"]:
                payload["artifact_error"] = artifact_bundle["error"]
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return

    if not args.body_only:
        print(f"# {page['fm'].get('title', page['path'])}")
        print(f"- path: `{page['path']}`")
        print(f"- id: `{page['fm'].get('id', '?')}`")
        for key, value in page["fm"].items():
            if key in ("title", "id"):
                continue
            if isinstance(value, (list, dict)):
                if value:
                    print(f"- {key}: `{json.dumps(value, ensure_ascii=False, default=str)}`")
            elif value not in (None, ""):
                print(f"- {key}: `{value}`")
        print()
        if args.frontmatter_only:
            if args.include_artifacts:
                print_artifact_bundle(artifact_bundle)
            return
        print("---")
        print()

    if not args.frontmatter_only:
        print(page["body"].rstrip())
        print()

    if args.include_artifacts:
        print_artifact_bundle(artifact_bundle)

    if args.follow_sources:
        print("\n## Referenced sources\n")
        if not sources:
            print("_No resolvable source pages._")
            return
        for s in sources:
            print(f"### {s['fm'].get('title', s['path'])}")
            print(f"- id: `{s['fm'].get('id', '?')}`")
            print(f"- path: `{s['path']}`")
            for key in ("url", "repo", "sha", "chips", "confidence", "source_category"):
                if s["fm"].get(key) not in (None, "", []):
                    print(f"- {key}: `{s['fm'][key]}`")
            if args.sources_full:
                print()
                print(s["body"].rstrip())
            print()


if __name__ == "__main__":
    main()
