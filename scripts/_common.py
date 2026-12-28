"""Shared helpers for MetaX KernelWiki scripts: YAML, frontmatter, vocabulary."""

from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _yaml_compat import yaml  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402

FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n(.*)", re.DOTALL)

SEARCH_FIELDS = (
    "tags",
    "techniques",
    "hardware_features",
    "kernel_types",
    "languages",
    "aliases",
    "symptoms",
    "dtypes",
    "chips",
    "quantization_schemes",
)


def rel(path: Path) -> str:
    return str(path.relative_to(WIKI_ROOT))


def load_yaml(path: Path, default=None):
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return default if data is None else data
    except FileNotFoundError:
        return default


def load_frontmatter(path: Path):
    """Return (frontmatter_dict, body) or (None, None)."""
    try:
        content = path.read_text(encoding="utf-8")
    except Exception:
        return None, None
    m = FRONTMATTER_RE.match(content)
    if not m:
        return None, None
    try:
        fm = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        return None, None
    if not isinstance(fm, dict):
        return None, None
    return fm, m.group(2)


def iter_pages(scope: str = "all"):
    """Yield dicts {path, fm, body, ptype} for markdown pages.

    scope: all | wiki | sources | wiki:<type> | sources:<kind>
    """
    if scope in ("all", "wiki") or scope.startswith("wiki:"):
        base = WIKI_ROOT / "wiki"
        if base.exists():
            for md in sorted(base.rglob("*.md")):
                fm, body = load_frontmatter(md)
                if fm is None:
                    continue
                yield {"path": rel(md), "fm": fm, "body": body or "",
                       "ptype": detect_page_type(fm, rel(md))}
    if scope in ("all", "sources") or scope.startswith("sources:"):
        base = WIKI_ROOT / "sources"
        if base.exists():
            for md in sorted(base.rglob("*.md")):
                fm, body = load_frontmatter(md)
                if fm is None:
                    continue
                yield {"path": rel(md), "fm": fm, "body": body or "",
                       "ptype": detect_page_type(fm, rel(md))}


def detect_page_type(fm, path: str) -> str:
    if "type" in fm:
        return f"wiki-{fm['type']}"
    parts = path.split("/")
    if parts[0] == "sources" and len(parts) > 1:
        return f"source-{parts[1].rstrip('s')}"
    return "unknown"


@lru_cache(maxsize=1)
def load_tag_data():
    raw = load_yaml(WIKI_ROOT / "data" / "tags.yaml", {}) or {}
    chips = raw.get("chips", {}) or {}
    categories = {}
    flat = set()
    for source in (raw.get("tags", {}) or {}, raw):
        if not isinstance(source, dict):
            continue
        for key, values in source.items():
            if key in ("chips", "dtypes", "backends", "languages", "tags"):
                continue
            if isinstance(values, list):
                categories[key] = [str(v) for v in values]
                flat.update(str(v) for v in values)
    for key in ("dtypes", "backends", "languages"):
        vals = [str(v) for v in (raw.get(key) or [])]
        categories[key] = vals
        flat.update(vals)
    categories["chips"] = list(chips.keys())
    flat.update(chips.keys())
    return {
        "chips": chips,
        "chip_ids": set(chips.keys()),
        "categories": categories,
        "all_tags": flat,
        "dtypes": set(categories.get("dtypes", [])),
        "backends": set(categories.get("backends", [])),
        "languages": set(categories.get("languages", [])),
    }


def all_tags_of(fm) -> set:
    out = set()
    for key in SEARCH_FIELDS:
        vals = fm.get(key) or []
        if isinstance(vals, str):
            vals = [vals]
        for v in vals:
            if isinstance(v, str):
                out.add(v.lower())
    return out


@lru_cache(maxsize=1)
def load_aliases():
    raw = load_yaml(WIKI_ROOT / "data" / "aliases.yaml", {}) or {}
    mapping = raw.get("aliases", raw) if isinstance(raw, dict) else {}
    out = {}
    if isinstance(mapping, dict):
        for alias, target in mapping.items():
            if isinstance(alias, str) and isinstance(target, str):
                key = re.sub(r"[\s_]+", "-", alias.strip().lower())
                out[key] = target.strip()
    return out


def expand_terms(term: str):
    """Return [term, canonical] when an alias maps the term."""
    t = term.strip()
    key = re.sub(r"[\s_]+", "-", t.lower())
    target = load_aliases().get(key)
    if target and target.lower() != t.lower():
        return [t, target]
    return [t]


@lru_cache(maxsize=1)
def load_repos():
    raw = load_yaml(WIKI_ROOT / "data" / "repos.yaml", {}) or {}
    return {r["repo_id"]: r for r in raw.get("repos", []) if "repo_id" in r}


def page_text(fm, body: str) -> str:
    return body.lower()


def repo_commit_url(repo_id: str, sha: str) -> str:
    cfg = load_repos().get(repo_id, {})
    github = cfg.get("github", "")
    return f"https://github.com/{github}/commit/{sha}" if github else ""


def repo_file_url(repo_id: str, sha: str, path: str) -> str:
    cfg = load_repos().get(repo_id, {})
    github = cfg.get("github", "")
    return f"https://github.com/{github}/blob/{sha}/{str(path).lstrip('/')}" if github else ""


def recorded_clone_root() -> Path:
    config = load_yaml(WIKI_ROOT / "data" / "repos.yaml", {}) or {}
    return Path(config.get("clone_root", "/mnt2/kezengxiang/inference/kerenl"))


def clone_root() -> Path:
    override = os.environ.get("METAX_KERNELWIKI_CLONE_ROOT")
    return Path(override) if override else recorded_clone_root()


def repo_local_path(repo_id: str) -> Path | None:
    repos = load_repos()
    cfg = repos.get(repo_id)
    if not cfg:
        return None
    return clone_root() / cfg.get("local_dir", repo_id)


def write_if_changed(path: Path, text: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True
