"""Shared wiki-root resolution for MetaX-KernelWiki scripts.

The skill is a flat repository: SKILL.md, data/, wiki/, sources/ and queries/
all live at the same root. Default root is this file's grandparent:

    <wiki-root>/scripts/_wiki_root.py -> <wiki-root>

An optional METAX_KERNELWIKI_ROOT override is honored for advanced setups.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _looks_like_wiki_root(p: Path) -> bool:
    return (p / "data" / "tags.yaml").is_file() and (p / "wiki").is_dir()


def _error(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


def resolve_wiki_root() -> Path:
    env = os.environ.get("METAX_KERNELWIKI_ROOT")
    if env:
        p = Path(env).expanduser().resolve()
        if _looks_like_wiki_root(p):
            return p
        _error(
            f"METAX_KERNELWIKI_ROOT={env!r} does not point at a valid "
            f"MetaX KernelWiki (missing data/tags.yaml or wiki/)."
        )

    default_root = Path(__file__).resolve().parent.parent
    if _looks_like_wiki_root(default_root):
        return default_root

    seen = set()
    for start in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        for candidate in [start, *start.parents]:
            if candidate in seen:
                continue
            seen.add(candidate)
            if _looks_like_wiki_root(candidate):
                return candidate

    _error(
        "Could not locate the MetaX KernelWiki root.\n"
        "       Expected a directory containing `data/tags.yaml` and `wiki/`.\n"
        "       Run scripts from inside the skill directory, or set\n"
        "       METAX_KERNELWIKI_ROOT to its absolute path."
    )
    return Path()  # unreachable


WIKI_ROOT = resolve_wiki_root()
