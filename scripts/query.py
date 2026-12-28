#!/usr/bin/env python3
"""Unified query tool for MetaX KernelWiki.

Examples:
    query.py "optimize rmsnorm bf16 on C500"
    query.py --type kernel --chip c500 --tag normalization
    query.py --type technique --tag vectorized-loads
    query.py --repo mcoplib --limit 20 --compact
    query.py --kernel-type gemm --chip c550
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    all_tags_of,
    expand_terms,
    iter_pages,
    load_aliases,
    load_tag_data,
    load_yaml,
)
from _wiki_root import WIKI_ROOT  # noqa: E402


def _as_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v]


def _norm(s: str) -> str:
    return s.strip().lower().replace("_", "-")


def version_tuple(value: str):
    nums = re.findall(r"\d+", str(value))
    return tuple(int(n) for n in nums) if nums else ()


def version_compatible(page_value: str, requested: tuple) -> bool:
    """True when a page's SDK version is the same or a compatible prefix."""
    got = version_tuple(page_value)
    if not got or not requested:
        return False
    n = min(len(got), len(requested))
    return got[:n] == requested[:n]


def available_sdk_versions(pages):
    versions = set()
    for p in pages:
        fm = p["fm"]
        for v in _as_list(fm.get("sdk_versions")):
            if version_tuple(v):
                versions.add(str(v))
        # Runtime `maca_version` on experiment pages is not wiki SDK evidence
        # with API pages; counting it makes API fallback pick an empty version.
        v = fm.get("sdk_version")
        if v and version_tuple(v):
            versions.add(str(v))
    data = load_yaml(WIKI_ROOT / "data" / "sdk-versions.yaml", {}) or {}
    local = (data.get("local") or {}).get("sdk_version")
    if local:
        versions.add(str(local))
    # Public release notes are not "available evidence" for a fallback target:
    # a 3.10.x release note does not mean this wiki has 3.10.x pages or headers.
    return versions


def resolve_sdk(requested: str, pages, allow_fallback=True):
    """Resolve a requested SDK to exact or nearest lower available version."""
    req = version_tuple(requested)
    available = available_sdk_versions(pages)
    parsed = sorted({version_tuple(v) for v in available if version_tuple(v)})
    if not req:
        return None, available, "unparseable SDK version"
    if req in parsed:
        return req, available, None
    # A shorter request such as 3.8.2 is an exact prefix of 3.8.2.6, not a
    # different version. Pick the highest matching build and say so.
    prefix = [v for v in parsed if v[:len(req)] == req]
    if prefix:
        chosen = max(prefix)
        note = None
        if chosen != req:
            note = ("SDK " + requested + " is a prefix of available SDK "
                    + ".".join(map(str, chosen)) + "; using that build")
        return chosen, available, note
    if not allow_fallback:
        return None, available, f"SDK {requested} not found (fallback disabled)"
    lower = [v for v in parsed if v < req]
    if not lower:
        return None, available, f"SDK {requested} not found and no lower version exists"
    chosen = max(lower)
    return chosen, available, (
        f"SDK {requested} not found; using nearest lower available SDK "
        f"{'.'.join(map(str, chosen))}"
    )


STOPWORDS = {
    "which", "what", "who", "how", "does", "do", "is", "are", "the", "a", "an",
    "of", "for", "on", "in", "to", "and", "or", "uses", "use", "using", "with",
    "by", "that", "this", "vs", "versus",
}

# Task words describe the stage of work, not the kernel. They are ignored
# when any content word remains, but still searched when they are the only
# word the user gave.
TASK_WORDS = {"forward", "backward", "fwd", "bwd"}
# These words are meaningful but appear on too many pages to rank a topic.
LOW_WEIGHT_WORDS = {"mask", "input", "output", "implementation", "impl"}


def phrase_pairs(text):
    # Keep SDK versions intact so 3.8 does not match every longer 3.8.x build.
    words = re.findall(r"[^\W_]+(?:\.[0-9]+)*", text.lower())
    return set(zip(words, words[1:]))


def alias_phrases(text):
    """Return normalized multi-word aliases present in the query.

    A hyphenated alias such as ``layer-norm`` would otherwise split into two
    weak words and never reach its canonical page. Matching the phrase keeps
    the alias as one keyword, which then expands through ``expand_terms``.
    """
    low = text.lower()
    aliases = load_aliases()
    found = {}
    for alias in aliases:
        parts = [re.escape(w) for w in re.split(r"[\s_-]+", alias) if w]
        if len(parts) < 2:
            continue
        pattern = (r"(?<![a-z0-9])" + r"[\s_-]+".join(parts)
                   + r"(?![a-z0-9])")
        if not re.search(pattern, low):
            continue
        # Nested aliases ("block-sparse", "block-sparse-attention",
        # "sparse-attention") share one target; keep the longest match so the
        # target page receives one route bonus, not three.
        target = aliases[alias]
        if target not in found or len(alias) > len(found[target]):
            found[target] = alias
    return sorted(found.values(), key=len, reverse=True)


def _term_in_text(term, text):
    parts = [re.escape(w) for w in re.split(r"[\s_-]+", str(term).lower()) if w]
    if not parts:
        return False
    return bool(re.search(r"(?<![a-z0-9])" + r"[\s_-]+".join(parts)
                          + r"(?![a-z0-9])", text))


def decomposition_for(text):
    """Return a registered no-page decomposition whose words all appear."""
    spec = load_yaml(WIKI_ROOT / "data" / "kernel-bases.yaml", {}) or {}
    low = text.lower()
    for name in spec.get("decompositions") or {}:
        parts = [p for p in re.split(r"[\s_-]+", str(name).lower()) if p]
        if parts and all(
            re.search(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])", low)
            for p in parts
        ):
            return str(name)
    return ""


SCOPE_FILTERS = (
    "type", "tag", "chip", "dtype", "repo", "language", "kernel_type",
    "symptom", "sdk", "api_kind", "confidence", "reproducibility",
    "correctness_status", "benchmark_status", "has_code", "operator",
    "contract", "route",
)


def has_scope_filter(args):
    """True when a filter may explain an empty result set."""
    return any(bool(getattr(args, name, None)) for name in SCOPE_FILTERS)


def fallback_hint(text):
    """One-line structural fallback for a query with no direct page."""
    spec = load_yaml(WIKI_ROOT / "data" / "kernel-bases.yaml", {}) or {}
    low = text.lower()
    bases = []
    for name, basis in (spec.get("bases") or {}).items():
        if not isinstance(basis, dict):
            continue
        if any(_term_in_text(term, low) for term in basis.get("terms") or []):
            bases.append((name, basis))
    if bases:
        pieces = []
        for name, basis in bases[:2]:
            pages = ", ".join(str(p) for p in basis.get("pages") or [])
            pieces.append(f"{name} -> {pages}")
        return ("[fallback] No direct page; isomorphic base(s): "
                + "; ".join(pieces)
                + ". Read one page with get_page.py and verify its contract.")
    for name, dec in (spec.get("decompositions") or {}).items():
        if _term_in_text(name, low):
            parts = "; ".join(str(p) for p in (dec or {}).get("parts") or [])
            return (f"[fallback] No direct page; decompose {name}: {parts}. "
                    "No fused page in this snapshot.")
    return ("[source-only] No page and no registered base term matched; read "
            "references/kernel-bases.md before declaring a gap; do not invent "
            "an implementation.")


def score_page(page, keywords, query_pairs, qualifiers):
    fm, body = page["fm"], page["body"]
    page_id = str(fm.get("id", "")).lower()
    title = str(fm.get("title", "")).lower()
    api_text = str(fm.get("api_name", "")).lower()
    tag_text = " ".join(sorted(all_tags_of(fm))).lower()
    dtypes = {_norm(t) for t in _as_list(fm.get("dtypes"))}
    body_l = body.lower()
    variant_text = " ".join(
        " ".join(str(v.get(k, "")) for k in
                 ("code_path", "repository", "variant_id", "source_commit",
                  "code_sha256", "notes"))
        for v in (fm.get("variants") or []) if isinstance(v, dict)
    ).lower()
    score = 0
    for kw in keywords:
        kw_l = kw.lower()
        if kw_l in STOPWORDS:
            continue
        weight = 0.25 if kw_l in LOW_WEIGHT_WORDS else 1.0
        best = 0
        for term in expand_terms(kw):
            t = term.lower()
            s = 0
            if t == page_id and page_id.startswith(("kernel-", "template-")):
                # A canonical operator alias is a direct route, not a weak
                # text hit. Language/page-id aliases do not get this boost.
                s += 20
            if t in title:
                s += 10
            if t in api_text:
                # The exact C++/Python symbol often appears only in api_name.
                s += 10
            if t in tag_text:
                s += 6
            if t in variant_text:
                s += 4
            if t in dtypes:
                s += 4
            s += min(body_l.count(t), 3)
            best = max(best, s)
        if kw.isdigit():
            best *= 3
        score += (min(best, 6) if kw in qualifiers else best) * weight
    # Adjacent terms in a title or section locate a topic more reliably than
    # independent mentions scattered through a long catalog.
    if query_pairs:
        title_pairs = phrase_pairs(title) | phrase_pairs(api_text)
        section_pairs = set()
        for heading in re.findall(r"^#{2,3}\s+(.+)$", body, re.MULTILINE):
            section_pairs.update(phrase_pairs(heading))
        score += 12 * len(query_pairs & title_pairs)
        score += 8 * len((query_pairs - title_pairs) & section_pairs)
    if score and page["ptype"] == "wiki-template" and "template" in keywords:
        score += 8
    # Prefer synthesized knowledge over raw source pages when relevance is close,
    # but never let the bonus turn a non-match into a match.
    if score > 0 and page["ptype"].startswith("wiki-"):
        score += 3
    return score


def page_matches(page, args):
    fm = page["fm"]
    ptype = page["ptype"]

    if args.type:
        t = args.type.strip()
        if not (ptype == t or ptype.endswith(t) or ptype == f"wiki-{t}"):
            return False

    if args.tag:
        wanted = {_norm(v) for v in expand_terms(args.tag)}
        if not (all_tags_of(fm) & wanted):
            return False

    if args.chip:
        requested = _norm(args.chip)
        if requested in ("xcore1000", "xcore-1000"):
            # One xcore1000 platform: include both product labels.
            wanted = {"c500", "c550"}
        else:
            wanted = {_norm(v) for v in expand_terms(args.chip)}
        chips = {_norm(c) for c in _as_list(fm.get("chips"))}
        if not chips:
            # Source-experiment pages use the scalar `chip` field.
            chips = {_norm(c) for c in _as_list(fm.get("chip"))}
        vchips = set()
        for v in fm.get("variants") or []:
            if isinstance(v, dict):
                app = v.get("applicability") or {}
                vchips.update(_norm(c) for c in _as_list(app.get("chips")))
        if not ((chips | vchips) & wanted):
            return False

    if args.dtype:
        wanted = {_norm(v) for v in expand_terms(args.dtype)}
        dtypes = {_norm(c) for c in _as_list(fm.get("dtypes"))}
        for v in fm.get("variants") or []:
            if isinstance(v, dict):
                app = v.get("applicability") or {}
                dtypes.update(_norm(c) for c in _as_list(app.get("dtypes")))
        if not (dtypes & wanted):
            return False

    if args.repo:
        want = _norm(args.repo)
        repos = {_norm(r) for r in _as_list(fm.get("repo"))}
        repos.update(_norm(v.get("repository", "")) for v in fm.get("variants") or [] if isinstance(v, dict))
        if not any(want in r for r in repos):
            return False

    if args.language:
        wanted = {_norm(v) for v in expand_terms(args.language)}
        vals = {_norm(v) for v in _as_list(fm.get("languages"))}
        vals.update(_norm(t) for t in all_tags_of(fm))
        if not (wanted & vals):
            return False

    if args.kernel_type:
        wanted = {_norm(v) for v in expand_terms(args.kernel_type)}
        declared = {_norm(v) for v in _as_list(fm.get("kernel_types"))}
        vals = set(declared)
        vals.update(_norm(t) for t in all_tags_of(fm))
        if not (wanted & vals):
            return False
        # A page that declares the kernel type outranks a page that only
        # carries it as a tag when the query has no keyword to score.
        page["_kernel_type_exact"] = 1 if (wanted & declared) else 0

    if args.symptom:
        wanted = {_norm(v) for v in expand_terms(args.symptom)}
        vals = {_norm(v) for v in _as_list(fm.get("symptoms"))}
        if not (wanted & vals):
            return False

    if args.confidence and _norm(str(fm.get("confidence", ""))) != _norm(args.confidence):
        return False

    if args.reproducibility and _norm(str(fm.get("reproducibility", ""))) != _norm(args.reproducibility):
        return False

    if args.correctness_status and _norm(str(fm.get("correctness_status", ""))) != _norm(args.correctness_status):
        return False

    if args.benchmark_status and _norm(str(fm.get("benchmark_status", ""))) != _norm(args.benchmark_status):
        return False

    if args.sdk:
        wanted = getattr(args, "_sdk_tuple", None) or version_tuple(args.sdk)
        vals = [str(v) for v in _as_list(fm.get("sdk_versions"))]
        vals += [str(fm.get("sdk_version", ""))]
        vals += [str(v) for v in _as_list(fm.get("maca_version"))]
        vals = [v for v in vals if version_tuple(v)]
        # non-versioned pages are not excluded by an SDK filter
        if vals and not any(version_compatible(v, wanted) for v in vals):
            return False

    if args.api_kind:
        if _norm(str(fm.get("api_kind", ""))) != _norm(args.api_kind):
            return False

    if args.has_code:
        if not any((v.get("code_path") for v in fm.get("variants") or [] if isinstance(v, dict))):
            return False

    return True


def _contract_norm(value) -> str:
    """Normalize a contract operator, field name or value for matching."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return re.sub(r"[\s_]+", "-", str(value).strip().lower())


def _contract_values(value) -> set:
    if isinstance(value, bool):
        return {_contract_norm(value)}
    if isinstance(value, (list, tuple, set)):
        return {_contract_norm(v) for v in value}
    return {_contract_norm(value)}


def _parse_contract_constraints(items) -> dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--contract expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        key, value = _contract_norm(key), _contract_norm(value)
        if not key or not value:
            raise ValueError(f"--contract expects a non-empty key and value, got {item!r}")
        out[key] = value
    return out


def _contract_operator_names(contract) -> set:
    names = {_contract_norm(contract.get("operator", ""))}
    for alias in _as_list(contract.get("operator_aliases")):
        names.add(_contract_norm(alias))
    names.discard("")
    return names


def page_routes(page):
    fm = page["fm"]
    library = fm.get("library")
    if library and library != "shared":
        return {"cuda-cpp" if library == "standalone" else library}
    routes = {route for contract in fm.get("contracts", []) for route in contract.get("routes", [])}
    languages = set(_as_list(fm.get("languages"))) | set(_as_list(fm.get("language")))
    languages.update(v.get("language", "") for v in fm.get("variants", []))
    if page["ptype"] == "wiki-api" and fm.get("id", "").startswith("api-mctlass-"):
        return {"mctlass"}
    for language, route in (("cuda-cpp", "cuda-cpp"), ("mctlass-cpp", "mctlass"),
                            ("tilelang", "tilelang"), ("triton", "mctriton")):
        if language in languages:
            routes.add(route)
    return routes


def author_targets(pages, query, operator):
    """Find the most specific registered operator phrase in a write query."""
    phrase = "-" + "-".join(re.findall(r"[\w]+", query.lower().replace("_", "-"))) + "-"
    candidates = []
    aliases = load_aliases()
    for page in pages:
        fm = page["fm"]
        for contract in fm.get("contracts", []):
            for name in _contract_operator_names(contract):
                if name == operator or (not operator and f"-{name}-" in phrase):
                    candidates.append((len(name), fm["id"], contract))
        if not operator:
            for name, target in aliases.items():
                if (target == fm.get("id") and f"-{name}-" in phrase
                        and target.startswith(("kernel-", "template-"))):
                    candidates.append((len(name), target, None))
    length = max((item[0] for item in candidates), default=0)
    targets = {}
    for size, pid, contract in candidates:
        if size == length or operator:
            targets.setdefault(pid, [])
            if contract and contract not in targets[pid]:
                targets[pid].append(contract)
    return targets


INTENT_TYPES = {
    "write": ("wiki-kernel", "wiki-template", "wiki-technique"),
    "reuse": ("wiki-api", "wiki-kernel", "wiki-template"),
    "debug": ("wiki-pattern", "wiki-technique", "wiki-kernel"),
}


def _known_contract_fields(pages) -> set:
    fields = set()
    for page in pages:
        for contract in page["fm"].get("contracts") or []:
            if not isinstance(contract, dict):
                continue
            for key in (contract.get("match") or {}):
                fields.add(_contract_norm(key))
            for key in (contract.get("fields") or {}):
                fields.add(_contract_norm(key))
            for key in _as_list(contract.get("pending")):
                fields.add(_contract_norm(key))
    return fields


def match_page_contracts(page, operator, constraints) -> list:
    """Return contract records on a page that satisfy the requested operator
    and explicit constraints. A constraint the contract does not model is
    reported as pending, not treated as a conflict."""
    entries = []
    for contract in page["fm"].get("contracts") or []:
        if not isinstance(contract, dict):
            continue
        if operator and operator not in _contract_operator_names(contract):
            continue
        match = {_contract_norm(k): v for k, v in (contract.get("match") or {}).items()}
        matched, unmatched, conflict = {}, [], False
        for key, wanted in constraints.items():
            if key in match:
                if wanted not in _contract_values(match[key]):
                    conflict = True
                    break
                matched[key] = wanted
            else:
                unmatched.append(key)
        if conflict:
            continue
        pending = []
        for field in _as_list(contract.get("pending")) + unmatched:
            if field not in pending:
                pending.append(field)
        entries.append({
            "contract_id": contract.get("contract_id", "?"),
            "status": "exact" if constraints and not unmatched else "candidate",
            "matched": matched,
            "pending": pending,
            "variants": _as_list(contract.get("variants")),
            "variant_conditions": contract.get("variant_conditions") or {},
            "api": contract.get("api"),
            "semantics": contract.get("semantics"),
            "boundary": contract.get("boundary"),
            "match": contract.get("match") or {},
            "evidence": _as_list(contract.get("evidence")),
        })
    entries.sort(key=lambda entry: 0 if entry["status"] == "exact" else 1)
    return entries


def list_contracts(pages):
    rows = []
    for page in pages:
        for contract in page["fm"].get("contracts") or []:
            if not isinstance(contract, dict):
                continue
            rows.append((_contract_norm(contract.get("operator", "")),
                         contract.get("contract_id", "?"), page["path"]))
    for operator, contract_id, path in sorted(rows):
        print(f"{operator}\t{contract_id}\t{path}")


def format_compact(page):
    fm = page["fm"]
    pid = fm.get("id", "?")
    title = fm.get("title", "Untitled")
    chips = ",".join(_as_list(fm.get("chips"))) or ",".join(_as_list(fm.get("chip"))) or "-"
    conf = fm.get("confidence", "-")
    variants = fm.get("variants") or []
    pref = sum(1 for v in variants if isinstance(v, dict)
               and (v.get("selection") or {}).get("status") == "preferred")
    contracts = page.get("_contracts") or []
    suffix = ""
    if contracts:
        suffix = " contract=" + ",".join(
            f"{c['contract_id']}({c['status']})" for c in contracts[:3])
    return (f"[{page['ptype']}] {pid}: {title} | chips={chips} conf={conf} "
            f"variants={len(variants)} preferred={pref}{suffix} | {page['path']}")


def format_rich(page):
    fm = page["fm"]
    lines = [f"## {fm.get('title', 'Untitled')}"]
    lines.append(f"- **id**: `{fm.get('id', '?')}`")
    lines.append(f"- **type**: `{page['ptype']}`")
    lines.append(f"- **path**: `{page['path']}`")
    for key in ("api_kind", "api_name", "sdk_versions", "chips", "dtypes",
                "confidence", "reproducibility",
                "correctness_status", "benchmark_status", "hardware_validation",
                "kernel_types", "languages", "constraints"):
        if fm.get(key) not in (None, "", []):
            lines.append(f"- **{key}**: {fm[key]}")
    tags = fm.get("tags") or []
    if tags:
        lines.append(f"- **tags**: {', '.join(str(t) for t in tags)}")

    variants = [v for v in (fm.get("variants") or []) if isinstance(v, dict)]
    if variants:
        lines.append(f"- **variants** ({len(variants)}):")
        for v in variants:
            app = v.get("applicability") or {}
            corr = v.get("correctness") or {}
            perf = v.get("performance") or {}
            sel = v.get("selection") or {}
            lines.append(
                f"  - `{v.get('variant_id', '?')}` repo={v.get('repository', '?')} "
                f"chips={app.get('chips', [])} dtypes={app.get('dtypes', [])} "
                f"correctness={corr.get('status', '?')} benchmark={perf.get('status', '?')} "
                f"selection={sel.get('status', '?')} code=`{v.get('code_path', '')}`"
            )

    claims = fm.get("performance_claims") or []
    for claim in claims[:3]:
        if isinstance(claim, dict):
            lines.append(
                f"- **perf**: {claim.get('value')} {claim.get('unit', '')} "
                f"{claim.get('metric')} on {claim.get('chip')} dtype={claim.get('dtype')} "
                f"shape={claim.get('shape')} source={claim.get('source_id')}"
            )
    for contract in page.get("_contracts") or []:
        targets = contract.get("variants") or []
        if contract.get("api"):
            targets = [contract["api"]] + targets
        lines.append(
            f"- **contract**: `{contract.get('contract_id')}` ({contract.get('status')})"
            f" targets={targets or '-'}")
        if contract.get("semantics"):
            lines.append(f"  - semantics: {contract['semantics']}")
        if contract.get("pending"):
            lines.append(f"  - pending: {', '.join(contract['pending'])}")
        for vid, condition in (contract.get("variant_conditions") or {}).items():
            lines.append(f"  - {vid}: {condition}")
        if contract.get("boundary"):
            lines.append(f"  - boundary: {contract['boundary']}")
    sources = fm.get("sources") or []
    if sources:
        lines.append(f"- **sources**: {sources[:8]}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Query MetaX KernelWiki")
    ap.add_argument("query", nargs="*", help="Free-text keywords")
    ap.add_argument("--intent", choices=INTENT_TYPES, help="Rank the results for the current task")
    ap.add_argument("--route", choices=("cuda-cpp", "mctlass", "mcoplib", "mcflashinfer",
                                        "tilelang", "mctriton"),
                    help="Target implementation path (cuda-cpp is standalone)")
    ap.add_argument("--type", help="Page type: kernel, technique, hardware, pattern, language, migration, commit, doc, benchmark, experiment")
    ap.add_argument("--tag", help="Controlled tag filter")
    ap.add_argument("--chip", help="Chip filter: c500, c550, c600u, unknown")
    ap.add_argument("--dtype", help="Dtype filter: bf16, fp16, fp8, int8, fp4, ...")
    ap.add_argument("--repo", help="Repository filter: mcoplib, tileops-metax, mctlass, ...")
    ap.add_argument("--language", help="Language filter: cuda-cpp, tilelang, triton, mctlass-cpp, mxcc")
    ap.add_argument("--kernel-type", help="Kernel type filter: gemm, attention, mla, moe, rmsnorm, ...")
    ap.add_argument("--symptom", help="Pattern symptom filter")
    ap.add_argument("--sdk", help="SDK version filter (e.g. 3.8.2.6 or 3.10.2.6)")
    ap.add_argument("--no-sdk-fallback", action="store_true",
                    help="Do not fall back to the nearest lower SDK version")
    ap.add_argument("--api-kind", help="base-template | ex-api | python-api")
    ap.add_argument("--operator", help="Operator contract to match, e.g. rmsnorm, rmsnorm-fused-add, scaled-gemm-w8a8, masked-grouped-gemm, segmented-scan")
    ap.add_argument("--contract", action="append", default=[],
                    metavar="KEY=VALUE",
                    help="Contract constraint, repeatable (e.g. --contract layout=TNT --contract residual=no)")
    ap.add_argument("--list-contracts", action="store_true",
                    help="List registered operator contracts and exit")
    ap.add_argument("--confidence", help="verified | source-reported | inferred | experimental")
    ap.add_argument("--reproducibility", help="concept | pseudocode | snippet | runnable | benchmarked")
    ap.add_argument("--correctness-status", help="verified | partial | unverified | failed | unknown")
    ap.add_argument("--benchmark-status", help="benchmarked | measured-unverified | unmeasured | unknown")
    ap.add_argument("--has-code", action="store_true", help="Only pages with at least one variant code path")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--compact", action="store_true", help="One line per result")
    ap.add_argument("--paths-only", action="store_true")
    ap.add_argument("--json", action="store_true", dest="as_json")
    ap.add_argument("--strict", action="store_true",
                    help="Exit with status 3 when no pages match (default: exit 0)")
    args = ap.parse_args()

    all_pages = list(iter_pages("all"))
    if args.list_contracts:
        list_contracts(all_pages)
        return
    if args.sdk:
        resolved, available, note = resolve_sdk(
            args.sdk, all_pages, allow_fallback=not args.no_sdk_fallback)
        if resolved is None:
            print(f"No SDK evidence: {note}", file=sys.stderr)
            if args.no_sdk_fallback:
                sys.exit(2)
            args._sdk_tuple = version_tuple(args.sdk)
        else:
            args._sdk_tuple = resolved
            if note:
                print(note, file=sys.stderr)

    pages = [p for p in all_pages if page_matches(p, args)]
    operator = _contract_norm(args.operator) if args.operator else ""
    targets = author_targets(all_pages, " ".join(args.query), operator) if args.intent == "write" else {}
    if args.route:
        pages = [p for p in pages if not page_routes(p) or args.route in page_routes(p)]
    scoped_targets = set()
    for page in pages:
        pid = page["fm"].get("id")
        if pid not in targets:
            continue
        contracts = targets[pid]
        if not args.route or not contracts or any(
            not c.get("routes") or args.route in c["routes"] for c in contracts
        ):
            scoped_targets.add(pid)

    contract_filter = bool(args.operator or args.contract)
    if contract_filter:
        try:
            constraints = _parse_contract_constraints(args.contract)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(2)
        known = _known_contract_fields(all_pages)
        unknown = sorted(set(constraints) - known)
        if unknown:
            print("Unknown contract field(s): " + ", ".join(unknown)
                  + ". Known fields: " + ", ".join(sorted(known)), file=sys.stderr)
            sys.exit(2)
        matched_pages = []
        for page in pages:
            entries = match_page_contracts(page, operator, constraints)
            if args.route:
                by_id = {c["contract_id"]: c for c in page["fm"].get("contracts", [])}
                entries = [e for e in entries if not by_id[e["contract_id"]].get("routes")
                           or args.route in by_id[e["contract_id"]]["routes"]]
            if entries:
                page["_contracts"] = entries
                matched_pages.append(page)
        pages = matched_pages
        if not pages:
            if args.intent == "write":
                print("[coverage] No operator contract satisfies the requested scope.", file=sys.stderr)
            if args.as_json:
                print("[]")
            elif not args.paths_only:
                print("No contract match.")
            if args.strict:
                sys.exit(3)
            return

    raw_query = " ".join(args.query)
    keywords = []
    for q in args.query:
        for tok in re.split(r"\s+", q.strip()):
            tok = tok.strip(".,;:!?()[]{}\"'")
            if tok:
                keywords.append(tok.lower())
    keywords.extend(alias_phrases(raw_query))
    keywords = list(dict.fromkeys(keywords))
    dec_name = decomposition_for(raw_query)
    if dec_name:
        # A registered decomposition has no page of its own. If the query is
        # only that phrase (plus chip/dtype qualifiers), score the phrase so
        # "product" does not find hardware pages. A query with another content
        # word keeps normal scoring and can still reach a direct page.
        dec_parts = set(re.split(r"[\s_-]+", dec_name))
        scope_terms = load_tag_data()["chip_ids"] | load_tag_data()["dtypes"]
        other_content = [
            kw for kw in keywords
            if kw not in STOPWORDS and kw not in TASK_WORDS
            and kw not in dec_parts
            and not scope_terms.intersection(expand_terms(kw))
        ]
        if not other_content:
            keywords = [dec_name]
    content_keywords = [kw for kw in keywords
                        if kw not in STOPWORDS and kw not in TASK_WORDS]
    scoring_keywords = content_keywords or keywords

    if scoring_keywords:
        tags = load_tag_data()
        scope_terms = tags["chip_ids"] | tags["dtypes"]
        qualifiers = {kw for kw in scoring_keywords
                      if scope_terms.intersection(expand_terms(kw))}
        # A chip or dtype refines a topic but should not outrank its name.
        if not set(scoring_keywords) - qualifiers - STOPWORDS:
            qualifiers.clear()
        query_pairs = phrase_pairs(" ".join(scoring_keywords))
        for p in pages:
            p["_score"] = score_page(p, scoring_keywords, query_pairs, qualifiers)
        pages = [p for p in pages if p["_score"] > 0 or p["fm"].get("id") in scoped_targets]
        pages.sort(key=lambda x: (
            0 if any(c["status"] == "exact" for c in x.get("_contracts") or []) else 1,
            0 if x["fm"].get("id") in scoped_targets else 1,
            0 if x["ptype"] in INTENT_TYPES.get(args.intent, ()) else 1,
            -x["_score"], x["path"]))
    else:
        pages.sort(key=lambda x: (x["fm"].get("id") not in scoped_targets,
                                  -x.get("_kernel_type_exact", 0), x["path"]))

    hinted = False
    if args.intent == "write":
        matched_targets = [p for p in pages if p["fm"].get("id") in scoped_targets]
        matched_contracts = [c for p in matched_targets
                             for c in targets[p["fm"]["id"]]]
        matched_operators = {c["operator"] for c in matched_contracts}
        worked = any(p["fm"].get("library") == "standalone"
                     and matched_operators.intersection(p["fm"].get("operators", []))
                     and page_matches(p, args) and args.route in (None, "cuda-cpp")
                     for p in all_pages)
        if not targets:
            print("[coverage] No operator contract identified for this query.", file=sys.stderr)
            print(fallback_hint(raw_query), file=sys.stderr)
            hinted = True
        elif not matched_targets:
            print("[coverage] Operator is indexed, but has no matching page in the requested scope.", file=sys.stderr)
        elif not matched_contracts:
            print("[coverage] Alias target found; no operator contract is indexed.", file=sys.stderr)
        elif not worked:
            print("[coverage] Operator guidance found. No standalone worked tree is recorded for this contract.",
                  file=sys.stderr)

    total = len(pages)
    pages = pages[:max(args.limit, 0)]
    if total > len(pages):
        print(f"# showing {len(pages)} of {total} matches; use --limit {total} to see all",
              file=sys.stderr)
    if (total == 0 and keywords and not hinted
            and not has_scope_filter(args)):
        print(fallback_hint(raw_query), file=sys.stderr)

    if args.as_json:
        print(json.dumps([
            {"path": p["path"], "type": p["ptype"], "score": p.get("_score", 0),
             "contract_matches": p.get("_contracts", []),
             "frontmatter": p["fm"]}
            for p in pages
        ], ensure_ascii=False, indent=2, default=str))
        if args.strict and not pages:
            sys.exit(3)
        return

    if args.paths_only:
        for p in pages:
            print(p["path"])
        if args.strict and not pages:
            sys.exit(3)
        return

    if not pages:
        if total:
            return
        print("No matching pages.")
        if args.strict:
            sys.exit(3)
        return

    if not args.compact and not args.as_json:
        print(f"# {len(pages)} result(s)")
        print()
    for p in pages:
        print(format_compact(p) if args.compact else format_rich(p))
        if not args.compact:
            print()


if __name__ == "__main__":
    main()
