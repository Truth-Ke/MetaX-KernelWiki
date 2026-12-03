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
        for key in ("sdk_version", "maca_version"):
            v = fm.get(key)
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


def score_page(page, keywords):
    fm, body = page["fm"], page["body"]
    title = str(fm.get("title", "")).lower()
    api_text = str(fm.get("api_name", "")).lower()
    tag_text = " ".join(sorted(all_tags_of(fm))).lower()
    body_l = body.lower()
    variant_text = " ".join(
        " ".join(str(v.get(k, "")) for k in
                 ("code_path", "repository", "variant_id", "source_commit",
                  "code_sha256", "notes"))
        for v in (fm.get("variants") or []) if isinstance(v, dict)
    ).lower()
    score = 0
    for kw in keywords:
        if kw.lower() in STOPWORDS:
            continue
        best = 0
        for term in expand_terms(kw):
            t = term.lower()
            s = 0
            if t in title:
                s += 10
            if t in api_text:
                # The exact C++/Python symbol often appears only in api_name.
                s += 10
            if t in tag_text:
                s += 6
            if t in variant_text:
                s += 4
            s += min(body_l.count(t), 3)
            best = max(best, s)
        if kw.isdigit():
            best *= 3
        score += best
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
        operator = _contract_norm(args.operator) if args.operator else ""
        matched_pages = []
        for page in pages:
            entries = match_page_contracts(page, operator, constraints)
            if entries:
                page["_contracts"] = entries
                matched_pages.append(page)
        pages = matched_pages
        if not pages:
            if args.as_json:
                print("[]")
            elif not args.paths_only:
                print("No contract match.")
            if args.strict:
                sys.exit(3)
            return

    keywords = []
    for q in args.query:
        for tok in re.split(r"\s+", q.strip()):
            if tok:
                keywords.append(tok)

    if keywords:
        for p in pages:
            p["_score"] = score_page(p, keywords)
        pages = [p for p in pages if p["_score"] > 0]
        pages.sort(key=lambda x: (
            0 if any(c["status"] == "exact" for c in x.get("_contracts") or []) else 1,
            -x["_score"], x["path"]))
    else:
        pages.sort(key=lambda x: (-x.get("_kernel_type_exact", 0), x["path"]))

    total = len(pages)
    pages = pages[:max(args.limit, 0)]
    if total > len(pages):
        print(f"# showing {len(pages)} of {total} matches; use --limit {total} to see all",
              file=sys.stderr)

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
        if args.as_json:
            print("[]")
        elif not args.paths_only:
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
