#!/usr/bin/env python3
"""Regenerate the cross-reference indices under queries/.

Deterministic: identical frontmatter produces byte-identical files.
Run after editing wiki pages or source pages.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import iter_pages, load_repos, load_yaml, write_if_changed  # noqa: E402
from _wiki_root import WIKI_ROOT  # noqa: E402

MARKER = "<!-- GENERATED: do not edit; run scripts/generate-indices.py -->\n\n"
CHIP_ORDER = ["c500", "c550", "c600u", "unknown"]


def as_list(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def page_line(p):
    fm = p["fm"]
    pid = fm.get("id", "?")
    title = fm.get("title", "Untitled")
    conf = fm.get("confidence", "")
    extra = f" — {conf}" if conf else ""
    return f"- [`{pid}`](../{p['path']}) — {title}{extra}"


def chips_of(fm):
    out = set(str(c) for c in as_list(fm.get("chips")))
    # Source-experiment pages use the scalar `chip` field.
    if not out:
        out.update(str(c) for c in as_list(fm.get("chip")))
    for v in fm.get("variants") or []:
        if isinstance(v, dict):
            out.update(str(c) for c in as_list((v.get("applicability") or {}).get("chips")))
    return out


def build_by_problem(pages):
    patterns = [p for p in pages if p["ptype"] == "wiki-pattern"]
    symptom_map = defaultdict(list)
    for p in patterns:
        for s in as_list(p["fm"].get("symptoms")):
            symptom_map[str(s)].append(p)
    lines = [MARKER, "# By problem / symptom\n",
             "Symptom → pattern page → candidate techniques. Pattern pages separate "
             "confirmed root causes from hypotheses; read the page before optimizing.\n"]
    for symptom in sorted(symptom_map):
        lines.append(f"## {symptom}\n")
        for p in sorted(symptom_map[symptom], key=lambda x: x["fm"].get("id", "")):
            lines.append(page_line(p))
            cands = as_list(p["fm"].get("candidate_techniques"))
            if cands:
                lines.append(f"  - candidate techniques: {', '.join(f'`{c}`' for c in cands)}")
        lines.append("")
    return "\n".join(lines)


def build_by_technique(pages):
    techs = sorted([p for p in pages if p["ptype"] == "wiki-technique"],
                   key=lambda p: p["fm"].get("id", ""))
    lines = [MARKER, "# By technique\n",
             "Technique → chips, confidence, reproducibility, source count.\n"]
    for p in techs:
        fm = p["fm"]
        lines.append(f"## {fm.get('title', '?')} (`{fm.get('id')}`)\n")
        lines.append(f"- path: `{p['path']}`")
        lines.append(f"- chips: {', '.join(as_list(fm.get('chips'))) or 'not stated'}")
        lines.append(f"- confidence: {fm.get('confidence', '?')}; reproducibility: {fm.get('reproducibility', '?')}")
        lines.append(f"- sources: {len(as_list(fm.get('sources')))}")
        used = [q for q in pages if q["ptype"] == "wiki-kernel" and fm.get("id") in as_list(q["fm"].get("related"))]
        if used:
            lines.append("- used by kernel pages: " + ", ".join(f"`{q['fm'].get('id')}`" for q in used))
        lines.append("")
    return "\n".join(lines)


def build_by_hardware(pages):
    hw = sorted([p for p in pages if p["ptype"] == "wiki-hardware"], key=lambda p: p["fm"].get("id", ""))
    feature_map = defaultdict(list)
    for p in pages:
        for f in as_list(p["fm"].get("hardware_features")):
            feature_map[str(f)].append(p)
    lines = [MARKER, "# By hardware feature\n",
             "Hardware pages, then feature tags that appear on kernels/techniques.\n"]
    lines.append("## Hardware pages\n")
    for p in hw:
        lines.append(page_line(p))
    lines.append("")
    for feature in sorted(feature_map):
        lines.append(f"## {feature}\n")
        for p in sorted(feature_map[feature], key=lambda x: x["fm"].get("id", "")):
            lines.append(page_line(p))
        lines.append("")
    return "\n".join(lines)


def build_by_repo(pages):
    repos = load_repos()
    # Source-repo pages use the GitHub slug (`MetaX-MACA/mcoplib`); wiki pages
    # use the short repo_id (`mcoplib`). Normalize both to repo_id.
    slug_to_id = {str(cfg.get("github")): rid for rid, cfg in repos.items()
                  if cfg.get("github")}
    repo_map = defaultdict(list)
    for p in pages:
        seen = set()
        if p["fm"].get("repo"):
            raw = str(p["fm"]["repo"])
            seen.add(slug_to_id.get(raw, raw))
        for v in p["fm"].get("variants") or []:
            if isinstance(v, dict) and v.get("repository"):
                seen.add(str(v["repository"]))
        for r in seen:
            repo_map[r].append(p)
    lines = [MARKER, "# By repository\n",
             "Kernel/technique/source pages that cite a repository variant.\n"]
    for repo_id in sorted(repos):
        cfg = repos[repo_id]
        lines.append(f"## {repo_id} — {cfg.get('github', '')}\n")
        lines.append(f"- frozen head: `{cfg.get('head', '?')}` ({cfg.get('branch', '?')})")
        lines.append(f"- role: {cfg.get('role', '')}")
        items = sorted(repo_map.get(repo_id, []), key=lambda p: p["fm"].get("id", ""))
        if not items:
            lines.append("- no wiki pages cite this repository yet")
        for p in items:
            lines.append(page_line(p))
        lines.append("")
    return "\n".join(lines)


def build_by_kernel_type(pages):
    kernels = [p for p in pages if p["ptype"] == "wiki-kernel"]
    type_map = defaultdict(list)
    for p in kernels:
        for t in as_list(p["fm"].get("kernel_types")):
            type_map[str(t)].append(p)
    lines = [MARKER, "# By kernel type\n"]
    for kt in sorted(type_map):
        lines.append(f"## {kt}\n")
        for p in sorted(type_map[kt], key=lambda x: x["fm"].get("id", "")):
            fm = p["fm"]
            lines.append(f"- [`{fm.get('id')}`](../{p['path']}) — {fm.get('title')} "
                         f"(chips: {', '.join(sorted(chips_of(fm))) or '?'}; "
                         f"correctness: {fm.get('correctness_status', '?')}; "
                         f"benchmark: {fm.get('benchmark_status', '?')})")
            pref = [v.get("variant_id") for v in fm.get("variants") or []
                    if isinstance(v, dict) and (v.get("selection") or {}).get("status") == "preferred"]
            if pref:
                lines.append(f"  - preferred: {', '.join(f'`{x}`' for x in pref)}")
        lines.append("")
    return "\n".join(lines)


def build_by_language(pages):
    langs = sorted([p for p in pages if p["ptype"] == "wiki-language"], key=lambda p: p["fm"].get("id", ""))
    lang_map = defaultdict(list)
    for p in pages:
        if p["ptype"] == "wiki-language":
            continue
        for l in as_list(p["fm"].get("languages")):
            lang_map[str(l)].append(p)
    lines = [MARKER, "# By language / DSL\n"]
    lines.append("## Language guides\n")
    for p in langs:
        lines.append(page_line(p))
    lines.append("")
    for lang in sorted(lang_map):
        lines.append(f"## {lang}\n")
        for p in sorted(lang_map[lang], key=lambda x: x["fm"].get("id", "")):
            lines.append(page_line(p))
        lines.append("")
    return "\n".join(lines)


def build_by_chip(pages):
    chip_map = defaultdict(list)
    for p in pages:
        for c in chips_of(p["fm"]):
            chip_map[c].append(p)
    lines = [MARKER, "# By chip\n",
             "C500 and C550 are one xcore1000 platform (C550 is the OAM product "
             "variant); C600U is adjacent xcore-2.0. Family-inherited claims are "
             "labeled; measured claims require a host run. **Wiki pages** are "
             "applicability; **evidence pages** are provenance only and do not "
             "assert that the commit runs on this chip.\n"]
    chips = [c for c in CHIP_ORDER if c in chip_map] + sorted(c for c in chip_map if c not in CHIP_ORDER)
    for chip in chips:
        lines.append(f"## {chip}\n")
        for label, want_source in (("Wiki pages (applicability)", False),
                                   ("Evidence pages (provenance)", True)):
            subset = [p for p in sorted(chip_map[chip], key=lambda x: x["fm"].get("id", ""))
                      if p["ptype"].startswith("source-") == want_source]
            if not subset:
                continue
            lines.append(f"### {label}\n")
            for p in subset:
                fm = p["fm"]
                lines.append(f"- [`{fm.get('id')}`](../{p['path']}) — {fm.get('title')} "
                             f"({p['ptype'].replace('wiki-', '')})")
            lines.append("")
    return "\n".join(lines)


def build_by_template(pages):
    items = sorted([p for p in pages if p["ptype"] == "wiki-template"],
                   key=lambda p: p["fm"].get("id", ""))
    lines = [MARKER, "# By operator template\n",
             "Operator implementation templates: code tree, applicability and "
             "C500 validation record. Start with the kernel-archetype cards when the operator "
             "shape is not yet fixed.\n"]
    for p in items:
        fm = p["fm"]
        val = fm.get("validation") or {}
        lines.append(f"- [`{fm.get('id')}`](../{p['path']}) — {fm.get('title')} "
                     f"(library: {fm.get('library')}; language: {fm.get('language')}; "
                     f"status: {val.get('status', '?')})")
    lines.append("")
    return "\n".join(lines)


def operator_entries(pages):
    contracts, templates = defaultdict(list), defaultdict(list)
    for page in pages:
        fm = page["fm"]
        for contract in fm.get("contracts", []):
            contracts[contract["operator"]].append((page, contract))
        if page["ptype"] == "wiki-template":
            for operator in fm.get("operators", []):
                templates[operator].append(page)
    return contracts, templates


def build_by_operator(pages):
    contracts, templates = operator_entries(pages)
    lines = [MARKER, "# By operator\n"]
    for operator in sorted(contracts.keys() | templates.keys()):
        lines.append(f"## {operator}\n")
        for page, contract in contracts.get(operator, []):
            lines.append(f"- `{contract['contract_id']}` [{page['fm']['id']}](../{page['path']})")
            if contract.get("variants"):
                lines.append("  - Variants: " + ", ".join(f"`{v}`" for v in contract["variants"]))
        lines.extend(page_line(page) for page in templates.get(operator, []))
        lines.append("")
    return "\n".join(lines)


def build_coverage_gaps(pages):
    contracts, templates = operator_entries(pages)
    targets = load_yaml(WIKI_ROOT / "data" / "operator-coverage.yaml", {})
    lines = [MARKER, "# Operator coverage gaps\n",
             "| Target operator | Contract | Kernel page | Standalone worked tree |",
             "|---|---|---|---|"]
    for operator in sorted(targets.get("operators", [])):
        entries = contracts.get(operator, [])
        cells = (bool(entries), any(p["ptype"] == "wiki-kernel" for p, _ in entries),
                 any(p["fm"].get("library") == "standalone" for p in templates.get(operator, [])))
        lines.append(f"| `{operator}` | " + " | ".join("yes" if cell else "gap" for cell in cells) + " |")
    return "\n".join(lines)


def build_by_api(pages):
    apis = sorted([p for p in pages if p["ptype"] == "wiki-api"], key=lambda p: p["fm"].get("id", ""))
    lines = [MARKER, "# By API\n",
             "MCTlass Base and MCTlassEx API records. Prefer MCTlassEx before writing a new kernel.\n"]
    for kind in ("base-template", "ex-api", "python-api"):
        subset = [p for p in apis if p["fm"].get("api_kind") == kind]
        if not subset:
            continue
        lines.append(f"## {kind}\n")
        for p in subset:
            fm = p["fm"]
            lines.append(f"- [`{fm.get('id')}`](../{p['path']}) — {fm.get('api_name', fm.get('title'))} "
                         f"(sdk: {', '.join(as_list(fm.get('sdk_versions'))) or '?'}; "
                         f"chips: {', '.join(as_list(fm.get('chips'))) or '?'})")
        lines.append("")
    return "\n".join(lines)


def build_by_sdk(pages):
    sdk_map = defaultdict(list)
    for p in pages:
        fm = p["fm"]
        versions = (as_list(fm.get("sdk_versions"))
                    or as_list(fm.get("sdk_version"))
                    or as_list(fm.get("maca_version")))
        for v in versions:
            sdk_map[str(v)].append(p)
    lines = [MARKER, "# By SDK\n",
             "Pages whose recorded SDK range includes this version. `sdk_versions` means observed or documented, not necessarily verified on hardware.\n"]
    for sdk in sorted(sdk_map):
        lines.append(f"## SDK {sdk}\n")
        for p in sorted(sdk_map[sdk], key=lambda x: x["fm"].get("id", "")):
            lines.append(f"- [`{p['fm'].get('id')}`](../{p['path']}) — {p['fm'].get('title')}")
        lines.append("")
    lines.append("## Version claims\n")
    registry = load_yaml(WIKI_ROOT / "data" / "version-claims.yaml", {}) or {}
    for claim in sorted(registry.get("claims", []), key=lambda c: c.get("id", "")):
        lines.append(f"- `{claim.get('id')}` — {claim.get('claim_valid_for')}")
    lines.append("")
    return "\n".join(lines)


def build_by_programming_model(pages):
    routes = {
        "mctlass-base": [p for p in pages if p["ptype"] in ("wiki-api", "wiki-language")
                         and (p["fm"].get("api_kind") == "base-template"
                              or p["fm"].get("id") == "lang-mctlass")],
        "mctlass-ex": [p for p in pages if p["ptype"] == "wiki-api"
                       and p["fm"].get("api_kind") in ("ex-api", "python-api")],
        "tilelang-maca": [p for p in pages if p["ptype"] in ("wiki-language", "wiki-kernel", "wiki-technique")
                          and "tilelang" in (set(as_list(p["fm"].get("languages"))) | set(as_list(p["fm"].get("tags"))))],
        "mctriton": [p for p in pages if p["ptype"] in ("wiki-language", "wiki-kernel", "wiki-technique")
                     and "triton" in (set(as_list(p["fm"].get("languages"))) | set(as_list(p["fm"].get("tags"))))],
        "cuda-cpp-maca": [p for p in pages if p["ptype"] == "wiki-language"
                          and p["fm"].get("id") == "lang-cuda-cpp-maca"],
    }
    lines = [MARKER, "# By programming model\n",
             "Three primary routes plus the CUDA-compatible C++ fallback. Do not translate low-level details across routes.\n"]
    for route, subset in routes.items():
        lines.append(f"## {route}\n")
        for p in sorted(subset, key=lambda x: x["fm"].get("id", "")):
            lines.append(f"- [`{p['fm'].get('id')}`](../{p['path']}) — {p['fm'].get('title')}")
        lines.append("")
    return "\n".join(lines)


def build_by_version(pages):
    registry = load_yaml(WIKI_ROOT / "data" / "version-claims.yaml", {}) or {}
    lines = [MARKER, "# By version claim\n",
             "Version-sensitive knowledge. A page is only valid within the recorded range.\n"]
    for claim in sorted(registry.get("claims", []), key=lambda c: c.get("id", "")):
        lines.append(f"## `{claim.get('id')}` ({claim.get('tool')})\n")
        lines.append(f"- valid for: {claim.get('claim_valid_for')}")
        lines.append(f"- last verified: {claim.get('last_verified_release')} at {claim.get('last_verified_at')}")
        for target in as_list(claim.get("applies_to")):
            lines.append(f"- page: [`{target}`](../{target})")
        lines.append("")
    return "\n".join(lines)


def main():
    pages = [p for p in iter_pages("all")]
    builders = {
        "by-problem.md": build_by_problem,
        "by-technique.md": build_by_technique,
        "by-hardware-feature.md": build_by_hardware,
        "by-repo.md": build_by_repo,
        "by-kernel-type.md": build_by_kernel_type,
        "by-language.md": build_by_language,
        "by-chip.md": build_by_chip,
        "by-version.md": build_by_version,
        "by-api.md": build_by_api,
        "by-template.md": build_by_template,
        "by-operator.md": build_by_operator,
        "coverage-gaps.md": build_coverage_gaps,
        "by-sdk.md": build_by_sdk,
        "by-programming-model.md": build_by_programming_model,
    }
    qdir = WIKI_ROOT / "queries"
    changed = []
    for name, fn in builders.items():
        text = fn(pages).rstrip() + "\n"
        if write_if_changed(qdir / name, text):
            changed.append(name)
    print(f"generated {len(builders)} indices ({len(changed)} changed): "
          + ", ".join(sorted(changed)) if changed else
          f"generated {len(builders)} indices (all unchanged)")


if __name__ == "__main__":
    main()
