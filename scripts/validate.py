#!/usr/bin/env python3
"""Validate MetaX KernelWiki schema, links, tags, commits, code and artifacts.

Exit codes: 0 clean, 1 errors, 2 usage/internal failure.
Run `validate.py --skip-git` for a fast structural check without touching the
seven local clones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    all_tags_of,
    iter_pages,
    load_aliases,
    load_frontmatter,
    load_repos,
    load_tag_data,
    load_yaml,
    rel,
    repo_commit_url,
)
from _wiki_root import WIKI_ROOT  # noqa: E402
from _yaml_compat import yaml  # noqa: E402

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
REPRO_ORDER = ["concept", "pseudocode", "snippet", "runnable", "benchmarked"]
CONF_ORDER = ["experimental", "inferred", "source-reported", "verified"]
PERF_EVIDENCE = ["measured", "source-reported", "inferred"]
PERF_STATISTICS = ["median", "mean", "p95", "min", "max", "iqr",
                   "throughput", "utilization", "unknown"]
PERF_UNITS = ["GB/s", "GiB/s", "TB/s", "ms", "us", "ns", "s",
              "TFLOPS", "TFLOP/s", "TOPS", "TOP/s", "%", "ratio", "x",
              "count", "cycles", "unknown"]
CORRECTNESS_STATUS = ["verified", "partial", "unverified", "failed", "unknown"]
BENCHMARK_STATUS = ["benchmarked", "measured-unverified", "unmeasured", "unknown"]
HARDWARE_VALIDATION = ["verified-on-chip", "compiled-only", "source-reported", "unverified"]
VARIANT_SELECTION = ["preferred", "supported", "experimental", "deprecated", "unknown"]
LEDGER_DECISIONS = ["pending", "include", "defer", "exclude"]
REVIEW_DECISIONS = ["include", "defer", "exclude"]


class Report:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def error(self, path, msg):
        self.errors.append((str(path), msg))

    def warn(self, path, msg):
        self.warnings.append((str(path), msg))

    def print(self):
        for path, msg in self.errors:
            print(f"ERROR   {path}: {msg}")
        for path, msg in self.warnings:
            print(f"WARNING {path}: {msg}")
        print(f"\n{len(self.errors)} error(s), {len(self.warnings)} warning(s)")


def duplicate_yaml_keys(text):
    """Return (path, key) for duplicate mapping keys, including nested ones."""
    compose = getattr(yaml, "compose", None)
    if compose is None:  # bundled fallback: no compose() API
        return []
    try:
        node = compose(text)
    except yaml.YAMLError:
        return []
    out = []

    def walk(node, path=""):
        if isinstance(node, yaml.MappingNode):
            seen = set()
            for key_node, value_node in node.value:
                key = str(key_node.value)
                if key in seen:
                    out.append((path or "<root>", key))
                seen.add(key)
                walk(value_node, f"{path}/{key}" if path else key)
        elif isinstance(node, yaml.SequenceNode):
            for idx, value_node in enumerate(node.value):
                walk(value_node, f"{path}[{idx}]")

    walk(node)
    return out


class GitIndex:
    def __init__(self, repos):
        self.repos = repos
        self._commit_cache = {}
        self._file_cache = {}
        self._sha_cache = {}

    def path(self, repo_id):
        cfg = self.repos.get(repo_id)
        if not cfg:
            return None
        root = Path(str((load_yaml(WIKI_ROOT / "data" / "repos.yaml", {}) or {}).get(
            "clone_root", "/mnt2/kezengxiang/inference/kerenl")))
        p = root / cfg.get("local_dir", repo_id)
        return p if (p / ".git").exists() else None

    def _git(self, repo_id, *args, binary=False):
        repo = self.path(repo_id)
        if repo is None:
            raise RuntimeError(f"no local clone for {repo_id}")
        proc = subprocess.run(["git", "-c", "core.quotePath=false", "-C", str(repo), *args], capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip()[:300])
        return proc.stdout if binary else proc.stdout.decode("utf-8", "replace")

    def commit_exists(self, repo_id, sha):
        key = (repo_id, sha)
        if key in self._commit_cache:
            return self._commit_cache[key]
        try:
            full = self._git(repo_id, "rev-parse", "--verify", f"{sha}^{{commit}}").strip()
            self._commit_cache[key] = full
        except RuntimeError:
            self._commit_cache[key] = None
        return self._commit_cache[key]

    def file_at_commit(self, repo_id, sha, path):
        key = (repo_id, sha, path)
        if key in self._file_cache:
            return self._file_cache[key]
        try:
            raw = self._git(repo_id, "show", f"{sha}:{path.lstrip('/')}", binary=True)
            self._file_cache[key] = raw
        except RuntimeError:
            self._file_cache[key] = None
        return self._file_cache[key]

    def sha256(self, repo_id, sha, path):
        key = (repo_id, sha, path)
        if key in self._sha_cache:
            return self._sha_cache[key]
        raw = self.file_at_commit(repo_id, sha, path)
        val = hashlib.sha256(raw).hexdigest() if raw is not None else None
        self._sha_cache[key] = val
        return val

    def commit_meta(self, repo_id, sha):
        """Return (parents, author_iso, changed_paths) for a commit.

        Rename detection is disabled so both the old and new path of a rename
        are listed, matching the ledger generated by sync-commits.py.
        """
        key = (repo_id, sha)
        cache = getattr(self, "_meta_cache", None)
        if cache is None:
            cache = self._meta_cache = {}
        if key in cache:
            return cache[key]
        try:
            raw = self._git(repo_id, "show", "-s", "--format=%P%x1f%aI", sha)
            parents_s, _, date_s = raw.rstrip("\n").partition("\x1f")
            parents = parents_s.split()
            if len(parents) > 1:
                # Merge commits: compare against the first parent, matching the
                # ledger's first-parent path list.
                listing = self._git(repo_id, "diff-tree", "--no-commit-id",
                                    "--name-only", "-r", "--no-renames", parents[0], sha)
            else:
                listing = self._git(repo_id, "diff-tree", "--no-commit-id",
                                    "--name-only", "-r", "--root", "--no-renames", sha)
            paths = [ln.strip() for ln in listing.splitlines() if ln.strip()]
            cache[key] = (parents, date_s.strip(), paths)
            return cache[key]
        except RuntimeError:
            cache[key] = None
            return None


def page_kind(fm, path):
    if "type" in fm:
        return f"wiki-{fm['type']}"
    parts = path.split("/")
    if parts[0] == "sources" and len(parts) > 1:
        singular = parts[1].rstrip("s")
        return f"source-{singular}"
    return "unknown"


def as_list(v):
    if v is None:
        return []
    if isinstance(v, list):
        return v
    return [v]


def check_required(rep, path, fm, schema):
    allow_empty = {"parents", "changed_paths", "performance_claims"}
    if fm.get("type") == "kernel" and fm.get("contracts"):
        allow_empty.add("variants")
    for field in schema.get("required", []):
        if field == "source_commit" and fm.get("type") == "template" and fm.get("source_repo") == "local":
            continue
        if field not in fm or fm[field] is None or fm[field] == "":
            rep.error(path, f"missing required field `{field}`")
        elif fm[field] == [] and field not in allow_empty:
            rep.error(path, f"required field `{field}` is empty")
    constraints = schema.get("constraints", {}) or {}
    if "type" in constraints and fm.get("type") != constraints["type"]:
        rep.error(path, f"type must be {constraints['type']!r}, got {fm.get('type')!r}")
    prefix = constraints.get("id_prefix")
    if prefix and not str(fm.get("id", "")).startswith(prefix):
        rep.error(path, f"id {fm.get('id')!r} must start with {prefix!r}")
    for key, allowed in constraints.items():
        if not isinstance(allowed, list) or key not in fm:
            continue
        values = fm[key] if isinstance(fm[key], list) else [fm[key]]
        for value in values:
            if value not in allowed:
                rep.error(path, f"{key} value {value!r} is not in {allowed}")


def check_tags(rep, path, fm, vocab):
    tag_fields = ["tags", "techniques", "hardware_features", "kernel_types",
                  "languages", "symptoms", "quantization_schemes"]
    for field in tag_fields:
        values = [str(t) for t in as_list(fm.get(field))]
        if len(values) != len(set(values)):
            rep.error(path, f"duplicate value in {field}")
        category = {k.replace("-", "_"): v for k, v in vocab["categories"].items()}.get(field)
        for tag in values:
            if tag not in vocab["all_tags"]:
                rep.error(path, f"unknown {field} tag {tag!r} (not in data/tags.yaml)")
            elif category is not None and field != "tags" and tag not in category:
                rep.error(path, f"{field} value {tag!r} is not in the {field} vocabulary")
    for chip in as_list(fm.get("chips")):
        if str(chip) not in vocab["chip_ids"]:
            rep.error(path, f"unknown chip {chip!r}")
    for dtype in as_list(fm.get("dtypes")):
        if str(dtype) not in vocab["dtypes"]:
            rep.error(path, f"unknown dtype {dtype!r}")

    conf = fm.get("confidence")
    if conf is not None and str(conf) not in CONF_ORDER:
        rep.error(path, f"invalid confidence {conf!r}")
    repro = fm.get("reproducibility")
    if repro is not None and str(repro) not in REPRO_ORDER:
        rep.error(path, f"invalid reproducibility {repro!r}")
    schema_min = None
    return schema_min


def check_contracts(rep, path, fm):
    page_variants = {v.get("variant_id") for v in as_list(fm.get("variants"))
                     if isinstance(v, dict)}
    seen = set()
    for idx, contract in enumerate(as_list(fm.get("contracts"))):
        label = f"contracts[{idx}]"
        if not isinstance(contract, dict):
            rep.error(path, f"{label} is not a mapping")
            continue
        cid = contract.get("contract_id")
        if not cid:
            rep.error(path, f"{label}: missing contract_id")
        elif cid in seen:
            rep.error(path, f"{label}: duplicate contract_id {cid!r}")
        else:
            seen.add(cid)
        if not contract.get("operator"):
            rep.error(path, f"{label}: missing operator")
        if not isinstance(contract.get("match"), dict) or not contract.get("match"):
            rep.error(path, f"{label}: match must be a non-empty mapping")
        if not as_list(contract.get("pending")):
            rep.error(path, f"{label}: pending must be a non-empty list")
        if not contract.get("boundary"):
            rep.error(path, f"{label}: missing boundary")
        for vid in as_list(contract.get("variants")):
            if vid not in page_variants:
                rep.error(path, f"{label}: variant {vid!r} is not defined on this page")
        conditions = contract.get("variant_conditions") or {}
        if not isinstance(conditions, dict):
            rep.error(path, f"{label}: variant_conditions must be a mapping")
        else:
            for vid in conditions:
                if vid not in as_list(contract.get("variants")):
                    rep.error(path, f"{label}: variant_conditions key {vid!r} is not in variants")


def check_status_fields(rep, path, fm):
    for field, allowed in (
        ("correctness_status", CORRECTNESS_STATUS),
        ("benchmark_status", BENCHMARK_STATUS),
        ("hardware_validation", HARDWARE_VALIDATION),
    ):
        value = fm.get(field)
        if value is not None and str(value) not in allowed:
            rep.error(path, f"invalid {field} {value!r}")
    if fm.get("confidence") == "verified" and not fm.get("evidence_basis"):
        rep.error(path, "confidence=verified requires a non-empty evidence_basis")


def check_repro(rep, path, fm, schema):
    minimum = (schema.get("constraints", {}) or {}).get("reproducibility_minimum")
    if not minimum:
        return
    value = fm.get("reproducibility")
    if value not in REPRO_ORDER:
        rep.error(path, f"invalid reproducibility {value!r}")
    elif REPRO_ORDER.index(value) < REPRO_ORDER.index(minimum):
        rep.error(path, f"reproducibility {value!r} below required {minimum!r}")


def check_variants(rep, path, fm, git, repos, all_ids, all_variants, skip_git,
                   source_ids, source_paths=None):
    for idx, v in enumerate(as_list(fm.get("variants"))):
        if not isinstance(v, dict):
            rep.error(path, f"variants[{idx}] is not a mapping")
            continue
        vid = v.get("variant_id")
        label = f"variant {vid or idx}"
        for field in ("variant_id", "repository", "source_commit", "code_path",
                      "backend", "language", "applicability", "correctness",
                      "performance", "selection"):
            if field not in v or v[field] in (None, "", []):
                rep.error(path, f"{label}: missing `{field}`")
        if vid in all_variants:
            rep.error(path, f"{label}: duplicate variant_id")
        all_variants.add(vid)

        repo_id = v.get("repository")
        if repo_id and repo_id not in repos:
            rep.error(path, f"{label}: unknown repository {repo_id!r}")
        elif repo_id and repos.get(repo_id, {}).get("variant_source") is False:
            rep.error(path, f"{label}: repository {repo_id!r} is reference-only and cannot be a variant source")
        commit = str(v.get("source_commit", ""))
        if commit and not SHA_RE.match(commit):
            rep.error(path, f"{label}: source_commit is not a full 40-hex SHA: {commit!r}")
        sha256 = str(v.get("code_sha256", ""))
        if sha256 and not SHA256_RE.match(sha256):
            rep.error(path, f"{label}: code_sha256 is not a full 64-hex digest: {sha256!r}")

        app = v.get("applicability") or {}
        if not as_list(app.get("chips")):
            rep.error(path, f"{label}: applicability.chips must not be empty")
        if not as_list(app.get("dtypes")):
            rep.error(path, f"{label}: applicability.dtypes must not be empty")
        if not as_list(app.get("shape_constraints")):
            rep.error(path, f"{label}: applicability.shape_constraints must not be empty")
        for chip in as_list(app.get("chips")):
            if str(chip) not in load_tag_data()["chip_ids"]:
                rep.error(path, f"{label}: unknown applicability chip {chip!r}")
        for dtype in as_list(app.get("dtypes")):
            if str(dtype) not in load_tag_data()["dtypes"]:
                rep.error(path, f"{label}: unknown applicability dtype {dtype!r}")

        backend = v.get("backend")
        if backend and backend not in load_tag_data()["backends"]:
            rep.error(path, f"{label}: unknown backend {backend!r}")
        lang = v.get("language")
        if lang and lang not in load_tag_data()["languages"]:
            rep.error(path, f"{label}: unknown language {lang!r}")

        corr = v.get("correctness") or {}
        perf = v.get("performance") or {}
        sel = v.get("selection") or {}
        if corr.get("status") not in CORRECTNESS_STATUS:
            rep.error(path, f"{label}: invalid correctness.status {corr.get('status')!r}")
        if perf.get("status") not in BENCHMARK_STATUS:
            rep.error(path, f"{label}: invalid performance.status {perf.get('status')!r}")
        if sel.get("status") not in VARIANT_SELECTION:
            rep.error(path, f"{label}: invalid selection.status {sel.get('status')!r}")
        if perf.get("status") == "benchmarked" and not (
                as_list(perf.get("claims")) or perf.get("benchmark_source")):
            rep.error(path, f"{label}: performance.status=benchmarked requires claims or benchmark_source")
        if corr.get("status") == "verified":
            if not as_list(corr.get("test_sources")):
                rep.error(path, f"{label}: correctness.status=verified requires test_sources")
            if not any(str(s).startswith(("exp-", "bench-")) for s in as_list(corr.get("test_sources"))):
                rep.error(path, f"{label}: correctness.status=verified requires an executed experiment or benchmark source")

        if sel.get("status") == "preferred":
            if corr.get("status") != "verified":
                rep.error(path, f"{label}: preferred requires correctness.status=verified")
            if perf.get("status") != "benchmarked":
                rep.error(path, f"{label}: preferred requires performance.status=benchmarked")
            if not v.get("code_sha256"):
                rep.error(path, f"{label}: preferred requires code_sha256")
            scope = as_list(sel.get("preferred_for"))
            if not scope:
                rep.error(path, f"{label}: preferred requires a non-empty scoped preferred_for")
            elif any(not str(item).strip() for item in scope):
                rep.error(path, f"{label}: preferred_for entries must be non-empty strings")

        for cidx, claim in enumerate(as_list(perf.get("claims"))):
            check_one_perf_claim(rep, path, f"{label} performance.claims[{cidx}]",
                                 claim, source_ids, fm.get("variants") or [],
                                 source_paths)

        if skip_git or not (repo_id and commit and v.get("code_path")):
            continue
        if repo_id not in repos:
            continue
        full = git.commit_exists(repo_id, commit)
        if not full:
            rep.error(path, f"{label}: commit {commit} not found in local clone of {repo_id}")
            continue
        raw = git.file_at_commit(repo_id, full, str(v["code_path"]))
        if raw is None:
            rep.error(path, f"{label}: code_path {v['code_path']!r} missing at {commit[:12]}")
        elif v.get("code_sha256"):
            actual = hashlib.sha256(raw).hexdigest()
            if actual != v["code_sha256"]:
                rep.error(path, f"{label}: code_sha256 mismatch (wiki={v['code_sha256'][:12]}, actual={actual[:12]})")


def check_one_perf_claim(rep, path, label, claim, source_ids, page_variants=None,
                         source_paths=None):
    if not isinstance(claim, dict):
        rep.error(path, f"{label} is not a mapping")
        return
    for field in ("chip", "dtype", "shape", "metric", "unit", "statistic",
                  "value", "source_id", "evidence_level"):
        if field not in claim or claim[field] in (None, ""):
            rep.error(path, f"{label}: missing `{field}`")
    if str(claim.get("chip")) not in load_tag_data()["chip_ids"]:
        rep.error(path, f"{label}: unknown chip {claim.get('chip')!r}")
    if str(claim.get("dtype")) not in load_tag_data()["dtypes"]:
        rep.error(path, f"{label}: unknown dtype {claim.get('dtype')!r}")
    if claim.get("evidence_level") not in PERF_EVIDENCE:
        rep.error(path, f"{label}: invalid evidence_level {claim.get('evidence_level')!r}")
    if claim.get("statistic") not in PERF_STATISTICS:
        rep.error(path, f"{label}: invalid statistic {claim.get('statistic')!r}")
    if claim.get("unit") not in PERF_UNITS:
        rep.error(path, f"{label}: invalid unit {claim.get('unit')!r}")
    value = claim.get("value")
    if isinstance(value, bool):
        rep.error(path, f"{label}: value must be numeric, got boolean {value!r}")
    else:
        try:
            number = float(value)
        except (TypeError, ValueError):
            rep.error(path, f"{label}: value must be numeric, got {value!r}")
        else:
            if not math.isfinite(number):
                rep.error(path, f"{label}: value must be finite, got {value!r}")
            elif number < 0:
                rep.error(path, f"{label}: value must be non-negative, got {value!r}")
    if claim.get("source_id") and claim["source_id"] not in source_ids:
        rep.error(path, f"{label}: source_id {claim['source_id']!r} does not resolve")
    if claim.get("evidence_level") == "measured":
        for field in ("maca_version", "compiler_version", "driver_version"):
            if not claim.get(field):
                rep.error(path, f"{label}: measured claim missing `{field}`")
        if not claim.get("source_locator"):
            rep.error(path, f"{label}: measured claim requires source_locator")
        sid = claim.get("source_id")
        if (source_paths and sid in source_paths
                and not source_paths[sid].startswith(("sources/experiments/",
                                                      "sources/benchmarks/"))):
            rep.error(path, f"{label}: measured claim source_id {sid!r} is not an experiment or benchmark page")
    vid = claim.get("variant_id")
    if vid and page_variants is not None:
        matches = [v for v in page_variants
                   if isinstance(v, dict) and v.get("variant_id") == vid]
        if not matches:
            rep.error(path, f"{label}: variant_id {vid!r} is not defined on this page")
        else:
            app = matches[0].get("applicability") or {}
            if claim.get("chip") and claim.get("chip") not in as_list(app.get("chips")):
                rep.error(path, f"{label}: claim chip {claim.get('chip')!r} is outside {vid}'s applicability")
            if claim.get("dtype") and claim.get("dtype") not in as_list(app.get("dtypes")):
                rep.error(path, f"{label}: claim dtype {claim.get('dtype')!r} is outside {vid}'s applicability")


def check_perf_claims(rep, path, fm, source_ids, source_paths=None):
    for idx, claim in enumerate(as_list(fm.get("performance_claims"))):
        check_one_perf_claim(rep, path, f"performance_claims[{idx}]",
                             claim, source_ids, fm.get("variants") or [],
                             source_paths)


def check_variant_relations(rep, records, all_ids, all_variants):
    for page in records:
        for field in ("supersedes", "same_as", "derived_from"):
            for target in as_list(page["fm"].get(field)):
                if target not in all_ids and target not in all_variants:
                    rep.error(page["path"], f"{field} target {target!r} does not resolve")


def check_links(rep, path, fm, all_ids, source_ids, strict_related=False):
    for rid in as_list(fm.get("related")):
        if rid not in all_ids:
            rep.error(path, f"related id {rid!r} does not resolve")
    for sid in as_list(fm.get("sources")):
        if sid not in source_ids:
            rep.error(path, f"source id {sid!r} does not resolve to sources/*.md")
    for field in ("candidate_techniques",):
        for rid in as_list(fm.get(field)):
            if rid not in all_ids:
                rep.error(path, f"{field} id {rid!r} does not resolve")


def check_version_claims(rep, page_records, source_ids):
    registry = load_yaml(WIKI_ROOT / "data" / "version-claims.yaml", {}) or {}
    claims = {c.get("id"): c for c in registry.get("claims", []) if isinstance(c, dict)}
    claim_schema = (load_yaml(WIKI_ROOT / "data" / "schemas.yaml", {}) or {}).get(
        "version-claims-registry", {})
    required = (claim_schema.get("claim_schema") or {}).get("required", [])
    allowed_tools = ((claim_schema.get("constraints") or {}).get("tool") or [])
    for cid, claim in claims.items():
        for field in required:
            if field not in claim or claim[field] in (None, "", []):
                rep.error("data/version-claims.yaml", f"{cid}: missing required field {field!r}")
        if allowed_tools and claim.get("tool") not in allowed_tools:
            rep.error("data/version-claims.yaml", f"{cid}: bad tool {claim.get('tool')!r}")
        if len(as_list(claim.get("applies_to"))) < 1:
            rep.error("data/version-claims.yaml", f"{cid}: applies_to must not be empty")
        if len(as_list(claim.get("source_ids"))) < 1:
            rep.error("data/version-claims.yaml", f"{cid}: source_ids must not be empty")
        for target in as_list(claim.get("applies_to")):
            p = WIKI_ROOT / target
            if not p.exists():
                rep.error("data/version-claims.yaml", f"{claim.get('id')}: applies_to path missing: {target}")
                continue
            rec = page_records.get(target) or page_records.get(str(p))
            if rec is None:
                rep.error("data/version-claims.yaml", f"{claim.get('id')}: {target} is not a parsed page")
                continue
            pointer = rec["fm"].get("version_sensitive")
            pid = pointer.get("id") if isinstance(pointer, dict) else pointer
            if pid != claim.get("id"):
                rep.error(target, f"version_sensitive pointer {pid!r} does not match registry id {claim.get('id')!r}")
        for sid in as_list(claim.get("source_ids")):
            if sid not in source_ids:
                rep.error("data/version-claims.yaml",
                          f"{claim.get('id')}: source id {sid!r} is not a sources/ page")

    for target, rec in page_records.items():
        pointer = rec["fm"].get("version_sensitive")
        if pointer:
            pid = pointer.get("id") if isinstance(pointer, dict) else pointer
            if pid not in claims:
                rep.error(target, f"version_sensitive {pid!r} not in data/version-claims.yaml")


def check_hardware_claims(rep, source_ids):
    data = load_yaml(WIKI_ROOT / "data" / "hardware-profiles.yaml", {}) or {}
    valid_evidence = {"official-doc", "runtime-query", "compiler-doc", "microbenchmark",
                      "profiler", "source-report", "inferred"}
    valid_verify = {"verified", "pending", "conflict", "refuted"}
    for chip, cfg in (data.get("chips") or {}).items():
        for claim in cfg.get("claims", []):
            cid = claim.get("claim_id", "?")
            for field in ("claim_id", "property", "value", "unit", "evidence_type",
                          "source_id", "verification"):
                if field not in claim:
                    rep.error("data/hardware-profiles.yaml", f"{cid}: missing {field}")
            if claim.get("evidence_type") not in valid_evidence:
                rep.error("data/hardware-profiles.yaml", f"{cid}: bad evidence_type")
            if claim.get("verification") not in valid_verify:
                rep.error("data/hardware-profiles.yaml", f"{cid}: bad verification")
            if claim.get("source_id") and claim["source_id"] not in source_ids:
                rep.error("data/hardware-profiles.yaml", f"{cid}: source id {claim['source_id']!r} missing")


def check_aliases(rep, all_ids):
    raw = load_yaml(WIKI_ROOT / "data" / "aliases.yaml", {}) or {}
    mapping = raw.get("aliases", raw) if isinstance(raw, dict) else {}
    normalized = {}
    if isinstance(mapping, dict):
        for alias, target in mapping.items():
            key = re.sub(r"[\s_]+", "-", str(alias).strip().lower())
            if key in normalized:
                other_alias, other_target = normalized[key]
                if str(target) != str(other_target):
                    rep.error("data/aliases.yaml",
                              f"alias {alias!r} normalizes to {key!r} but targets {target!r}, "
                              f"conflicting with {other_alias!r} -> {other_target!r}")
            else:
                normalized[key] = (alias, target)
    aliases = load_aliases()
    vocab = load_tag_data()
    targets = vocab["all_tags"] | set(vocab["chip_ids"]) | set(load_repos()) | all_ids
    for alias, target in aliases.items():
        if target not in targets:
            rep.error("data/aliases.yaml", f"alias {alias!r} -> {target!r} does not resolve to a tag, chip, repo or page id")


def check_queries(rep):
    qdir = WIKI_ROOT / "queries"
    for md in qdir.glob("*.md"):
        text = md.read_text(encoding="utf-8", errors="replace")
        if "GENERATED" not in text[:400]:
            rep.warn(md, "query index lacks a GENERATED marker; regenerate with scripts/generate-indices.py")


def check_artifacts(rep, git, skip_git):
    for prov_path in sorted((WIKI_ROOT / "artifacts").rglob("PROVENANCE.yaml")):
        data = load_yaml(prov_path, {}) or {}
        for field in ("origin_url", "upstream_repo", "license", "retrieved_at",
                      "asset_mode", "source_commit", "files"):
            if field not in data:
                rep.error(prov_path, f"missing {field}")
        if data.get("asset_mode") not in ("verbatim", "extracted", "derived"):
            rep.error(prov_path, f"bad asset_mode {data.get('asset_mode')!r}")
        commit = str(data.get("source_commit", ""))
        if commit and not SHA_RE.match(commit):
            rep.error(prov_path, f"source_commit not full SHA: {commit!r}")
        for f in data.get("files", []):
            if not isinstance(f, dict):
                rep.error(prov_path, "files entry is not a mapping")
                continue
            for field in ("local_path", "role", "mode", "sha256"):
                if field not in f:
                    rep.error(prov_path, f"file {f.get('local_path')}: missing {field}")
            local = prov_path.parent / str(f.get("local_path", ""))
            if not local.exists():
                rep.error(prov_path, f"local file missing: {f.get('local_path')}")
            elif f.get("sha256"):
                actual = hashlib.sha256(local.read_bytes()).hexdigest()
                if actual != f["sha256"]:
                    rep.error(prov_path, f"sha256 mismatch for {f.get('local_path')}")


def check_templates(rep, pages):
    for page in pages:
        if page["ptype"] != "wiki-template":
            continue
        fm, path = page["fm"], page["path"]
        template_path = WIKI_ROOT / str(fm.get("template_path", ""))
        if not template_path.is_dir():
            rep.error(path, f"template_path is not a directory: {fm.get('template_path')!r}")
        validation = fm.get("validation")
        if not isinstance(validation, dict):
            rep.error(path, "validation must be a mapping")
            continue
        status = validation.get("status")
        if status not in ("verified", "partial", "unverified"):
            rep.error(path, f"validation.status {status!r} is not verified|partial|unverified")
        chip = validation.get("chip")
        if chip and str(chip) not in [str(c) for c in as_list(fm.get("chips"))]:
            rep.error(path, f"validation.chip {chip!r} is not in chips")
        commit = str(fm.get("source_commit", ""))
        if fm.get("source_repo") == "local":
            provenance = load_yaml(template_path / "PROVENANCE.yaml", {}) or {}
            pinned = {entry.get("local_path") for entry in provenance.get("files", [])
                      if isinstance(entry, dict) and SHA256_RE.fullmatch(str(entry.get("sha256", "")))}
            if not fm.get("source_paths") or not set(fm["source_paths"]).issubset(pinned):
                rep.error(path, "local template source_paths must be SHA256-pinned in PROVENANCE.yaml")
        if commit and not SHA_RE.match(commit):
            rep.error(path, f"source_commit is not a full SHA: {commit!r}")


def check_reviewed(rep, repos):
    reviewed_dir = WIKI_ROOT / "candidates" / "reviewed"
    pages_dir = WIKI_ROOT / "sources" / "commits"
    for review_path in sorted(reviewed_dir.glob("*.yaml")):
        text = review_path.read_text(encoding="utf-8")
        for location, key in duplicate_yaml_keys(text):
            rep.error(review_path, f"duplicate YAML key {key!r} at {location}")
        data = load_yaml(review_path, {}) or {}
        if not isinstance(data, dict):
            rep.error(review_path, "review file is not a mapping")
            continue
        repo = data.get("repo")
        if repo != review_path.stem:
            rep.error(review_path, f"repo {repo!r} != filename {review_path.stem!r}")
        if repo not in repos:
            rep.error(review_path, f"unknown repo {repo!r}")
        snapshot = str(data.get("snapshot_sha", ""))
        if not SHA_RE.match(snapshot):
            rep.error(review_path, f"snapshot_sha is not a full 40-hex SHA: {snapshot!r}")
        elif repo in repos and repos[repo].get("head") and snapshot != repos[repo]["head"]:
            rep.error(review_path, f"snapshot_sha {snapshot[:12]} != repos.yaml head {str(repos[repo]['head'])[:12]}")
        counts = {}
        for field in ("total_commits", "included", "excluded", "deferred"):
            value = data.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                rep.error(review_path, f"{field} must be a non-negative integer")
            else:
                counts[field] = value
        if len(counts) == 4 and counts["total_commits"] != (
                counts["included"] + counts["excluded"] + counts["deferred"]):
            rep.error(review_path, "total_commits != included + excluded + deferred")
        rows = data.get("commits")
        if not isinstance(rows, list):
            rep.error(review_path, "commits must be a list")
            continue
        seen = set()
        decisions = {key: 0 for key in REVIEW_DECISIONS}
        includes = set()
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                rep.error(review_path, f"commits[{idx}] is not a mapping")
                continue
            label = f"commits[{idx}]"
            for field in ("sha", "title", "date", "decision", "reason"):
                if not row.get(field):
                    rep.error(review_path, f"{label}: missing `{field}`")
            sha = str(row.get("sha", ""))
            if not SHA_RE.match(sha):
                rep.error(review_path, f"{label}: sha is not a full 40-hex SHA: {sha!r}")
            elif sha in seen:
                rep.error(review_path, f"{label}: duplicate sha {sha}")
            else:
                seen.add(sha)
            decision = row.get("decision")
            if decision not in REVIEW_DECISIONS:
                rep.error(review_path, f"{label}: invalid decision {decision!r}")
            else:
                decisions[decision] += 1
            if "classification" in row and not isinstance(row["classification"], list):
                rep.error(review_path, f"{label}: classification must be a list")
            if "files" in row and not isinstance(row["files"], list):
                rep.error(review_path, f"{label}: files must be a list")
            source_page = row.get("source_page")
            if source_page and not (WIKI_ROOT / str(source_page)).exists():
                rep.error(review_path, f"{label}: source_page not found: {source_page}")
            artifact_dir = row.get("artifact_dir")
            if artifact_dir and not (WIKI_ROOT / str(artifact_dir)).exists():
                rep.error(review_path, f"{label}: artifact_dir not found: {artifact_dir}")
            if decision == "include" and SHA_RE.match(sha):
                includes.add(sha)
                page = pages_dir / str(repo) / f"{sha[:12]}.md"
                if not page.exists():
                    rep.error(review_path, f"{label}: include row has no generated page {rel(page)}")
                else:
                    fm, _ = load_frontmatter(page)
                    if fm is None or str(fm.get("sha")) != sha:
                        rep.error(review_path, f"{label}: generated page {rel(page)} does not carry sha {sha}")
        mapping = {"included": "include", "excluded": "exclude", "deferred": "defer"}
        for field in ("included", "deferred"):
            expected = counts.get(field)
            actual = decisions.get(mapping[field], 0)
            if expected is not None and actual != expected:
                rep.error(review_path, f"{field}={expected} but {actual} {mapping[field]} row(s)")
        # Excluded rows are intentionally omitted from `commits`; the remaining
        # rows must account for the include and defer counts exactly. A review
        # that lists every row (including excluded) is also accepted.
        if len(counts) == 4:
            listed = len(rows)
            expected = counts["included"] + counts["deferred"]
            if listed not in (expected, counts["total_commits"]):
                rep.error(review_path,
                          f"{listed} commit row(s) != included + deferred "
                          f"({counts['included']} + {counts['deferred']}) "
                          f"and != total_commits ({counts['total_commits']})")
        expected_pages = {f"{sha[:12]}.md" for sha in includes}
        repo_pages = pages_dir / str(repo)
        if repo_pages.exists():
            for page in repo_pages.glob("*.md"):
                if page.name not in expected_pages:
                    rep.error(review_path, f"generated page {rel(page)} has no include row")


def check_ledgers(rep, repos):
    for ledger in sorted((WIKI_ROOT / "candidates" / "commit-ledgers").glob("*.jsonl")):
        count = 0
        seen = set()
        for lineno, line in enumerate(ledger.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            count += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                rep.error(ledger, f"line {lineno}: invalid JSON: {exc}")
                continue
            if not isinstance(row, dict):
                rep.error(ledger, f"line {lineno}: row is not a JSON object")
                continue
            for field in ("repo", "sha", "parents", "author_date", "committer_date",
                          "subject", "changed_paths", "patch_id", "is_merge",
                          "classification", "disposition"):
                if field not in row:
                    rep.error(ledger, f"line {lineno}: missing {field}")
            if row.get("repo") not in repos:
                rep.error(ledger, f"line {lineno}: unknown repo {row.get('repo')!r}")
            sha = str(row.get("sha", ""))
            if not SHA_RE.match(sha):
                rep.error(ledger, f"line {lineno}: bad sha")
            elif sha in seen:
                rep.error(ledger, f"line {lineno}: duplicate sha {sha}")
            else:
                seen.add(sha)
            if not isinstance(row.get("parents"), list):
                rep.error(ledger, f"line {lineno}: parents must be a list")
            if not isinstance(row.get("changed_paths"), list):
                rep.error(ledger, f"line {lineno}: changed_paths must be a list")
            if not isinstance(row.get("classification"), list):
                rep.error(ledger, f"line {lineno}: classification must be a list")
            if not isinstance(row.get("is_merge"), bool):
                rep.error(ledger, f"line {lineno}: is_merge must be a boolean")
            if row.get("disposition") not in LEDGER_DECISIONS:
                rep.error(ledger, f"line {lineno}: bad disposition {row.get('disposition')!r}")
        if count == 0:
            rep.warn(ledger, "empty commit ledger")


def check_source_pages(rep, git, repos, page_records, skip_git):
    """Check source-commit/source-repo pages against the local clones."""
    github_to_repos = {}
    for rid, cfg in repos.items():
        github_to_repos.setdefault(str((cfg or {}).get("github")), []).append(rid)
    for path, rec in page_records.items():
        if not path.startswith("sources/"):
            continue
        fm = rec["fm"]
        kind = page_kind(fm, path)
        if kind == "source-commit":
            repo_id = str(fm.get("repo", ""))
            sha = str(fm.get("sha", ""))
            if repo_id not in repos:
                rep.error(path, f"unknown commit repo {repo_id!r}")
                continue
            if not SHA_RE.match(sha):
                rep.error(path, f"commit sha is not a full 40-hex SHA: {sha!r}")
                continue
            stem = Path(path).stem
            if stem != sha[:12]:
                rep.error(path, f"filename {stem!r} != sha prefix {sha[:12]!r}")
            pid = str(fm.get("id", ""))
            expected_id = f"commit-{repo_id}-{sha[:12]}"
            if pid != expected_id:
                rep.error(path, f"id {pid!r} != {expected_id!r}")
            cfg = repos[repo_id]
            if fm.get("branch") != cfg.get("branch"):
                rep.error(path, f"branch {fm.get('branch')!r} != repos.yaml {cfg.get('branch')!r}")
            if fm.get("url") != repo_commit_url(repo_id, sha):
                rep.error(path, "commit URL does not match repo_commit_url(repo_id, sha)")
            if fm.get("notes_source"):
                src = WIKI_ROOT / str(fm["notes_source"])
                if not src.exists():
                    rep.error(path, f"notes_source does not resolve: {fm['notes_source']}")
            if "chips_evidence" in fm and not isinstance(fm["chips_evidence"], list):
                rep.error(path, "chips_evidence must be a list")
            if skip_git:
                continue
            try:
                shallow = git._git(repo_id, "rev-parse", "--is-shallow-repository").strip()
            except RuntimeError:
                shallow = "unknown"
            if shallow == "true":
                rep.error(path, f"commit page for shallow clone {repo_id}; fetch full history or drop the page")
                continue
            full = git.commit_exists(repo_id, sha)
            if not full or full != sha:
                rep.error(path, f"commit {sha} not found in local clone of {repo_id}")
                continue
            meta = git.commit_meta(repo_id, sha)
            if meta is None:
                rep.error(path, "could not read commit metadata from git")
                continue
            parents, date_iso, paths_at_commit = meta
            if [str(x) for x in as_list(fm.get("parents"))] != parents:
                rep.error(path, f"parents {fm.get('parents')!r} != git parents {parents!r}")
            page_date = str(fm.get("date", ""))
            if page_date and not date_iso.startswith(page_date):
                rep.error(path, f"date {page_date!r} != git author date {date_iso!r}")
            page_paths = [str(x) for x in as_list(fm.get("changed_paths"))]
            if sorted(page_paths) != sorted(paths_at_commit):
                missing = sorted(set(paths_at_commit) - set(page_paths))
                extra = sorted(set(page_paths) - set(paths_at_commit))
                rep.error(path, f"changed_paths is incomplete or differs from git "
                                f"(page={len(page_paths)}, git={len(paths_at_commit)}, "
                                f"missing={missing[:5]}, extra={extra[:5]}); commit pages must list every path")
    for path, rec in page_records.items():
        if not path.startswith("sources/repos/"):
            continue
        fm = rec["fm"]
        repo_slug = str(fm.get("repo", ""))
        candidates = github_to_repos.get(repo_slug, [])
        sha = str(fm.get("repo_sha", ""))
        repo_id = next((rid for rid in candidates if repos[rid].get("head") == sha), None)
        if repo_id is None:
            rep.error(path, f"repo {repo_slug!r} / repo_sha {sha[:12]!r} does not match any repos.yaml snapshot")
            continue
        cfg = repos[repo_id]
        if sha != cfg.get("head"):
            rep.error(path, f"repo_sha {sha[:12]!r} != frozen head {str(cfg.get('head'))[:12]!r}")
        url = str(fm.get("url", ""))
        base = f"https://github.com/{repo_slug}/"
        if not url.startswith(base):
            rep.error(path, "URL does not start with the repository URL")
        local = fm.get("local_path")
        if local:
            lp = Path(str(local))
            if not lp.exists():
                rep.error(path, f"local_path missing: {local}")
        if skip_git:
            continue
        if url.startswith(base + "blob/" + sha + "/"):
            rel_path = url.split("/blob/" + sha + "/", 1)[1]
            if git.file_at_commit(repo_id, sha, rel_path) is None:
                rep.error(path, f"URL blob path missing at pinned commit: {rel_path}")
        elif not url.startswith(base + "tree/" + sha):
            rep.error(path, "URL is neither a pinned blob nor a pinned tree URL")


def check_repo_snapshots(rep, repos, skip_git):
    for repo_id, cfg in repos.items():
        head = str(cfg.get("head", ""))
        if not SHA_RE.match(head):
            rep.error("data/repos.yaml", f"{repo_id}: head is not a full SHA: {head!r}")
        if skip_git:
            continue
        root = Path(str((load_yaml(WIKI_ROOT / "data" / "repos.yaml", {}) or {}).get(
            "clone_root", "/mnt2/kezengxiang/inference/kerenl")))
        local = root / cfg.get("local_dir", repo_id)
        if not (local / ".git").exists():
            rep.warn("data/repos.yaml", f"{repo_id}: local clone missing at {local}")
            continue
        proc = subprocess.run(["git", "-C", str(local), "rev-parse", "HEAD"],
                              capture_output=True, text=True)
        actual = proc.stdout.strip()
        if actual and actual != head:
            rep.error("data/repos.yaml", f"{repo_id}: local HEAD {actual[:12]} != frozen head {head[:12]}")
        branch = subprocess.run(["git", "-C", str(local), "rev-parse", "--abbrev-ref", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        if cfg.get("branch") and branch and branch != str(cfg["branch"]):
            rep.error("data/repos.yaml", f"{repo_id}: local branch {branch!r} != recorded {cfg['branch']!r}")
        date = subprocess.run(["git", "-C", str(local), "log", "-1", "--format=%aI", head],
                              capture_output=True, text=True).stdout.strip()
        cdate = subprocess.run(["git", "-C", str(local), "log", "-1", "--format=%cI", head],
                               capture_output=True, text=True).stdout.strip()
        if cfg.get("head_date") and date and str(cfg["head_date"]) not in (date, cdate):
            rep.error("data/repos.yaml",
                      f"{repo_id}: HEAD date {date!r}/{cdate!r} != recorded {cfg['head_date']!r}")
        if cfg.get("file_count") is not None:
            listing = subprocess.run(["git", "-C", str(local), "ls-files", "-z"],
                                     capture_output=True, text=True).stdout
            count = len([x for x in listing.split("\0") if x])
            if count != int(cfg["file_count"]):
                rep.error("data/repos.yaml", f"{repo_id}: tracked files {count} != recorded {cfg['file_count']}")


def check_frontmatter(rep):
    """Fail closed: a page with no/invalid frontmatter must not be silently skipped."""
    for base in (WIKI_ROOT / "wiki", WIKI_ROOT / "sources"):
        if not base.exists():
            continue
        for md in sorted(base.rglob("*.md")):
            fm, _ = load_frontmatter(md)
            if fm is None:
                rep.error(rel(md), "missing or invalid YAML frontmatter")


def main():
    ap = argparse.ArgumentParser(description="Validate MetaX KernelWiki")
    ap.add_argument("--skip-git", action="store_true", help="Skip commit/file/hash checks")
    ap.add_argument("--strict", action="store_true", help="Treat warnings as errors")
    ap.add_argument("--only", help="Validate only paths matching this prefix")
    args = ap.parse_args()

    rep = Report()
    schemas = load_yaml(WIKI_ROOT / "data" / "schemas.yaml", {}) or {}
    repos = load_repos()
    git = GitIndex(repos)

    check_frontmatter(rep)

    all_records = list(iter_pages("all"))
    records = [p for p in all_records
               if not args.only or p["path"].startswith(args.only)]

    # Cross-reference IDs come from the full corpus, not the filtered subset,
    # so `--only` does not manufacture false missing-reference errors.
    all_ids = {str(p["fm"].get("id")) for p in all_records if p["fm"].get("id")}
    source_ids = {str(p["fm"].get("id")) for p in all_records if p["path"].startswith("sources/")}
    source_paths = {str(p["fm"].get("id")): p["path"] for p in all_records
                    if p["path"].startswith("sources/") and p["fm"].get("id")}
    all_variants = set()

    seen_ids = {}
    for page in records:
        path, fm = page["path"], page["fm"]
        pid = str(fm.get("id", ""))
        if not pid:
            rep.error(path, "missing id")
        elif not ID_RE.match(pid):
            rep.error(path, f"id {pid!r} is not lowercase kebab-case")
        if pid in seen_ids:
            rep.error(path, f"duplicate id {pid!r} (also {seen_ids[pid]})")
        else:
            seen_ids[pid] = path

        kind = page_kind(fm, path)
        schema = schemas.get(kind)
        if not schema:
            rep.error(path, f"no schema for page kind {kind!r}")
            continue
        check_required(rep, path, fm, schema)
        check_tags(rep, path, fm, load_tag_data())
        check_contracts(rep, path, fm)
        check_status_fields(rep, path, fm)
        check_repro(rep, path, fm, schema)

    for page in records:
        path, fm = page["path"], page["fm"]
        check_links(rep, path, fm, all_ids, source_ids)
        check_perf_claims(rep, path, fm, source_ids, source_paths)
        if "variants" in fm:
            check_variants(rep, path, fm, git, repos, all_ids, all_variants,
                           args.skip_git, source_ids, source_paths)

    check_variant_relations(rep, records, all_ids, all_variants)

    # Registry and source checks need the full corpus even under --only.
    page_map = {p["path"]: p for p in all_records}
    check_version_claims(rep, page_map, source_ids)
    check_source_pages(rep, git, repos, page_map, args.skip_git)
    check_hardware_claims(rep, source_ids)
    check_aliases(rep, all_ids)
    check_queries(rep)
    check_artifacts(rep, git, args.skip_git)
    check_templates(rep, all_records)
    check_ledgers(rep, repos)
    check_reviewed(rep, repos)
    check_repo_snapshots(rep, repos, args.skip_git)

    rep.print()
    if args.strict and rep.warnings:
        sys.exit(1)
    sys.exit(1 if rep.errors else 0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # malformed data or an internal bug
        print(f"INTERNAL ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
