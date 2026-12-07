"""Smoke tests for MetaX KernelWiki scripts.

Run: python3 -m pytest -q tests
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def run(*args, cwd=ROOT):
    return subprocess.run([sys.executable, *args], cwd=cwd,
                          capture_output=True, text=True)


def test_validator_clean():
    p = run(str(SCRIPTS / "validate.py"), "--skip-git")
    assert p.returncode == 0, p.stdout + p.stderr


def test_query_finds_rmsnorm():
    p = run(str(SCRIPTS / "query.py"), "rmsnorm", "--type", "kernel", "--compact")
    assert p.returncode == 0
    assert "kernel-rmsnorm" in p.stdout


def test_query_no_match_is_empty():
    p = run(str(SCRIPTS / "query.py"), "zzzzznotfound", "--compact")
    assert p.returncode == 0
    assert "No matching pages." in p.stdout


def test_query_strict_no_match_exits_3():
    p = run(str(SCRIPTS / "query.py"), "zzzzznotfound", "--compact", "--strict")
    assert p.returncode == 3
    assert "No matching pages." in p.stdout


def test_query_strict_with_match_exits_0():
    p = run(str(SCRIPTS / "query.py"), "rmsnorm", "--type", "kernel",
            "--compact", "--strict")
    assert p.returncode == 0
    assert "kernel-rmsnorm" in p.stdout


def test_grep_strict_no_match_exits_3():
    p = run(str(SCRIPTS / "grep_wiki.py"), "zzzzznotfound", "--strict")
    assert p.returncode == 3
    assert "No matches." in p.stdout


def test_grep_strict_with_match_exits_0():
    p = run(str(SCRIPTS / "grep_wiki.py"), "rms_norm", "--only", "sources",
            "--strict")
    assert p.returncode == 0
    assert "sources/" in p.stdout


def test_query_chip_filter():
    p = run(str(SCRIPTS / "query.py"), "rmsnorm", "--type", "kernel",
            "--chip", "c500", "--compact")
    assert p.returncode == 0
    assert "kernel-rmsnorm" in p.stdout


def test_query_chip_filter_c550_is_first_class():
    # C550 is a C500-class family chip; kernel/technique/API/language pages must
    # be discoverable with a plain chip filter, not only via the C500 label.
    for ptype in ("kernel", "technique", "api", "language"):
        p = run(str(SCRIPTS / "query.py"), "--type", ptype, "--chip", "c550", "--compact")
        assert p.returncode == 0
        assert "No matching pages." not in p.stdout, ptype
    p = run(str(SCRIPTS / "query.py"), "rmsnorm", "--type", "kernel", "--chip", "c550", "--compact")
    assert "kernel-rmsnorm" in p.stdout


def test_query_rich_shows_all_variants():
    # kernel-moe has 8 variants; the rich output must not silently stop at 6.
    p = run(str(SCRIPTS / "query.py"), "--type", "kernel",
            "--kernel-type", "moe", "--limit", "1")
    assert p.returncode == 0, p.stderr
    assert "- **variants** (8):" in p.stdout
    assert "moe-tilekernels-top2-gate" in p.stdout


def test_sdk_fallback_to_lower_version():
    p = run(str(SCRIPTS / "query.py"), "--type", "api", "--sdk", "3.10.2.6",
            "--limit", "100", "--compact")
    assert p.returncode == 0
    assert "nearest lower available SDK" in p.stderr
    assert "api-mctlass-ex-scaled-gemm" in p.stdout


def test_sdk_no_fallback():
    p = run(str(SCRIPTS / "query.py"), "--type", "api", "--sdk", "3.10.2.6",
            "--no-sdk-fallback", "--compact")
    assert p.returncode == 2
    assert p.stdout.strip() == ""
    assert "fallback disabled" in p.stderr


def test_sdk_prefix_is_exact():
    p = run(str(SCRIPTS / "query.py"), "--type", "api", "--sdk", "3.8.2",
            "--no-sdk-fallback", "--limit", "100", "--compact")
    assert p.returncode == 0
    assert "api-mctlass-ex-scaled-gemm" in p.stdout
    assert "prefix of available SDK 3.8.2.6" in p.stderr


def test_filter_aliases():
    for args, expected in (
        (("--kernel-type", "rms_norm"), "kernel-rmsnorm"),
        (("--symptom", "memory bound"), "pattern-memory-bound"),
        (("--type", "language", "--language", "tilelang"), "lang-tilelang-maca"),
    ):
        p = run(str(SCRIPTS / "query.py"), *args, "--compact")
        assert p.returncode == 0, p.stderr
        assert expected in p.stdout, (args, p.stdout)


def test_contract_list_has_first_batch_operators():
    p = run(str(SCRIPTS / "query.py"), "--list-contracts")
    assert p.returncode == 0, p.stderr
    for operator in ("rmsnorm", "rmsnorm-fused-add", "scaled-gemm-w8a8",
                     "masked-grouped-gemm", "segmented-scan"):
        assert operator in p.stdout, operator


def test_contract_layernorm_has_no_match():
    # The corpus has no LayerNorm implementation. A contract query must say so
    # instead of returning RMSNorm because the words are related.
    p = run(str(SCRIPTS / "query.py"), "layer_norm", "--operator", "layer-norm",
            "--strict", "--compact")
    assert p.returncode == 3
    assert "No contract match." in p.stdout
    p = run(str(SCRIPTS / "query.py"), "layer_norm", "--operator", "layer-norm",
            "--strict", "--json")
    assert p.returncode == 3
    assert p.stdout.strip() == "[]"


def test_contract_plain_rmsnorm_excludes_fused_add():
    p = run(str(SCRIPTS / "query.py"), "--operator", "rmsnorm",
            "--contract", "residual=false", "--type", "kernel", "--chip", "c500",
            "--strict", "--compact")
    assert p.returncode == 0, p.stderr
    assert "kernel-rmsnorm" in p.stdout
    assert "rmsnorm-textbook(exact)" in p.stdout
    assert "rmsnorm-fused-add" not in p.stdout


def test_contract_fused_add_requires_mutation():
    p = run(str(SCRIPTS / "query.py"), "--operator", "rmsnorm-fused-add",
            "--contract", "mutation=in-place-residual", "--strict", "--compact")
    assert p.returncode == 0, p.stderr
    assert "rmsnorm-fused-add(exact)" in p.stdout
    p = run(str(SCRIPTS / "query.py"), "--operator", "rmsnorm-fused-add",
            "--contract", "mutation=none", "--strict", "--compact")
    assert p.returncode == 3
    assert "No contract match." in p.stdout


def test_contract_scaled_gemm_w8a8_tnt():
    p = run(str(SCRIPTS / "query.py"), "--operator", "scaled-gemm-w8a8",
            "--contract", "layout=TNT", "--contract", "grouping=dense",
            "--chip", "c500", "--strict", "--compact")
    assert p.returncode == 0, p.stderr
    assert "api-mctlass-ex-scaled-gemm" in p.stdout
    assert "scaled-gemm-w8a8-dense(exact)" in p.stdout
    # A dense contract query must not fall through to a grouped kernel.
    p = run(str(SCRIPTS / "query.py"), "--operator", "scaled-gemm-w8a8",
            "--contract", "grouping=masked", "--strict", "--compact")
    assert p.returncode == 3
    assert "No contract match." in p.stdout


def test_contract_json_and_text_share_filter():
    args = ("--operator", "segmented-scan", "--contract", "segments=multi",
            "--strict")
    text = run(str(SCRIPTS / "query.py"), *args, "--compact")
    data = run(str(SCRIPTS / "query.py"), *args, "--json")
    assert text.returncode == data.returncode == 0, (text.stderr, data.stderr)
    payload = json.loads(data.stdout)
    assert [x["path"] for x in payload] == ["wiki/kernels/reduction-scan.md"]
    assert payload[0]["contract_matches"][0]["contract_id"] == "scan-multi-segment"
    assert "kernel-reduction-scan" in text.stdout


def test_contract_unknown_field_is_a_tool_error():
    p = run(str(SCRIPTS / "query.py"), "--operator", "rmsnorm",
            "--contract", "nonsense=1", "--strict", "--compact")
    assert p.returncode == 2
    assert "Unknown contract field" in p.stderr
    p = run(str(SCRIPTS / "query.py"), "--operator", "rmsnorm",
            "--contract", "not-a-pair", "--strict", "--compact")
    assert p.returncode == 2
    assert "key=value" in p.stderr


def _perf_claim(**overrides):
    claim = {
        "chip": "c500", "dtype": "bf16", "shape": "M=64,N=64,K=64",
        "metric": "latency", "unit": "ms", "statistic": "median",
        "value": 0.1, "source_id": "exp-demo", "evidence_level": "source-reported",
    }
    claim.update(overrides)
    return claim


def _perf_errors(claim):
    import sys as _sys
    _sys.path.insert(0, str(SCRIPTS))
    import validate as V
    rep = V.Report()
    V.check_one_perf_claim(rep, "wiki/demo.md", "performance_claims[0]",
                           claim, {"exp-demo"}, [])
    return " ".join(msg for _, msg in rep.errors)


def test_validator_rejects_non_numeric_performance_values():
    for value in ("fast", True, False, float("nan"), float("inf"), -1):
        errors = _perf_errors(_perf_claim(value=value))
        assert "value" in errors, (value, errors)


def test_validator_rejects_bad_performance_enums():
    assert "evidence_level" in _perf_errors(_perf_claim(evidence_level="trust-me"))
    assert "statistic" in _perf_errors(_perf_claim(statistic="p99"))
    assert "unit" in _perf_errors(_perf_claim(unit="bananas"))
    assert "dtype" in _perf_errors(_perf_claim(dtype="fp64"))


def test_validator_requires_measured_environment_and_locator():
    claim = _perf_claim(evidence_level="measured", maca_version="3.8.2.6",
                        compiler_version="mxcc", driver_version="KMD")
    errors = _perf_errors(claim)
    assert "source_locator" in errors
    claim["source_locator"] = "results.txt, latency line"
    assert "source_locator" not in _perf_errors(claim)


def test_validator_measured_claim_must_cite_experiment_or_benchmark():
    import sys as _sys
    _sys.path.insert(0, str(SCRIPTS))
    import validate as V
    claim = _perf_claim(evidence_level="measured", maca_version="3.8.2.6",
                        compiler_version="mxcc", driver_version="KMD",
                        source_id="doc-demo", source_locator="guide table 3")
    rep = V.Report()
    V.check_one_perf_claim(rep, "wiki/demo.md", "performance_claims[0]", claim,
                           {"doc-demo"}, [], {"doc-demo": "sources/docs/demo.md"})
    assert any("experiment or benchmark" in msg for _, msg in rep.errors)


def test_validator_rejects_empty_variant_applicability():
    import sys as _sys
    _sys.path.insert(0, str(SCRIPTS))
    import validate as V
    variant = {
        "variant_id": "demo-v1", "repository": "demo",
        "source_commit": "a" * 40, "code_path": "demo.cu",
        "backend": "maca", "language": "cuda-cpp",
        "applicability": {}, "correctness": {"status": "partial"},
        "performance": {"status": "unmeasured"}, "selection": {"status": "experimental"},
    }
    rep = V.Report()
    V.check_variants(rep, "wiki/demo.md", {"variants": [variant]}, None,
                     {"demo": {"variant_source": True}}, set(), set(), True, set())
    text = " ".join(msg for _, msg in rep.errors)
    assert "applicability.chips" in text
    assert "applicability.dtypes" in text


def test_validator_rejects_reference_only_repo_as_variant_source():
    import sys as _sys
    _sys.path.insert(0, str(SCRIPTS))
    import validate as V
    variant = {
        "variant_id": "demo-v1", "repository": "ref-only",
        "source_commit": "a" * 40, "code_path": "demo.cu",
        "backend": "maca", "language": "cuda-cpp",
        "applicability": {"chips": ["c500"], "dtypes": ["bf16"]},
        "correctness": {"status": "partial"},
        "performance": {"status": "unmeasured"},
        "selection": {"status": "experimental"},
    }
    rep = V.Report()
    V.check_variants(rep, "wiki/demo.md", {"variants": [variant]}, None,
                     {"ref-only": {"variant_source": False}}, set(), set(), True, set())
    assert any("reference-only" in msg for _, msg in rep.errors)


def test_validator_requires_evidence_basis_for_verified_pages():
    import sys as _sys
    _sys.path.insert(0, str(SCRIPTS))
    import validate as V
    rep = V.Report()
    V.check_status_fields(rep, "wiki/demo.md", {"confidence": "verified"})
    assert any("evidence_basis" in msg for _, msg in rep.errors)
    rep = V.Report()
    V.check_status_fields(rep, "wiki/demo.md",
                          {"confidence": "verified", "evidence_basis": "SDK header",
                           "hardware_validation": "made-up"})
    assert any("hardware_validation" in msg for _, msg in rep.errors)


def test_duplicate_yaml_keys_are_rejected():
    import sys as _sys
    _sys.path.insert(0, str(SCRIPTS))
    import validate as V
    text = "repo: demo\ncommits:\n  - sha: a\n    notes: one\n    notes: two\n"
    assert ("commits[0]", "notes") in V.duplicate_yaml_keys(text)


def test_reviewed_ledger_counts_and_generated_pages(tmp_path, monkeypatch):
    import sys as _sys
    _sys.path.insert(0, str(SCRIPTS))
    import validate as V
    import _common
    sha = "a" * 40
    (tmp_path / "candidates" / "reviewed").mkdir(parents=True)
    (tmp_path / "sources" / "commits" / "demo").mkdir(parents=True)
    review = (
        "repo: demo\n"
        f"snapshot_sha: {sha}\n"
        "reviewed_at: '2026-12-01'\n"
        "total_commits: 2\n"
        "included: 1\n"
        "excluded: 1\n"
        "deferred: 0\n"
        "commits:\n"
        "  - sha: " + sha + "\n"
        "    title: Demo\n"
        "    date: '2026-12-01'\n"
        "    decision: include\n"
        "    reason: demo\n"
    )
    review_path = tmp_path / "candidates" / "reviewed" / "demo.yaml"
    review_path.write_text(review, encoding="utf-8")
    page = tmp_path / "sources" / "commits" / "demo" / f"{sha[:12]}.md"
    page.write_text(f"---\nid: commit-demo-{sha[:12]}\nsha: {sha}\n---\n", encoding="utf-8")
    monkeypatch.setattr(V, "WIKI_ROOT", tmp_path)
    monkeypatch.setattr(_common, "WIKI_ROOT", tmp_path)
    repos = {"demo": {"head": sha}}
    rep = V.Report()
    V.check_reviewed(rep, repos)
    assert rep.errors == []

    bad = review.replace("total_commits: 2", "total_commits: 999999")
    review_path.write_text(bad, encoding="utf-8")
    rep = V.Report()
    V.check_reviewed(rep, repos)
    assert any("total_commits" in msg for _, msg in rep.errors)

    page.unlink()
    rep = V.Report()
    V.check_reviewed(rep, repos)
    assert any("no generated page" in msg for _, msg in rep.errors)


def test_commit_chip_provenance_dispositions():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "generate_commit_pages", SCRIPTS / "generate-commit-pages.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    chips, disposition, evidence = module.derive_chips(
        "tileops-metax", ["src/kernels/scan_maca.cu"], {})
    assert chips == ["c500", "c550"] and disposition == "target"
    assert evidence == ["src/kernels/scan_maca.cu"]
    chips, disposition, _ = module.derive_chips(
        "tileops-metax", ["src/kernels/scan.py"], {})
    assert chips == ["c500"] and disposition == "family"
    chips, disposition, _ = module.derive_chips(
        "tilekernels-metax", ["tile_kernels/nv_sm90.cu"], {})
    assert chips == ["unknown"] and disposition == "unknown"
    chips, disposition, _ = module.derive_chips(
        "mcoplib", ["csrc/flash_fwd_kernel_sm90.cu"], {})
    assert chips == ["unknown"] and disposition == "unknown"
    chips, disposition, _ = module.derive_chips(
        "tileops-metax", ["src/kernels/scan.py"], {"chips": ["unknown"]})
    assert chips == ["unknown"] and disposition == "reviewed-override"
    chips, disposition, _ = module.derive_chips(
        "flashattn", ["csrc/xcore1500/kernel.cu"], {})
    assert chips == ["c600u"] and disposition == "target"


def test_validator_rejects_bad_contract_records():
    import sys as _sys
    _sys.path.insert(0, str(SCRIPTS))
    import validate as V
    rep = V.Report()
    V.check_contracts(rep, "wiki/demo.md", {
        "variants": [{"variant_id": "demo-v1"}],
        "contracts": [{
            "contract_id": "demo", "operator": "demo", "match": {},
            "pending": [], "variants": ["missing-v2"],
            "variant_conditions": {"other-v3": "x"},
        }],
    })
    text = " ".join(msg for _, msg in rep.errors)
    assert "match" in text
    assert "pending" in text
    assert "missing-v2" in text
    assert "other-v3" in text


def test_contract_evidence_status_is_visible_for_c500_and_c550():
    for chip in ("c500", "c550"):
        p = run(str(SCRIPTS / "query.py"), "--operator", "rmsnorm",
                "--contract", "residual=false", "--chip", chip, "--compact")
        assert p.returncode == 0, p.stderr
        assert "rmsnorm-textbook(exact)" in p.stdout


def test_validator_rejects_bogus_source_commit():
    import copy
    sys.path.insert(0, str(SCRIPTS))
    import validate as V
    from _common import iter_pages, load_repos
    page = next(p for p in iter_pages("all")
                if p["path"] == "sources/commits/mcoplib/39511c53f37e.md")
    bad = copy.deepcopy(page)
    bad["fm"]["parents"] = ["0" * 40]
    bad["fm"]["changed_paths"] = ["nope.txt"]
    rep = V.Report()
    V.check_source_pages(rep, V.GitIndex(load_repos()), load_repos(),
                         {bad["path"]: bad}, False)
    text = " ".join(msg for _, msg in rep.errors)
    assert "parents" in text
    assert "changed_paths" in text


def test_validator_rejects_empty_required_list():
    import copy
    sys.path.insert(0, str(SCRIPTS))
    import validate as V
    from _common import iter_pages, load_yaml
    page = next(p for p in iter_pages("all") if p["path"] == "wiki/kernels/rmsnorm.md")
    bad = copy.deepcopy(page)
    bad["fm"]["sources"] = []
    schemas = load_yaml(ROOT / "data" / "schemas.yaml", {})
    rep = V.Report()
    V.check_required(rep, bad["path"], bad["fm"], schemas["wiki-kernel"])
    assert any("sources" in msg and "empty" in msg for _, msg in rep.errors)


def test_get_page_list_sources():
    p = run(str(SCRIPTS / "get_page.py"), "kernel-rmsnorm", "--list-sources")
    assert p.returncode == 0, p.stderr
    assert "doc-mcoplib-operator-manual" in p.stdout
    assert "mcoplib operator manual" in p.stdout.lower()
    assert "sources/docs/mcoplib-operator-manual.md" in p.stdout
    assert "repo-mcoplib-readme" in p.stdout
    assert "sources/repos/mcoplib/README.md" in p.stdout
    # A compact listing, not the page body.
    assert "# RMSNorm and fused-add RMSNorm on MACA" not in p.stdout


def test_get_page_include_artifacts():
    p = run(str(SCRIPTS / "get_page.py"), "exp-c500-mcoplib-rms-norm",
            "--body-only", "--include-artifacts")
    assert p.returncode == 0, p.stderr
    assert "## Artifacts" in p.stdout
    assert "`artifacts/examples/mcoplib/rms_norm_c500`" in p.stdout
    assert "### PROVENANCE.yaml" in p.stdout
    assert "origin_url:" in p.stdout
    assert "test_rms_norm_installed.py" in p.stdout
    assert "role: derived-source" in p.stdout
    assert (p.stdout.index("### PROVENANCE.yaml")
            < p.stdout.index("### test_rms_norm_installed.py"))


def test_get_page_include_artifacts_json():
    p = run(str(SCRIPTS / "get_page.py"), "exp-c500-mcoplib-rms-norm",
            "--include-artifacts", "--json")
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["artifact_dir"] == "artifacts/examples/mcoplib/rms_norm_c500"
    by_path = {e["path"]: e for e in data["artifacts"]}
    assert data["artifact_provenance"] is True
    assert by_path["PROVENANCE.yaml"]["role"] == "provenance"
    assert by_path["test_rms_norm_installed.py"]["role"] == "derived-source"


def test_get_page_include_artifacts_uses_legacy_template_path():
    p = run(str(SCRIPTS / "get_page.py"), "template-mctlass-dense-gemm",
            "--include-artifacts", "--json")
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["artifact_dir"] == "artifacts/templates/mctlass-dense-gemm"
    assert data["artifact_provenance"] is True
    assert {"PROVENANCE.yaml", "build.sh"} <= {entry["path"] for entry in data["artifacts"]}


def test_get_page_artifacts_with_frontmatter_only():
    p = run(str(SCRIPTS / "get_page.py"), "exp-c500-mcoplib-rms-norm",
            "--frontmatter-only", "--include-artifacts")
    assert p.returncode == 0, p.stderr
    assert "## Artifacts" in p.stdout
    assert "### PROVENANCE.yaml" in p.stdout
    assert "## Provenance gap" not in p.stdout  # page body is still suppressed


def test_get_page_artifacts_without_provenance():
    # The sdk-3.8.2.6 compile bundle has no PROVENANCE.yaml; say so instead of
    # printing blank role/mode fields.
    p = run(str(SCRIPTS / "get_page.py"), "exp-c500-device-query",
            "--body-only", "--include-artifacts")
    assert p.returncode == 0, p.stderr
    assert "No PROVENANCE.yaml" in p.stdout
    p = run(str(SCRIPTS / "get_page.py"), "exp-c500-device-query",
            "--include-artifacts", "--json")
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["artifact_provenance"] is False


def test_artifact_bundle_is_confined_and_reports_skips(tmp_path, monkeypatch):
    sys.path.insert(0, str(SCRIPTS))
    import get_page as G

    bundle_dir = tmp_path / "artifacts" / "bundle"
    bundle_dir.mkdir(parents=True)
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    (bundle_dir / "big.txt").write_text("x" * (G.ARTIFACT_MAX_BYTES + 10),
                                        encoding="utf-8")
    (bundle_dir / "binary.bin").write_bytes(b"\x00\x01\x02")
    (bundle_dir / "outside-link.txt").symlink_to(tmp_path / "secret.txt")
    (bundle_dir / "PROVENANCE.yaml").write_text(
        "files:\n  - local_path: big.txt\n    role: derived-source\n"
        "    mode: derived\n", encoding="utf-8")
    monkeypatch.setattr(G, "WIKI_ROOT", tmp_path)

    assert G.load_artifact_bundle("../etc")["error"]
    assert G.load_artifact_bundle(".")["error"]

    bundle = G.load_artifact_bundle("artifacts/bundle")
    assert bundle["error"] is None
    by_path = {e["path"]: e for e in bundle["entries"]}
    assert by_path["PROVENANCE.yaml"]["role"] == "provenance"
    assert by_path["big.txt"]["role"] == "derived-source"
    assert by_path["big.txt"]["truncated"] is True
    assert len(by_path["big.txt"]["source"].encode("utf-8")) == G.ARTIFACT_MAX_BYTES
    assert "binary.bin" not in by_path
    assert "outside-link.txt" not in by_path
    assert bundle["skipped"] == 2


def test_get_page_json():
    p = run(str(SCRIPTS / "get_page.py"), "kernel-rmsnorm", "--json")
    assert p.returncode == 0
    data = json.loads(p.stdout)
    assert data["frontmatter"]["id"] == "kernel-rmsnorm"


def test_get_code_variant_json():
    p = run(str(SCRIPTS / "get_code.py"), "--kernel", "kernel-rmsnorm", "--json")
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["resolved_commit"]
    assert data["sha256_match"] is True
    assert data["commit_url"].startswith("https://github.com/MetaX-MACA/")
    assert data["file_url"].startswith("https://github.com/MetaX-MACA/")


def test_get_code_chip_selection_json():
    p = run(str(SCRIPTS / "get_code.py"), "--kernel", "kernel-rmsnorm",
            "--chip", "c550", "--json")
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["variant_id"] == "rmsnorm-mcoplib-default-op"
    assert data["selection_status"] == "supported"
    assert "c550" in data["chips"]
    assert data["correctness_status"] == "partial"
    assert data["benchmark_status"] == "unmeasured"


def test_get_code_default_prefers_supported_variant():
    # kernel-grouped-gemm's first variant is experimental/unbuilt; the supported
    # variant is fourth. Default selection must not return the dead first entry.
    p = run(str(SCRIPTS / "get_code.py"), "--kernel", "kernel-grouped-gemm",
            "--lines", "1:1")
    assert p.returncode == 0, p.stderr
    assert "# variant: grouped-tileops-general" in p.stdout
    assert "# selection: supported" in p.stdout


def test_get_code_chip_header():
    p = run(str(SCRIPTS / "get_code.py"), "--kernel", "kernel-rmsnorm",
            "--chip", "c550", "--lines", "1:1")
    assert p.returncode == 0, p.stderr
    assert "# variant: rmsnorm-mcoplib-default-op" in p.stdout
    assert "# chips: c500, c550" in p.stdout
    assert "# correctness: partial" in p.stdout
    assert "# benchmark: unmeasured" in p.stdout


def test_get_code_explicit_variant_not_mislabeled_as_chip_pick():
    p = run(str(SCRIPTS / "get_code.py"), "--kernel", "kernel-rmsnorm",
            "--variant", "rmsnorm-mcoplib-default-op", "--chip", "c600u",
            "--lines", "1:1")
    assert p.returncode == 0, p.stderr
    assert "# variant: rmsnorm-mcoplib-default-op" in p.stdout
    assert "selected by --chip" not in p.stdout


def test_get_code_output_keeps_provenance_header(tmp_path, monkeypatch, capsys):
    # --output writes only the body, but the commit/file/hash/status header
    # that the trace-code stop gate reads must still be emitted. A recorded-hash
    # mismatch must also say so before exiting 3.
    repo = tmp_path / "repo"
    repo.mkdir()
    source = b"__global__ void demo() {}\n"
    (repo / "demo.cu").write_bytes(source)
    git = ["git", "-C", str(repo), "-c", "user.email=test@example.invalid",
           "-c", "user.name=test", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(git + ["add", "demo.cu"], check=True)
    subprocess.run(git + ["commit", "-qm", "init"], check=True)
    commit = subprocess.run(git + ["rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    digest = hashlib.sha256(source).hexdigest()

    variant = {
        "variant_id": "demo-v1",
        "repository": "demo-repo",
        "source_commit": commit,
        "code_path": "demo.cu",
        "code_sha256": digest,
        "applicability": {"chips": ["c500"]},
        "correctness": {"status": "verified"},
        "performance": {"status": "benchmarked"},
        "selection": {"status": "preferred"},
    }
    page = {"fm": {"id": "kernel-demo", "variants": [variant]}}

    sys.path.insert(0, str(SCRIPTS))
    import get_code as G
    monkeypatch.setattr(G, "find_kernel_page", lambda kernel_id: page)
    monkeypatch.setattr(G, "repo_local_path", lambda repo_id: repo)
    monkeypatch.setattr(G, "repo_commit_url",
                        lambda repo_id, sha: f"https://example.test/commit/{sha}")
    monkeypatch.setattr(
        G, "repo_file_url",
        lambda repo_id, sha, path: f"https://example.test/blob/{sha}/{path}")

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["get_code.py", *args])
        try:
            G.main()
        except SystemExit as exc:
            return exc.code
        return 0

    out = tmp_path / "demo.cu.out"
    assert invoke("--kernel", "kernel-demo", "--output", str(out)) == 0
    captured = capsys.readouterr()
    header = captured.out + captured.err
    assert "# commit: https://example.test/commit/" in header
    assert "# file:   https://example.test/blob/" in header
    assert f"# sha256: {digest} (matches wiki)" in header
    assert "# variant: demo-v1" in header
    assert "# selection: preferred" in header
    assert "# correctness: verified" in header
    assert "# benchmark: benchmarked" in header
    body = out.read_text(encoding="utf-8")
    assert body == source.decode("utf-8")
    assert "# commit:" not in body and "# sha256:" not in body

    variant["code_sha256"] = "0" * 64
    assert invoke("--kernel", "kernel-demo", "--output", str(out)) == 3
    captured = capsys.readouterr()
    assert "# HASH MISMATCH" in captured.out + captured.err


def test_indices_have_generated_marker():
    for name in ("by-api.md", "by-sdk.md", "by-chip.md", "by-programming-model.md"):
        text = (ROOT / "queries" / name).read_text(encoding="utf-8")
        assert text.startswith("<!-- GENERATED"), name


def test_lab_artifact_provenance():
    prov = ROOT / "artifacts/examples/mctlass/dense_gemm_c500_authoring/PROVENANCE.yaml"
    assert prov.exists()
    assert "Positive lab" in prov.read_text(encoding="utf-8")


def test_relative_links():
    p = run(str(SCRIPTS / "check-links.py"))
    assert p.returncode == 0, p.stdout + p.stderr
    assert "0 broken" in p.stdout
