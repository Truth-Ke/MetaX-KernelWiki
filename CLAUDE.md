# MetaX KernelWiki — Schema and Navigation

A structured knowledge base for MetaX MACA kernel work, modeled on
mit-han-lab/KernelWiki. Optimized for agent retrieval, not human tutorials.

## Navigation

Use the scripts first:

```bash
python3 scripts/query.py "<keywords>" [filters]
python3 scripts/query.py --operator <operator> --contract key=value [filters]
python3 scripts/query.py --list-contracts
python3 scripts/query.py '<operator>' --intent write --route cuda-cpp --compact
python3 scripts/get_page.py <id-or-path> [--follow-sources]
python3 scripts/get_page.py <id-or-path> --summary
python3 scripts/grep_wiki.py "<regex>" [--only wiki|sources]
python3 scripts/get_code.py --kernel <kernel-id> [--variant <id>]
```

`--operator`/`--contract` filters before ranking and truncation; text and JSON
share the filter. Exit 3 means no contract/keyword match, exit 2 means a
malformed or tool error. Use `--strict` for selection; read a matched
contract's `pending` fields before running code.

Direct navigation:

1. `index.md` — curated entry points; `references/workflows.md` — six task
   recipes with stop conditions and output contracts. For mcTlass authoring,
   read `references/mctlass-reading-guide.md` then
   `wiki/api/mctlass-authoring-guide.md`; the compile-verified example is
   `wiki/api/mctlass-example-dense-gemm.md`.
2. `queries/by-kernel-type.md` — kernel → pages.
3. `queries/by-api.md` — mcTlass/mcTlassEx API → pages (generated).
4. `queries/by-template.md` — library operator templates and kernel-archetype
   cards (generated).
5. `queries/by-technique.md`, `by-chip.md`, `by-repo.md`, `by-language.md`,
   `by-hardware-feature.md`, `by-problem.md`, `by-version.md`, `by-sdk.md`,
   `by-programming-model.md`.
6. From any page, follow `sources:` IDs to raw evidence.

For a new operator implementation, start with
`wiki/templates/kernel-archetypes.md`, then the library template:
`template-mcoplib-moe-gate`, `template-mctlass-dense-gemm`, or
`template-mcflashinfer-batch-decode`. Each template carries a standalone tree
under `artifacts/templates/` and a landing map back to the library.

## Three layers

- `sources/` — raw evidence with YAML frontmatter and unique IDs:
  - `sources/sdk/<version>/` — installed SDK snapshot, header manifest,
    compiler/package versions.
  - `sources/repos/<repo>/` — pinned repository docs.
  - `sources/commits/` — high-value commit evidence pages.
  - `sources/docs/`, `sources/papers/`, `sources/benchmarks/`,
    `sources/experiments/`.
- `wiki/` — synthesized knowledge:
  - `hardware/`, `techniques/`, `kernels/`, `patterns/`, `languages/`,
    `migration/`, plus `api/` for MCTlass Base/Ex API records and
    `templates/` for operator implementation templates.
- `queries/` — generated cross-reference indices. Do NOT edit.

Supporting: `data/` (schema, vocabulary, versions), `candidates/`
(commit ledgers + review decisions), `artifacts/` (pinned code, patches,
compile/benchmark records), `scripts/`.

## Page types and IDs

| Type | ID prefix | Location | Required focus |
|---|---|---|---|
| source-commit | `commit-` | `sources/commits/` | repo, full SHA, parents, changed paths, inclusion reason |
| source-doc | `doc-` | `sources/docs/` | URL/path, chips, evidence category |
| source-repo | `repo-` | `sources/repos/` | repo, pinned SHA, URL |
| source-sdk | `sdk-` | `sources/sdk/` | SDK/compiler/driver/torch versions, header manifest |
| source-benchmark | `bench-` | `sources/benchmarks/` | command, environment, results |
| source-experiment | `exp-` | `sources/experiments/` | chip, SDK, compiler, command, results |
| wiki-hardware | `hw-` | `wiki/hardware/` | chips, evidence_basis, claims |
| wiki-technique | `technique-` | `wiki/techniques/` | chips, reproducibility ≥ snippet |
| wiki-kernel | `kernel-` | `wiki/kernels/` | contract, variants, correctness, performance |
| wiki-pattern | `pattern-` | `wiki/patterns/` | symptoms, candidate techniques |
| wiki-language | `lang-` | `wiki/languages/` | programming model, build, limits |
| wiki-migration | `migration-` | `wiki/migration/` | from/to, code and compile differences |
| wiki-api | `api-` | `wiki/api/` | api_kind, api_name, sdk_versions, constraints |
| wiki-template | `template-` | `wiki/templates/` | library, language, source pin, template path, validation |

## Variant contract

A kernel page aggregates variants across repositories. Each variant carries:

```yaml
variant_id: <stable-id>
repository: mcoplib | tileops-metax | tilekernels-metax | mcflashinfer | flashmla | flashattn | mctlass
source_commit: <full 40-hex SHA>
code_path: <repo-relative path>
code_sha256: <sha256 of the file at that commit>
backend: maca | cuda | hybrid | unknown
language: cuda-cpp | tilelang | triton | mctlass-cpp | python
applicability:
  chips: [c500, c550]
  dtypes: [bf16]
  shape_constraints: []
correctness: {status: verified|partial|unverified|failed|unknown, test_sources: []}
performance: {status: benchmarked|measured-unverified|unmeasured|unknown, claims: []}
selection: {status: preferred|supported|experimental|deprecated|unknown, preferred_for: [], supersedes: []}
```

Rules:

- `preferred` requires `correctness: verified`, `performance: benchmarked`,
  `code_sha256`, and a scoped `preferred_for`.
- A newer commit does not automatically supersede an older one. Scope the
  comparison by chip, dtype, shape, SDK and test coverage.
- `same_as` / `derived_from` / `supersedes` must be explicit.

## Confidence / reproducibility / evidence

- confidence: `verified` > `source-reported` > `inferred` > `experimental`.
- reproducibility: `concept` → `pseudocode` → `snippet` → `runnable` →
  `benchmarked`; technique/kernel/language/api pages require `snippet`.
- correctness_status, benchmark_status and hardware_validation are separate
  from confidence. A verified concept can still have an unverified C550
  implementation.

## Controlled vocabulary

All tags must appear in `data/tags.yaml`. Chips: `c500`, `c550`, `c600u`,
`unknown`. Backends: `maca`, `cuda`, `hybrid`, `unknown`. Dtypes and languages
are also controlled. Aliases in `data/aliases.yaml` map common names to
canonical terms or page IDs.

On **source-commit** pages, `chips` records provenance (which target's paths
the diff touches), not kernel applicability; NVIDIA-only commits use
`unknown`, and the reviewed YAML may override the path-derived value.

## Version handling

- Local SDK is 3.8.2.6; public releases are recorded separately in
  `data/sdk-versions.yaml`.
- API pages use `sdk_versions` (list) plus `sdk_range` when applicable; do not
  hard-bind every API to one SDK.
- Every version-sensitive page carries `version_sensitive: <id>` pointing to
  `data/version-claims.yaml`; the validator enforces bidirectional links.
- SDK header manifest: `sources/sdk/3.8.2.6/header-manifest.sha256`.

## Commands

```bash
python3 scripts/validate.py            # full checks including git
python3 scripts/validate.py --skip-git # fast structural checks
python3 scripts/generate-indices.py
python3 scripts/repo_status.py
python3 scripts/sync-commits.py
python3 scripts/classify-commits.py
python3 scripts/capture-sdk-snapshot.py
python3 scripts/verify-artifacts.py
```
