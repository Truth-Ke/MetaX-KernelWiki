# Schema Reference

Full machine schema: `data/schemas.yaml`. This is the working summary.

## Page frontmatter

Common fields: `id`, `title`, `type` (wiki pages), `chips`, `tags`,
`confidence`, `reproducibility`, `related`, `sources`, `aliases`,
`version_sensitive`.

On **source-commit** pages, `chips` is provenance: the target whose evidence
the diff touches (derived from paths), not an applicability claim. A commit
that only changes NVIDIA SM89/SM90 paths, or has no MACA evidence, uses
`chips: [unknown]`; the reviewed YAML may override the path-derived value.

Kernel pages additionally require: `kernel_types`, `languages`, `dtypes`,
`variants`, `correctness_status`, `benchmark_status`, `hardware_validation`,
`performance_claims`.

API pages additionally require: `api_kind`, `api_name`, `sdk_versions`,
`dtypes`, `languages`, `constraints`. `data/mctlass-api-index.yaml` also
records `evidence_scope` (`verified`, `family-inherited`, `source-reported`)
for the chip claim; it is a registry field, not a page field.

Source pages use directory-based types: `sources/commits` → source-commit,
`sources/docs` → source-doc, `sources/repos` → source-repo, `sources/sdk` →
source-sdk, `sources/benchmarks` → source-benchmark, `sources/experiments` →
source-experiment.

## IDs

Lowercase kebab-case. Prefixes: `hw-`, `technique-`, `kernel-`, `pattern-`,
`lang-`, `migration-`, `api-`, `commit-`, `doc-`, `repo-`, `sdk-`, `bench-`,
`exp-`. IDs are stable forever; rename means alias + new page, not silent edit.

## Chips and backends

Chips: `c500`, `c550`, `c600u`, `unknown`. Backends: `maca`, `cuda`, `hybrid`,
`unknown`. Dtypes and languages are controlled in `data/tags.yaml`.

## Variants

Required: `variant_id`, `repository`, `source_commit`, `code_path`, `backend`,
`language`, `applicability`, `correctness`, `performance`, `selection`.
Recommended: `code_sha256`, `derived_from`, `same_as`, `notes`.

`selection.status: preferred` is gated on:
- `correctness.status: verified`
- `performance.status: benchmarked`
- non-empty `code_sha256`
- a `preferred_for` scope (chip, dtype, shape class)
- comparable test/benchmark environment for any supersedes claim

## Performance claims

Required: `chip`, `dtype`, `shape`, `metric`, `unit`, `statistic`, `value`,
`source_id`, `evidence_level`.

Measured claims additionally require `maca_version`, `compiler_version`,
`driver_version`. Optional: `kernel_id`, `variant_id`, `layout`, `stride`,
`alignment`, `baseline`, `benchmark_source`, `batch`, `warmup`, `repetitions`,
`source_locator`.

Never record a bare "10 us". A performance number without shape, dtype, chip,
SDK and statistic is not a claim; it is an anecdote.

## Confidence vs test status

| Field | Meaning |
|---|---|
| confidence | strength of the knowledge claim |
| correctness_status | worst/representative correctness evidence |
| benchmark_status | whether a reproducible measurement exists |
| hardware_validation | verified-on-chip / compiled-only / source-reported / unverified |

These are independent. A verified hardware fact can coexist with an unverified
kernel implementation.

## Reproducibility

`concept` → `pseudocode` → `snippet` → `runnable` → `benchmarked`.
Technique, kernel, language and API pages require at least `snippet`.

## Version claims

Every page with version-dependent capability carries
`version_sensitive: <id>` (or `{id: ...}`). The id must exist in
`data/version-claims.yaml`, whose `applies_to` must point back to the page.
Validator enforces both directions.

SDK policy: pages list `sdk_versions` (and optionally `sdk_range`) rather than
assuming one SDK. The local verified version is 3.8.2.6; public 3.10.x claims
are recorded with their own evidence status.

## Operator contracts

Kernel and API pages may carry a `contracts:` list. `query.py --operator` and
repeatable `--contract key=value` filter on it before ranking and truncation.
Each record has:

- required: `contract_id`, `operator`, non-empty `match`, non-empty `pending`,
  and `boundary`.
- optional: `operator_aliases`, `variants`, `api`, `semantics`, `fields`,
  `variant_conditions`, `evidence`.
- `match` keys are machine-filterable (`residual`, `mutation`, `layout`,
  `grouping`, `segments`, scale axes, dtype fields). `fields` is prose for the
  same scope. `pending` names what the caller must still verify; a constraint
  the contract does not model is reported as pending, not as a pass.
- `variant_conditions` maps a listed variant to a call condition (for example,
  `rms_div=False`). It is printed with the query result.
- A contract whose `variants` are defined on another page is invalid; API-only
  contracts use `api` instead.

## Experiment and artifact records

Every new experiment keeps the following minimum, in the experiment page and
the artifact bundle. Fields that the current schema cannot express go in a
structured result or the bundle README until they stabilise.

| Record | Minimum |
|---|---|
| Source and build | repository, full commit, path, file SHA256, or the actual wheel identity and a readable build record. For Wiki citations, record the Wiki HEAD and file digest so a dirty tree is reproducible. |
| Environment | chip product, actual compile target, MACA, compiler, driver, torch, backend and wheel versions. Record device type and run mode when re-runnable. |
| Case | input contract, shape, dtype, stride, layout, seed, command, reference implementation, threshold, and positive/negative result. |
| Measurement | baseline, same-chip conditions, synchronisation, warmup, sample count, raw samples, p50/p95, spread and unit. Mark precompiled and profiler-collected numbers separately. |
| Products | stdout, stderr or trace, structured result, exit status, purpose and SHA256 of every file. Mark raw, transcribed or derived. |

Promotion rules:

- `correctness.status: verified` requires the same build to pass the recorded
  contract scope, not only a same-family document or a metadata check.
- `performance.status: benchmarked` requires a re-runnable measurement of the
  same build plus the comparison conditions.
- `selection.status: preferred` keeps the existing gate: verified correctness,
  benchmarked performance, non-empty source hash, a non-empty `preferred_for`
  scope, and a comparable baseline.
- A tie, a spread larger than the explained variance, or an unresolved build
  identity records the result and its limitation; it does not promote.
- `supersedes` requires same semantics and comparable conditions, not a newer
  date.

Artifact bundles have a root `PROVENANCE.yaml`; every file carries `role`,
`mode` and `sha256`. `asset_mode: derived` covers a bundle with any derived
file; per-file `mode: verbatim` identifies preserved raw output such as
stdout, stderr, exit codes and environment records.

## Source provenance boundaries

Generated commit pages and rewritten source records use these fields so an
agent can tell what is verbatim, what is a summary, and what the chip labels
mean:

- `body_contract`: `verbatim`, `excerpt` or `derived`.
- `notes_mode`: `reviewed`, `source`, `none` or `derived`;
  `notes_source` points at the reviewed YAML or source record.
- `chips_disposition`: `target` (the diff names a MACA target),
  `family` (a repository-family inference, not a target token), `unknown`
  (no MACA evidence), or `reviewed-override` (a human-set `chips` value).
- `chips_evidence`: the paths or reviewed record behind the disposition.

Do not read `chips` on a source-commit page as kernel applicability. It is
provenance for the target whose evidence the diff touches; the wiki page's
`chips` field carries applicability.
