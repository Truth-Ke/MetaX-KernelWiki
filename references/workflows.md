# Agent Workflows

Six task recipes for using the wiki. Each recipe gives the commands, the pages
and sources to read, a completion gate, and an output contract. The **Stop
when** block is the completion gate: do not advance past a failed check.

All commands run from the skill root (the directory that contains `SKILL.md`).
`<...>` marks a placeholder; replace it with an id or value printed by an
earlier command. Use the page IDs and paths the scripts print; do not assume a
page exists.

## Shared rules

These rules apply to every recipe and do not replace `SKILL.md`.

- Evidence levels, the variant contract and the `preferred` gate are defined in
  `schema.md` and `source-precedence.md`. A recipe never relaxes them.
- If the target has no verified preferred variant, say exactly:
  `No verified preferred variant for this target.` Then list the candidates
  with their unverified status and apply the ladder in `agent-usage.md` §2.1.
- Cite page IDs and relative paths. For code, cite repository, commit SHA, code
  path, commit URL, variant ID and the SHA256 check result.
- Keep KB-backed claims separate from your own inference. When the KB has no
  evidence for a sub-question, report the gap and name the query that returned
  nothing.

## select-implementation

**Use when** the task starts with an operator, dtype, layout, chip and shape,
and you need an existing implementation before writing a new one.

**Commands**

```bash
python3 scripts/query.py --list-contracts
python3 scripts/query.py --operator rmsnorm --contract residual=false --chip c500 --dtype bf16 --strict
python3 scripts/query.py --operator scaled-gemm-w8a8 --contract layout=TNT --contract grouping=dense --chip c500 --strict
python3 scripts/query.py "W4A16 fused MoE" --chip c500 --dtype bf16 --has-code --compact
python3 scripts/query.py --type api --tag mctlass-ex --compact
python3 scripts/get_page.py kernel-moe --follow-sources
python3 scripts/get_code.py --kernel kernel-moe --list-variants
```

A contract query is the precise path: it filters before ranking and truncation,
text and JSON share the filter, exit 3 means no match, exit 2 means a
malformed/tool error. Read the matched contract's `pending` fields before
running code. The keyword commands remain the discovery path when the operator
name is uncertain.

The first keyword command is an example; substitute your operator and dtype.
The second lists every MCTlassEx API page, per the default decision order; the
`mctlass-ex` tag covers both `api_kind: ex-api` and `api_kind: python-api`
(6 pages in this snapshot). Use the kernel ID printed by the first command in
place of `kernel-moe`.

**Example: a contraction with a fused output transform**

If the exact contract is missing, choose terms from the dataflow. For a GEMM
followed by bias and activation, check the contraction's input layouts and
accumulation type separately from the epilogue's ordering and rounding.

```bash
python3 scripts/query.py --type api --tag mctlass-ex --compact
python3 scripts/query.py --type api --chip c500 epilogue --compact
python3 scripts/get_page.py api-mctlass-epilogue --summary
```

Check whether an MCTlassEx API supports both operations and the consumer can
reach that specialization. If the epilogue differs, use the
[Base reading guide](mctlass-reading-guide.md) and `template-mctlass-dense-gemm`
to check whether a supported composition preserves the output semantics.
The SDK snapshot in `sources/sdk/3.8.2.6/` describes one version. Compile
against the target's installed headers and check the entire result against
a reference before timing. Report any unresolved requirement explicitly.

**Read**

- `queries/by-kernel-type.md`, `queries/by-api.md` and
  `queries/by-programming-model.md` for the generated index rows.
- The kernel page sections `Contract routing`, `Operator Contract` and the
  frontmatter variant ledger; the API page fields `api_kind`, `api_name`,
  `sdk_versions`, `constraints`, `evidence_basis` and `code_locators`.
- For each candidate: `repository`, `source_commit`, `code_path`,
  `correctness.status`, `performance.status`, `selection.status` and
  `selection.preferred_for`. A contract's `pending` list is not evidence that
  the field is satisfied.
- `data/mctlass-api-index.yaml` for the machine-readable API ledger. The rich
  `query.py` output prints every variant, but caps performance claims at 3 and
  sources at 8; use `--json` or `get_code.py --list-variants` for the full
  record.
- The decision sits near the end of long kernel pages. Read
  `## Variant Selection` first, or run
  `get_page.py <kernel-id> --frontmatter-only` for variant status without the
  body.
- If no contract or keyword page matches, read `kernel-bases.md`. Name the
  structural basis (Contraction, Reduction/Scan, Streaming, Layout/Indexing)
  and the isomorphic page, or split the operator into primitives from two
  bases. If neither is defensible, exit source-only with the query that
  returned nothing. Do not stretch an unrelated page into a match.

**Stop when (API branch)**

- An API page matches the operator contract: its `api_name` and signatures
  implement the requested operator, dtype, layout and chip.
- Its `sdk_versions` covers the requested SDK, exactly or through the
  documented `--sdk` fallback, and every entry in `constraints` passes for the
  requested shape class. Record the failing entry and continue to the variant
  branch if any check fails.
- You have named the consumer code locator and the test, correctness run or
  benchmark run that must pass before the API is reported as verified.
- API pages are statusless by design: they have no `variants`,
  `correctness.status`, `performance.status` or `selection.status` fields. Do
  not apply the variant gates below to an API choice.

**Output contract (API branch)**

- API page ID and path; `api_kind` (`ex-api` or `python-api`); `api_name`;
  `sdk_versions` requested and resolved; each `constraints` entry with a
  pass/fail verdict for the requested chip, dtype, layout and shape class; the
  consumer code locator from `code_locators`; and the verification requirement.
- API pages carry no test or benchmark status. State that the match is
  contract-level, and name the consumer test or correctness/benchmark run that
  must pass before the API is reported as verified.

**Stop when (variant branch)**

- The chosen variant's `Operator Contract` matches the requested operator,
  not just the chip/dtype/shape (RMSNorm is not LayerNorm; a keyword hit is not
  a contract match).
- Every candidate has a status and an applicability verdict for the requested
  chip, dtype and shape class.
- A variant is called `preferred` only when its `preferred_for` covers that
  exact scope. In the current snapshot the corpus has 0 preferred variants.
- If no preferred variant exists, you have applied the fallback ladder in
  `agent-usage.md` §2.1 and named the highest usable rung.

**Output contract (variant branch)**

- Kernel page ID and path; exactly one first choice variant, or the exact
  refusal sentence.
- If the refusal applies, name the fallback rung (API, supported, experimental)
  and its verification requirement. When no rung applies, state the
  new-implementation route from `agent-usage.md` §2.1.
- Chip, dtype and shape class; repository, commit SHA, code path, commit URL
  and variant ID; correctness, benchmark and hardware-validation status; SDK
  and compiler.
- Why this variant; alternatives and their status; techniques; hardware
  constraints; known issues.

## trace-code

**Use when** a page, benchmark or answer cites a variant and you need the exact
upstream file and lines.

**Commands**

```bash
python3 scripts/get_code.py --kernel kernel-grouped-gemm --list-variants
python3 scripts/get_code.py --kernel kernel-grouped-gemm --variant grouped-mcoplib-tn-config --lines 1:120
python3 scripts/get_code.py --repo mcoplib --commit 39511c53f37e309128284b5fd0097cbe3ee721de --path op/sglang/include/gemm_tn_configure.h --json
```

Add `--chip c550` instead of `--variant` to let the tool pick the first
variant whose applicability lists C550. Add `--output <file>` to save the body.

**Read**

- The printed header (or the `--json` keys): `# <repo> @ <full sha>`,
  `# commit`, `# file`, `# path` and `# sha256`.
- The variant record in the kernel page: `source_commit`, `code_path` and
  `code_sha256`.
- The file body, limited to the line range you will quote.

**Stop when**

- The commit resolves to a full 40-hex SHA and the file exists at that commit.
- For a variant read with a recorded hash, the header says `(matches wiki)`.
  A direct `--repo --commit --path` read, or a variant without a recorded hash,
  prints `(no recorded hash; not verified)`; report it that way.
- If the header warns that the recorded hash does not match, stop and report
  the mismatch; do not cite the file as evidence.

**Output contract**

- Variant ID or direct locator; repository; full SHA; code path; line range;
  commit URL; pinned file URL; SHA256 status; the quoted snippet.
- For example: `kernel-grouped-gemm` variant `grouped-mcoplib-tn-config` is
  mcoplib at `39511c53f37e309128284b5fd0097cbe3ee721de`,
  `op/sglang/include/gemm_tn_configure.h`, SHA256
  `a4d6c04f19307ee525fbb7cd48216ee0d0c4e0d6b6dd6bb6b0ecc41233ee342e`.

## debug-wrong-answer

**Use when** the output is wrong, NaN/Inf, truncated, or a regression appeared
after a layout, scale, dtype, SDK or commit change.

**Commands**

```bash
python3 scripts/get_page.py kernel-quantization --follow-sources
python3 scripts/grep_wiki.py "mismatch|acc err|wrong|bugfix" --only sources --max 10
python3 scripts/query.py --type experiment mismatch --compact
python3 scripts/get_page.py exp-c500-mctlass-base-gemm-mismatch
```

Substitute the kernel page for your operator. When a commit page looks
relevant, read its changed files at the pinned SHA:

```bash
python3 scripts/get_page.py commit-mcoplib-8aada6c7bfcc
python3 scripts/get_code.py --repo mcoplib --commit 8aada6c7bfcc4b2348f60d6fcbd171845797c17f --path kernel/fused_moe_gate.cuh --lines 1:120
```

**Read**

- The kernel page `Operator Contract`, `Correctness` and `Known Issues`; the API
  page `constraints` for layout, scale and padding rules.
- `api-mctlass-ex-scaled-gemm`: header-derived TNT/TTT layout semantics; TNT is
  the only instantiated storage; a true `(K,N)` row-major B raises a size error.
- `exp-c500-mctlass-base-gemm-mismatch`: `device::Gemm` compiled and launched
  but produced incomplete output; the page marks it as a negative lab, not a
  reference implementation.
- Commit pages list `changed_paths` and `classification`, not the diff. Read the
  file at the commit with `get_code.py`.
- `source-precedence.md` when two sources disagree.

**Stop when**

- A specific contract clause or a specific commit change explains the symptom,
  and you can name a test that discriminates it; or
- The corpus has no explanation. Then say `not confirmed by this wiki` and list
  the next diagnostic check. A successful compile, a matching `can_implement`
  status, or a passing single element is not a correctness result.

**Output contract**

- Symptom; expected vs observed values; chip, dtype, layout, shape and SDK.
- The violated contract clause; evidence page IDs; commit and code locator;
  discriminating test; status (`confirmed` or `unconfirmed`) and what to
  measure next.

## optimize-kernel

**Use when** the kernel is correct but slow, or you need a technique for a
reported symptom.

**Commands**

```bash
python3 scripts/query.py --symptom wave-tail --chip c500 --compact
python3 scripts/get_page.py pattern-wave-tail --follow-sources --body-only
python3 scripts/get_page.py technique-split-k --body-only
python3 scripts/query.py --type kernel --tag split-k --compact
python3 scripts/query.py --symptom launch-bound --compact
python3 scripts/get_page.py pattern-arch-gated-kernel --summary
```

Substitute the symptom and the page IDs printed by the first command. Do not
assume a pattern page named after the symptom; read the returned page.

**Identify the recoverable cost**

Compare the loaded build, dispatch predicate and profiler kernel name for a
representative call. If the feature is disabled, reserve it for workloads
that enable it. If the wrapper falls back, identify which condition rejected
the input. Keep fallbacks needed for precision or state semantics. When
coverage is unknown, probe a call and check the launch count and output
(`pattern-silent-no-launch`, `pattern-op-schema-drift`).

For an observed workload mix, rank changes by
`calls × (current full-call time − candidate full-call time)`. With unknown
counts, report per-call deltas. Inspect dispatch, allocation and conversion
on the host timeline alongside device work. Calibrate memory probes to the
actual read/write pattern.

For example, if removing one writeback cannot close the gap and most calls
fall back, test whether the fast path can consume the original layout.
Keep inputs, environment and the task baseline fixed. Time the full call,
including any required conversion. Compare interface changes separately.

**Read**

- The pattern page sections `Symptom`, `Diagnostic evidence`,
  `Confirmed root causes in source` and `Possible root causes (hypothesis)`.
- The pattern's `candidate_techniques`, then each technique page; then the
  kernel pages that use the technique.
- `queries/by-problem.md` and `queries/by-technique.md`. Classify the roof
  (memory-bound vs compute-bound) before scheduling or tiling changes.
- For a wave-tail case, use `wiki/patterns/wave-tail.md` sections `Minimal
  instrumentation` and `What NOT to conclude`. Do not use
  `effective_occupancy_pct` as a tail diagnosis; compare the same shape at the
  nearest multiple of 104 and with a persistent scheduler.
- `wiki/hardware/c500.md`, `wiki/hardware/c550.md`,
  `wiki/hardware/maca-execution-model.md`,
  `wiki/hardware/memory-hierarchy.md` and
  `wiki/hardware/compiler-targets.md` for limits and targets.
- `source-precedence.md` to keep measured, source-reported and inferred
  evidence apart.

**Stop when**

- The symptom maps to a pattern page, and confirmed causes are separated from
  hypotheses.
- The memory or compute roof is checked before a scheduling or tiling change.
- The chosen technique has a kernel variant, snippet or source path you can
  point to.
- The measurement plan names chip, dtype, shape, baseline, candidate, metric,
  unit and statistic. Until a run exists, the result is a hypothesis.

**Output contract**

- Symptom; pattern page ID; confirmed cause vs hypothesis; candidate technique
  IDs; applicable kernel and variant; expected effect; measurement plan;
  hardware and SDK constraints.
- No performance number without chip, dtype, shape, metric, unit, statistic,
  value and source. Measured claims also need MACA, compiler and driver
  versions.

## benchmark-and-promote

**Use when** correctness is established and you need to compare, record or
promote a result.

**Commands**

```bash
python3 scripts/query.py --benchmark-status measured-unverified --compact
python3 scripts/query.py --type experiment --compact
python3 scripts/get_page.py exp-c500-mcoplib-rms-norm
python3 scripts/get_code.py --kernel kernel-rmsnorm --list-variants
```

Check the promotion gate directly:

```bash
python3 scripts/query.py --correctness-status verified --benchmark-status benchmarked --compact
```

In the 2026-11-30 snapshot this prints `No matching pages.` The corpus has 0
preferred variants, so a benchmark alone does not create one.

**Read**

- The experiment page frontmatter: `command`, `maca_version`,
  `compiler_version`, `torch_version`, `driver_version`, `results`,
  `artifact_dir`, and its `What this proves` / `What it does not prove`
  sections.
- `schema.md` sections `Variants` and `Performance claims` for the required
  fields and the `preferred` gate.
- `agent-usage.md` for the task contract, candidate loop and promotion steps.
  Record median/P95/IQR, warmup and batches; exclude compile time.
- The artifact bundle under `artifacts/examples/` for the run script and raw
  results.

**Stop when**

- Correctness and benchmark both pass, with the same environment for baseline
  and candidate. The statistic is median or P95, not a best-of.
- If the installed package's build commit is unresolved, the result stays an
  experiment; do not bind it to a variant.
- The variant has `code_sha256` and a scoped `preferred_for`. Without both,
  promotion stops at `supported` or `experimental`; it never becomes
  `preferred`.
- `python3 scripts/validate.py --skip-git` and
  `python3 scripts/verify-artifacts.py` pass, and
  `python3 scripts/generate-indices.py` has been run after wiki edits.

**Output contract**

- Experiment ID and path; command; environment; results with chip, dtype,
  shape, metric, unit, statistic and value; what the result proves and does not
  prove; artifact directory.
- The proposed variant or source change, its current and proposed status, and
  the gate check. Apply wiki edits only in a workspace with promotion
  permission.

## version-chip-check

**Use when** an answer depends on SDK, package, compiler, driver or chip
version.

**Commands**

```bash
python3 scripts/query.py --type api --sdk 3.8.2.6 --no-sdk-fallback --compact
python3 scripts/query.py --type api --sdk 3.10.2.6 --compact
python3 scripts/get_page.py sdk-maca-3-8-2-6
python3 scripts/get_page.py hw-c550
```

The second command demonstrates the fallback; the script prints the SDK notice
to stderr and uses the nearest lower available version. Add
`--no-sdk-fallback` to require an exact match.

**Read**

- The API page `sdk_versions`, `sdk_range`, `version_sensitive` and
  `constraints`.
- `queries/by-version.md`, `queries/by-sdk.md`,
  `data/version-claims.yaml`, `data/sdk-versions.yaml` and
  `sources/sdk/3.8.2.6/environment.md`.
- `wiki/hardware/c500.md` (runtime-verified), `wiki/hardware/c550.md`
  (source-reported, with family-inherited values),
  `wiki/migration/c500-to-c550.md` and `exp-c500-device-query`.
- `doc-metax-c550-product-summary` for product-level C550 claims, and
  `source-precedence.md` for conflict handling.

**Stop when**

- You know whether the requested SDK was found exactly or resolved through
  fallback, and the public release line is separated from the installed
  headers.
- The chip evidence level is stated: `verified`, `source-reported`,
  `inferred` or `family-inherited`.
- A C550 measured claim has a C550 host run. C500 family defaults are labeled
  `family-inherited`; C600U is xcore-2.0 and does not transfer. An mcTlass
  ArchTag (`Sm80`/`Sm90`) is not a MetaX chip.
- "Newer is better" is supported by `preferred_for` or `supersedes` with
  comparable test and measurement scope, never by a commit date.

**Output contract**

- API or symbol; SDK requested and resolved (fallback noted); package,
  compiler and driver versions; chip and evidence level.
- What applies, what does not, the supersede scope when the question is
  newer-vs-better, and which page or source states it.
