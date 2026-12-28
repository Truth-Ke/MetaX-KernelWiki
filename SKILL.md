---
name: MetaX-KernelWiki
description: Use when the task involves MetaX MACA GPU kernels on C500/C550 — mcTlass/mcTlassEx GEMM or grouped/masked GEMM, TileLang-MACA, mcTriton, FlashAttention/FlashMLA/McFlashInfer, RMSNorm/RoPE/MoE/quantization kernels, MACA hardware facts, compiler limits, or kernel migration from CUDA. Provides pinned source locations, commits, tests, benchmarks and variant-selection rules. Do NOT use for SGLang/vLLM scheduler, router, deployment, distributed communication, or generic Python framework work.
argument-hint: "[natural-language question] | [--tag foo --type kernel] | [page-id]"
allowed-tools: "Bash Read Grep Glob"
---

# MetaX KernelWiki — Agent-first MACA kernel knowledge

This is a structured, evidence-pinned knowledge base for writing and optimizing
MACA kernels. It is **not** a tutorial collection and **not** a mirror of the
seven repositories. Source code stays in its pinned repository; pages point to
exact commits, paths and SHA256 hashes.

Run `python3 scripts/repo_status.py` for current corpus counts. The snapshot
date and repository heads live in `data/repos.yaml` and
`data/refresh-cutoff.yaml`.

## When to use

- Writing or optimizing a MACA kernel for **C500 / C550**.
- Choosing between **mcTlassEx, mcTlass Base, TileLang-MACA and mcTriton**.
- Finding the existing best implementation before writing a new one.
- Locating MACA hardware/compiler facts, MMA/async-copy behavior, or SDK limits.
- Comparing kernel variants across mcoplib, TileOPs-Metax, McFlashInfer,
  FlashMLA, flashattn and mcTlass.
- Migrating a CUDA/CUTLASS/Triton kernel to MACA.
- Diagnosing memory-bound, occupancy, tail, pipeline or reduction symptoms.

Do NOT use for host-side framework integration, request scheduling, model
serving, distributed communication or model business logic.

## Start here

All commands run from the skill root. Choose the task; the full recipe (all
commands, stop condition, output contract) is in `references/workflows.md`.

| Task | Recipe | Done when |
|---|---|---|
| Find an implementation | [select-implementation](references/workflows.md#select-implementation) | One API or variant is named with constraints and status; or the refusal plus a fallback rung |
| Write a new operator | `wiki/templates/kernel-archetypes.md` + a library template | A standalone tree builds, passes its reference test, and has a landing map |
| Get exact code | [trace-code](references/workflows.md#trace-code) | Commit URL, file URL, hash status and line range are cited |
| Debug a wrong result | [debug-wrong-answer](references/workflows.md#debug-wrong-answer) | A contract clause or commit explains it, or it is marked unconfirmed with a discriminating test |
| Optimize a kernel | [optimize-kernel](references/workflows.md#optimize-kernel) | Confirmed causes are separated from hypotheses and one measurement plan is chosen |
| Benchmark and promote | [benchmark-and-promote](references/workflows.md#benchmark-and-promote) | The perf fields and environment are recorded; promotion stops at the gate |
| Check version / chip | [version-chip-check](references/workflows.md#version-chip-check) | SDK, evidence level and transfer scope are stated |

## Retrieval protocol

`query.py` searches only `wiki/` and `sources/`; `tests/`, `scripts/`, `audit/`
and `candidates/` are control plane, not knowledge. Before a benchmarked
campaign, record the wiki commit and working tree:

```bash
git rev-parse HEAD
git status --porcelain
```

A dirty tree means query results may not be reproducible from a commit.

If local repository clones are relocated, set `METAX_KERNELWIKI_CLONE_ROOT` to
the mirror root preserving each `local_dir` layout (overrides `data/repos.yaml`).

Canonicalize the operator before searching: `top-k`/`topk`, `min-p`/`minp`,
`layer-norm`/`layernorm`, `block-sparse`, `vector-add`/`dropout`/`elementwise`
map to their owning pages. Stage words (`forward`, `backward`) are dropped when
a content word exists; a stage-only query is broad and not operator-specific.
Then route in this order:

1. **Direct** — a contract, kernel page or API page for this operator.
2. **Isomorphic** — no direct page, but the structure matches one of the four
   bases: Contraction, Reduction/Scan, Streaming, Layout/Indexing. Read
   `references/kernel-bases.md`; copy the topology, verify the contract.
3. **Decompose** — split the fused operator into primitives from two bases.
   Compose the worked trees; do not claim the fused kernel exists. For an
   MCTlass Ex/Base validation path, see `references/workflows.md#select-implementation`.
4. **Source-only exit** — no page and no defensible mapping: report the gap and
   the query that returned nothing; do not invent an implementation.

`query.py` prints a `[fallback]` or `[source-only]` line on stderr when it has
no direct contract for a write query or no page for any query.

### Find an implementation

Use a contract query when the operator, dtype, layout or mutation semantics are
known. The filter runs before ranking and truncation; text and JSON share it.
Exit 3 means no contract match, exit 2 means a malformed/tool error.
On a valid `--strict` miss, choose primitive/layout/epilogue/bottleneck words
yourself and re-query or decompose; do not script keyword splitting or treat
the miss as a tool failure.

```bash
python3 scripts/query.py --list-contracts
python3 scripts/query.py --operator rmsnorm --contract residual=false --chip c500 --dtype bf16 --strict
python3 scripts/query.py --operator rmsnorm-fused-add --contract mutation=in-place-residual --strict
python3 scripts/query.py --operator scaled-gemm-w8a8 --contract layout=TNT --contract grouping=dense --chip c500 --strict
python3 scripts/query.py --operator segmented-scan --contract segments=multi --strict
```

Read the matched contract's `pending` fields before running code. Keyword
queries remain the discovery path when the operator name is uncertain:

```bash
python3 scripts/query.py "W4A16 fused MoE" --chip c500 --dtype bf16 --has-code --compact
python3 scripts/query.py --type api --tag mctlass-ex --compact
python3 scripts/get_page.py kernel-moe --follow-sources
```

The API query lists every MCTlassEx page, whether `api_kind` is `ex-api` or
`python-api` (6 pages in this snapshot). For writing a new mcTlass operator,
read `wiki/api/mctlass-authoring-guide.md`, the compile-verified
`wiki/api/mctlass-example-dense-gemm.md`, and
`wiki/techniques/mctlass-optimization-map.md`. Read the kernel page `Contract
routing` and the frontmatter variant ledger. On long kernel pages, jump to the
contract/selection section first. Then run
`get_code.py --kernel <id> --list-variants`. Recipe:
`references/workflows.md#select-implementation`.

### Write a new operator

```bash
python3 scripts/query.py 'conv2d 3x3 fp32' --intent write --route cuda-cpp --chip c500 --compact
python3 scripts/get_page.py kernel-stencil-conv --summary
python3 scripts/get_code.py --template template-standalone-row-ops
```

Use `queries/by-operator.md` for the contract and `queries/by-template.md` for
a worked tree. The archetype cards cover launch, memory and correctness when a
worked tree is pending. Each validation record scopes the C500 evidence.
For library integration use `--intent reuse` and the library route or API filter.
Use `--section '<heading>'` on a long page and follow evidence for key claims.

### Get exact code

```bash
python3 scripts/get_code.py --kernel kernel-grouped-gemm --list-variants
python3 scripts/get_code.py --kernel kernel-grouped-gemm --variant grouped-mcoplib-tn-config --lines 1:120
python3 scripts/get_code.py --repo mcoplib --commit 39511c53f37e309128284b5fd0097cbe3ee721de --path op/sglang/include/gemm_tn_configure.h --json
```

The source read prints a `# commit`, `# file` and `# sha256` header;
`--list-variants` prints one line per variant, and `--json` returns the fields
as keys. `(matches wiki)` means the recorded variant hash was checked;
`(no recorded hash; not verified)` means no hash was available for that read.
Recipe: `references/workflows.md#trace-code`.

### Debug a wrong result

```bash
python3 scripts/get_page.py kernel-quantization --follow-sources
python3 scripts/grep_wiki.py "mismatch|acc err|wrong|bugfix" --only sources --max 10
python3 scripts/query.py --type experiment mismatch --compact
```

Read the kernel page `Correctness` and `Known Issues`, plus
`exp-c500-mctlass-base-gemm-mismatch` and any matching commit page. Recipe:
`references/workflows.md#debug-wrong-answer`.

### Optimize a kernel

```bash
python3 scripts/query.py --symptom wave-tail --chip c500 --compact
python3 scripts/get_page.py pattern-wave-tail --follow-sources --body-only
python3 scripts/query.py --type kernel --tag split-k --compact
```

Read the pattern's confirmed vs possible causes, then its
`candidate_techniques` and `wiki/hardware/c500.md`. Check intended vs actually
loaded path (profiler kernel/specialization and launch count, loaded build/schema,
dispatch predicate); separate unavailable-in-config, silent fallback/other
specialization, and missing observation. Split host/launch overhead from device
kernel cost, rank by recoverable saving on real traffic, and use matched
controls (`pattern-silent-no-launch`, `pattern-arch-gated-kernel`,
`pattern-op-schema-drift`, `kernel-mctlass-integration`, `pattern-launch-bound`,
`pattern-memory-bound`, `pattern-compute-bound`). Recipe:
`references/workflows.md#optimize-kernel`.

### Benchmark and promote

```bash
python3 scripts/query.py --benchmark-status measured-unverified --compact
python3 scripts/query.py --type experiment --compact
python3 scripts/get_page.py exp-c500-mcoplib-rms-norm
python3 scripts/query.py --correctness-status verified --benchmark-status benchmarked --compact
```

Read the experiment environment and results, then `references/schema.md`
(`Variants`, `Performance claims`). The last command shows the gate: in this
snapshot it returns `No matching pages.` Recipe:
`references/workflows.md#benchmark-and-promote`.

### Check version / chip

```bash
python3 scripts/query.py --type api --sdk 3.8.2.6 --no-sdk-fallback --compact
python3 scripts/query.py --type api --sdk 3.10.2.6 --compact
python3 scripts/get_page.py sdk-maca-3-8-2-6
python3 scripts/get_page.py hw-c550
```

The second command prints the SDK fallback notice and uses the nearest lower
version. Read the API `sdk_versions`, `queries/by-version.md` and the C550
evidence level. Recipe: `references/workflows.md#version-chip-check`.

## Default decision order (v2)

```text
Task contract (operator, shape, dtype, layout, chip, SDK)
  -> query mcTlassEx for an existing matching API
     -> if covered: reuse it, verify constraints
     -> else if it is a GEMM-template problem: mcTlass Base
     -> else: TileLang-MACA or mcTriton
  -> correctness + benchmark
  -> only verified results are promoted back
```

This is the general Wiki default. A stricter task/consumer policy (e.g.
MCTlassEx/Base-only production, or mcTriton only for probes when permitted)
takes precedence; state any conflict with the requested scope. Where no policy
narrows routes, all documented routes remain supported.

Do not rewrite a working SDK kernel just to use a preferred DSL. Do not treat
mcTlass Base, mcTlassEx, TileLang and mcTriton as interchangeable: they share
operator contracts, not thread mapping, MMA lowering, layouts or barriers.

## Query paths

All commands run from the skill root.

### 1. Unified search

```bash
python3 scripts/query.py "W4A16 fused MoE" --chip c500 --dtype bf16
python3 scripts/query.py --type kernel --chip c500 --tag normalization
python3 scripts/query.py --type technique --tag vectorized-loads
python3 scripts/query.py "MacaDefaultMaskedGroupedGemm" --type api
python3 scripts/query.py --type api --sdk 3.8.2.6 --chip c500
python3 scripts/query.py --type api --sdk 3.10.2.6   # falls back to highest lower SDK (3.8.2.6)
python3 scripts/query.py --repo mcoplib --limit 20 --compact
python3 scripts/query.py --symptom wave-tail
```

Filters: `--type`, `--tag`, `--chip`, `--dtype`, `--repo`, `--language`,
`--kernel-type`, `--symptom`, `--confidence`, `--reproducibility`,
`--correctness-status`, `--benchmark-status`, `--sdk`, `--api-kind`,
`--has-code`, `--limit`, `--compact`, `--paths-only`, `--json`.
Aliases are accepted (`rms_norm`, `fa2`, `mctlass`, `MXC550`, ...).

**SDK fallback:** if the requested `--sdk` has no wiki evidence, the query uses
the highest available SDK version lower than the request and prints a notice
(e.g. `3.10.2.6 → 3.8.2.6`). Use `--no-sdk-fallback` to require an exact match.
The fallback uses pages/local headers, not public release-note version numbers.

### 2. Fetch a page

```bash
python3 scripts/get_page.py kernel-grouped-gemm
python3 scripts/get_page.py api-mctlass-ex-fused-moe --follow-sources
python3 scripts/get_page.py lang-mctlass --body-only
```

### 3. Regex search

```bash
python3 scripts/grep_wiki.py "MacaDefaultMaskedGroupedGemm" --only sources
python3 scripts/grep_wiki.py "maca_mma" "_vmov_cp_async" --any
```

### 4. Read exact code

```bash
python3 scripts/get_code.py --kernel kernel-grouped-gemm --list-variants
python3 scripts/get_code.py --kernel kernel-grouped-gemm --variant <variant-id> --lines 1:120
python3 scripts/get_code.py --kernel kernel-grouped-gemm --chip c550
python3 scripts/get_code.py --repo mcoplib --commit <sha> \
  --path op/sglang/include/gemm_tn_configure.h --json
```

`get_code.py` resolves the commit, reads `git show <sha>:<path>`, and prints the
GitHub commit and file URLs. For a variant read it checks the recorded
`code_sha256` when present and prints `(matches wiki)`. A variant without a
recorded hash, or a direct `--repo --commit --path` read, prints
`(no recorded hash; not verified)`. When no variant is `preferred`, it ranks
preferred > supported > experimental > deprecated > unknown and prints the
candidate list to stderr.

**Evidence-reading flags.** `get_page.py --follow-sources` prints the referenced
source sections; add `--sources-full` for the full bodies. `--list-sources`
prints only the source IDs with resolved titles/paths. `--include-artifacts`
prints the page's `artifact_dir` bundle with `PROVENANCE.yaml` first (text files
only, 200 KiB cap). For automation, `query.py --strict` and `grep_wiki.py
--strict` exit 3 when nothing matches; the default remains exit 0.

### 5. Pre-built indices

- `queries/by-kernel-type.md` — kernel type to kernel pages, with chip,
  correctness and benchmark status.
- `queries/by-api.md` — mcTlass/mcTlassEx symbol to API page and SDK range.
- `queries/by-chip.md`, `queries/by-sdk.md`, `queries/by-version.md` —
  target-scope entry.
- `queries/by-problem.md` — symptom to pattern page and candidate techniques.
- `queries/by-technique.md`, `queries/by-language.md`, `queries/by-repo.md`,
  `queries/by-programming-model.md`, `queries/by-hardware-feature.md` —
  cross-reference.

### 6. Companion references

For a broad or unfamiliar question, read `references/primer.md` first. For any
mcTlass question, read `references/mctlass-reading-guide.md` before the API
page. For a task, open `references/workflows.md`.

- `references/workflows.md` — six task recipes with commands, stop conditions
  and output contracts.
- `references/primer.md` — topic map and canonical IDs.
- `references/schema.md` — frontmatter, confidence, reproducibility, variants.
- `references/source-precedence.md` — which source wins when evidence conflicts.
- `references/mctlass-reading-guide.md` — how to read mcTlass from Device API
  down to MACA builtins without confusing ArchTag with chip.
- `references/kernel-bases.md` — route an unfamiliar operator by structural
  basis when no direct page exists.
- `references/examples.md` — worked query patterns.
- `references/agent-usage.md` — task-contract and promotion workflow.

## Output contract

Answer within the requested chip, dtype, shape class and SDK scope. When
answering from this KB:

1. Cite page IDs **and** relative paths (`kernel-grouped-gemm`,
   `wiki/kernels/grouped-gemm.md`). For quoted code, add the line range and the
   pinned file URL.
2. For every implementation, report: repository, commit SHA (full when quoting
   code), code path, commit URL, variant ID, and SHA256 status (`matches wiki`
   or `not verified`).
3. Separate: `confidence` (knowledge), `correctness.status` (tests),
   `performance.status` (benchmark), `hardware_validation` (chip evidence).
4. Never call a variant `preferred` unless the page marks it preferred **for
   the requested chip, dtype and shape class**.
5. Performance claims must include chip, dtype, shape, metric, unit, statistic,
   value and source. Measured claims also include MACA, compiler and driver
   versions.
6. If no verified variant exists, say exactly:
   `No verified preferred variant for this target.` and list candidates with
   their unverified status. Then name the highest usable fallback from
   `references/agent-usage.md` §2.1 (API, supported, experimental) and its
   verification requirement.
7. mcTlass answers must state whether they refer to **mcTlass Base** or
   **mcTlassEx**, and the SDK/package version range.
8. Never map mcTlass ArchTag `Sm80`/`Sm90` to a MetaX chip, and never equate
   template logical warp size with the hardware wave size.
9. State which parts are KB-backed and which are your own inference. When the
   KB has no evidence, report the gap and the query that returned nothing.

## Evidence rules

- `verified` requires official-doc/SDK-header evidence plus upstream code
  (and a test/benchmark when claiming behavior).
- `source-reported` means an authoritative source states it but this wiki has
  not reproduced it.
- `inferred` must name its reasoning basis. C550 is C500-class (same XCORE 1.0
  family): a C500 default may be used for C550 when labeled `family-inherited`,
  but a measured C550 claim still requires a C550 host run. C600U is adjacent
  xcore-2.0 scope and does not transfer.
- `experimental` is never a default recommendation.
- Public mcTlass repo ≠ installed SDK headers. Prefer `sources/sdk/<version>/`
  and the local header manifest for compile-time facts.
- Current local SDK is 3.8.2.6; public 3.10.x claims are recorded separately.
  The underlying API family is expected to be similar, but every version
  difference must be stated, not assumed.
