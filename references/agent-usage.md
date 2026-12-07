# Agent Usage: Task Contract → Verified Kernel

KernelWiki provides knowledge and evidence. It does not run the optimization
loop; KDA or the task workspace does.

## 1. Task contract

```yaml
task: optimize-<operator>
target:
  platform: maca
  chips: [c500, c550]    # same XCORE 1.0 family; per-variant status still applies
  sdk: "3.8.2.6"
  compiler: "mxcc 1.0.0"
operator:
  name: fused_moe_gemm
  dtype: bf16
  weight_format: w4a16
workload:
  tokens: [1, 16, 128, 1024]
  experts: [8, 64, 128]
  topk: [2, 4]
baseline:
  repository: mcoplib
  commit: "<full SHA>"
knowledge:
  skill: MetaX-KernelWiki
  snapshot: "<wiki commit>"
validation:
  correctness: required
  benchmark: required
promotion:
  correctness_pass: required
  benchmark_complete: required
  regression_policy: "no regression on recorded workloads"
```

## 2. Retrieve before writing

For standalone MACA CUDA-C++, start with
`query.py '<operator>' --intent write --route cuda-cpp --chip c500 --compact`.
Read the operator contract and see `queries/by-template.md` for a worked tree.
Use `get_page.py <id> --summary` on long pages, then `--section '<heading>'`.
Use `--intent reuse` with `--route mctlass`, `--route mcoplib`, or
`--route mcflashinfer` for the library APIs.
Use `--type template` when you need a runnable starting point.

1. Query the operator/kernel. Read the contract and the variants relevant to the task.
2. Query `--type api` for mcTlassEx first.
3. Read exact code with `get_code.py`; verify commit and SHA256.
4. Read hardware/compiler constraints for the requested chip.
5. Check version claims against the local SDK.

Do not modify a kernel before knowing which kernel is actually launched.

### 2.1 When no variant is preferred

The preferred gate is deliberately strict: verified correctness, benchmarked
performance, a code hash, and a scoped `preferred_for`. When it does not fire,
choose in this order and name the rung in the answer:

1. **API** — an mctlassEx page whose `sdk_versions` covers the target SDK and
   whose `constraints` all pass. Reuse before writing.
2. **Supported** — `selection: supported` with `correctness: partial` and at
   least one in-repo test. Run that test before use.
3. **Experimental** — only when the variant `notes` name a build target that
   exists at the pinned commit. Unbuilt or orphaned files are reading samples,
   not candidates.
4. **Refuse** — return the candidates table and the exact sentence
   `No verified preferred variant for this target.`
5. **No existing implementation** — when no API or variant is usable, the
   refusal is not the end: continue with the default decision order in
   `SKILL.md` — mcTlass Base for a GEMM-template problem, otherwise
   TileLang-MACA or mcTriton. State the selected route and why, name the
   starting pages and techniques, and author and validate the kernel in the
   task workspace. Distinguish "no existing variant" (the refusal sentence)
   from "no wiki page for `<operator>`" (no page matched the contract).

A rung-2 or rung-3 pick becomes `preferred` only after a correctness run and a
benchmark run in the same environment; until then its recorded status stands.
The `select-implementation` recipe in `workflows.md` applies this ladder.

## 3. Candidate loop (in the task workspace, not in this repo)

- One primary hypothesis per candidate.
- Record baseline, change, correctness, benchmark, profiler evidence.
- Correctness: abs/relative/RMS error, cosine only as auxiliary; NaN/Inf,
  zero/extreme inputs, boundary shapes, non-contiguous layouts, in-place
  semantics, repeated calls. Add operator-specific invariants (expert IDs,
  padding, scale layouts, LSE/mask, state across chunks).
- Benchmark: kernel-only and operator-level, median/P95/IQR, multiple batches,
  warmup, compile time excluded, same environment for baseline/candidate.

## 4. Promotion back to KernelWiki

Use task-local `wiki_candidates.jsonl` for reusable claims. Record `page_id`,
`kind`, `claim`, `evidence`, `source_hash`, `shape`, `chip` and `sdk`.
The archive operator reviews the entries using the
[candidate guide](../candidates/README.md). For a standalone template, keep the
pinned source, scripts, correctness and benchmark evidence in the runnable tree.

When starting from a template, `get_page.py <id> --include-artifacts` lists
the attached bundle. Tests and benchmarks should inherit the caller's device
visibility. Use the recorded GPU number to identify a historical run.

For build identity, clock-sensitive timing or campaign evidence, see
[compiler build reproducibility](../wiki/patterns/build-reproducibility.md).
For exact text lookup, `grep_wiki.py` uses Python regular expressions.
Quote the pattern in the shell. Use `a|b` for alternatives and `\|` for a
literal pipe.

Only after correctness and benchmark pass:

1. Add or update a variant with the exact repo, commit, path, SHA256,
   applicability, correctness and benchmark status.
2. Add a source-experiment page with command and environment.
3. Link the kernel/technique/pattern pages.
4. If a new implementation dominates only for some shapes, encode
   `preferred_for` conditions; do not overwrite older variants.
5. If it fails, record the failure and its conditions; do not promote a
   hypothesis as a general rule.

## 5. Answer format

```text
Kernel: <title> (<id>)
Best matching variant: <variant-id> (or "No verified preferred variant...")
  chip / dtype / shape class:
  repository / commit / path / URL:
  correctness / benchmark:
  SDK / compiler:
Why this variant:
Alternatives and their status:
Techniques:
Hardware constraints:
Known issues:
```
