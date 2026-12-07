# Candidates: full commit ledger, selective source pages

Two different records live here:

1. **`commit-ledgers/<repo>.jsonl`** — every commit reachable from the frozen
   ref, one JSON object per line. This is a machine index, not a wiki page.
   Fields: `repo`, `sha`, `parents`, `author_date`, `committer_date`,
   `subject`, `changed_paths`, `patch_id`, `is_merge`, `classification`,
   `disposition`. Regenerate with `scripts/sync-commits.py`.

2. **`reviewed/<repo>.yaml`** — the editorial decisions for commits that
   matter to kernel knowledge: `include`, `defer` or `exclude`, with a reason.
   Only `include` commits get a Markdown page under `sources/commits/` and,
   when useful, an artifact bundle under `artifacts/commits/`.

Rules:

- A new commit is not automatically better. `disposition: include` means
  "worth preserving evidence", not "recommended implementation".
- `supersedes` relationships are only allowed when semantics, test scope and
  measurement environment are comparable. Shape-specific wins become
  conditional `preferred_for` rules, never a global replacement.
- The ledger is complete; the reviewed list is deliberately selective.
- Ledger rows are append-only for a frozen ref. When the snapshot advances,
  run `scripts/sync-commits.py --since <old-cutoff>` and review new rows.

## Task discoveries

A task may append a record to its own `wiki_candidates.jsonl` for a reusable
variant, pattern, technique or template. Each line has `page_id`, `kind`,
`claim`, `evidence`, `source_hash`, `shape`, `chip` and `sdk`. Evidence
identifies the archive revision, formal run, and file or symbol. The archive
operator reviews entries by `page_id + claim + source_hash`. Promote facts
with a pinned source and a scoped validation result. Keep deferred entries
here with the missing evidence or scope.

When reviewing campaign handoffs, read `evidence_refs` and `scope` alongside
the task-local format above. Use the most specific evidence for the claim:
pinned source for API behavior, a run with its inputs for measured results,
and a counterexample when the same technique fails under another scope.
Update the closest existing page first. A trial on another shape, dtype, chip,
SDK or operator supports transfer only for the dimension and conditions
actually tested. Retrieve-and-read tests measure page discovery.

The [round-9 fused MLA experiment](../sources/experiments/exp-c500-mcoplib-mla-offset.md)
shows a promoted defect with an independent reference, affected shapes and the
candidate's validation record.
