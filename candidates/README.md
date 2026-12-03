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
