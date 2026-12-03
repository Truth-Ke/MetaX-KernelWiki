# Review protocol

MetaX KernelWiki is reviewed commit by commit, in three rounds. The findings
and fixes are recorded in `audit/fix-log.md`; this file keeps the protocol.

## Round 1 — independent commit review

One reviewer per commit (or per coherent slice of a large commit):

| Commit | Scope |
|---|---|
| `f30c3d1` | framework, data, scripts, references, tests |
| `efc480c` | commit ledgers, reviewed decisions, commit pages |
| `5051b07` | SDK/repo/consumer/experiment sources |
| `720816c` | hardware/techniques/kernels/patterns |
| `720816c` | api/languages/migrations/queries/lab |

Reviewers are adversarial and read-only. They may run `validate.py`, `pytest` and
`git show`, but must not edit wiki/source content. Findings are graded:

- **P0** — factually wrong, misleading recommendation, broken evidence chain.
- **P1** — schema/evidence violation, missing required proof, wrong commit/path.
- **P2** — quality, clarity, duplication, missing cross-link.

## Fix pass

The main session applies P0/P1 fixes and records them in `audit/fix-log.md`.
Every fix must keep `validate.py` at 0 errors and must not invent evidence.

## Round 2 — cross-review after fixes

A second set of reviewers re-read the fix commit against the original findings:

- verify each P0/P1 is actually fixed, not just reworded;
- look for regressions introduced by the fix;
- check cross-page consistency (versions, chips, statuses, URLs);
- run the validator and tests again.

## Round 3 — full-commit and cross-page review

Triggered by the round-3 follow-up (large-commit completeness, C550 family
policy, corpus expansion). Reviewers must read at least 50% of core lines in
large commits and the full `changed_paths` set. Seven adversarial reports
across these scopes:

- mcTlass Base API/pages vs SDK 2.10.0 (architecture, epilogue, identity).
- the 709-path mcoplib bulk commit.
- the 996-path flashattn commit and attention page.
- ten TileOPs perf/fix commits (one C500 P0).
- 43 variants on activation/dense-gemm/kv-cache, plus 2 scan variants on
  `kernel-reduction-scan`.

Cross-review verifies each P0/P1 against pinned source, not just the report.
Round-3 also adds an NVIDIA-KernelWiki alignment pass covering architecture,
usage, page style, API pages, source format, framework and cross-cutting
consistency.

Only after round 3 passes is the snapshot considered review-complete. P2 items
may remain as a backlog in `audit/fix-backlog.md`; they must be visible, not
hidden.
