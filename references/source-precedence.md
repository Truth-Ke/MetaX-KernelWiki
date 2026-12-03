# Source Precedence

When sources disagree, prefer the higher level for the question being asked.
Never merge evidence from different levels into a single "verified" claim.

| Rank | Source | What it proves |
|---|---|---|
| 1 | Installed SDK headers (`/opt/maca/include/mctlass`, `mctlassEx`) | What can compile on this host |
| 1 | Runtime device query / microbenchmark on the target chip | Actual hardware behavior |
| 2 | Compiler output, disassembly, compile logs | What the compiler actually emitted |
| 2 | Consumed kernel code with pinned commit (mcoplib, consumers) | How the API is used; real constraints |
| 3 | Official SDK release notes / user guides | Intended capability, version history |
| 3 | Repo README / operator manual | Declared contract; not runtime proof |
| 4 | Public `MetaX-MACA/mcTlass` snapshot | Historical Base structure; not current SDK |
| 5 | NVIDIA CUTLASS docs / upstream README | Concepts only; never MACA support evidence |

## Rules

- A public repo branch name is not an SDK version.
- A release note is not a shape-level guarantee.
- A successful compile is not a correctness result.
- A correctness pass is not a performance result.
- C550 is C500-class (same XCORE 1.0 family). Family-inherited C500 defaults are
  allowed when labeled `family-inherited`; measured C550 claims still require a
  C550 host run. C600U is adjacent xcore-2.0 scope and does not transfer.
- `sm80` in an mcTlass template is an ArchTag, not a MetaX chip.
- If the SDK header lacks a symbol, consumer code that includes it proves the
  consumer expects it, not that the current SDK provides it.

## Conflict handling

Record both values, mark `verification: conflict`, link both sources, and do
not choose a winner without a runtime test. The C500 shared-memory numbers in
the public optimization guide (64 KB vs 164 KB) are the canonical example:
runtime query says 65536 bytes; the conflicting claim remains visible as
`source-reported/conflict`.
