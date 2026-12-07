---
id: pattern-build-reproducibility
title: "Compiler build reproducibility and benchmark provenance"
type: pattern
chips: [c500]
tags: [maca, mxcc, build, benchmark-suite, debugging, test]
confidence: source-reported
symptoms: [numerical-mismatch, low-throughput]
candidate_techniques: [lang-mxcc]
related: [hw-compiler-targets]
sources: [sdk-maca-3-8-2-6, doc-metax-mxmaca-language-compiler]
---

# Compiler build reproducibility and benchmark provenance

A build command can finish successfully while producing a different binary.
Track the inputs to the build and the exact artifact used by correctness and
timing. This lets you tell a code change from a rebuild, a stale executable,
or a difference in the measurement environment.

## Concurrent compiler builds and idle replay

If two builds differ unexpectedly, first compare source revision, generated
sources, compiler version, arguments, target and linked libraries. Replay in
separate build directories to rule out shared outputs. If concurrent compiler
jobs are a suspected factor, compare with an idle build. Record the results as
an observation about that toolchain and build configuration.

- When a build reproduces the expected hash, that replay confirms byte-level
  identity for the tested inputs.
- When otherwise equivalent builds differ, identify which bytes or sections
  changed if the distinction matters. A different hash alone leaves runtime
  equivalence open. Run correctness and timing against the selected artifact
  and identify it in the report.
- Expensive builds can keep and reuse the measured artifact. Record whether a
  rebuild was skipped, attempted or reproduced. A smoke test can use the
  compiler command and version without a replay.

## Campaign evidence, stage logs and freeze provenance

For a result that others will compare, keep the build, correctness and
benchmark records together. A compact record identifies the source and build
artifact, the evaluator and workloads, and the timing method. Include device
visibility and workload-relevant clock readings when investigating timing
noise. An A/A control estimates noise. A comparison against an independent
reference checks correctness.

When publishing an experiment with a frozen evaluator, link to the actual
stage log and attempts. Check that the evaluated artifact and tool versions
agree with the declared inputs. If a tool or evaluator changes before the
comparison, record the new inputs and rerun the affected comparison. A report
can summarize the evidence and link to the underlying records.

## C500 example

KDA v20 observed multiple binary hashes from the same recorded source hash
and `cucc` command on its mcTlass path. The report documents the retries
and the binary that the campaign measured. v20 also checks its live campaign
records against the frozen tooling. See the
[improvement record](../../docs/kernelwiki-improvement-plan-2026-12.md) for
the issue and build evidence locators.
