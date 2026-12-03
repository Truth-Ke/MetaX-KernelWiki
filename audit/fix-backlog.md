# Backlog (open items, not blockers)

Last pruned: 2026-12-01 (round-3 improvement-plan batch A/B/C/D/E/F pass).

Completed this pass: contract retrieval for RMSNorm/LayerNorm boundary,
fused-add RMSNorm, dense W8A8 ScaledGEMM, masked/contiguous grouped GEMM and
segmented scan; hard validator checks for performance claims, variant
applicability/relations, reviewed-ledger duplicate keys/counts/include pages
and `verified` evidence basis; preserved TileOPs scan raw logs; commit-page
`body_contract`/`notes_mode`/`chips_disposition`; three entry pages; C550
validation matrix.

- Expand contract metadata beyond the first six operators (W8A16/W4A16/FP8
  ScaledGEMM, contiguous grouped GEMM, other kernels). The current query
  supports any `contracts:` record, but only the first batch is populated.
- Runtime-verify the one-group `MacaGemmGrouped` dense example on C550 and add
  bias/scale/split-K variants; the current example is alpha=1/beta=0 and
  C500-only. Most Maca per-shape and epilogue pages remain header-derived.
- Recheck public 2.20.2 vs SDK line anchors when a new SDK is installed; the
  48 differing headers are not interchangeable and the pages cite both trees.
- Extend `body_contract`/`notes_mode`/`chips_disposition` to docs, repo,
  experiment and artifact records; commit pages and reviewed overrides are
  covered. New source types (`sources/prs/`, `sources/blogs/`) were not added:
  there is no stable set of linkable records yet.
- Run the TileOPs scan differential on the intended TileLang 0.1.11/0.1.15
  wheels and on C550. The 2026-12-01 rerun used the installed 0.1.9+maca wheel
  and is preserved in the artifact bundle; 0.1.11/0.1.15 and C550 remain
  unverified.
- Add the wider scan matrix: single/multi-segment cumsum/cumprod, boundary and
  tail shapes, per-position first difference, max error and non-finite counts.
  The current raw run covers three cases.
- Add the C550 RMSNorm and W8A8 reruns from the validation matrix in
  `hw-c550`; no C550 host is available.
- Expand the SDK version registry beyond 3.8.2.6 when 3.10.x headers are
  captured; keep the highest-lower-version fallback and exact-match opt-out.
- Add more MCTlassEx labs: W4A16 FusedMoeGEMM, MaskedGroupedGEMM, FP8 blockwise,
  HC prenorm split-K buckets.
- Build and run a compile-verified dense INT8/W8A16
  `MacaGemmUniversalAdapter` lab; the authoring-guide §4.A/§4.B skeletons are
  header-derived only, unlike the grouped BF16/FP16 example.
- Run the mcoplib and TileOPs suites on C500; most variants remain
  `partial`/`unverified`. RMSNorm has one executed run
  (`exp-c500-mcoplib-rms-norm`) but the wheel build commit is unresolved.
- Build and test the pinned TileLang `eeb2c9d0` and the mcTriton 3.6 source
  tree; the installed wheels are not the same artifacts. The snapshot also
  needs TileLang >= 0.1.11 for `tilelang.backend.target`.
- Capture mcTracer/CycleTrace artifacts for at least one kernel and attach a
  normalized profile summary.
- Add a C550 host capture; every C550 numeric field remains source-reported or
  family-inherited until then.
- Add explicit `supersedes` records only where a newer commit is proven better
  under the same semantics; do not infer them from dates.
- Consider a BM25/SQLite FTS backend only if the query test set shows keyword
  recall gaps; no vector database.
- Decide whether an SDK filter should exclude pages with no recorded SDK
  evidence, or expose `--include-unversioned`.
- Add a full-git validator test fixture (tests currently cover `--skip-git`
  plus targeted negative cases).
- Consider merging thin, overlapping technique pages (fusion, load-balancing/
  tail-effect, ping-pong) if retrieval noise appears.
- If a consumer needs one symbol per API record, split the layout family into
  separate index entries; the page and index currently name the family and
  record the sm75 primary plus sm80 secondary headers.

## After the deep-pass-2 consumer audit (2026-12-03)

- No consumer path was built or run. McFlashInfer's `DefaultGemmGrouped`
  instantiation cannot compile at `4d23f89` (8 missing `mctlass/util/*`
  includes); mcoplib's two mctlass targets were removed at HEAD; vLLM's runtime
  is the 3.10.1.3 wheel, not the 3.8.2.6 SDK lab. A consumer build/lab is the
  next evidence step.
- The three vendored trees were sha256/line-counted and every non-identical
  file diffed, but the large Base rewrites (`mma_tensor_op_tile_iterator.h`,
  `functional.h`, `array.h`, `numeric_conversion.h`) were sized, not read line
  by line. No wiki claim depends on their unread hunks.
- Public 2.20.2 remains non-buildable as-is (`matrix.h` `set_slice3x3`); the
  public tree is historical structure, not a drop-in SDK overlay. Recheck when
  a newer SDK ships.
- C550 remains family-inherited; no C550 host was available for any deep-pass-2
  claim.

