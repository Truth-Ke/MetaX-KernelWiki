# Fix log

Fixes applied after the round-1 commit reviews. Each entry names the finding,
the commit/file changed, and the re-verification command.

## mcTlass deep-read + authoring pass (2026-12-03)

Ran 25 parallel line-by-line slice reviews (17 public-tree s01-s17 reports plus
8 consumer reports c01-c09) against the public mcTlass 2.20.2 snapshot, the
installed SDK MCTLASS 2.10.0 headers and six consumer repositories, then added
authoring-grade pages. No external operator repository was modified.

Coverage and outputs:

- **Header diff**: 396 public headers vs 652 SDK files; 348 byte-identical,
  48 differing (462 hunks, +4,758/-776), 256 SDK-only (178 `[Mm]aca*`). All 48
  diffs read; `wiki/languages/mctlass.md` now carries the version-boundary and
  line-level map.
- **Line-level pages**: `mctlass-arch-mma`, `mctlass-device-gemm`,
  `mctlass-default-gemm`, `mctlass-gemm-kernel-catalog` (new),
  `mctlass-threadblock-mma`, `mctlass-threadblock-catalog` (new, 76 files /
  38,399 lines including all 60 per-shape specializations),
  `mctlass-multistage`, `mctlass-warp-mma`, `mctlass-warp-policy-catalog`
  (new), `mctlass-epilogue` (76 public / 143 SDK files, 25,439/39,023 lines),
  `mctlass-layout`, `mctlass-ex-scaled-gemm`, `mctlass-ex-fused-moe`,
  `mctlass-ex-hc-prenorm-gemm`, `mctlass-ex-masked-grouped-gemm`,
  `mctlass-ex-contiguous-grouped-gemm`, `mctlass-conv` (new),
  `mctlass-reduction` (new), plus consumer sections in `dense-gemm` and
  `grouped-gemm`.
- **Authoring**: `mctlass-authoring-guide` (new), `mctlass-example-dense-gemm`
  (new), `mctlass-optimization-map` (new). The example bundle
  `artifacts/examples/mctlass/dense_gemm_c500_authoring/` compiles and runs on
  C500: FP16 max_abs 1.52e-05, BF16 max_abs 1.13e-04, both exit 0. The dense
  `MacaGemmUniversal` blocker is captured as a 3-error compile probe.
- **Authoring depth**: the guide adds an 8-step new-specialization recipe
  (§10: copy/selector/register/probe) and the example page now embeds the
  verbatim host launcher plus an optimization-to-line table (4-wave CTA,
  64 KiB static shared memory, 4-deep register pipeline, 16-byte LDG, XOR
  swizzle, direct store). M=130 was re-run on 2026-12-03: max_abs 1.4931e-05,
  exit 0.
- **Selection findings**: generic `device::Gemm` and several `Maca*` primaries
  are empty/no-op; `MacaGemmGrouped` with `problem_count=1` is the working
  dense FP16/BF16 path; `MacaSpecialTag_` is inert; `Stages`/swizzle/quant
  flags are dead on the hand-written MACA kernels; `NormalScale` is dead;
  multiple Maca epilogue and per-shape paths ignore alpha/beta/bias/scales.

- **Consumer audit**: 8 line-by-line slices over the pinned FlashMLA,
  flashattn, McFlashInfer, mcoplib, vLLM-Metax and tilelang-metax trees;
  140+ files/66,000+ lines were read for the direct call sites, plus a sha256
  drift audit of all four vendored mcTlass trees. Result:
  FlashMLA/flashattn are type-layer consumers with no mcTlass operator; tilelang
  is not a consumer; McFlashInfer instantiates `DefaultGemmGrouped` but cannot
  compile its include closure; mcoplib's two targets were removed at HEAD; vLLM
  reaches the 3.10.1.3 wheel. Page: `wiki/kernels/mctlass-integration.md`.
- **Cross-checks**: 7 independent reviewers (R1-R7) re-opened 900+ locators,
  re-ran coverage, and recomputed vendor hashes/closures. Their concrete fixes
  are in `audit/deep2/CORRECTIONS.md` (enum name, clamp locators, W4A16
  accumulator, consumer labels, vendor copyright counts, locator ranges, stale
  generated indices).

## Improvement-plan implementation (2026-12-01)

Implemented against the round-3 improvement plan. No operator
repository was modified; the TileOPs differential used `git archive` exports of
the pinned commits and the existing repro.

| Batch | Change | Verification |
|---|---|---|
| A | `query.py` contract filter (`--operator`, repeatable `--contract`, `--list-contracts`) runs before ranking/truncation, shared by text/JSON; exit 3 no match, 2 tool error. Contracts added for plain/fused-add/QK RMSNorm, dense W8A8 ScaledGEMM, masked/contiguous grouped GEMM, segmented scan, plus the LayerNorm no-match boundary. Layout page now states symbol-family identity and public/SDK/wheel locators. | `pytest -k contract`; `query.py --list-contracts`; plan acceptance commands |
| B | Reran the TileOPs child/parent differential on C500 with installed `tilelang 0.1.9+maca`; preserved stdout/stderr/exit in the artifact bundle and recorded the missing 0.1.11/0.1.15/C550 combinations. | `verify-artifacts.py`; `exp-c500-tileops-scan-segments` |
| C | Validator hard checks: finite numeric performance values, unit/statistic/evidence enums, measured environment + `source_locator`, measured source must be experiment/benchmark, variant applicability chips/dtypes/shape constraints, reference-only repos, verified-variant evidence, relation resolution, reviewed-ledger duplicate keys/counts/unique SHA/include-page matching, `verified` evidence basis, page status enums, normalized alias conflicts. Negative fixtures added. | `pytest -k 'validator or reviewed or duplicate'`; full `validate.py` |
| D | Rewrote the three entry pages (`kernel-rmsnorm`, `api-mctlass-ex-scaled-gemm`, `kernel-reduction-scan`) with verdict, contract routing, traceable anchor, measured scope/failures and reverification; removed the duplicated RMSNorm variant table; dense GEMM links to the ScaledGEMM API page. Added experiment/artifact/promotion and source-boundary rules to `references/schema.md`. | `check-links.py`; `validate.py`; manual diff review |
| E | Commit-page generator emits `body_contract`, `notes_mode`, `notes_source`, `chips_disposition` and `chips_evidence`; reviewed rows can override them. `chips_disposition` separates target, repo-family, unknown and reviewed-override; NV-only path heuristic; reviewed chip overrides preserved. Cleaned duplicate `notes:` keys in two reviewed ledgers. No PR/blog source type added (no stable linkable set). | `generate-commit-pages.py` twice; `pytest -k commit_chip`; `validate.py` |
| F | C550 page now has a kernel validation matrix and toolchain-identity table; every row is family-inherited/unmeasured, with no C550 host. | `validate.py`; manual read |

Plan items still open are in `audit/fix-backlog.md` (wider scan matrix, target
TileLang wheels, C550 reruns, more operator contracts, docs/experiment
provenance fields, source types).

Verification after this pass (re-run 2026-12-03 after the deep pass; these
values supersede the earlier numbers):

| Check | Result |
|---|---|
| `python3 scripts/validate.py` (full, git) | 0 errors / 0 warnings |
| `python3 -m pytest tests/ -q` | 51 passed in 1992.13s (0:33:12) |
| `python3 scripts/check-links.py` | 942 relative links, 0 broken |
| `python3 scripts/verify-artifacts.py` | 9 bundles, 45 files, 0 errors |
| `python3 scripts/eval-queries.py` | 31 tests, recall@5 1.000, MRR 0.890 (all 31 HIT; the drop from 0.909 reflects the new catalog/consumer pages ranking above older pages on q05/q09/q24) |
| `python3 scripts/repo_status.py` | 104 wiki pages, 134 source pages, 109 variants, 9 bundles |
| `generate-commit-pages.py`, `generate-variant-ledger.py`, `generate-indices.py` | second run stable |
| `git diff --check` | clean |

## Pre-review corrections

| Item | Change | Verification |
|---|---|---|
| Commit page parents | Regenerated 74 source commit pages from ledgers; only the true root commit has empty `parents` | `python3 scripts/validate.py` |
| SDK fallback | `query.py --sdk <missing>` now returns the highest lower available SDK and prints a notice; `--no-sdk-fallback` opts out | `pytest tests/test_wiki.py` |
| Variant ledger | Added `candidates/kernel-variants.yaml` generated from 61 variants | `scripts/generate-variant-ledger.py` |
| Generic Base GEMM | Recorded negative lab: `device::Gemm` compiled/launched but output was incomplete; API page warns not to treat `Status::kSuccess` as proof | `sources/experiments/exp-c500-mctlass-base-gemm-mismatch.md` |
| Ex version registry | Added `vs-mctlassex-0.1.1` and pointers on 6 Ex API pages | `python3 scripts/validate.py` |

Round-1 findings will be appended below after the review reports land.

## Round-1 fixes (applied after the five reports landed)

| Review | Finding | Change | Verification |
|---|---|---|---|
| sources P0-1 | flashattn kernel-traits path was dead | Repointed URL/local_path to `csrc/flash_attn/flash_kernel/kernel_traits/kernel_traits.h`; validator now checks blob paths at the pinned commit | `validate.py` |
| sources P0-2 | gpuBenchmark commands/artifacts missing | Added `artifacts/compile/gpubenchmark-c500/` with real per-case commands, environment and raw outputs; page commands now runnable | `verify-artifacts.py` |
| sources P1-1 | device-query artifact incomplete | Captured full torch property dump and `mx-smi --show-memory`; page table now matches artifacts | `exp-c500-device-query` |
| sources P1-2 | ScaledGEMM provenance pointed at public mcTlass | PROVENANCE origin is now the installed mctlassEx/SDK; mcTlass is `related_repo`/`related_sha` background only; license corrected to SDK EULA + BSD-3-Clause headers | `verify-artifacts.py` |
| sources P1-3 | vLLM 3.7/3.8/3.10 feature map absent from pinned repo | Rewrote page to the verified 0.24.0/0.29.0 release notes; the v2-plan map is explicitly not evidence | `validate.py` |
| sources P1-4 | thrust 1429 vs 1464 GB/s | Corrected to 1464 GB/s and propagated to downstream pages | `exp-c500-gpubenchmark-memory` |
| core P1-1 | absolute "C550 absent" claims false | Added flashattn `default_c550_solution_table` evidence; C550 target still `unknown`, no runtime claim | `hw-c550`, `hw-compiler-targets` |
| core P1-2 | paged-attention v1 partial/supported | v1 is now `unverified`/`experimental`; page `correctness_status: unverified` | `validate.py` |
| core P1-3 | occupancy units per-thread vs per-wave | Standardized on per-wave inputs and documented the AP/PEU budgets as a conservative heuristic | `technique-occupancy-tuning`, `hw-c500`, `pattern-low-occupancy` |
| core P2-1..14 | RMSNorm rms_div, MoE topk 1-4, MTREG wording, DeltaNet gate, mctlass_ex include, stale pending text, software-pipeline confidence, rope fused status, xcore1500 chips, register conflict row, snippet label, header counts, locators | All applied; xcore1500 variants use `chips: [unknown]` until C600/C600U is resolved | `validate.py` |
| API P1-1 | device::Gemm signature/defaults wrong | Replaced with the 23-parameter header declaration (`ElementAccumulator_`, `ArchTag_=Sm70`, `DefaultGemmConfiguration` defaults, gather/scatter fields) | header re-read |
| API P1-2 | LinearCombination missing `Scale` | Added `ScaleType::Kind Scale` and fixed `ElementCompute_=ElementOutput_` | header re-read |
| API P1-3 | five Ex pages claimed C550 | All Ex pages and the machine index are `chips: [c500]`; by-chip regenerated | `queries/by-chip.md` |
| API P1-4 | Fused-MoE kernel-M divisor | `M_per_group = ceil(M / problem_size.batch())` (experts), W4A16-only, `mul_weight` added | header re-read |
| API P1-5 | MaskedGroupedGEMM dead FP8 branch | Documented the dead `type_b=="fp8"` branch, generic blockwise fallback and blockwise `KeyError` | wrapper re-read |
| API P1-6 | ScaledGEMM TTT contradiction | Header lists TTT/TNN; the Python wrapper does not validate the B layout, so the page states each layout's B and scale strides | wrapper + header re-read |
| API P1-7 | device-GEMM no-op limitation missing | Added the empty-`operator()`/no-op-specialization warning and downgraded page confidence to `source-reported` | `lang-mctlass` |
| framework P1 | validator accepted empty lists, bogus commits, unchecked version claims | Required-list non-empty check, git-backed source-commit/source-repo checks, version-claim schema/tool/source checks, `preferred_for` gate, schema enum checks | `pytest` negative tests |
| framework P1 | ledger dropped rename source paths | `sync-commits.py` now uses `--no-renames`; `--refresh-paths` re-derived all ledger paths; pages regenerated | `validate.py` source-commit diff |
| framework P1 | query SDK prefix/fallback and aliases | Prefix versions resolve exactly; `--no-sdk-fallback` exits 2 with no pages; language/kernel-type/symptom aliases expand | `pytest` |
| framework P1 | repo history/size/version claims | Scoped unshallow claim to the seven primary repos; measured sizes; triton and compiler versions corrected; capture script now derives versions from live output | `validate.py`, `capture-sdk-snapshot.py` |
| API P2 | index names/status/dtypes, PROVENANCE license, by-sdk wording, async fallback, locators, ledger gaps, b96 | All applied; indices regenerated | `generate-indices.py`, `validate.py` |

## Round-2 fixes (after cross-review of e47f949)

| Source | Finding | Change | Verification |
|---|---|---|---|
| R2 framework P0 | 1-row ledgers/pages claimed shallow repos were roots and listed the whole tree | Removed all commit ledgers, reviewed rows and commit pages for the seven shallow supplementary repos; they remain source-repo pages with pinned SHAs. Validator now rejects any source-commit page backed by a shallow clone | `validate.py`, `repo_status.py` |
| R2 verifier N-1 | vLLM 3.7/3.8/3.10 mapping survived on three API pages and the index | Removed the mapping; pages now cite only the pinned 0.24/0.29 notes; HC prenorm no longer claims a release-note basis | grep for 3.7/3.8 map |
| R2 verifier N-2 / L-P1-2 | generic "many headers" fallback created false `new-kernel` pages; "fixed" adjective counted as correctness-fix | Fallback restricted to genuine `init` commits with kernel source; removed `fixed` from the correctness regex; added `performance` to the optimization regex | 816fc now kernel-optimization; mcoplib new-kernel rows back to 3 |
| R2 verifier L-P0-2 | kernel-source exclude rows were still called build-only | Kernel-related rows whose classes are all exclude-tier are now `defer` with an explicit reason, not `exclude` | reviewed counts; `grep` reasons |
| R2 verifier WC-P1-2 | paged-attention summary table still said partial/supported | Summary row now unverified/experimental, matching frontmatter | `paged-attention.md:246` |
| R2 verifier S-P1-4 | 92%/78% ratios stale after 1429→1464 | Updated to 94% of the 1558 GB/s read envelope and 79% of the 1843.2 GB/s arithmetic peak | patterns pages |
| R2 verifier S-P1-3/N-4..N-11 | release-note citations, C550 generator wording, Triton suffix, gpuBenchmark artifact pointer, TTT transcript, 80-path total | All applied: TTT test/output committed; truncation note includes total; `grep_wiki` searches frontmatter; `get_page` opens generated indices; query scores commit SHA/code hash | `pytest`, `validate.py`, `verify-artifacts.py` |
| R2 verifier F-P1-4 | `performance_claims: []` still required by schema | `performance_claims` is optional for kernel pages; empty means no measured claim | `validate.py` |
| Fact audit C1/C2/C5/C9/C13 | HBM registry values/locators stale, core clock unresolved, C550 over-scoped in variants, SBO citation wrong, version wording | Registry now 1558/1358 with raw locators and pending verification; core clock 1125 MHz observed; 17 variants dropped unverified c550; SBO cites sglang source; public/SDK claim says "same lineage, not byte-identical" | `validate.py`, live mx-smi |
| Fact audit C10/C11 | TileLang/mcTriton scripts absent; TTT had no transcript | Added artifact bundles for TileLang (3 scripts + logs), mcTriton (reconstructed script + results), Base GEMM (`.cu` + compile/run logs); TTT A/B transcript added | `verify-artifacts.py`: 5 bundles / 23 files |

## Post-review execution evidence (round-2, after the fact audit)

| Source | Finding | Change | Verification |
|---|---|---|---|
| Paired-report P0 recommendation | No variant loop closed end-to-end for RMSNorm | Ran `unit_test/test_op_vllm_rms_norm.py` on C500 GPU2 against the installed wheel: 59/59 configs `cos_sim=1.000000`, peak 1341.0 GB/s at (8192,7168) = 98.7% of the 1358 GB/s measured envelope. Added `exp-c500-mcoplib-rms-norm`, artifact bundle `artifacts/examples/mcoplib/rms_norm_c500/`, and a measured `performance_claims` entry. **Not promoted**: wheel build commit `9ca2367` is absent from the local clone and returns HTTP 404 publicly, so no 40-hex SHA exists; page statuses are `correctness partial` / `benchmark measured-unverified` / `hardware verified-on-chip` | `validate.py`, `verify-artifacts.py`, run log |
| Lab finding | Upstream test wrapper silently falls back to the torch reference on exception, so a missing kernel can print `cos_sim=1.0` | Removed the fallback in the lab copy and documented it on the kernel page; the installed `_C::rms_norm` schema is 4-arg (no `zero_centered`) while source `39511c53` binds 5 args, so `zero_centered` configs were skipped, not passed | `results.txt`, `environment.txt` |
| Version claim | `vs-mcoplib-0.4.10-runtime` lacked a concrete API-drift example | Added the 4-arg vs 5-arg schema evidence and the unresolved `9ca2367` build commit to the claim notes | `validate.py` |

## Round-3 (user follow-up): complete commits and C550 family policy

| Source | Finding | Change | Verification |
|---|---|---|---|
| User: big commits must be complete | Commit pages truncated `changed_paths` at 80 paths; the C3 answer showed `setup.py` missing from f325795's page | Removed `MAX_PATHS` from `generate-commit-pages.py`; all 77 pages now list every path in frontmatter and body (largest: flashattn b04811c0, 996 paths). `validate.py` now requires the page path set to equal the git path set exactly — the old "first 80 is acceptable" branch is gone | `validate.py` full git: 0/0; page-vs-ledger check: 0 mismatches |
| User: review big commits fully | 15 included commits have >80 paths (10 >200, max 996) | Three commit reviewers cover every included commit per repo, reading full `git show --no-renames --name-status` and key diffs for the big ones | reports pending at time of writing |
| User: C550 ≈ C500 | Wiki treated C550 as an unrelated unknown chip and variants excluded it | Added `doc-metax-c550-product-summary` (user-provided, source-report): OAM 1.5/2.0, XCORE 1.0, 15 TFLOPS FP32, 280 TFLOPS FP16/BF16, 560 TOPS INT8, 64 GB HBM2e, 1600-1800 GB/s class, 450 W/250 W conflict, 896 GB/s 8-card aggregate. Updated hardware profiles, chip capabilities (C500 MMA rows repeated as family-inherited), `hw-c550`, `hw-c500`, `hw-memory-hierarchy`, `hw-maca-execution-model`, `hw-compiler-targets`, `migration-c500-to-c550`, references, SKILL and README. 47 C500-only variants and 10 kernel pages now list `chips: [c500, c550]`; correctness/performance statuses stay unverified/unmeasured | `validate.py --skip-git`: 0/0; `query.py --chip c550` returns 10 kernel pages |
| User: latest mcoplib is OK | The pinned head might be stale; wheel commit `9ca2367` unresolved | Checked 2026-12-01: public `main` and `dev` both `39511c53f37e309128284b5fd0097cbe3ee721de` (the pinned head is current main); release branches exist through `mcoplib-0.4.16`; `9ca2367` is not reachable from any of the 47 public refs, so the wheel build is non-public. Version claim and RMSNorm PROVENANCE updated with this evidence | `git ls-remote` with global URL rewrite bypassed; bare clone of all refs |

## Round-3 follow-up (commit completeness, C550 family policy, merge blindness)

| Source | Finding | Change | Verification |
|---|---|---|---|
| User: commits must be complete | `generate-commit-pages.py` truncated `changed_paths` at 80; reviewed YAML truncated `files` at 12 | Commit pages now list every path; validator requires exact set equality with git (no 80-path branch). Reviewed YAML included rows carry full `files` + `file_count`; excluded/deferred rows keep a sample but record the true count | `validate.py` full git 0/0; 77 included pages complete |
| TileOPs review P0 | Merge commits were ledgered with zero paths, hiding 695 merge-unique path incidences incl `build_target.py` MACA wiring | `sync-commits.py` and `validate.py` now use the first-parent diff for merges; all primary ledgers refreshed. Merge `294267db` included as evidence (1371 first-parent paths) | `validate.py` full; merge page exists |
| mcoplib review P0/P1 | `7b6cd3bc` dead-code deletion labeled hardware-adaptation; `e88184bd` debug instrumentation labeled new-kernel; `39511c53` path C-quoted | Classifications corrected to refactor; `core.quotePath=false` in git wrappers; mcoplib paths refreshed; schema-break notes added (gptq_gemm, gather_and_maybe_dequant_cache, CUTLASS/11 ops removal, stale duplicate tree, intermediate buggy fix) | pages regenerated; validator 0/0 |
| flash review P1 | FlashMLA 557095a/d4d889f are 5-path-different duplicate snapshots; flashattn C550 table codegen-only; McFlashInfer GoogleTest unwired | Evidence notes added to those commit pages; commit chips now derived from paths (`c500,c550` or `unknown`) | pages regenerated |
| C550 restriction audit | 143 hard-restriction hits: 52 page-level chip omissions, 14 API index entries, technique/pattern/API/migration text, toolchain matrix, three generator scripts, eval expectations | All applied: c550 added to 52 pages and 14 index entries; 20 technique + 11 pattern rows reworded to family-inherited; toolchain/generators/eval B1/C8 updated; residual 3 lines fixed. `query.py --chip c550` now returns 142 pages (10 kernel/20 technique/11 pattern/5 language/14 api/4 migration) | `query.py` counts; validator 0/0; 16 tests |
| C550 proposal | Product/conflict/family data rows incomplete | Added 250 W and 240 TFLOPS conflict rows, INT8 unit TOPS, AP/threads/regs/L2/compute/compile-target family rows, reference fp16/tf32, architecture, shared/block; FP8-KV carve-outs on six attention/paged variants | validator 0/0; proposal 25 claim IDs resolve |
| Commit review: mcoplib | 21 included commits; 0 P0 after fixes; P1: intermediate buggy MLA fix, router op removal, new router/permute kernels mislabeled, classifier leak | Added supersession/schema/op-removal notes; 93afb now carries new-kernel; classifier no longer treats generic `metax`/`op dump` as hardware/new-kernel | pages regenerated |
| Commit review: TileOPs/TileKernels | 45 included commits; P0 merge blindness; 2 wrong classifications; MACA target wiring merge-only | First-parent paths for all merges; merge 294267db included (1371 paths); 987134ed -> correctness-fix; f689bfb -> documentation; MACA/C600 dispatch fixes b31098e9 and 4df32b28 included; TileOPs commit chips c550 only when the diff touches MACA | `validate.py` full 0/0; 43 TileOPs includes |
| Usage alignment | 15 usage gaps vs NVIDIA KernelWiki, led by selection dead-end, API-first contradiction, get_code first-variant, missing recipes/artifacts | Subagents implementing recipes/selection ladder, get_code ranking, artifact access, strict no-result | in progress |
| User decision: C500 = C550 = xcore1000 | Wiki still separated C550 target/clock/compile wording | Unified target to literal `xcore1000` in data/wiki/references; clock/bus family value; product-level differences kept (OAM, 280 TFLOPS, 560 TOPS, HBM 1600-1800, 450/250 W, 896 GB/s) | validator 0/0 |
| Corpus expansion | Missing dense GEMM, activation and KV-cache coverage | New `kernel-dense-gemm` (8 variants, 2 source docs), `kernel-activation` (23 variants), `kernel-kv-cache` (13 variants, 5 source docs); 105 variants total, 0 preferred | full validator 0/0; 31 tests |
| Debug knowledge | Fixes must be mined for debugging, not just listed | Fix mining covered 30/30/11 findings (tile 79.8% core lines, flash ~60-100% core, mcoplib CPU models); new patterns `silent-wrong-answer`, `silent-no-launch`, `int-overflow`, `cache-layout-mismatch`, `arch-gated-kernel`, `wave64-partial-mask`, `op-schema-drift`; linked from flashmla/flash-attention/moe/rmsnorm/kv-cache/activation/dense pages | validator 0/0; links 588/0 |
| Optimization knowledge | Optimization evidence scattered and H200-heavy | Optimization mining ranked 15 techniques with evidence grades; new `technique-wave-filling-tiles` and `technique-dispatch-cost-model`; H200 numbers marked non-MACA | validator 0/0; 31 query tests, MRR 0.922 |
| Tool UX | Selection dead-end, first-variant, no artifact access, no strict signal | `query.py --strict` (exit 3), `grep_wiki.py --strict`, `get_page.py --list-sources/--include-artifacts/--sources-full`, `get_code.py` status-ranked selection + header/JSON fields, rich query shows all variants; 31 tests | pytest 31 passed |
| Usage layer | No task recipes/completion gates; selection dead-end | SKILL/index/README router + `references/workflows.md` six recipes with stop conditions; selection ladder API→supported→experimental→refuse | links 588/0; commands executed by agent |

## Round-3 cross-review application (7 reports)

| Source | Finding | Change | Verification |
|---|---|---|---|
| R3 mcTlass arch P0-1/P0-3 | Arch page's failure model was false; a matched `MacaMma` specialization can have an empty body gated on `__MACA_ARCH__`, and the gating snippet was misattributed to `maca_mma.h` | Added the per-specialization gate table (int8 16x16x16/float 16x16x4 = 1000; int8 16x16x32 = 1500/1600; fp8 dual body; unconditional half/bf16/tf32/f64), separated `arch::Mma` (`mma_sm80.h:52-58`) from `MacaMma` value gates, and rewrote failure modes | SDK header re-read |
| R3 mcTlass arch P0-2/P0-5 | `maca_mma.h` is SDK-only (absent from public 3d125cdd); all pages omitted the SDK-only MACA frontends and no-op primaries | Marked `maca_mma.h` SDK-only, removed the broken public URL, added the two-track map and census (1+9 `MacaMma`, 1+20 `MacaMmaMultistage`, 1+0 `MacaMmaTensorOp`) | 399-path commit check; SDK header read |
| R3 mcTlass arch P0-4 | Warp page claimed `MmaTensorOp::Operator`/`MmaShape` | Moved both aliases to `MmaTensorOpPolicy` (`mma_tensor_op_policy.h:56,58`); class exposes `OperatorClass` | header grep |
| R3 mcTlass arch P0-6/P1-3/P1-4 | `MacaSpecialTag_` is inert; `MmaBase` owns no barriers; cp.async commit/wait are disabled | Marked the tag hardcoded false (`mma_multistage.h:115-116`), attributed barriers to `MmaMultistage`, added the MACA async-copy note and disabled sparse/ldmatrix table | header read |
| R3 mcTlass arch P1-2/P1-7 | Layout page omitted the 21 `Maca*` layouts; C550 claimed without page-local labels | Added the 21-layout table with SM80-core use sites; added family-inherited C550 caveats to all five API pages | layout header read |
| R3 mcTlass epilogue P0-1/P0-2 | `Count = 128/sizeof` was 8x wrong; `NormalScale` is dead | Fixed both pages to `128/sizeof_bits`; documented `NormalScale` as ignored and the effective `FuseScale` only | header re-read |
| R3 mcTlass epilogue P1-1..P1-7 | Wrong `Scale` ordinal, source-needed condition, multistage sync pair, public/SDK divergence, void* constructors, 122/222, short overloads | Fixed epilogue ordinal/`is_source_needed`; rewrote multistage sync and divergence; documented void* reinterpretation, 122/222 unit-scale requirement, overload selection | SDK header re-read |
| R3 mcTlass identity P1-1 | mctlass commit page classification was not reproducible (`new-kernel` vs classifier `hardware-adaptation`) | Updated ledger, reviewed YAML and page to `hardware-adaptation` | classifier replay; page regenerated |
| R3 mcTlass identity P1-2 | Language page's include guidance did not compile | `mctlass.h` alone does not declare `gemm`/`half_t`; use `gemm/device/gemm.h`; `maca_mma.h` needs `functional.h` + `gemm/gemm.h` | compile-tested by reviewer |
| R3 mcTlass identity P2-1..P2-6 | Unquantified identity delta, C550 registry gap, Ex header bound to wheel claim, `frontend_op::` pseudo-namespace, overstated `sdk_range`, missing `version_sensitive` | Added 348/396 + 48/0 counts; C550 in claim and pages; Ex header -> `vs-mctlass`; fixed namespace and 1600 mapping; added `version_sensitive` to 5 pages; normalized `sdk_range` | validator bidirectional check |
| R3 mcoplib bulk P0 | `fp32_router_gemm` was claimed in `_moe_C`; at HEAD it is `_C::fp32_router_gemm` | Corrected `pattern-op-schema-drift` and `kernel-moe`; verified `torch_bindings.cpp:996` inside `STABLE_TORCH_LIBRARY_FRAGMENT(_C)` | git grep at 39511c53 and parent |
| R3 mcoplib bulk P1 | 39511 notes omitted schema breaks, docs contradiction, latent smem issue | Expanded page notes: gptq desc_act unusable, fp32_router stable `_C`, hisparse/topk/indexer/MACA-floor breaks, stale manual, sampled_topk 40 vs >=73 KiB | page regenerated |
| R3 flashattn P1-1..P1-5 | Shape matrix understated checked-in kernels; `__MACA_ARCH__` called runtime; asymmetric q/v, hdim512, C550 applicability | Enumerated full-kernel dims per arch; compile-time arch wording; documented 192/128-only asymmetric path, dense+split hdim512 no-launch, C550 mapping/setup.py refusal | full-kernel listing; CMake/setup read |
| R3 tileops P0-1 | `73995db7` breaks multi-segment cumsum/cumprod on C500 (32-lane fold vs 64-thread wave) | Added `kernel-reduction-scan` + `pattern-warp-lane-assumption` + `exp-c500-tileops-scan-segments` + derived artifact bundle; marked the variant failed/deprecated | C500 differential transcribed; validator 0/0 |
| R3 tileops P1-1..P1-6 | Staged RMSNorm dead on C500, paired rule mis-fitted, GQA long-context arch narrowed, TileLang pin, tags/chips | Added RMSNorm/paged Known Issues; added 5 `chips: [unknown]` overrides; documented source-commit chips semantics; generator override | validator; pages regenerated |
| R3 new pages P0/P1 | kv-cache listed E5M2 for writers that encode E4M3; stale variant ledger; missing tilelang; duplicate `moe_swiglu_dq` | Removed E5M2 from both reshape writers (kept E4M3 + code note); regenerated ledger (106); added tilelang; kept the MoE variant only and cross-linked | validator; variant ledger |

## NV KernelWiki alignment pass (in progress)

Seven read-only auditors compare this working tree against the local NVIDIA
KernelWiki (`mit-han-lab/KernelWiki` at `b6b4301f15e8`) on architecture, usage,
page style, API pages, source format, framework, and cross-cutting consistency.
Findings are recorded here as they are applied, before the final
code-review and commit.

## NV KernelWiki alignment fixes (7 audits + 2 verifiers)

| Dimension | Finding | Change | Verification |
|---|---|---|---|
| Architecture P0 | `queries/by-chip.md` truncated each chip lane to 80 IDs, hiding all kernel/technique pages | Removed `[:40]`/`[:80]` caps; split each chip lane into "Wiki pages (applicability)" and "Evidence pages (provenance)" | c500 lane 202 entries, c550 136; validate 0/0 |
| Architecture P1 | source-repo pages missing from `by-repo` (slug vs repo_id); experiments not indexable/filterable; C550 product summary had no artifact | Slug→repo_id normalization; `chips_of`/query fall back to scalar `chip`; `maca_version` joins by-sdk; created `artifacts/docs/metax-c550-product-summary` with PROVENANCE and `artifact_dir` | by-repo 23 source-repo links; `--type experiment --chip c500` returns 9; verify-artifacts 8/32/0 |
| Architecture P1 | four reviewed rows contradicted path-derived chips | `chips: [unknown]/[c600u]` overrides for SM89/SM90 and C600-U commits; reviewed-YAML override supported in the generator; provenance semantics documented in `references/schema.md` and `CLAUDE.md` | pages regenerated; by-chip split |
| Usage P1 | MCTlassEx query missed python-api pages; API branch had no stop gate; dead example; no-preferred ladder dead-ended | `--tag mctlass-ex` (6 pages); API stop gate/output contract; `kernel-moe` example; ladder rung 5 hands off to Base/TileLang/mcTriton | usage doc checks; 32 tests |
| Usage P1/P2 | query/grep truncated silently; `get_code --output` hid provenance; false six-variant claim | `showing N of M` on stderr for query/grep; output mode prints commit/file/hash header to stderr; hash mismatch line before exit 3; corrected workflows wording | command checks; new `get_code` test |
| Page style P0 | pattern/technique pages routed evidence through untracked `audit/` files | Replaced with commit source IDs (`e80a8a19`, `38344c5b`, `39511c53`, `f325795`, etc.) | `grep -rn "audit/" wiki/` = 0 |
| Page style P1 | false `reproducibility: snippet` on new pages; pattern bodies lacked remedy tables | Added verbatim anchors to dense/activation/reduction/6 techniques/5 existing pages; added Candidate Techniques tables to all 19 patterns; demoted sketches to "derived" labels | anchors byte-compared to pinned source; validator 0/0 |
| Page style P2 | long thesis titles, H1 drift, tutorial voice, unqualified single-segment claim, unprovenanced kv-cache block | Shortened five titles and matched H1s; added activation lead; qualified scan claims; labeled the kv-cache usage block | page checks |
| Sources P0 | scan experiment presented as direct run while artifact said derived | `notes` + body evidence-mode banner: raw log not preserved, repro.py reconstructed | experiment page + PROVENANCE consistent |
| Sources P1 | experiment command not runnable; manual classification overrides undocumented; commit pages lacked completeness fields | `../TileOPs-Metax` path; "Human-reviewed override" reasons; `changed_files_count` + `changed_paths_complete: true` | command check; 82 pages regenerated |
| Framework P0 | malformed/frontmatter-less pages silently skipped by tools and validator | `check_frontmatter()` fails closed; `--only` cross-refs use the full corpus | mutation-free tree 0/0; `--only wiki/kernels` 0/0 |
| Framework P1 | alias duplicate `flashmla`; space/underscore normalization; `xcore1000` excluded c550 | Removed duplicate; normalized alias keys/terms; `--chip xcore1000` expands to c500+c550 | tag/chip queries |
| API P0 | SDK-labeled line numbers actually from the public commit | Corrected threadblock/multistage/arch/default-gemm locators against installed SDK (e.g. waiters 633-655, MacaSpecialTag 774/1456/2138/2760/3392/4871/5612) | 206 cited lines checked; 0 real mismatches |
| API P1 | device-gemm range/const, layout api_name/signature, unlabeled SDK-only Ex headers, dead NormalScale, fused locator | Fixed template range 169-233, const refs, layout signature, SDK-only notes, NormalScale dead note, `run_w4a16` locator | API page checks; validate 0/0 |
| Cleanup | stale eval/exec artifacts and completed backlog items | Deleted `audit/eval-report.md`, `eval-answers-*`, `eval-results-session.md`, `exec-test-1..6.md`; pruned `fix-backlog.md`; updated `REVIEW-PROTOCOL.md` to three rounds; README counts 93/134/106/82 | `git status`; validate |

### Holistic follow-up (self-containment)

- Removed the last `audit/` citations from the TileOPs scan experiment page,
  its artifact `PROVENANCE.yaml` and `results.txt`; provenance now names the
  pinned child/parent differential and date, so the knowledge layer does not
  depend on an untracked audit report.
- Downgraded `kernel-reduction-scan` hardware validation to `source-reported`
  (the differential is transcribed, raw log not preserved) and labelled the
  table "transcribed differential".
- Fixed stale cross-document claims: README "two rounds" → "three rounds" and
  the artifact tree now lists `docs/`; `REVIEW-PROTOCOL.md` variant count
  43+2; `CLAUDE.md` navigation now points at `references/workflows.md`.

## deep3 line-by-line consumer/vendor audit (2026-12-04)

Re-read every mcTlass-touching file in FlashMLA, flashattn, McFlashInfer,
mcoplib, vLLM-Metax, SGLang and tilelang-metax at their pinned
SHAs, plus all 29 mcTlass-touching commits. 20 reader agents and 12
independent reviewers; no external repository was modified.

Key corrections applied:

- **SDK cute layer**: the installed SDK 3.8.2.6 ships `/opt/maca/include/cute`
  with the same 71 relative paths (sha256: 60/71 identical to FlashMLA, 62/71
  to flashattn and McFlashInfer). The public repo has no `cute/`. Pages that
  called the CuTe layer vendor-only were reframed; new page
  `wiki/api/mctlass-cute-layer.md`.
- **Vendor variants**: V1 FlashMLA (`d4d889`/HEAD `b246af19` except LICENSE),
  V2 flashattn (`3251083` + `b04811c`), V3 McFlashInfer (`4d23f89`); 546
  headers = 475 mctlass + 71 cute. Measured pinned census 504 all-three /
  pairwise 38/42/9; the C1 vendor-add 498/38/6/4 figure is source-reported
  only. `set_slice_3x3` is correct in FlashMLA/flashattn and SDK; McFlashInfer
  and public retain the broken `set_slice3x3` spelling.
- **SGLang**: `mctlass_output_supported` is computed and never read; bias is
  dropped and non-contiguous C is copied. Live `ContinuousGroupedGEMM`,
  `MaskedGroupedGEMM`, `ScaledGEMM` and `FusedMoeGEMM` paths documented;
  dead env knobs identified.
- **Commit attribution**: the W4A16 printf→`TORCH_CHECK` conversion is
  `ef4153a`, not `734ebbb`; ledger totals reconciled to 41/117 commits.
- **flashattn generated surface**: 442 full-kernel TUs / 25,056 explicit
  instantiations; split-KV `num_splits=0` is not a heuristic; xcore1500
  append+rotary Q branch is commented out; hdim512 dropout sign-encoding bug.
- **McFlashInfer**: `cutlass_utils.cuh` includes eight `mctlass/util/*`
  headers absent from the vendored tree; the SDK supplies seven, but
  `packed_stride.hpp` is absent everywhere, so the TU is not compilable at
  the pin.

Validation after edits: `generate-indices.py` twice (11 indices unchanged),
`validate.py --skip-git` 0 errors / 0 warnings, `check-links.py` 975 links /
0 broken, `verify-artifacts.py` 9 bundles / 45 files / 0 errors.
