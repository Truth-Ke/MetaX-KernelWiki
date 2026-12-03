# Worked Query Patterns

## 1. Choose an implementation for W4A16 fused MoE

```bash
python3 scripts/query.py "W4A16 fused MoE" --chip c500 --dtype bf16
python3 scripts/query.py --type api --tag w4a16
python3 scripts/get_page.py kernel-moe --follow-sources
```

Expect: `kernel-moe` first (8 variants: 4 `supported`, 4 `experimental`, none
preferred) and `api-mctlass-ex-fused-moe` second from the free-text query. The
API query returns `api-mctlass-ex-fused-moe` first, with BF16 activation,
block-scale layout, group_size and expert-ID constraints, then
`api-mctlass-ex-scaled-gemm` for the W4A16 ScaledGEMM path. The API is the
reuse-first candidate; the kernel page carries the alternative TileLang and
Triton variants with their verification status.

## 2. Find an mcTlassEx API by symbol

```bash
python3 scripts/query.py "MacaDefaultMaskedGroupedGemm" --type api
python3 scripts/get_page.py api-mctlass-ex-masked-grouped-gemm --follow-sources
```

Then read the header at the pinned SDK manifest and the consumer example:

```bash
python3 scripts/get_code.py --repo mcoplib --commit 39511c53f37e309128284b5fd0097cbe3ee721de \
  --path op/sglang/include/gemm_tn_configure.h
```

## 3. Compare FlashAttention variants across repos

```bash
python3 scripts/query.py "flash attention prefill" --type kernel --chip c500
python3 scripts/get_page.py kernel-flash-attention --follow-sources
python3 scripts/get_code.py --kernel kernel-flash-attention --list-variants
```

Report each variant's repository, commit, path, MACA evidence
(`__MACA_ARCH__`, xcore1000/1500), test and benchmark status separately.

## 4. Diagnose a slow small-shape GEMM

```bash
python3 scripts/query.py --symptom slow-small-shape
python3 scripts/query.py --symptom wave-tail --chip c500
python3 scripts/get_page.py pattern-wave-tail
```

Follow `candidate_techniques` to technique pages, then to kernels that use
them. Do not optimize before reading the pattern's confirmed vs possible
causes.

## 5. Check a C550 claim's evidence level

```bash
python3 scripts/query.py "wave size" --chip c550
python3 scripts/get_page.py hw-c550
```

C550 is C500-class (same XCORE 1.0). A value labeled `family-inherited` or
`inferred` with `verification: pending` is a starting assumption, not a C550
measurement; state that evidence level and do not present it as a measured
C550 limit. The product-level differences (form factor, 280 TFLOPS FP16/BF16,
560 TOPS INT8, 1600-1800 GB/s HBM class, 450 W/250 W, 896 GB/s interconnect)
are in `doc-metax-c550-product-summary`.

## 6. Find the exact code behind a wiki claim

```bash
python3 scripts/get_page.py kernel-rmsnorm --follow-sources
python3 scripts/get_code.py --kernel kernel-rmsnorm --variant <id> --lines 1:120
```

The output includes commit URL and pinned file URL. Cite both.

## 7. Trace a commit's evolution

```bash
python3 scripts/grep_wiki.py "moe_align" --only sources
python3 scripts/get_page.py commit-mcoplib-<sha> --follow-sources
```

If the source page does not exist, query the ledger:

```bash
rg '"sha": "<sha>"' candidates/commit-ledgers/mcoplib.jsonl
```

## 8. Check SDK/version sensitivity

```bash
python3 scripts/query.py --type api --sdk 3.8.2.6
python3 scripts/get_page.py lang-mctlass --follow-sources
```

Read `sdk_versions` / `sdk_range` and `version_sensitive` before recommending
an API. Public 3.10.x is a separate evidence line.
