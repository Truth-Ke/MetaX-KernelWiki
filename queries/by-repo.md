<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By repository

Kernel/technique/source pages that cite a repository variant.

## flashattn — MetaX-MACA/flashattn

- frozen head: `8f279843ce18cb5c1c9e695267e28060d0b6273c` (2.25.2)
- role: FlashAttention-2 MACA port plus LayerNorm, Fused Dense, Fused Softmax, FT Attention
- [`commit-flashattn-3251083f4baa`](../sources/commits/flashattn/3251083f4baa.md) — init
- [`commit-flashattn-b04811c0e4c5`](../sources/commits/flashattn/b04811c0e4c5.md) — Add more functions and refactorings
- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) — source-reported
- [`kernel-flash-attention`](../wiki/kernels/flash-attention.md) — FlashAttention-2 forward and backward on MACA — source-reported
- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA — source-reported
- [`kernel-layernorm`](../wiki/kernels/layernorm.md) — LayerNorm and fused LayerNorm on MACA — source-reported
- [`repo-flashattn-kernel-traits`](../sources/repos/flashattn/kernel-traits.md) — flashattn kernel traits and tile tables
- [`repo-flashattn-kvcache-contract`](../sources/repos/flashattn/kvcache-contract.md) — flashattn kvcache append/write contract, page-size and dtype gates
- [`repo-flashattn-readme`](../sources/repos/flashattn/README.md) — flashattn (MACA) README

## flashmla — MetaX-MACA/FlashMLA

- frozen head: `b246af19465084b1a97d4de480c3ea0c1b356e4c` (main)
- role: DeepSeek MLA decode for MACA with xcore1000/xcore1500 specializations, paged KV cache, MTP
- [`commit-flashmla-2e747f0a42c7`](../sources/commits/flashmla/2e747f0a42c7.md) — Fix: fix large input length offset overflow
- [`commit-flashmla-30f7561775f7`](../sources/commits/flashmla/30f7561775f7.md) — Performance: Add new tile for small bs
- [`commit-flashmla-414a2f3eedeb`](../sources/commits/flashmla/414a2f3eedeb.md) — Initial commit
- [`commit-flashmla-48b347b79493`](../sources/commits/flashmla/48b347b79493.md) — Performance: improve perf by new tile
- [`commit-flashmla-502d48590ade`](../sources/commits/flashmla/502d48590ade.md) — Performance improvement
- [`commit-flashmla-557095a36499`](../sources/commits/flashmla/557095a36499.md) — Update flashMLA implementation on MACA
- [`commit-flashmla-569544b04a7b`](../sources/commits/flashmla/569544b04a7b.md) — Feature：Support flashMLA decoding via flashAttn2(#1) Changes: 1. Implement flashMLA with matrix absorption algorithm via flashAttn2 2. Add golden test on MXMACA platform
- [`commit-flashmla-640115cb881b`](../sources/commits/flashmla/640115cb881b.md) — Support splitKV>1
- [`commit-flashmla-82c9f1bbda34`](../sources/commits/flashmla/82c9f1bbda34.md) — Update flashMLA implementation on MACA
- [`commit-flashmla-d4d889febbf6`](../sources/commits/flashmla/d4d889febbf6.md) — Update flashMLA implementation on MACA (#1)
- [`commit-flashmla-f1999a14b446`](../sources/commits/flashmla/f1999a14b446.md) — 1. Support MTP>1 2. Add full dependency for build and run
- [`kernel-flashmla`](../wiki/kernels/flashmla.md) — FlashMLA and MLA decode on MACA — source-reported
- [`repo-flashmla-kernel-traits`](../sources/repos/flashmla/kernel-traits.md) — FlashMLA kernel traits and xcore specializations
- [`repo-flashmla-kv-cache-contract`](../sources/repos/flashmla/kv-cache-contract.md) — FlashMLA KV-cache contract and FP8 rejection
- [`repo-flashmla-readme`](../sources/repos/flashmla/README.md) — FlashMLA (MACA) README

## gpuBenchmark — MetaX-MACA/gpuBenchmark

- frozen head: `c036397faf50b02173820f4ceba61771c473c181` (main)
- role: Hardware microbenchmarks: compute, memory, op, algorithm; measured on C500
- [`repo-gpubenchmark-readme`](../sources/repos/gpuBenchmark/readme.md) — MetaX gpuBenchmark methodology

## maca-samples — MetaX-MACA/maca-samples

- frozen head: `e6de14cc4d9248768d066a1475450ed7705fd766` (main)
- role: MACA runtime/memory/stream samples; compiled and run on C500 for this wiki
- [`repo-maca-samples-readme`](../sources/repos/maca-samples/readme.md) — MACA samples (compiled/run on C500)

## mcflashinfer — MetaX-MACA/McFlashInfer

- frozen head: `4d23f89fab846c48f40dc096a90fcb2b3ea3e006` (master)
- role: FlashInfer port for MACA: prefill/decode, MLA, paged attention, cascade, FP8 GroupGEMM/BMM, norm, RoPE, sampling, sparse
- [`commit-mcflashinfer-4d23f89fab84`](../sources/commits/mcflashinfer/4d23f89fab84.md) — flashInfer implementation on MACA
- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) — source-reported
- [`kernel-flash-attention`](../wiki/kernels/flash-attention.md) — FlashAttention-2 forward and backward on MACA — source-reported
- [`kernel-flashmla`](../wiki/kernels/flashmla.md) — FlashMLA and MLA decode on MACA — source-reported
- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA — source-reported
- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA — source-reported
- [`kernel-mctlass-integration`](../wiki/kernels/mctlass-integration.md) — mcTlass consumer integration and reachability — source-reported
- [`kernel-paged-attention`](../wiki/kernels/paged-attention.md) — Paged attention (decode and prefill) on MACA — source-reported
- [`kernel-rmsnorm`](../wiki/kernels/rmsnorm.md) — RMSNorm and fused-add RMSNorm on MACA — source-reported
- [`kernel-rope`](../wiki/kernels/rope.md) — Rotary Position Embedding (RoPE) on MACA — source-reported
- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA — inferred
- [`repo-mcflashinfer-paged-kv-contract`](../sources/repos/mcflashinfer/paged-kv-contract.md) — McFlashInfer paged KV append contract and FP8 E4M3/E5M2 support
- [`repo-mcflashinfer-readme`](../sources/repos/mcflashinfer/README.md) — McFlashInfer README

## mcoplib — MetaX-MACA/mcoplib

- frozen head: `39511c53f37e309128284b5fd0097cbe3ee721de` (main)
- role: Flagship operator/kernel library: CUDA-compatible kernels, 197 operator manual pages, tests, benchmarks, C500/C600 optimization guides
- [`commit-mcoplib-04c43a8251a9`](../sources/commits/mcoplib/04c43a8251a9.md) — submit mcoplib opensource codes
- [`commit-mcoplib-2205956f0ae1`](../sources/commits/mcoplib/2205956f0ae1.md) — fixfor undefined sysmbol
- [`commit-mcoplib-33da5d2e5c81`](../sources/commits/mcoplib/33da5d2e5c81.md) — Add fp32_router_gemm
- [`commit-mcoplib-39511c53f37e`](../sources/commits/mcoplib/39511c53f37e.md) — update code
- [`commit-mcoplib-3fbf94c69db8`](../sources/commits/mcoplib/3fbf94c69db8.md) — Add per_token_group_fp8_quant
- [`commit-mcoplib-6bc236b5d939`](../sources/commits/mcoplib/6bc236b5d939.md) — fix for build fail
- [`commit-mcoplib-734ebbb3b382`](../sources/commits/mcoplib/734ebbb3b382.md) — update code for latest
- [`commit-mcoplib-74deb608248c`](../sources/commits/mcoplib/74deb608248c.md) — MC3-11071 fast_topk_transformer_fused算子优化
- [`commit-mcoplib-7b0dd6e0e02b`](../sources/commits/mcoplib/7b0dd6e0e02b.md) — fix fp32_router_gemm
- [`commit-mcoplib-7b6cd3bc4815`](../sources/commits/mcoplib/7b6cd3bc4815.md) — delete op# dir
- [`commit-mcoplib-8aada6c7bfcc`](../sources/commits/mcoplib/8aada6c7bfcc.md) — bugfix for glm moe acc error
- [`commit-mcoplib-93afb19b1ea5`](../sources/commits/mcoplib/93afb19b1ea5.md) — update code for mcoplib main
- [`commit-mcoplib-a34a77e1441a`](../sources/commits/mcoplib/a34a77e1441a.md) — mxbench changes
- [`commit-mcoplib-b239d1ad3bcd`](../sources/commits/mcoplib/b239d1ad3bcd.md) — fixfor lora moe model error
- [`commit-mcoplib-bb5fab97837e`](../sources/commits/mcoplib/bb5fab97837e.md) — bugfix for infer qwen3 model acc anormly and rms_norm  support uncontinguous input
- [`commit-mcoplib-c41be95f5d95`](../sources/commits/mcoplib/c41be95f5d95.md) — feature for vllm0.12.0
- [`commit-mcoplib-d63f1b4d27c5`](../sources/commits/mcoplib/d63f1b4d27c5.md) — Update fused_mla_impl.cuh fix for fused_mla_absorb_rotary_emb acc err
- [`commit-mcoplib-d664aeb3731e`](../sources/commits/mcoplib/d664aeb3731e.md) — bugfix for fused_mla_absorb_rotary_emb op acc err
- [`commit-mcoplib-e80a8a19ca1d`](../sources/commits/mcoplib/e80a8a19ca1d.md) — fix(moe):improve prefix synchronization in moe_align_kernel, avoiding unexpectable expert_ids to be passed to moe gemm kernel
- [`commit-mcoplib-e88184bdd9a4`](../sources/commits/mcoplib/e88184bdd9a4.md) — add op dump support
- [`commit-mcoplib-ee45feb45fa8`](../sources/commits/mcoplib/ee45feb45fa8.md) — update topk_softmax optimize
- [`commit-mcoplib-ee58aea5a032`](../sources/commits/mcoplib/ee58aea5a032.md) — update code for mcoplib main
- [`commit-mcoplib-f03ec0122fa7`](../sources/commits/mcoplib/f03ec0122fa7.md) — bigfix for gptq_gemm acc error
- [`commit-mcoplib-f325795aac1e`](../sources/commits/mcoplib/f325795aac1e.md) — update the newest mcoplib code
- [`commit-mcoplib-ffedb5c11a1c`](../sources/commits/mcoplib/ffedb5c11a1c.md) — bugfix for kernel trap topk op
- [`doc-mcoplib-dsv3-dense-gemms`](../sources/docs/mcoplib-dsv3-dense-gemms.md) — mcoplib dsv3 dense BF16 GEMMs (fused-A and router)
- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) — source-reported
- [`kernel-elementwise`](../wiki/kernels/elementwise.md) — Streaming elementwise ops: add, bias add and dropout — source-reported
- [`kernel-flashmla`](../wiki/kernels/flashmla.md) — FlashMLA and MLA decode on MACA — source-reported
- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA — source-reported
- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA — source-reported
- [`kernel-layernorm`](../wiki/kernels/layernorm.md) — LayerNorm and fused LayerNorm on MACA — source-reported
- [`kernel-linear-attention`](../wiki/kernels/linear-attention.md) — Linear attention (DeltaNet, GDN, KDA, GLA) on MACA — source-reported
- [`kernel-mctlass-integration`](../wiki/kernels/mctlass-integration.md) — mcTlass consumer integration and reachability — source-reported
- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA — source-reported
- [`kernel-paged-attention`](../wiki/kernels/paged-attention.md) — Paged attention (decode and prefill) on MACA — source-reported
- [`kernel-quantization`](../wiki/kernels/quantization.md) — Quantization and low-precision GEMM on MACA — source-reported
- [`kernel-rmsnorm`](../wiki/kernels/rmsnorm.md) — RMSNorm and fused-add RMSNorm on MACA — source-reported
- [`kernel-rope`](../wiki/kernels/rope.md) — Rotary Position Embedding (RoPE) on MACA — source-reported
- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA — inferred
- [`repo-mcoplib-kv-cache-contract`](../sources/repos/mcoplib/kv-cache-contract.md) — mcoplib KV-cache write, reshape, quant and dequant contracts
- [`repo-mcoplib-readme`](../sources/repos/mcoplib/README.md) — mcoplib README

## mctlass — MetaX-MACA/mcTlass

- frozen head: `3d125cdd2ae265d6f76c5f5ac3d2cadcd2bfb47d` (2.20.2)
- role: Header-only CUTLASS-style template library for MACA (GEMM, Conv, Reduction, Transform, Epilogue)
- [`commit-mctlass-3d125cdd2ae2`](../sources/commits/mctlass/3d125cdd2ae2.md) — init
- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) — source-reported
- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA — source-reported
- [`repo-mctlass-readme-mx`](../sources/repos/mctlass/README_MX.md) — mcTlass README_MX (public snapshot)

## mctriton — MetaX-MACA/mcTriton

- frozen head: `eb5e9b9a7c1f3ef644dca91aafadc961a46f3615` (3.6)
- role: Primary mcTriton research line (MACA backend, TTIR/TTGIR/LLVM lowering, autotune)
- no wiki pages cite this repository yet

## mctriton-3-0 — MetaX-MACA/mcTriton

- frozen head: `7dd407c26568fceaca44cb894138e5202d369805` (3.0)
- role: mcTriton comparison line; branch date is newer than 3.6 but version is older
- [`repo-mctriton-maca-backend`](../sources/repos/mctriton/maca-backend.md) — mcTriton 3.6 MACA backend

## op_optimization — MetaX-MACA/op_optimization

- frozen head: `67875de0d2f159f7380ad6471a34bf8c6551a8f1` (master)
- role: Historical TileLang build/race-test notes (MACA 3.5.3.20); documentation source only
- [`repo-op-optimization-tilelang-build`](../sources/repos/op_optimization/tilelang-build.md) — op_optimization TileLang build notes (historical)

## sglang — MetaX-MACA/sglang

- frozen head: `5e6ce8f91a491df888b9fe07d4339f534c1bfd5e` (release/v0.5.22-cr1)
- role: Serving framework: mctlassEx/cutlass kernel references in MoE, quantized linear and DeepGEMM wrappers; consumer evidence only
- [`repo-sglang-mctlass`](../sources/repos/sglang/README.md) — SGLang mcTlassEx consumer surface

## tilekernels-metax — MetaX-MACA/TileKernels-Metax

- frozen head: `0266ab740980de7dc03a828b8259cd73d100c2eb` (dev)
- role: Small TileLang kernel library: MoE gating/routing, FP8/FP4 quantization, transpose, Engram, mHC; NVIDIA-oriented upstream, MACA evidence pending
- [`commit-tilekernels-metax-0266ab740980`](../sources/commits/tilekernels-metax/0266ab740980.md) — [MetaXGPU][mhc] Optimize kernels in Mhc. (#13)
- [`commit-tilekernels-metax-6de5ba78ca3c`](../sources/commits/tilekernels-metax/6de5ba78ca3c.md) — [MetaXGPU][test] fix precision issue in swiglu_forward_and_per_token_cast_kernel.py (#3)
- [`commit-tilekernels-metax-732867290a58`](../sources/commits/tilekernels-metax/732867290a58.md) — Initialize dev branch for MetaX-MACA
- [`commit-tilekernels-metax-79461d72d6f9`](../sources/commits/tilekernels-metax/79461d72d6f9.md) — Initial commit
- [`commit-tilekernels-metax-f689bfb2062e`](../sources/commits/tilekernels-metax/f689bfb2062e.md) — add MetaX copyright headers to changed files
- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA — source-reported
- [`repo-tilekernels-readme`](../sources/repos/tilekernels-metax/README.md) — TileKernels-Metax README

## tilelang-metax — tile-ai/tilelang-metax

- frozen head: `d0232872e3c748f99ef81cd64200a5bcdb55955a` (dev)
- role: TileLang MACA backend, language intrinsics, GEMM templates, examples and agent skills
- [`repo-tilelang-metax-maca-backend`](../sources/repos/tilelang-metax/maca-backend.md) — TileLang-Metax MACA backend

## tileops-metax — MetaX-MACA/TileOPs-Metax

- frozen head: `916221870e092fff9c2219ef7d15f2e52299e141` (dev)
- role: Spec-driven TileLang LLM operator library with workloads, references, tests and benchmarks
- [`commit-tileops-metax-0573b75667c1`](../sources/commits/tileops-metax/0573b75667c1.md) — [Perf][foundry][GEMM] Fill one wave with a native-width tile for two-tile small-M NT GEMMs (#2834)
- [`commit-tileops-metax-0c447818aed0`](../sources/commits/tileops-metax/0c447818aed0.md) — [Perf][foundry][Attention] Split the keys of few-tile D128 dense calls and exponentiate only the needed half of the diagonal tile (#2777)
- [`commit-tileops-metax-1301da692d7b`](../sources/commits/tileops-metax/1301da692d7b.md) — [Perf][GEMM] Read less DRAM at the power cap: one raster group for q-b, fewest CTAs on uniform coop2 grids (#2794)
- [`commit-tileops-metax-14d9def311c0`](../sources/commits/tileops-metax/14d9def311c0.md) — [Perf][GEMM] Run TN/TT/NN on a transposed persistent kernel with mixed tile widths (#2789)
- [`commit-tileops-metax-1539e91bfa0a`](../sources/commits/tileops-metax/1539e91bfa0a.md) — [Fix] Respect the key tile constraint in FP32 GLA decode selection (#2795)
- [`commit-tileops-metax-19fca3e37819`](../sources/commits/tileops-metax/19fca3e37819.md) — [Perf][foundry][Elementwise] Run 16-bit SiLU without the IEEE divide and at four elements a thread (#2809)
- [`commit-tileops-metax-1c7fd8178ee5`](../sources/commits/tileops-metax/1c7fd8178ee5.md) — [Fix] Initialize variance merge from the first partial (#2821)
- [`commit-tileops-metax-258d1e8a1c05`](../sources/commits/tileops-metax/258d1e8a1c05.md) — [Perf][foundry][Elementwise] Divide 16-bit Sigmoid and SiLUAndMul without the range-checked divide (#2814)
- [`commit-tileops-metax-294267db590b`](../sources/commits/tileops-metax/294267db590b.md) — [Maintain] Merge branch main of https://github.com/tile-ai/TileOPs into dev
- [`commit-tileops-metax-2a66fbddef51`](../sources/commits/tileops-metax/2a66fbddef51.md) — [Perf][foundry][Attention] Overlap the WS decode softmax with its matrix products where a CTA streams alone (#2817)
- [`commit-tileops-metax-2db7f883a36a`](../sources/commits/tileops-metax/2db7f883a36a.md) — [Perf][foundry][Attention] Run the D128 persistent dense forward per thread and write its log-sum-exp (#2774)
- [`commit-tileops-metax-364cb2a63949`](../sources/commits/tileops-metax/364cb2a63949.md) — [Perf][foundry][Reduction] Hold eight vectors a thread in block-per-row ArgMax/ArgMin (#2828)
- [`commit-tileops-metax-38344c5b8f25`](../sources/commits/tileops-metax/38344c5b8f25.md) — [Perf][GDN] Stage complete chunks in the narrow prefill scan (#2786)
- [`commit-tileops-metax-3979278e2da6`](../sources/commits/tileops-metax/3979278e2da6.md) — [Fix] Preserve NaNs in extrema reductions (#2787)
- [`commit-tileops-metax-3d34a1b95d78`](../sources/commits/tileops-metax/3d34a1b95d78.md) — [Perf][foundry][Attention] Serve paged MHA decode at every head dim a block's shared memory holds (#2807)
- [`commit-tileops-metax-4062bf9d43a1`](../sources/commits/tileops-metax/4062bf9d43a1.md) — [Fix][Elementwise] Tune where and masked_fill, whose uint8 selector tuned mode refused (#2782)
- [`commit-tileops-metax-45026fddc675`](../sources/commits/tileops-metax/45026fddc675.md) — [Perf][foundry][Reduction] Scan few long rows as seeded segments in two launches (#2790)
- [`commit-tileops-metax-4df32b284f46`](../sources/commits/tileops-metax/4df32b284f46.md) — [Fix][GemmFwdop] Correct MACA small-batch dispatch on C600-U (#157)
- [`commit-tileops-metax-4ea4bdd0c39a`](../sources/commits/tileops-metax/4ea4bdd0c39a.md) — [Perf][foundry][Attention] Score the first warpgroup's causal diagonal tile at 64 keys in the D128 dense program (#2783)
- [`commit-tileops-metax-5191c0945522`](../sources/commits/tileops-metax/5191c0945522.md) — [Perf][GEMM] Rank W4A16 tiles by one refitted cost and stage each split's own metadata (#2825)
- [`commit-tileops-metax-53fd52a1bf1f`](../sources/commits/tileops-metax/53fd52a1bf1f.md) — [Perf][foundry][Kernels] Read read-once operands with the default cache policy (#2820)
- [`commit-tileops-metax-57ca009f5131`](../sources/commits/tileops-metax/57ca009f5131.md) — [Perf][foundry][Attention] Scan unmasked key tiles apart from the masked tail in the packed varlen program (#2831)
- [`commit-tileops-metax-5bb758c5b874`](../sources/commits/tileops-metax/5bb758c5b874.md) — [Perf][Elementwise] Carry an 8-byte operand one vector a thread on long launches (#2813)
- [`commit-tileops-metax-60437414d718`](../sources/commits/tileops-metax/60437414d718.md) — [Perf][foundry][Attention] Choose GQADenseFwdOp's decode and prefill programs by one measured rule (#2808)
- [`commit-tileops-metax-68b622f1d200`](../sources/commits/tileops-metax/68b622f1d200.md) — [Fix][Roofline] Charge attention, grouped-GEMM and NSA inputs at what each call reads (#2830)
- [`commit-tileops-metax-73995db72b31`](../sources/commits/tileops-metax/73995db72b31.md) — [Perf][foundry][Reduction] Scan few long cumprod rows as seeded segments (#2798)
- [`commit-tileops-metax-816fc7866f1b`](../sources/commits/tileops-metax/816fc7866f1b.md) — [Perf][Reduction] Cache fixed kernel layouts (#2835)
- [`commit-tileops-metax-9009944984dd`](../sources/commits/tileops-metax/9009944984dd.md) — [Fix] Use valid row tiles for parallel cumulative sums (#2788)
- [`commit-tileops-metax-955cdbc1adf5`](../sources/commits/tileops-metax/955cdbc1adf5.md) — [Fix][Kernels] Key every compiled program by the target it was built for (#2802)
- [`commit-tileops-metax-987134ed35cf`](../sources/commits/tileops-metax/987134ed35cf.md) — [Fix][Norm] Take fused add layer norm and instance norm statistics less a row element (#2811)
- [`commit-tileops-metax-a59b027fc0df`](../sources/commits/tileops-metax/a59b027fc0df.md) — [Perf] Split sparse long GDN prefill scans (#2779)
- [`commit-tileops-metax-b1893f68ba43`](../sources/commits/tileops-metax/b1893f68ba43.md) — [Perf][foundry][Elementwise] Read broadcast operands of lerp, where, clamp and masked_fill in place (#2832)
- [`commit-tileops-metax-b31098e98b95`](../sources/commits/tileops-metax/b31098e98b95.md) — [Fix] Align MACA kernel dispatch with manifests (#174)
- [`commit-tileops-metax-ca35eb6dedd7`](../sources/commits/tileops-metax/ca35eb6dedd7.md) — [Perf][Ops] Decide call-tensor staging in the plan, keyed by each tensor's alignment (#2778)
- [`commit-tileops-metax-cc89c53c7b3f`](../sources/commits/tileops-metax/cc89c53c7b3f.md) — [Perf][GEMM] Calibrate the GEMM selector off the manifest on busy time and run coop2 on TN/TT (#2784)
- [`commit-tileops-metax-d904ef1b88fc`](../sources/commits/tileops-metax/d904ef1b88fc.md) — [Fix][Attention] Drop the paged decode kernel from GQAPagedFwdOp and cap paged MHA decode at head dims that build (#2797)
- [`commit-tileops-metax-e050efb18edc`](../sources/commits/tileops-metax/e050efb18edc.md) — [Perf][foundry][Elementwise] Run unary launches held in L2 as one wave when the body is a few single instructions (#2829)
- [`commit-tileops-metax-e612dd0c87d6`](../sources/commits/tileops-metax/e612dd0c87d6.md) — [Perf][foundry][Reduction] Propagate extrema NaNs with max.NaN instead of integer keys (#2792)
- [`commit-tileops-metax-e923f5d5f550`](../sources/commits/tileops-metax/e923f5d5f550.md) — [Perf][foundry][GEMM] Run the coop2 producer in one warp and offer 192-wide transposed tiles (#2806)
- [`commit-tileops-metax-f4b5d3e1e566`](../sources/commits/tileops-metax/f4b5d3e1e566.md) — [Perf][foundry][Attention] Pack short varlen requests by KV group and split scarce long scans in one launch (#2819)
- [`commit-tileops-metax-f7714d8bc1d4`](../sources/commits/tileops-metax/f7714d8bc1d4.md) — [Perf][foundry][GEMM] Run a partial one-wave W4A8 prefill grid one tile per CTA (#2805)
- [`commit-tileops-metax-f7e03a759435`](../sources/commits/tileops-metax/f7e03a759435.md) — [Fix] Keep MoE tuning shape construction inside the JIT builder (#2776)
- [`commit-tileops-metax-fc9964337093`](../sources/commits/tileops-metax/fc9964337093.md) — [Perf][foundry][MoE] Gather pre-permute rows by token and ping-pong routed groups past one tile (#2815)
- [`doc-tileops-dense-gemm-maca`](../sources/docs/tileops-dense-gemm-maca.md) — TileOPs-Metax dense GEMM paths and MACA selection
- [`kernel-activation`](../wiki/kernels/activation.md) — Gated activations (SiLU/SwiGLU/GELU) — source-reported
- [`kernel-dense-gemm`](../wiki/kernels/dense-gemm.md) — Dense GEMM (BF16/FP8) — source-reported
- [`kernel-elementwise`](../wiki/kernels/elementwise.md) — Streaming elementwise ops: add, bias add and dropout — source-reported
- [`kernel-grouped-gemm`](../wiki/kernels/grouped-gemm.md) — Grouped GEMM and masked grouped GEMM on MACA — source-reported
- [`kernel-kv-cache`](../wiki/kernels/kv-cache.md) — KV-cache write, reshape and FP8 layout on MACA — source-reported
- [`kernel-layernorm`](../wiki/kernels/layernorm.md) — LayerNorm and fused LayerNorm on MACA — source-reported
- [`kernel-linear-attention`](../wiki/kernels/linear-attention.md) — Linear attention (DeltaNet, GDN, KDA, GLA) on MACA — source-reported
- [`kernel-moe`](../wiki/kernels/moe.md) — MoE gating, routing, activation and expert GEMM on MACA — source-reported
- [`kernel-paged-attention`](../wiki/kernels/paged-attention.md) — Paged attention (decode and prefill) on MACA — source-reported
- [`kernel-quantization`](../wiki/kernels/quantization.md) — Quantization and low-precision GEMM on MACA — source-reported
- [`kernel-reduction-scan`](../wiki/kernels/reduction-scan.md) — Cumulative scan (cumsum/cumprod) on TileOPs-MACA — source-reported
- [`kernel-rmsnorm`](../wiki/kernels/rmsnorm.md) — RMSNorm and fused-add RMSNorm on MACA — source-reported
- [`kernel-rope`](../wiki/kernels/rope.md) — Rotary Position Embedding (RoPE) on MACA — source-reported
- [`kernel-sampling`](../wiki/kernels/sampling.md) — Sampling and top-k selection on MACA — inferred
- [`repo-tileops-paged-kv-contract`](../sources/repos/tileops-metax/paged-kv-contract.md) — TileOPs paged KV read and write contracts (E4M3 only)
- [`repo-tileops-readme`](../sources/repos/tileops-metax/README.md) — TileOPs-Metax README

## vllm-metax — MetaX-MACA/vLLM-metax

- frozen head: `02de88f4cbfa8904c411b3835b37b363afebe405` (master)
- role: Consumer evidence only: mctlassEx Python API, fused MoE, HC prenorm and quantized linear dispatch
- [`repo-vllm-metax-fused-moe-utils`](../sources/repos/vllm-metax/fused-moe-utils.md) — vLLM-MetaX fused MoE and mctlassEx dispatch
- [`repo-vllm-metax-hc-prenorm`](../sources/repos/vllm-metax/hc-prenorm.md) — vLLM-MetaX HC prenorm GEMM (TileLang/mctlassEx)
- [`repo-vllm-metax-python-api-ops`](../sources/repos/vllm-metax/python-api-ops.md) — vLLM-MetaX mctlassEx Python API integration
- [`repo-vllm-metax-release-notes`](../sources/repos/vllm-metax/release-notes.md) — vLLM-MetaX release notes (MCTlassEx/MCTlass features)
