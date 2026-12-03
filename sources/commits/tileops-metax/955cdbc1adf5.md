---
id: commit-tileops-metax-955cdbc1adf5
repo: tileops-metax
sha: 955cdbc1adf51f030a2d870b8621426a3aae1aae
parents: ["f7714d8bc1d4e711deaec49f55382ba3da938305"]
branch: "dev"
date: '2026-11-01T19:31:26'
title: "[Fix][Kernels] Key every compiled program by the target it was built for (#2802)"
url: https://github.com/MetaX-MACA/TileOPs-Metax/commit/955cdbc1adf51f030a2d870b8621426a3aae1aae
source_category: upstream-code
chips: [c500]
chips_disposition: family
chips_evidence: ["repo-family: tileops-metax"]
tags: ["maca", "debugging"]
classification: ["correctness-fix"]
inclusion_reason: "kernel-related: correctness-fix"
notes: "As committed, target-keying covers non-MACA targets. The is_maca -> Target(\"maca\") branch and streaming_load_maca.h enter in merge 294267db590b1a459c769555707e29efa6a94d50 (included separately)."
notes_source: "candidates/reviewed/tileops-metax.yaml"
notes_mode: reviewed
body_contract: derived
changed_paths: [".pre-commit-config.yaml", "docs/code-style.md", "docs/design/ops-design.md", "docs/design/testing.md", "scripts/lint/device_api_lint.py", "scripts/lint/tilelang_idioms_lint.py", "src/tileops/_kernels/attention/dsa/decode.py", "src/tileops/_kernels/attention/dsa/decode_ws.py", "src/tileops/_kernels/attention/dsa/paged.py", "src/tileops/_kernels/attention/dsa/paged_mma.py", "src/tileops/_kernels/attention/fp8_lightning_indexer.py", "src/tileops/_kernels/attention/gqa/bwd.py", "src/tileops/_kernels/attention/gqa/bwd_ws.py", "src/tileops/_kernels/attention/gqa/decode.py", "src/tileops/_kernels/attention/gqa/decode_bs1.py", "src/tileops/_kernels/attention/gqa/decode_fp8.py", "src/tileops/_kernels/attention/gqa/decode_ws.py", "src/tileops/_kernels/attention/gqa/dense.py", "src/tileops/_kernels/attention/gqa/dense_fp8.py", "src/tileops/_kernels/attention/gqa/paged.py", "src/tileops/_kernels/attention/gqa/paged_decode.py", "src/tileops/_kernels/attention/gqa/paged_decode_bs1.py", "src/tileops/_kernels/attention/gqa/paged_fp8_decode.py", "src/tileops/_kernels/attention/gqa/paged_fp8_ws.py", "src/tileops/_kernels/attention/gqa/paged_rope_prepare.py", "src/tileops/_kernels/attention/gqa/paged_ws.py", "src/tileops/_kernels/attention/gqa/prefill_varlen.py", "src/tileops/_kernels/attention/gqa/prefill_varlen_ws.py", "src/tileops/_kernels/attention/gqa/sliding_window_varlen.py", "src/tileops/_kernels/attention/gqa/varlen_fp8.py", "src/tileops/_kernels/attention/merge_states.py", "src/tileops/_kernels/attention/mha/decode_paged_ws.py", "src/tileops/_kernels/attention/mla/bwd.py", "src/tileops/_kernels/attention/mla/bwd_ws.py", "src/tileops/_kernels/attention/mla/decode.py", "src/tileops/_kernels/attention/mla/paged.py", "src/tileops/_kernels/attention/mla/prefill_varlen.py", "src/tileops/_kernels/attention/mla/prefill_varlen_ws.py", "src/tileops/_kernels/attention/mla/seesaw.py", "src/tileops/_kernels/attention/mla_cache_write.py", "src/tileops/_kernels/attention/nsa/compressed_varlen.py", "src/tileops/_kernels/attention/nsa/topk_varlen.py", "src/tileops/_kernels/attention/nsa/varlen.py", "src/tileops/_kernels/attention/paged_cache_gather.py", "src/tileops/_kernels/attention/paged_cache_write.py", "src/tileops/_kernels/attention/topk_select.py", "src/tileops/_kernels/attention/varlen_rope.py", "src/tileops/_kernels/autotune.py", "src/tileops/_kernels/build_target.py", "src/tileops/_kernels/convolution/conv1d.py", "src/tileops/_kernels/convolution/conv2d.py", "src/tileops/_kernels/convolution/conv3d.py", "src/tileops/_kernels/elementwise/_builders.py", "src/tileops/_kernels/elementwise/activations.py", "src/tileops/_kernels/elementwise/alibi.py", "src/tileops/_kernels/elementwise/arithmetic.py", "src/tileops/_kernels/elementwise/clamp.py", "src/tileops/_kernels/elementwise/dropout.py", "src/tileops/_kernels/elementwise/masked_fill.py", "src/tileops/_kernels/elementwise/prelu.py", "src/tileops/_kernels/elementwise/sinusoidal.py", "src/tileops/_kernels/elementwise/where.py", "src/tileops/_kernels/fft.py", "src/tileops/_kernels/gemm/bmm.py", "src/tileops/_kernels/gemm/dense.py", "src/tileops/_kernels/gemm/fp8_1d2d.py", "src/tileops/_kernels/gemm/fp8_swap_ab.py", "src/tileops/_kernels/gemm/grouped/general.py", "src/tileops/_kernels/gemm/heuristics.py", "src/tileops/_kernels/gemm/int8_w8a8.py", "src/tileops/_kernels/gemm/persistent/heuristics.py", "src/tileops/_kernels/gemm/persistent/template.py", "src/tileops/_kernels/gemm/w4a16.py", "src/tileops/_kernels/gemm/w4a16_repack.py", "src/tileops/_kernels/gemm/w4a8_decode.py", "src/tileops/_kernels/gemm/w4a8_prefill.py", "src/tileops/_kernels/gemm/w4a8_repack.py", "src/tileops/_kernels/kernel_base.py", "src/tileops/_kernels/linear_attention/delta_decode.py", "src/tileops/_kernels/linear_attention/deltanet/chunk_bwd.py", "src/tileops/_kernels/linear_attention/deltanet/chunk_fwd.py", "src/tileops/_kernels/linear_attention/deltanet/compute_w_u_bwd.py", "src/tileops/_kernels/linear_attention/deltanet/dense_prefill.py", "src/tileops/_kernels/linear_attention/deltanet/fused_prepare_compute_w_u.py", "src/tileops/_kernels/linear_attention/deltanet/partition_scan.py", "src/tileops/_kernels/linear_attention/deltanet/prefill_forward.py", "src/tileops/_kernels/linear_attention/deltanet/prefill_prepare.py", "src/tileops/_kernels/linear_attention/deltanet/recurrent.py", "src/tileops/_kernels/linear_attention/gdn/prefill.py", "src/tileops/_kernels/linear_attention/gdn/prefill_forward.py", "src/tileops/_kernels/linear_attention/gdn/prefill_fused.py", "src/tileops/_kernels/linear_attention/gdn/prefill_prepare.py", "src/tileops/_kernels/linear_attention/gla/chunk_bwd.py", "src/tileops/_kernels/linear_attention/gla/chunk_fwd.py", "src/tileops/_kernels/linear_attention/gla/dense_decode.py", "src/tileops/_kernels/linear_attention/gla/dense_prefill_partitioned.py", "src/tileops/_kernels/linear_attention/gla/dense_prefill_subchunk.py", "src/tileops/_kernels/linear_attention/gla/recurrent.py", "src/tileops/_kernels/linear_attention/gla/varlen_prefill.py", "src/tileops/_kernels/linear_attention/gla/varlen_prefill_partitioned.py", "src/tileops/_kernels/linear_attention/kda/chunk_programs.py", "src/tileops/_kernels/linear_attention/kda/decode_program.py", "src/tileops/_kernels/linear_attention/kda/fused_program.py", "src/tileops/_kernels/linear_attention/kda/prepare_split.py", "src/tileops/_kernels/mamba/causal_conv1d.py", "src/tileops/_kernels/mamba/selective_scan.py", "src/tileops/_kernels/mamba/ssd_chunk_coupling.py", "src/tileops/_kernels/mamba/ssd_chunk_cumsum.py", "src/tileops/_kernels/mamba/ssd_chunk_scan.py", "src/tileops/_kernels/mamba/ssd_chunk_state.py", "src/tileops/_kernels/mamba/ssd_recurrent.py", "src/tileops/_kernels/mamba/ssd_state_passing.py", "src/tileops/_kernels/moe/fused_topk.py", "src/tileops/_kernels/moe/indexed_expert_gemm.py", "src/tileops/_kernels/moe/moe_grouped_gemm.py", "src/tileops/_kernels/moe/moe_grouped_gemm_fp8.py", "src/tileops/_kernels/moe/moe_grouped_gemm_fp8_mma.py", "src/tileops/_kernels/moe/permute_align.py", "src/tileops/_kernels/moe/shared_expert_mlp.py", "src/tileops/_kernels/moe/unpermute.py", "src/tileops/_kernels/norm/ada_layer_norm.py", "src/tileops/_kernels/norm/batch_norm.py", "src/tileops/_kernels/norm/fused_add_norm.py", "src/tileops/_kernels/norm/fused_add_rms_norm_quant.py", "src/tileops/_kernels/norm/fused_qk_norm_rope.py", "src/tileops/_kernels/norm/group_norm.py", "src/tileops/_kernels/norm/group_norm_split.py", "src/tileops/_kernels/norm/instance_norm.py", "src/tileops/_kernels/norm/layer_norm.py", "src/tileops/_kernels/norm/layer_norm_warp_row.py", "src/tileops/_kernels/norm/rms_norm.py", "src/tileops/_kernels/norm/rms_norm_on_chip.py", "src/tileops/_kernels/norm/rms_norm_streaming.py", "src/tileops/_kernels/pool/adaptive_avg_pool2d.py", "src/tileops/_kernels/pool/adaptive_max_pool2d.py", "src/tileops/_kernels/pool/avg_pool1d.py", "src/tileops/_kernels/pool/avg_pool1d_register.py", "src/tileops/_kernels/pool/avg_pool2d.py", "src/tileops/_kernels/pool/avg_pool2d_register.py", "src/tileops/_kernels/pool/avg_pool3d.py", "src/tileops/_kernels/pool/max_pool1d.py", "src/tileops/_kernels/pool/max_pool2d.py", "src/tileops/_kernels/pool/max_pool2d_register.py", "src/tileops/_kernels/pool/max_pool3d.py", "src/tileops/_kernels/pool/mean_pooling.py", "src/tileops/_kernels/quantization/fp8_quant.py", "src/tileops/_kernels/quantization/fp8_quant_per_block.py", "src/tileops/_kernels/quantization/int4_quant_per_group.py", "src/tileops/_kernels/quantization/int8_dequant.py", "src/tileops/_kernels/quantization/int8_quant_per_block.py", "src/tileops/_kernels/quantization/int8_quant_per_channel.py", "src/tileops/_kernels/quantization/int8_quant_per_tensor.py", "src/tileops/_kernels/reduction/_primitives.py", "src/tileops/_kernels/reduction/_split_softmax.py", "src/tileops/_kernels/reduction/argreduce.py", "src/tileops/_kernels/reduction/cumulative.py", "src/tileops/_kernels/reduction/logical_reduce.py", "src/tileops/_kernels/reduction/logsumexp.py", "src/tileops/_kernels/reduction/reduce.py", "src/tileops/_kernels/reduction/softmax.py", "src/tileops/_kernels/reduction/softmax_on_chip.py", "src/tileops/_kernels/reduction/softmax_warp_rows.py", "src/tileops/_kernels/reduction/vector_norm.py", "src/tileops/_kernels/rope.py", "src/tileops/_kernels/sampling/chain_speculative_sampling.py", "src/tileops/_kernels/sampling/min_p_mask.py", "src/tileops/_kernels/sampling/sampling_from_probs.py", "src/tileops/_kernels/sampling/top_k_mask.py", "src/tileops/_kernels/sampling/top_k_top_p_mask.py", "src/tileops/_kernels/sampling/top_p_mask.py", "src/tileops/_kernels/sequence_modeling/engram/decode.py", "src/tileops/_kernels/sequence_modeling/engram/gate_conv_bwd.py", "src/tileops/_kernels/sequence_modeling/engram/gate_conv_fwd.py", "src/tileops/_kernels/sequence_modeling/mhc/post.py", "src/tileops/_kernels/sequence_modeling/mhc/pre.py", "src/tileops/_kernels/transform/hadamard_register.py", "src/tileops/_kernels/transform/hadamard_shared.py", "src/tileops/_ops/op_base.py", "tests/build_target_facts.py", "tests/kernels/test_autotune_supply_key.py", "tests/kernels/test_build_target.py", "tests/lint/test_device_api_lint.py", "tests/lint/test_tilelang_idioms_lint.py", "tests/ops/test_build_target.py", "tests/test_op_base.py"]
changed_files_count: 185
changed_paths_complete: true
captured_at: '2026-11-30'
---

# [Fix][Kernels] Key every compiled program by the target it was built for (#2802)

- Repository: `MetaX-MACA/TileOPs-Metax`
- Commit: [`955cdbc1adf5`](https://github.com/MetaX-MACA/TileOPs-Metax/commit/955cdbc1adf51f030a2d870b8621426a3aae1aae) on branch `dev`
- Author date: `2026-11-01T19:31:26+08:00`
- Classification: `correctness-fix`
- Inclusion reason: kernel-related: correctness-fix
- Chip provenance: `family`
- Evidence note: As committed, target-keying covers non-MACA targets. The is_maca -> Target("maca") branch and streaming_load_maca.h enter in merge 294267db590b1a459c769555707e29efa6a94d50 (included separately).

## Changed paths

185 path(s), complete list (no truncation).
- `.pre-commit-config.yaml`
- `docs/code-style.md`
- `docs/design/ops-design.md`
- `docs/design/testing.md`
- `scripts/lint/device_api_lint.py`
- `scripts/lint/tilelang_idioms_lint.py`
- `src/tileops/_kernels/attention/dsa/decode.py`
- `src/tileops/_kernels/attention/dsa/decode_ws.py`
- `src/tileops/_kernels/attention/dsa/paged.py`
- `src/tileops/_kernels/attention/dsa/paged_mma.py`
- `src/tileops/_kernels/attention/fp8_lightning_indexer.py`
- `src/tileops/_kernels/attention/gqa/bwd.py`
- `src/tileops/_kernels/attention/gqa/bwd_ws.py`
- `src/tileops/_kernels/attention/gqa/decode.py`
- `src/tileops/_kernels/attention/gqa/decode_bs1.py`
- `src/tileops/_kernels/attention/gqa/decode_fp8.py`
- `src/tileops/_kernels/attention/gqa/decode_ws.py`
- `src/tileops/_kernels/attention/gqa/dense.py`
- `src/tileops/_kernels/attention/gqa/dense_fp8.py`
- `src/tileops/_kernels/attention/gqa/paged.py`
- `src/tileops/_kernels/attention/gqa/paged_decode.py`
- `src/tileops/_kernels/attention/gqa/paged_decode_bs1.py`
- `src/tileops/_kernels/attention/gqa/paged_fp8_decode.py`
- `src/tileops/_kernels/attention/gqa/paged_fp8_ws.py`
- `src/tileops/_kernels/attention/gqa/paged_rope_prepare.py`
- `src/tileops/_kernels/attention/gqa/paged_ws.py`
- `src/tileops/_kernels/attention/gqa/prefill_varlen.py`
- `src/tileops/_kernels/attention/gqa/prefill_varlen_ws.py`
- `src/tileops/_kernels/attention/gqa/sliding_window_varlen.py`
- `src/tileops/_kernels/attention/gqa/varlen_fp8.py`
- `src/tileops/_kernels/attention/merge_states.py`
- `src/tileops/_kernels/attention/mha/decode_paged_ws.py`
- `src/tileops/_kernels/attention/mla/bwd.py`
- `src/tileops/_kernels/attention/mla/bwd_ws.py`
- `src/tileops/_kernels/attention/mla/decode.py`
- `src/tileops/_kernels/attention/mla/paged.py`
- `src/tileops/_kernels/attention/mla/prefill_varlen.py`
- `src/tileops/_kernels/attention/mla/prefill_varlen_ws.py`
- `src/tileops/_kernels/attention/mla/seesaw.py`
- `src/tileops/_kernels/attention/mla_cache_write.py`
- `src/tileops/_kernels/attention/nsa/compressed_varlen.py`
- `src/tileops/_kernels/attention/nsa/topk_varlen.py`
- `src/tileops/_kernels/attention/nsa/varlen.py`
- `src/tileops/_kernels/attention/paged_cache_gather.py`
- `src/tileops/_kernels/attention/paged_cache_write.py`
- `src/tileops/_kernels/attention/topk_select.py`
- `src/tileops/_kernels/attention/varlen_rope.py`
- `src/tileops/_kernels/autotune.py`
- `src/tileops/_kernels/build_target.py`
- `src/tileops/_kernels/convolution/conv1d.py`
- `src/tileops/_kernels/convolution/conv2d.py`
- `src/tileops/_kernels/convolution/conv3d.py`
- `src/tileops/_kernels/elementwise/_builders.py`
- `src/tileops/_kernels/elementwise/activations.py`
- `src/tileops/_kernels/elementwise/alibi.py`
- `src/tileops/_kernels/elementwise/arithmetic.py`
- `src/tileops/_kernels/elementwise/clamp.py`
- `src/tileops/_kernels/elementwise/dropout.py`
- `src/tileops/_kernels/elementwise/masked_fill.py`
- `src/tileops/_kernels/elementwise/prelu.py`
- `src/tileops/_kernels/elementwise/sinusoidal.py`
- `src/tileops/_kernels/elementwise/where.py`
- `src/tileops/_kernels/fft.py`
- `src/tileops/_kernels/gemm/bmm.py`
- `src/tileops/_kernels/gemm/dense.py`
- `src/tileops/_kernels/gemm/fp8_1d2d.py`
- `src/tileops/_kernels/gemm/fp8_swap_ab.py`
- `src/tileops/_kernels/gemm/grouped/general.py`
- `src/tileops/_kernels/gemm/heuristics.py`
- `src/tileops/_kernels/gemm/int8_w8a8.py`
- `src/tileops/_kernels/gemm/persistent/heuristics.py`
- `src/tileops/_kernels/gemm/persistent/template.py`
- `src/tileops/_kernels/gemm/w4a16.py`
- `src/tileops/_kernels/gemm/w4a16_repack.py`
- `src/tileops/_kernels/gemm/w4a8_decode.py`
- `src/tileops/_kernels/gemm/w4a8_prefill.py`
- `src/tileops/_kernels/gemm/w4a8_repack.py`
- `src/tileops/_kernels/kernel_base.py`
- `src/tileops/_kernels/linear_attention/delta_decode.py`
- `src/tileops/_kernels/linear_attention/deltanet/chunk_bwd.py`
- `src/tileops/_kernels/linear_attention/deltanet/chunk_fwd.py`
- `src/tileops/_kernels/linear_attention/deltanet/compute_w_u_bwd.py`
- `src/tileops/_kernels/linear_attention/deltanet/dense_prefill.py`
- `src/tileops/_kernels/linear_attention/deltanet/fused_prepare_compute_w_u.py`
- `src/tileops/_kernels/linear_attention/deltanet/partition_scan.py`
- `src/tileops/_kernels/linear_attention/deltanet/prefill_forward.py`
- `src/tileops/_kernels/linear_attention/deltanet/prefill_prepare.py`
- `src/tileops/_kernels/linear_attention/deltanet/recurrent.py`
- `src/tileops/_kernels/linear_attention/gdn/prefill.py`
- `src/tileops/_kernels/linear_attention/gdn/prefill_forward.py`
- `src/tileops/_kernels/linear_attention/gdn/prefill_fused.py`
- `src/tileops/_kernels/linear_attention/gdn/prefill_prepare.py`
- `src/tileops/_kernels/linear_attention/gla/chunk_bwd.py`
- `src/tileops/_kernels/linear_attention/gla/chunk_fwd.py`
- `src/tileops/_kernels/linear_attention/gla/dense_decode.py`
- `src/tileops/_kernels/linear_attention/gla/dense_prefill_partitioned.py`
- `src/tileops/_kernels/linear_attention/gla/dense_prefill_subchunk.py`
- `src/tileops/_kernels/linear_attention/gla/recurrent.py`
- `src/tileops/_kernels/linear_attention/gla/varlen_prefill.py`
- `src/tileops/_kernels/linear_attention/gla/varlen_prefill_partitioned.py`
- `src/tileops/_kernels/linear_attention/kda/chunk_programs.py`
- `src/tileops/_kernels/linear_attention/kda/decode_program.py`
- `src/tileops/_kernels/linear_attention/kda/fused_program.py`
- `src/tileops/_kernels/linear_attention/kda/prepare_split.py`
- `src/tileops/_kernels/mamba/causal_conv1d.py`
- `src/tileops/_kernels/mamba/selective_scan.py`
- `src/tileops/_kernels/mamba/ssd_chunk_coupling.py`
- `src/tileops/_kernels/mamba/ssd_chunk_cumsum.py`
- `src/tileops/_kernels/mamba/ssd_chunk_scan.py`
- `src/tileops/_kernels/mamba/ssd_chunk_state.py`
- `src/tileops/_kernels/mamba/ssd_recurrent.py`
- `src/tileops/_kernels/mamba/ssd_state_passing.py`
- `src/tileops/_kernels/moe/fused_topk.py`
- `src/tileops/_kernels/moe/indexed_expert_gemm.py`
- `src/tileops/_kernels/moe/moe_grouped_gemm.py`
- `src/tileops/_kernels/moe/moe_grouped_gemm_fp8.py`
- `src/tileops/_kernels/moe/moe_grouped_gemm_fp8_mma.py`
- `src/tileops/_kernels/moe/permute_align.py`
- `src/tileops/_kernels/moe/shared_expert_mlp.py`
- `src/tileops/_kernels/moe/unpermute.py`
- `src/tileops/_kernels/norm/ada_layer_norm.py`
- `src/tileops/_kernels/norm/batch_norm.py`
- `src/tileops/_kernels/norm/fused_add_norm.py`
- `src/tileops/_kernels/norm/fused_add_rms_norm_quant.py`
- `src/tileops/_kernels/norm/fused_qk_norm_rope.py`
- `src/tileops/_kernels/norm/group_norm.py`
- `src/tileops/_kernels/norm/group_norm_split.py`
- `src/tileops/_kernels/norm/instance_norm.py`
- `src/tileops/_kernels/norm/layer_norm.py`
- `src/tileops/_kernels/norm/layer_norm_warp_row.py`
- `src/tileops/_kernels/norm/rms_norm.py`
- `src/tileops/_kernels/norm/rms_norm_on_chip.py`
- `src/tileops/_kernels/norm/rms_norm_streaming.py`
- `src/tileops/_kernels/pool/adaptive_avg_pool2d.py`
- `src/tileops/_kernels/pool/adaptive_max_pool2d.py`
- `src/tileops/_kernels/pool/avg_pool1d.py`
- `src/tileops/_kernels/pool/avg_pool1d_register.py`
- `src/tileops/_kernels/pool/avg_pool2d.py`
- `src/tileops/_kernels/pool/avg_pool2d_register.py`
- `src/tileops/_kernels/pool/avg_pool3d.py`
- `src/tileops/_kernels/pool/max_pool1d.py`
- `src/tileops/_kernels/pool/max_pool2d.py`
- `src/tileops/_kernels/pool/max_pool2d_register.py`
- `src/tileops/_kernels/pool/max_pool3d.py`
- `src/tileops/_kernels/pool/mean_pooling.py`
- `src/tileops/_kernels/quantization/fp8_quant.py`
- `src/tileops/_kernels/quantization/fp8_quant_per_block.py`
- `src/tileops/_kernels/quantization/int4_quant_per_group.py`
- `src/tileops/_kernels/quantization/int8_dequant.py`
- `src/tileops/_kernels/quantization/int8_quant_per_block.py`
- `src/tileops/_kernels/quantization/int8_quant_per_channel.py`
- `src/tileops/_kernels/quantization/int8_quant_per_tensor.py`
- `src/tileops/_kernels/reduction/_primitives.py`
- `src/tileops/_kernels/reduction/_split_softmax.py`
- `src/tileops/_kernels/reduction/argreduce.py`
- `src/tileops/_kernels/reduction/cumulative.py`
- `src/tileops/_kernels/reduction/logical_reduce.py`
- `src/tileops/_kernels/reduction/logsumexp.py`
- `src/tileops/_kernels/reduction/reduce.py`
- `src/tileops/_kernels/reduction/softmax.py`
- `src/tileops/_kernels/reduction/softmax_on_chip.py`
- `src/tileops/_kernels/reduction/softmax_warp_rows.py`
- `src/tileops/_kernels/reduction/vector_norm.py`
- `src/tileops/_kernels/rope.py`
- `src/tileops/_kernels/sampling/chain_speculative_sampling.py`
- `src/tileops/_kernels/sampling/min_p_mask.py`
- `src/tileops/_kernels/sampling/sampling_from_probs.py`
- `src/tileops/_kernels/sampling/top_k_mask.py`
- `src/tileops/_kernels/sampling/top_k_top_p_mask.py`
- `src/tileops/_kernels/sampling/top_p_mask.py`
- `src/tileops/_kernels/sequence_modeling/engram/decode.py`
- `src/tileops/_kernels/sequence_modeling/engram/gate_conv_bwd.py`
- `src/tileops/_kernels/sequence_modeling/engram/gate_conv_fwd.py`
- `src/tileops/_kernels/sequence_modeling/mhc/post.py`
- `src/tileops/_kernels/sequence_modeling/mhc/pre.py`
- `src/tileops/_kernels/transform/hadamard_register.py`
- `src/tileops/_kernels/transform/hadamard_shared.py`
- `src/tileops/_ops/op_base.py`
- `tests/build_target_facts.py`
- `tests/kernels/test_autotune_supply_key.py`
- `tests/kernels/test_build_target.py`
- `tests/lint/test_device_api_lint.py`
- `tests/lint/test_tilelang_idioms_lint.py`
- `tests/ops/test_build_target.py`
- `tests/test_op_base.py`

## Evidence use

This page records commit-level evidence. It does not by itself
prove that the change is faster or correct. Promote a kernel variant only
after reading the diff, tests and benchmark evidence.
