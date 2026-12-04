#pragma once

#include <optional>

#include <torch/extension.h>

// Fused DeepSeek MoE gate: sigmoid scores + correction bias + grouped top-k.
// The output tensors are preallocated by the caller; the kernel writes
// out_routing_weights [tokens, topk] (float32) and out_selected_experts
// [tokens, topk] (int32).
int fused_moe_gate_deepseek(
    torch::Tensor& gating_outputs,
    torch::Tensor& correction_bias,
    torch::Tensor& out_routing_weights,
    torch::Tensor& out_selected_experts,
    int topk,
    bool renormalize,
    int num_expert_group,
    int topk_group,
    std::optional<int> num_fused_shared_experts,
    std::optional<float> routed_scaling_factor,
    std::optional<int> moegate_type = 0);
