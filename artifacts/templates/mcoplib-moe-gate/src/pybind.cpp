#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include "fused_moe_gate.h"

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_moe_gate_deepseek", &fused_moe_gate_deepseek,
        "Fused DeepSeek MoE gate: sigmoid + correction bias + grouped top-k",
        py::arg("gating_outputs"), py::arg("correction_bias"),
        py::arg("out_routing_weights"), py::arg("out_selected_experts"),
        py::arg("topk"), py::arg("renormalize"),
        py::arg("num_expert_group"), py::arg("topk_group"),
        py::arg("num_fused_shared_experts") = py::none(),
        py::arg("routed_scaling_factor") = py::none(),
        py::arg("moegate_type") = py::none());
}
