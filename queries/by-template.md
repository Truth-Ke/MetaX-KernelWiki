<!-- GENERATED: do not edit; run scripts/generate-indices.py -->


# By operator template

Operator implementation templates: code tree, applicability and C500 validation record. Start with the kernel-archetype cards when the operator shape is not yet fixed.

- [`template-kernel-archetypes`](../wiki/templates/kernel-archetypes.md) — Kernel archetype cards for operator templates (library: shared; language: mixed; status: partial)
- [`template-mcflashinfer-batch-decode`](../wiki/templates/operator-template-mcflashinfer-batch-decode.md) — McFlashInfer paged decode attention operator template (library: mcflashinfer; language: cuda-cpp; status: verified)
- [`template-mcoplib-moe-gate`](../wiki/templates/operator-template-mcoplib-moe-gate.md) — mcoplib MoE gate operator template (library: mcoplib; language: cuda-cpp; status: verified)
- [`template-mctlass-dense-gemm`](../wiki/templates/operator-template-mctlass-dense-gemm.md) — mcTlass dense GEMM operator template (library: mctlass; language: mctlass-cpp; status: verified)
- [`template-standalone-bf16-training`](../wiki/templates/operator-template-standalone-bf16-training.md) — Standalone tiled BF16 GEMM and RMSNorm backward (library: standalone; language: cuda-cpp; status: verified)
- [`template-standalone-row-ops`](../wiki/templates/operator-template-standalone-row-ops.md) — Standalone masked softmax and inclusive cumprod (library: standalone; language: cuda-cpp; status: verified)
