# MetaX KernelWiki

**Agent-first 的 MetaX / MACA Kernel 知识库与优化工作流**，架构对齐
[mit-han-lab/KernelWiki](https://github.com/mit-han-lab/KernelWiki)：
三层 `sources/` → `wiki/` → `queries/`，八类知识页
（hardware / techniques / kernels / patterns / languages / migration / api / templates），
加上 `data/`、`candidates/`、`artifacts/`、`scripts/` 和 `SKILL.md`。

它不是面向人的 GPU 教程集合，也不是七个仓库的代码镜像。它是一个
**Claude Code Skill**：Agent 接到算子任务后，先找到已有最佳实现和适用条件，
再读取准确的源码、Commit、测试和 Benchmark，最后在独立 Task Workspace 中
实现和验证；只有验证过的结果才回写知识库。

## 交付状态（2026-12-07）

- 107 个知识页（不含 templates；hardware / techniques / kernels / patterns /
  languages / migration / api），143 个 source 证据页；新增 dense GEMM、
  activation、KV-cache、reduction scan、LayerNorm、streaming elementwise
  六个 kernel 页、14 个 debugging
  pattern（pattern 总数 25）和 6 个 technique（wave filling、dispatch cost、host/device
  geometry、MoE align、stride/empty-state、top-k vectorization）；
- mcTlass 深读新增 11 页：kernel catalog、threadblock/warp 合并页、
  conv/reduction、authoring guide、compile-verified dense example、
  optimization-to-knob map，以及 public core、public transform、consumer
  integration；public 2.20.2 的 396 个头文件 / 227,859 行已逐行读过，另对
  FlashMLA / flashattn / McFlashInfer 的 vendored tree、mcoplib /
  vLLM-Metax / tilelang-metax 的 mcTlass 调用点做了逐行审计；deep3 又对
  FlashMLA / flashattn / McFlashInfer 的 546-header vendored tree（475
  mctlass + 71 cute）、29 个 commit、SGLang 的
  13 个 Python 调用点以及 mcoplib / vLLM 的 Ex API 调用做了逐文件复读；12 位
  独立 reviewer 交叉复核 locator 与跨页计数，修正记录见
  `audit/deep2/CORRECTIONS.md` 与 `audit/fix-log.md`；
  公开 2.20.2 与 SDK 2.10.0 的 48 个差异文件、462 个 hunk 全部读过；
- 跨 7 个仓库聚合出 119 个 Kernel Variant，全部带 full SHA、code path 与
  SHA256；**0 个 preferred**——本快照没有完成“同一环境 correctness +
  benchmark”闭环的 Variant，不制造虚假推荐；
- 1,894 条 Commit Ledger，88 个重要 Commit Source Page（含 merge 的
  first-parent 完整路径）；
- 21 个 artifact bundle，其中新增 C500 上实际编译并跑通的 FP16/BF16 dense
  GEMM 示例（`artifacts/examples/mctlass/dense_gemm_c500_authoring/`，
  FP16 max_abs 1.52e-05、BF16 max_abs 1.13e-04，均 exit 0）；
- 1 个 mcoplib RMSNorm 正确性/带宽实验（C500，59/59 通过，峰值 1341 GB/s，
  安装包 build commit 未解析、不提升为 preferred），以及 2 个 TileLang /
  mcTriton 最小实验证据；
- 负面实验：generic `mcTlass::gemm::device::Gemm` 在本 SDK 上编译/启动
  但输出不完整；dense `device::MacaGemmUniversal` 因 epilogue 签名不匹配
  无法编译；TileOPs 分段 cumsum/cumprod 在 C500 上多段结果错误。三者都
  明确标记不可作为参考实现。

`audit/REVIEW-PROTOCOL.md` 记录三轮 commit-by-commit 审查流程。

## v2 重点：MCTlass 优先

三条 Kernel 开发路线并列建档，但默认决策顺序是：

1. **MCTlassEx**：先查 SDK 是否已有匹配的专用 GEMM / MoE / 量化 GEMM API。
2. **MCTlass Base**：没有现成 API、且属于 GEMM 模板问题时，用模板组合。
3. **TileLang-MACA / mcTriton**：自定义融合、Tile 级编程或 JIT 场景。

三者共享 Operator Contract、Workload、Correctness 和 Benchmark，但
**不共享**线程映射、MMA 指令、Shared Memory Layout、Async Copy、Barrier
和 Pipeline 语义。

**公开 `MetaX-MACA/mcTlass` 仓库只是历史 Base 快照；实际编译以安装的
MACA SDK 头文件为准**。本 Wiki 同时记录 SDK header manifest、公开仓库、
消费者代码和版本声明，并严格区分：

- SDK 版本 / Driver / Compiler；
- 仓库 Branch / Tag；
- Python Package 版本；
- mcTlass Base 与 MCTlassEx；
- 硬件 Wave Size / 编译器逻辑 Warp / 模板 Warp Size。

## 快照

主仓库（2026-11-30，本地 HEAD 已校验）：

| 仓库 | 分支 | HEAD | 规模 | 定位 |
|---|---|---|---|---|
| mcoplib | main | `39511c53f37e` | 2037 文件 / 50M | 旗舰算子库；MCTlassEx 调用、197 算子手册、测试与 Benchmark |
| TileOPs-Metax | dev | `916221870e09` | 969 / 36M | Spec-driven TileLang 算子库；Workload/Reference/Test/Benchmark |
| TileKernels-Metax | dev | `0266ab740980` | 127 / 871K | TileLang 小型 Kernel 库；部分 MetaX 移植 |
| McFlashInfer | master | `4d23f89fab84` | 779 / 14M | FlashInfer MACA 移植；Attention/MLA/Paged/GroupGEMM |
| FlashMLA | main | `b246af194650` | 609 / 12M | MLA Decode；xcore1000/xcore1500 |
| flashattn | 2.25.2 | `8f279843ce18` | 1636 / 50M | FlashAttention-2 MACA 移植；Fwd/Bwd/SplitKV/Varlen |
| mcTlass | 2.20.2 | `3d125cdd2ae2` | 399 / 8.3M | 公开 CUTLASS 风格 Base Template 快照 |

补充证据源（按 v2 计划采集）：

- 本地 MACA SDK `3.8.2.6`：`/opt/maca/include/mctlass`、`mctlassEx` header
  manifest 与 `mctlassEx` Python 包；
- mcoplib 的 MCTlassEx 调用与构建文档；
- vLLM-MetaX 的 `FusedMoeGEMM` / `ScaledGEMM` / `HcPrenormGEMM` 使用案例；
- mcTriton 3.6 / 3.0，TileLang-Metax `dev` 与 TileOPs pinned submodule；
- maca-samples、gpuBenchmark、op_optimization；
- MetaX 工作台里的 C500 架构、mxcc、profiling 与 GEMM 优化经验。

## 目录

```text
MetaX-KernelWiki/
├── SKILL.md                 # Agent 主入口
├── README.md
├── CLAUDE.md                # schema/navigation 摘要
├── index.md                 # 人工导航
├── references/              # primer / schema / source-precedence / kernel-bases /
│                            # mctlass-reading-guide / workflows
├── data/                    # schemas, tags, aliases, repos, sdk-versions,
│                            # hardware-profiles, toolchain-matrix, kernel-bases,
│                            # mctlass-api-index, version-claims, refresh-cutoff
├── candidates/              # commit-ledgers/*.jsonl（全量）
│                            # reviewed/*.yaml（收录决策）
│                            # mctlass-ex-api-ledger.yaml
├── sources/                 # sdk/, repos/, commits/, docs/, benchmarks/, experiments/
├── artifacts/               # compile/, docs/, examples/, experiments/,
│                            # templates/
├── wiki/                    # hardware/ techniques/ kernels/ patterns/
│                            # languages/ migration/ api/
├── queries/                 # 自动生成，不要手改
└── scripts/                 # query / get_page / grep / get_code / validate /
                             # generate-indices / sync-commits / classify-commits /
                             # capture-sdk-snapshot / verify-artifacts / repo_status
```

## 快速开始

Agent 从 `SKILL.md` 的 Start here 进入。人按任务查下面的配方，每个配方给出命令、
要读的页面、停止条件和输出格式。

| 任务 | 配方 |
|---|---|
| 找现成实现 | [select-implementation](references/workflows.md#select-implementation) |
| 取准确源码 | [trace-code](references/workflows.md#trace-code) |
| 查错误结果 | [debug-wrong-answer](references/workflows.md#debug-wrong-answer) |
| 优化 Kernel | [optimize-kernel](references/workflows.md#optimize-kernel) |
| Benchmark 与回写 | [benchmark-and-promote](references/workflows.md#benchmark-and-promote) |
| 核对版本与芯片 | [version-chip-check](references/workflows.md#version-chip-check) |

```bash
cd MetaX-KernelWiki

python3 scripts/repo_status.py
python3 scripts/query.py --list-contracts
python3 scripts/query.py --operator rmsnorm --contract residual=false --chip c500 --dtype bf16 --strict
python3 scripts/query.py --operator scaled-gemm-w8a8 --contract layout=TNT --chip c500 --strict
python3 scripts/query.py "W4A16 fused MoE" --chip c500 --dtype bf16
python3 scripts/query.py "MacaDefaultMaskedGroupedGemm" --type api
python3 scripts/get_page.py kernel-grouped-gemm --follow-sources
python3 scripts/get_code.py --kernel kernel-grouped-gemm --variant <id>
python3 scripts/validate.py
```

契约查询在排序和截断前过滤，文本与 JSON 共用同一逻辑；命中返回页面、契约、
variant/API 和 `pending` 待核对字段，无匹配时 `--strict` 退出 3，参数或工具
错误退出 2。关键词查询仍用于算子名不确定时的发现。

`get_code.py` 打印 commit URL 和 pinned file URL。按 `--variant` 读取时校验
`code_sha256`；直接按 `--repo --commit --path` 读取没有记录哈希，输出会标记
`not verified`。

## 证据与版本

- **全量历史可追溯，默认只读高价值知识**：所有目标 Commit 进入
  `candidates/commit-ledgers/*.jsonl`；只有有价值的 Commit 形成
  `sources/commits/*.md`。
- **更新不等于更好**：`supersedes` 只在语义、测试范围和测量环境可比时建立；
  局部 Shape 优势只能形成条件化 `preferred_for`。
- **C550 是 C500 同族迭代**：同为 XCORE 1.0；产品级差异（OAM、280 TFLOPS
  FP16/BF16、560 TOPS INT8、1600-1800 GB/s HBM 档、450 W/250 W、896 GB/s
  八卡互联）按 source-report 记录。产品资料未给出的微架构参数使用 C500
  family-inherited 默认值，标注证据级别；C550 实测结论仍需 C550 主机。
- **SDK 不锁死单版本**：API 页面记录 `sdk_versions` / 适用区间和验证证据；
  3.8.2.6 与公开 3.10.x 的差异逐条标注，不默认等价。
- **SDK 查询自动回退**：`query.py --sdk 3.10.2.6` 若没有该版本证据，会返回
  低于它的最高可用版本（当前为 3.8.2.6）并打印提示；`--no-sdk-fallback`
  可要求精确匹配。
- **没有验证就不推荐**：`experimental` / `unverified` 不得伪装成
  `preferred`。没有 `preferred` 时，按 `references/agent-usage.md` §2.1 的
  阶梯选择：mctlassEx API → `supported` → `experimental`，并在答案中写明层级。

## 范围

包含：底层 MACA Kernel、mcTlass/mcTlassEx、TileLang-MACA、mcTriton、
Attention/MLA/GEMM/MoE/Norm/Quantization/Reduction/Linear Attention、
C500/C550 硬件差异、编译器与 SDK 限制、正确性与性能证据、迁移与失败经验。

不包含：SGLang/vLLM Scheduler、Router、请求调度、分布式通信、
EP/TP/PP 策略、服务部署、模型业务逻辑。

## 维护

```bash
python3 scripts/sync-commits.py          # 增量/全量 Commit Ledger
python3 scripts/classify-commits.py      # 生成 reviewed 决策
python3 scripts/capture-sdk-snapshot.py  # SDK 版本与 header manifest
python3 scripts/generate-indices.py      # 重建 queries/
python3 scripts/validate.py              # schema/link/commit/hash 校验
python3 scripts/verify-artifacts.py      # artifact SHA256 校验
```

内容以英文为 canonical（与 NVIDIA KernelWiki 对齐），本 README 与
`references/` 中的中文说明用于本地协作。
