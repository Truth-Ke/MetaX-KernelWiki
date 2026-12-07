# MetaX KernelWiki 改进记录

目标是让 KDA 从算子、库或故障出发，找到适用的机制、合同和可运行模板。任务证据经审阅后更新 Wiki。本文汇总基于 `MetaX-KernelWiki@639db7f` 的调研、实施、验收和待办。

## 当前状态与时间线

Round-10 的四项 standalone 实现已完成 C500 回放，四份 benchmark 记录均通过 KDA 校验。共享 KDA 已切到以 v20 为基线的 `rsi/v20-wiki`。新任务默认检索同级 `MetaX-KernelWiki`，可以用 `KERNELWIKI_CHECKOUT` 指定其他版本。

| 时间（北京时间） | 里程碑 | 结果 |
|---|---|---|
| 2026-12-05，实施前 | 调研与计划 | 核对复盘、方法论和现有 Wiki。复现检索错路由，确认复盘中的断链已经修复。 |
| 2026-12-05 18:08 起 | 实施 | 增加算子合同、检索意图与路由、按需阅读、生成索引和 CI。引入 4 棵 standalone 模板，将 round-9 fused MLA 溢出写回模式页、variant 和实验页。 |
| 2026-12-05 18:16 | C500 dense GEMM | Claude 完成 BF16、FP16 各 4 个尺寸，两条实现路径均通过抽样正确性检查。8192³ Torch 路径最高观测吞吐分别为 225.45 和 225.84 TFLOPS。FP16 512³ 的计时波动已记录。 |
| 2026-12-05 18:20 | C500 模板重跑 | Claude 在 C500 上通过构建、独立 reference 和 KDA benchmark 检查。SwiGLU、direct Conv2d、scatter-add、contiguous decode 主负载相对各自基线分别为 2.84×、8.36×、1.44×、28.42×。 |
| 2026-12-05 18:24 | 最终回归 | Claude 跑过 51 条 Wiki 测试、39 条检索用例。旧正例 Recall@5 为 1.000，MRR 为 0.890。完整结构校验 0 错误、0 警告，1,097 条相对链接无断链，18 个 artifact bundle 的 151 个文件校验通过，14 个索引重算一致。Round-10 四个任务的首项检索均命中预期。 |
| 2026-12-05 18:34 | 文档汇总 | 将实施状态、时间线、实验结果和剩余验收汇总到本文。 |
| 2026-12-05 19:11 | Round-10 行算子真机验收 | Masked softmax、cumprod 各通过 5 个形状和主形状负例。主负载相对各自行串行基线为 11.84×、10.27×。两份 KDA benchmark 记录通过 2 ms 门槛，row-reduction 和 scan 模板已收录。 |
| 2026-12-05 19:12 | Round-10 BF16 复测 | GEMM 和 RMSNorm backward 各通过 5 个形状和主形状负例。将 GEMM 的小矩阵和 RMSNorm backward 的少分块 guard 改为低开销路径后，全量复测无超过 5% 的 guard 回退。主负载相对各自控制组为 1.75×、2.00×，两份 KDA benchmark 记录通过 2 ms 门槛。 |
| 2026-12-05 19:17 | 仓库回归 | Claude 复跑 51 条 Wiki 测试和 39 条检索用例，均通过。masked softmax 已有模板，缺口用例改用 transpose。完整结构校验 0 错误、0 警告，1,121 条链接无断链，20 个 artifact bundle 的 169 个文件完成哈希校验。 |
| 2026-12-06 10:37～10:44 | RSI 调研与修订 | 对比共享问题记录、v13～v20 台账和当前工作树。修订检索、机制页、模板入口和 KDA 的 Wiki 调用指引。 |
| 2026-12-06 10:52 | RSI 检索回归 | Claude 复跑 51 条检索用例，全部通过。新增 12 条均命中前三，原有写作路由首项仍为 6/6。旧 SDK 回退用例在修正版本号分词后重新通过。 |
| 2026-12-06 10:54～10:55 | Wiki 和模板复核 | Claude 对固定工作树副本跑过 52 条测试。14 个索引重算一致。mcTlass 的设备继承、编译器选择和错误返回通过替身测试。McFlashInfer 两个入口通过语法和模拟导入检查。 |
| 2026-12-06 10:56 | KDA 历史复核 | Claude 重跑共享 v9.1 的 132 条测试、v20 的 308 条测试和 v20 live campaign evidence 检查，均通过。历史测试与当前工作区版本分别核对。 |
| 2026-12-06 11:13 | 更新共享入口 | 从 v9.1 切换到基于 v20 的本地分支 `rsi/v20-wiki`。带入原任务提示改动，默认读取同级最新版 Wiki。v21 的正式实验继续使用冻结版本。 |
| 2026-12-06 11:17 | 验证新入口 | Claude 复查 KDA 的 308 条测试、三种 Wiki 选择方式和三个原先错排的查询。均通过。三条构建测试用隔离的进程夹具复跑。 |

[模板索引与重跑证据](../queries/by-template.md) · [C500 dense GEMM 实测](../sources/experiments/exp-c500-dense-bf16-tflops.md) · [Fused MLA 溢出证据](../sources/experiments/exp-c500-mcoplib-mla-offset.md)

## 剩余事项

| 事项 | 当前进展 | 完成条件 |
|---|---|---|
| Git 版本发布 | 共享 KDA 已升级到 v20 基线，日常任务可直接读取新版 Wiki 工作树。Git 子模块仍记录 `a732292`。 | 固定本次 Wiki 修改对应的提交，并记录到目标 KDA 版本的 gitlink。托管 CI 结果仍待发布。 |

Round-10 回放用独立 PyTorch 参考比对各算子的完整输出，检查主形状负例、输入不变和重复调用一致性。4 个算子共 20 个形状。计时使用同一二进制和共享 burst，各 workload 的 XCORE 均为 1125 MHz，最大 A/A 为 0.46%。收益以各任务自带控制组为分母。

[行算子模板及证据](../wiki/templates/operator-template-standalone-row-ops.md) · [BF16 模板及证据](../wiki/templates/operator-template-standalone-bf16-training.md) · [可复跑入口](../scripts/replay-round10.py)

## 12 月 6 日 RSI 修订

### 问题与改动

| 反复出现的问题 | 处理结果 |
|---|---|
| Softmax、LayerNorm、块稀疏索引被无关 GEMM 或注意力页挤出前列 | 查询给标题和小节中的短语更高权重。自然语言里的 chip、dtype 作为排序线索。显式过滤器仍按原条件工作。补齐行规约的 reduction state、边界和实现来源，以及块表转 offset 的位宽与 stride 条件。 [行规约](../wiki/techniques/wave-reduction.md) · [整数溢出](../wiki/patterns/int-overflow.md) |
| mcTlass dense GEMM 找到 API，却漏掉可运行模板。模板工件入口和叙述不一致 | 将合同、API 和模板互相链接。`get_page --include-artifacts` 支持既有 `template_path`。区分 A/B 类型、输出类型及对应 epilogue。MoE 源码变体和 standalone 模板各自引用自己的测试记录。 [mcTlass 模板](../wiki/templates/operator-template-mctlass-dense-gemm.md) · [MoE 源码入口](../wiki/kernels/moe.md) |
| 同一模板难以换设备或 SDK 路径 | mcTlass、McFlashInfer 的 launcher 继承调用方分配的设备。mcoplib MoE 示例也沿用调用方环境。mcTlass 构建支持 `MXCC`、`PATH` 和 `MACA_PATH`。历史设备号留在测试记录中。 |
| 构建哈希变化、阶段记录缺失、计时环境不一致时缺少排查入口 | 补一个通用模式页。说明如何识别实际执行的二进制、排查并行编译影响，以及关联构建、正确性、benchmark 与工具版本。重编成本高时可保留测量用二进制并记录重放状态。 [构建与实验复现](../wiki/patterns/build-reproducibility.md) |
| KDA 的 Wiki 指引默认所有任务都走 standalone 路线 | 按任务选择构建路线。库任务先找库模板或 API，再查 dtype、布局和验证范围。提交有复用价值的候选时可附影响适用性的反例。 |

### 方法取舍与证据

从 Wiki 方法论取用软排序、显式过滤和关键结论的证据指向。从 RSI v2 §5、§8～9 及其批判性吸收取用机制优先、候选审阅、检索与工程迁移分开验收。知识页沿用现有字段。Softmax 和 LayerNorm 共用行规约页，块稀疏转换用已有的 offset 模式。旧 campaign 期望的 `kernel-softmax`、`kernel-layer-norm`、`kernel-block-sparse` 等 ID 是当时的建议。后续 Wiki 检索验收使用 `data/query-tests.yaml` 中实际页面 ID。旧台账对应当时冻结的 Wiki 版本。

KDA 以 v20 已验收记录为准。v11～v13 已处理 evaluator 隔离、成对比较与 campaign 记录，v20 已处理 live stage log、冻结工具内容、pytest 收集边界和 helper replay。v21 已有构建确定性探针及运行目录，调研时尚未形成最终结果。相同 `cucc` 命令生成不同哈希是 v20 的 mcTlass 观测，根因和适用工具链仍需探针验证。设备号、单个维度的调优结果和具体 profiler 服务异常留在原问题记录。

| 证据 | 本次用途 |
|---|---|
| `metax-eval/round-kda-v8-ab/WIKI_ISSUES.md` §§1～38 及 v19/v20 additions | 从实际查询提取回归用例。前一轮已完成 standalone BF16 GEMM、RMSNorm backward、FP32 masked softmax、cumprod 和 fused MLA 偏移溢出。 |
| `metax-eval/round-cont-opt/WIKI_RSI_HANDOFF.md`、`OBSERVATIONS.md`、`REPORT.md` 和 `campaign-v{13..20}/issues.jsonl` | 核对问题频率、已有修复和跨任务的证据要求。架构文档和三个 task-local 记录用于核对旧版本语境。 |
| `/tmp/kda-v20/docs/rsi-v20.md` 的 C500 campaign result，`metax-eval/round-cont-opt/campaign-v20/{campaign-evidence,campaign-freeze,verification}.json` | 查验运行证据结构，并绑定到 v20 的实际工具内容和阶段记录。 |
| `metax-tasks/v20/mctlass-dense-gemm/runs/run_001/build/{build_guard.json,attempts.jsonl}`，对应 `campaign-v20/issues.jsonl` 中的 `build-v20-mctlass-nondeterminism` | 查验相同输入记录下的不同构建哈希。BF16 输入、FP32 输出的证据另外见 `metax-tasks/cont-opt-mctlass/dense-gemm/KDA_ISSUES.md` 的 W2、W3 和 v20 报告的 mcTlass duel。 |
| `metax-eval/round-cont-opt/packages/{flashattn-layer-norm-v19,mcflashinfer-block-sparse-offsets-v17}/task.yaml` 和 v20 报告 | 核对固定源码和实测边界。LayerNorm 是 standalone forward port。块稀疏任务测的是 int32 offset 转换。 |
| `metax-tasks/round-ab4/v7/rmsnorm-backward-bf16/KDA_ISSUES.md` 第 1 条，`metax-tasks/rsi-v10/softmax-masked-fp32/KDA_ISSUES.md` W2 | 前者是同一统计 kernel 的向量宽度对照，后者记录了 `cucc` 对 64 位 shuffle mask 的编译验证。 |

本轮验证的是查询、工件读取和 launcher 行为。BF16 softmax 目前有实现建议，已归档的 masked softmax 真机模板使用 FP32。跨范围性能、任务收益和迁移另看独立运行的证据。

### 检索回放

以下使用本轮工作树改动前后的同一查询和 C500 过滤条件。看榜单时可先选模板、API 或机制页，再核对合适的实现和验证范围。

| 查询 | 改前相关入口 | 改后相关入口 |
|---|---|---|
| `softmax bf16` | 前四项缺少通用 softmax 实现指引，首项是 dense GEMM | 行规约机制第 1 |
| `flashattn layer norm forward` | 前四项缺少 LayerNorm 源码入口 | 行规约机制第 1 |
| `block sparse attention offsets` | 前三项由 mcTlass 和 FlashMLA 占据 | offset 溢出模式第 1 |
| `mctlass dense gemm` | API 示例第 1，模板和算子页都在前四项之外 | API 示例第 1，模板第 2，算子页第 3 |
| `cucc concurrent compiler build reproducibility` | 编译器和目标页提供基础资料 | 构建复现模式第 1 |
| `campaign evidence stage log freeze provenance` | 前三项是 mcTlass API | 构建复现模式第 1 |

同一组 31 条旧正例的 Recall@5 保持 1.000。MRR 从 0.890 变为 0.868，其中 mcTriton lowering 和 C550 wave size 各后移一位，其余排名与旧记录相同。加入 12 条 RSI 查询后，43 条正例的 MRR 为 0.851。完整门禁包含 51 条用例。

## KDA 与 Wiki 历史修复复核

复核覆盖 MetaX 适配起点 `56a12a2` 到 v20，以及 Wiki 从已归档模板、12 月复盘到本次工作树修订的主要变化。判断依据是对应版本的入口、回归和已归档真机结果。v21 的最终结果以该 campaign 结束后的报告为准。

| 主线 | 复核结论 | 核验依据 |
|---|---|---|
| KDA MetaX 适配与测量有效性，早期至 v9.1 | 已验证。设备、原始计时窗口、XCORE 时钟和 run-scoped marker 都能追溯。保留正式证据检查，开发小样本可继续用开发入口。 | 共享 `kda@fef374d` 的 132 条测试通过。C500 正负例及提前到达的有效 marker 见 `kda/docs/rsi-commit-review.md` 和 `docs/evidence/rsi-v9/`。 |
| KDA 尝试记录、执行入口与 evaluator 隔离，v8～v11 | 已验证。重试保留独立 attempt。stage 获得实际 KDA 根目录，独立 evaluator 绑定到任务包和正确性记录。 | `docs/rsi-v8.md`、`/tmp/kda-v20/docs/rsi-v10.md`、`rsi-v11.md` 有阶段记录及 C500 证据。v20 回归包含 attempt、provenance 和 task package 测试。 |
| KDA 成对比较、划分、冻结与候选 lineage，v12～v18 | 已验证。正式晋级使用同一评估合同及候选对应关系，test 在选择之后执行。 | v12 有同任务真机 duel。v13、v14 的 split 和 duel 负例按预期拒绝。v15～v18 的 `verification.json` 均通过。 |
| KDA profiler 与实验归因，v15～v16 | 流程已验证。diagnosis 可以绑定实际实验，结论可保留为不确定或证据不足。 | v15、v16 报告及 `experiments_check.json`。Profiler RPC、计数器是否可用取决于宿主交付，v20 的真机结果未引用未采集的计数器。 |
| KDA 构建与评估证据，v19～v21 | v20 已验证。正式比较可追溯到实际二进制和冻结工具。构建 guard 和 campaign 校验按命令场景启用，重编政策可声明。v21 探针已有实现，正式结果待归档。 | `/tmp/kda-v20@21b2ca2` 的 308 条测试通过。live checker 本次确认 v20 的 53 条 stage 记录。v19 的缺失记录和工具绑定问题以 v20 的修复为准。 |
| Wiki SDK 快照、源码定位与版本边界 | 已验证检索、版本回退和源码哈希入口。源码分析支撑 API 与实现定位。硬件正确性和吞吐仍以各自的运行记录为准。 | 早期 mcTlass API 审计 `a35e4d7`、`274d9ab`。本次完整结构检查、SDK 回退和 `get_code` 回归通过。 |
| Wiki 知识、模板、检索与工件读取 | 工作树已通过验证。早期库模板、round-8/9 与 round-10 新证据保留各自的适用范围。 | 52 条 Wiki 测试、51 条检索用例、20 个 bundle 的 169 个文件校验，以及 14 个索引重算。Round-10 实测为 C500 上的 4 个算子、20 个形状。 |
| Wiki 回写与 KDA 消费 | 已验证任务可以用工作树检索，回写已有样例。默认子模块是发布缺口。 | KDA v9、v20、v21 的 gitlink 均为 `a732292`。共享入口是 v9.1。v20 campaign 的任务显式运行 `/tmp/kda-v20`，其冻结 Wiki 也仍是 `a732292`。 |

复核时，共享 `kda/` 还是 v9.1，Wiki 子模块是 `a732292`。各新版 campaign 运行各自固定的 KDA 和 Wiki，已有结果对应当时的版本。后续共享入口的变更见下节。

v21 的 `campaign-freeze.json` 已固定 `KDA@6dd7fcf` 和 `Wiki@a732292`。初步查询记录仍报 mcTlass dense GEMM、块稀疏 offset 和 FlashAttn LayerNorm 三处旧错排。本轮工作树上的同样查询已命中前三。两个结果对应不同 Wiki 版本。

日常开发沿用轻量查询和开发运行。正式选优再绑定 evaluator、方向一致的成对计时和可追溯产物。本次复核沿用既有门槛。单一算子、单一 GPU 号、单次 RPC 异常及固定 shape 的调优决策仍留在原记录。

复核日志位于 `/tmp/kernelwiki-rsi-followup.RxYufn/logs/` 和 `/tmp/kda-history-audit.YX1UCp/`。Claude CLI 报告模型名未注册，实际会话及上述检查均已运行。新增的 launcher 检查使用替身和模拟环境。C500 正确性与性能结论引用对应的历史回放。

## 共享入口版本

共享 `kda/` 由 `rsi/v9@fef374d` 切换到 `rsi/v20-wiki`，以已完成 C500 campaign 验收的 `rsi/v20@21b2ca2` 为基线。选择 v20 时，v21 还在运行正式实验。该实验的清单继续固定 `KDA@6dd7fcf` 与 `Wiki@a732292`。

共享入口上的任务提示、基础流程与 Claude Code 安装说明使用同一选择顺序。显式设置 `KERNELWIKI_CHECKOUT` 时使用指定目录。共享工作区默认使用同级 `MetaX-KernelWiki`，同级 checkout 缺失时使用已初始化的子模块。更新默认入口后，新任务可以读到本次加入的模板、检索排序和复现指引。

入口复查验证了默认工作树、显式目录和子模块回退三条路径。默认路径下，FlashAttn LayerNorm、块稀疏 offset 和 mcTlass dense GEMM 均命中前三。共享 KDA 的 308 条测试通过，其中三条合成构建用例的进程扫描在复跑时使用临时夹具，避开同期 v21 的真实编译进程。任务提示为 656 行，符合 v20 的回归用例。日志见 `/tmp/kda-version-wiki-check.fwbq62/`。

## 调研基线

| 复盘问题 | 当前证据 | 对计划的影响 |
|---|---|---|
| §3.1、§3.2、§3.8 覆盖和检索 | 回放带 `--chip c500 --compact --limit 3` 的真实用词。`conv2d convolution 3x3 fp32` 和 `transpose 2d tiled` 的首项都是 `api-mctlass-conv`。`scatter add atomics duplicates` 首项是 `pattern-atomic-contention`。`masked softmax` 首项是 masked grouped GEMM。`rmsnorm backward gradient` 命中 RMSNorm 前向页。`--operator conv2d --contract layout=NCHW --strict` 返回 3。 | 优先解决查询意图和算子身份。RMSNorm 命中页面仍需核对合同。 |
| §3.3 模板 | 现有 3 棵 worked tree 都有库集成目标。round-8 的 4 棵 standalone tree 有源码、构建清单、正确性和正式 benchmark。按各自构建脚本的算法重算，7 次正式运行的归档源码和 runner 哈希均与清单一致。 | 从已验证的树提炼最小骨架。移植版可引用原始证据，新测量对应新构建。 |
| §3.4 回写 | 已有 `candidates/` 和 promotion 说明，缺少任务发现的交接文件。round-9 归档保有固定的基线、候选源码和正确性数据。 | 增加任务候选和归档时的人工审阅。先回写已证实的溢出。 |
| §3.5 C500 计算吞吐 | 已有 512³ BF16 的 12.053 TFLOPS `torch.matmul` 数据及单点 FP16 实验。没有跨 shape 的 dense BF16/FP16 实测表。当前主机可枚举 8 张 MXC500，`/opt/maca/tools/cu-bridge/bin/cucc` 存在。 | 复用现有实验入口，采集可比较的吞吐曲线。设备枚举只确认环境可见。 |
| §3.6 读取体量 | 269 个知识 Markdown，约 400 万字符。37 个 Wiki 页和 13 个 Source 页超过 20 KiB。`get_page.py api-mctlass-conv` 输出 67,076 字符，单独读 frontmatter 也有 5,556 字符。 | 摘要要挑字段。优先处理高频大页，保留证据原文。 |
| §3.7 校验和 CI | 结构校验 0 错误、0 警告。990 条相对链接，0 断链。复盘的 epilogue 链接已随 `639db7f` 修复。现有 12 个生成索引重算无差异。31 条正例 Recall@5 为 1.000、MRR 为 0.890。评测脚本目前总是返回 0，仓库无已跟踪的 CI workflow。 | 沿用现有检查，验收阶段加门禁。负例必须能区分预期缺口和工具失败。 |
| KDA 消费版本 | KDA 当前 gitlink 和实际子模块均为 `a732292`。任务提示及 round-10 生成器引用 `kda/skills/MetaX-KernelWiki`。round-10 当前只有 `setup_round10.py`，已有 4 个任务定义，尚无任务运行证据。 | 验收用 KDA 实际调用的入口。集成时再更新 gitlink。 |

[复盘](kernelwiki-retrospective-2026-12.md) · [检索代码](../scripts/query.py) · [评测代码](../scripts/eval-queries.py) · [当前模板索引](../queries/by-template.md) · [C500 硬件页](../wiki/hardware/c500.md) · [BF16 单点实验](../sources/experiments/exp-c500-tilelang-bf16-gemm.md)

归档证据可在同级工作区定位。`metax-eval@31fda2e9093e0d05fce715f8bae6e9324b151a15` 下的 `round-8/evidence/<task>/` 包含任务日志、源码和正式 run。`metax-eval@39e6b202ca285f0e04fd3b5c1314ceae2e3cce50` 下的 `round-9/evidence/` 包含 `REPORT.md` §7、`KDA_ISSUES.md`、`src/baseline/`、`src/candidates/` 和 `runs/run_003/`。KDA 入口可核查 `kda@2ae13d8` 的 `.gitmodules` 和 `prompts/task-workspace.md`。本地 `metax-eval/round-10/setup_round10.py` 尚未纳入 Git，调研时的 SHA256 为 `d4c6054bafdb3c616f7ba1c7199f6b15689c74b627a06ddce360b94e3aaef172`。

## 方法论取舍

参考 `kda/.vscode/AI_Infra_Agent_Knowledge_Base_Methodology.md` §1、§4、§7、§8、§11～§13。调研时的本地文件 SHA256 为 `a474e468dbae22c5e0a0397cd2f258035304a0a295f71825e8e825d10410ea0a`。沿用现有 Source、Wiki 和生成索引。性能、缺陷和版本边界逐条挂证据，普通说明留在正文。候选经审阅后更新已有页面，有独立合同或复用价值时再新建页面。

第一批检索修复用精确算子匹配、现有关键词排序和显式意图。用户给定的 chip、SDK 和语义合同按已有规则过滤。作者查询可以返回通用卡，同时标明验证范围。已有 31 条正例和真实任务回放足以约束这次改动。BM25、向量库、图谱和全库换 schema 留待检索数据表明有必要时再评估。

## 实施顺序

先补算子内容和检索入口，再回收已验证模板。回写流程可用 round-9 的案例并行起步。摘要读取和 C500 吞吐实验各自独立。测试和集成验收统一放在最后。

### P0 · 算子入口和检索路由（复盘 §3.1、§3.2、§3.8）

1. 在 `wiki/templates/kernel-archetypes.md` 补 stencil/conv、gather/scatter、transpose 卡。Stencil 讲 halo、padding、边界和尾块，以 round-8 的 FP32 NCHW 3×3 cross-correlation 为实例，包含省略 padding、翻转 kernel、遗漏 bias 的负例。Gather/scatter 讲重复索引、输出清零、热地址和确定性，用 `np.add.at` 对照 scatter-add。Transpose 讲读写合并、共享内存 bank conflict、tile padding 和矩形尾块，引用 `metax-eval/round-6/evidence/transpose-2d/`。
2. 给 direct conv2d、scatter-add、transpose、masked softmax 和 RMSNorm backward 建可查询的合同。合同至少写清 layout、dtype、边界、reference 和待定字段。RMSNorm backward 在 `wiki/kernels/rmsnorm.md` 加独立条目，含 `grad_x` 和 `grad_weight` 公式。按 round-10 固定实例记录 `eps=1e-5`、FP32 reduction、BF16 `grad_x` 和 FP32 `grad_weight`。Masked softmax 挂到 row-reduction 入口，声明 mask 语义和每行至少保留一项的适用边界。Cumprod 复用已有 scan 页，明确 round-10 的 inclusive、顺序和无分段约束。
3. 在 `scripts/query.py` 增加 `--intent write|reuse|debug`。`write` 优先匹配同算子的 kernel、合同或 archetype。`reuse` 优先版本匹配的 API 或实现。`debug` 优先匹配故障模式和相关技术。`--route` 表示实现路径，支持 standalone `cuda-cpp`、`mctlass`、`tilelang`、`mctriton`。从已有语言、库和 variant 元数据推导，单靠 `cuda-cpp` 标签会同时命中库模板。`data/aliases.yaml` 和合同别名接入短语级精确匹配，覆盖 `conv2d`、`convolution`、`stencil`、`scatter-add`、`index-add`、`masked-softmax`、`transpose-2d` 等。按完整词或短语匹配，避免 `masked softmax` 只因 `masked` 排到 GEMM。
4. 显式 `write` 查询缺少目标实现页时，输出缺口原因。区分算子未收录、只有通用卡或库 API、目标版本/实现路径未覆盖。按目标算子和 scope 判断，任意 kernel 字面命中不足以证明覆盖。诊断放 stderr，JSON 继续输出数组，`--paths-only` 保持纯路径。保留无意图的默认排序、`--strict` 空结果返回 3、合同 pending 和 SDK fallback 语义。现有 `--type` 只收一个值，文档示例直接使用 `--intent write --route cuda-cpp`。
5. 从合同及模板元数据生成 `queries/by-operator.md`。用一份小清单登记目标 operator/archetype，生成 `queries/coverage-gaps.md`，指出合同、实现页和 worked tree 分别缺在哪里。清单只列范围，生成器从现有页面计算状态。同步 `index.md`、`SKILL.md`、`CLAUDE.md` 和 `references/agent-usage.md` 中实际受影响的入口。

[archetype 卡](../wiki/templates/kernel-archetypes.md) · [RMSNorm](../wiki/kernels/rmsnorm.md) · [scan 合同](../wiki/kernels/reduction-scan.md) · [别名](../data/aliases.yaml) · [索引生成器](../scripts/generate-indices.py)

### P0 · Standalone 模板（复盘 §3.3）

1. 首先从 `swiglu-bf16/run_003` 提炼 `artifacts/templates/` 下的 standalone CUDA-C++ 骨架。包含单 TU `cucc` 构建、runner 的 `check` 和 `bench`、输入生成、独立 reference、最小 benchmark JSON 和 README。JSON 字段沿用 KDA 校验器。脚本使用相对路径和可配置的 SDK/设备，固定任务路径从骨架中移除。
2. 按同一目录约定收录 4 个 worked example。选用 SwiGLU `vec8_fast`（`run_003`）、direct conv2d `tiled_smem`（`run_001`）、scatter-add `hybrid_dispatch`（`run_001`）和 contiguous BF16 decode `grouped_splitkv`（`run_002`）。所在目录均为 `round-8/evidence/<task>/runs/`。先以 SwiGLU 和 conv2d 验证目录结构，随后接入 scatter 和 decode。Decode 卡注明 contiguous KV 与 McFlashInfer paged KV 各自的合同。
3. 复用 `wiki-template`、`PROVENANCE.yaml` 和 validation record，给 `library` 增加 `standalone` 值。记录归档 commit、原路径、源码和二进制哈希、C500/SDK/编译器、合同及正式结果。原始 hash 齐全的 run 可作为历史验证。改动过的模板记录自身版本，并在最终验收重新 build、check 和 bench。只收可运行源码、脚本及必要证据。
4. 更新 `by-template.md` 和各卡的验证状态。给 `get_code.py` 增加模板入口，按模板 ID 列出 tree 并按 provenance 校验源码哈希。库调用方继续用 variant 的 repo/commit/path 入口。

[模板 schema](../data/schemas.yaml) · [源码 CLI](../scripts/get_code.py) · [现有模板索引](../queries/by-template.md)

### P0 · 任务发现回写（复盘 §3.4）

1. 更新 `kda/prompts/task-workspace.md` 和 round-10 的任务提示，在已有 `KDA_ISSUES.md` 之外，由任务按需追加 `wiki_candidates.jsonl`。每行包含 `page_id`、`kind`、`claim`、`evidence`、`source_hash`、`shape`、`chip` 和 `sdk`。`evidence` 指到归档 commit/run、文件和符号或结果。`kind` 取 `pattern`、`variant`、`technique` 或 `template`。父任务归档时按 `page_id + claim + source_hash` 去重并审阅。证据齐全的更新现有页，待核实的留在 `candidates/` 并记理由。
2. 首条回写取 round-9 fused MLA。用固定的 `mcoplib@39511c53f37e309128284b5fd0097cbe3ee721de` 核对 `bmm.cuh` 的输出地址、q 指针和 `fused_mla_impl.cuh` 的 RoPE 输出地址。按完整表达式记录 token、head 和 lane 偏移，引用 65536×128、1048576×8 和 1048576×32 的证据。把 `baseline_overflow`、独立 reference、64 位乘加候选和结果写入实验页，再链接到 `pattern-int-overflow` 和 `mla-mcoplib-fused`。候选修复的范围以归档版本为准。基线出错的 shape 记录正确性，性能比较以可比样本为准。
3. 在已有 mcoplib 迁移说明补 Round-9 的具体 header、`cpp_extension.load` 默认模块模式的 `PYBIND11_MODULE` 要求，以及 build/log 目录的任务配置约束。M-tiled BMM 和 flat RoPE 保留各自的 shape 条件、候选状态和可比性记录。更新 `references/agent-usage.md` 与 `candidates/README.md`，沿用现有人工 promotion。

[溢出模式页](../wiki/patterns/int-overflow.md) · [FlashMLA variant](../wiki/kernels/flashmla.md) · [回写规则](../references/agent-usage.md) · [候选说明](../candidates/README.md)

### P1 · 按需阅读（复盘 §3.6、P2 页面预算）

给 `get_page.py` 加 `--summary`、`--max-chars N` 和 `--section`。摘要提供 ID、标题、用途、关键约束、验证范围、来源 ID 和章节入口。优先读取可选 `summary` 字段，旧页用首段和标题目录回退。章节读取以 Markdown 标题为边界，跳过代码块内的伪标题。限长含截断标记，JSON 保持可解析。保留裸调用的原语义，在 agent 入口先用 `query --compact`，再 `get_page --summary`，需要时展开章节或来源。

先补 `api-mctlass-conv`、`kernel-rmsnorm`、`kernel-flashmla` 和复盘列出的高频大页摘要。`20 KiB` 作为后续编辑时评估摘要和拆页的提示。长 Source 保留原文并加摘要入口，先处理最大 commit 页。首批目标是每个试点摘要不超过 2,000 字符，引用仍能定位原章或证据。

[页面 CLI](../scripts/get_page.py) · [卷积大页](../wiki/api/mctlass-conv.md) · [最大 commit 页](../sources/commits/flashattn/b04811c0e4c5.md)

### P1 · C500 dense GEMM 实测（复盘 §3.5）

沿用已可运行的库和手写 GEMM 入口，在同一块 C500 上测 BF16/FP16 的 `M=N=K` 为 512、2048、4096、8192。统一累加、输出类型、layout 和计时协议。同协议内分别记录库路径和可确认的设备实现。固定 reference、warm-up、burst、时钟记录和重复次数，保存原始结果及命令、SDK/编译器、库版本、源码和构建哈希。吞吐用 `2MNK / seconds / 1e12`。

将结果写入 `sources/experiments/exp-c500-dense-bf16-tflops.md`，同步 C500、matrix-compute 和 dense GEMM 页。报告各路径的最高观测值、对应 shape 及测量范围。C550 产品对照页收录了互相冲突的 C500 标称数据，继续保留原出处。理论上限须另有芯片规格或可追溯推导。用 round-9 的 BMM 对比时注明 shape、访存和实现差异，避免直接把 dense GEMM 比值当作 BMM 剩余 headroom。

[C500](../wiki/hardware/c500.md) · [矩阵计算](../wiki/hardware/matrix-compute.md) · [Dense GEMM](../wiki/kernels/dense-gemm.md)

### P2 · Row reduction 和 scan worked example（复盘优先级摘要）

复用 standalone 骨架。等 round-10 的 masked softmax 和 cumprod 有可核验归档后，各提炼一棵最小树。分别记录全 mask 行的支持范围和跨块扫描的累乘顺序。RMSNorm backward 可复用 row-reduction 卡的 host 协议，按两路梯度记录自己的 reference 和容差。证据不足时由 coverage 报告继续列为缺口。

## 测试与发布验收条件

下表保留实施时采用的验收条件。已通过的检查见时间线，仍待完成的事项见上表。

| 验收项 | 执行方式和通过条件 |
|---|---|
| CPU 门禁 | 通用 CI 跑 `python3 scripts/validate.py --skip-git`、`python3 scripts/check-links.py`、`python3 scripts/verify-artifacts.py`、检索评测，生成索引后跑 `git diff --exit-code -- queries`。`python3 -m pytest -q tests` 当前 51 条通过，其中部分需要 `data/repos.yaml` 指向的固定源码 checkout。将这组测试和完整 `validate.py` 放到具备这些 checkout 的 runner。实施前的 artifact 基线为 12 个 bundle、71 个文件、0 错误。根目录全量 `pytest -q` 有模板同名 `reference` 模块冲突，模板按各自的入口验收。 |
| 检索门禁 | 保留 31 条正例，Recall@5 保持 1.000，记录 MRR。另加真实 conv、scatter、transpose、RMSNorm backward、masked softmax 的 top-1 页面或合同断言，加入库复用反例、未知算子和目标版本/route 冲突等负例。评测分别记录意图命中和缺口诊断，检查退出码、JSON、预期 ID/contract 及排除项。断言失败、非法输出或 CLI 出错均以非零退出。 |
| 摘要和索引 | 试点页验收摘要字符数、章节定位、来源引用和 JSON 解析。新 operator/模板均可从索引找到。合成一个已知缺口确认 coverage 报告能展示，并在补齐证据时移出。 |
| GPU 模板与硬件数据 | 在 C500 对每棵改动后的模板跑 build、独立 reference 和至少一次正式 benchmark，核对 `--check-benchmark`、源码和二进制哈希、A/A 和时钟。硬件页的每个吞吐数字都能对应一条同协议原始数据。 |
| KDA 与知识回写 | 固定 round-10 的任务定义和待验收 Wiki 版本，回放 GEMM、masked softmax、RMSNorm backward、cumprod。每个 draft 引用适用合同或卡，并记录正确性、benchmark、clock 和 A/A 的结果。至少一个任务复用新骨架。用 round-9 候选走通一次归档审阅，从查询能定位溢出和 variant 边界。验收后更新 KDA gitlink，复核任务提示中的实际入口。 |

[结构校验](../scripts/validate.py) · [链接检查](../scripts/check-links.py) · [artifact 校验](../scripts/verify-artifacts.py) · [现有查询集](../data/query-tests.yaml) · [Wiki 测试](../tests/test_wiki.py)
