# MetaX KernelWiki 复盘与改进建议（2026-12）

复盘对象：`/mnt2/kezengxiang/inference/kerenl/MetaX-KernelWiki`（269 个
Markdown 页面，约 400 万字符）。证据来自 round-4 到 round-9 的真实 operator
任务：task 的 `docs/draft.md`、`KDA_ISSUES.md`、`STATUS.md`，round-8/9 的
agent transcript，以及本仓库的 `query.py` / `get_page.py` /
`eval-queries.py` / `validate.py` / `check-links.py` 实际输出。

一句话结论：**Wiki 的证据层和 mcTlass 侧很强，短板在“从零写常见 kernel”
的最后一公里——覆盖、检索意图、模板落地和知识回写。** 这不是内容少，而是
内容结构偏向库实现（mcTlass/McFlashInfer/mcoplib），而 operator agent
在 round-6/7/8/9 里反复遇到的恰恰是 stencil、gather/scatter、transpose、
RMSNorm backward 这类“没有库模板、需要手写”的形状。

## 0. 优先级摘要

| 优先级 | 改进 | 直接收益 |
|---|---|---|
| P0 | 补 stencil/conv、gather/scatter、transpose 的 archetype card；补 RMSNorm backward 合同 | 覆盖 round-8/10 的真实缺口 |
| P0 | 把 round-8 已验证的 standalone kernel（SwiGLU、conv2d、scatter、decode attention）提升为 Wiki 模板/变体 | 把“source-only card”变成可复用的 worked tree |
| P0 | 检索加意图/路由与“无 kernel 页”提示；加负例/缺口查询测试 | 避免 conv2d 这类查询把 agent 送到 mcTlass API 页 |
| P0 | 建立 task → Wiki 的回写通道（`wiki_candidates.jsonl`），补 round-9 的 mcoplib fused MLA 32-bit overflow | 把 KDA_ISSUES 里的可复用缺陷沉淀下来 |
| P1 | 补 C500 dense BF16/FP16 实测 TFLOPS 上限 | 让 compute-bound 优化能量化剩余 headroom |
| P1 | `get_page --summary/--max-chars` 与大页面 summary 字段 | 降低检索 token 与上下文污染 |
| P1 | `check-links` 进 CI；`eval-queries` 加负例并作为门禁；生成 coverage-gap 报告 | 防止 1 个 broken link 和“满分召回”掩盖缺口 |
| P2 | 页面大小预算、source 页摘要、row-reduction/scan 的 worked template | 长期可维护性 |

## 1. 复盘方法与总体数据

- 页面：269 个 md（`wiki/`、`sources/`、`queries/`、`references/`），
  约 4.0M 字符；类型统计：technique 27、api 24、pattern 24、kernel 15、
  hardware 6、language 5、migration 4、template 4。
- 检索自测：`python3 scripts/eval-queries.py` 输出
  `tests=31 recall@5=1.000 mrr=0.890`。31 条都是“已知页面”的查询。
- 结构校验：`python3 scripts/validate.py --skip-git` 输出
  `0 error(s), 0 warning(s)`；`python3 scripts/check-links.py` 检查 990 条
  相对链接，发现 **1 条 broken**（见 3.7）。
- 真实使用（round-8 的 4 个 transcript）：
  - attention 任务出现 74 次 `query.py`、29 次 `get_page.py`、12 次
    `grep_wiki.py` 相关调用；4 个任务合计可提取 23 条 `query.py` 命令。
  - 任务 `docs/draft.md` 明确引用了 `template-kernel-archetypes`、
    `template-mcflashinfer-batch-decode`、`hw-c500`、
    `technique-shared-memory-tiling`、`pattern-atomic-contention`、
    `kernel-activation` 等页面。
  - 实际命令多用 `--compact` / `--chip c500`，实现类查询很少带
    `--type kernel/technique` 或 `--language cuda-cpp`。
- round-9（mcoplib fused MLA）用 `hw-c500` 的 HBM 数据做包络判断，
  用 `kernel-flashmla` 的 variant ledger 定位 mcoplib `fused_mla_*`；
  Wiki 的价值是真实的，不是“文档摆设”。

## 2. 已经做得好的（改进时不要改坏）

1. **证据分级做得好。** `wiki/hardware/c500.md` 把 HBM 1843.2 GB/s 明确
   标为“由时钟和位宽推断的 ceiling”，把 1558 GB/s read-only、679 GB/s
   one-way copy、1358 GB/s read+write 标为实测，并指出不同单位/协议不可
   直接比较。round-9 的 REPORT 正是引用这组数判断 KV 已在 HBM 包络。
2. **缺陷模式页可复用。** `pattern-int-overflow` 已记录 FlashMLA paged-KV
   的 `block_table[page]*page_stride` 32-bit 溢出、sparse top-k 越界、
   split-K 32-bit 乘积、INT8 scale 偏移；每行都有 commit 证据。这是
   “模式页”应有的样子。
3. **选择阶梯和拒绝语义清楚。** `references/agent-usage.md` 的
   API → supported → experimental → refuse → no-page 顺序，以及
   `No verified preferred variant for this target.` 的固定句，让 agent
   不会把“没找到”说成“没有”。`query.py --strict` 的 exit 3 也把
   “无合同匹配”和“工具错误”分开了。
4. **archetype card 的字段完整。** `wiki/templates/kernel-archetypes.md`
   每张卡都有 mapping / memory / launch / reference and test / benchmark /
   failure modes / sources。attention 任务就是按 attention card 的
   “one block per (batch, q-head group), KV walked in tiles, online softmax,
   split-K adds a workspace and a combine step” 来设计的。
5. **库侧模板有验证记录。** 3 个 worked template 都有 C500 的
   build/test/benchmark 记录和 landing map；`queries/by-template.md` 由
   `generate-indices.py` 生成，保持同步。
6. **模式页直接指导了实现。** scatter-add 任务引用
   `pattern-atomic-contention` 的“block partial + one atomic per block”
   规则，先做了 shared-memory 累积再 flush；这不是泛泛的“注意 atomics”。
7. **结构校验干净。** `validate.py` 0 error/0 warning；schema、tags、
   version-claims 的双向链接都通过。

## 3. 核心问题与建议

### 3.1 覆盖缺口：stencil/conv、gather/scatter、transpose、RMSNorm backward

**现象与证据**

- round-8 conv2d 的 draft 原话：
  > “No cuda_cpp conv implementation template exists in the Wiki
  > (`template-mctlass-dense-gemm`, `template-mcoplib-moe-gate`,
  > `template-mcflashinfer-batch-decode` are the only worked trees and none
  > matches a direct stencil conv).”
  路径：`metax-eval/round-8/evidence/conv2d-3x3-fp32/docs/draft.md:35-38`。
- round-8 scatter 的 draft 原话：
  > “No scatter-add operator template exists (`--list-contracts` has none).”
  路径：`.../scatter-add-rows-fp32/docs/draft.md:19-20`。
- 实际查询（本仓库运行）：
  - `query.py "conv2d 3x3 stencil convolution"` 的 top 是
    `api-mctlass-conv`（score 41），后面是 `lang-mctlass`、`api-mctlass-arch-mma`；
    没有 kernel/technique 级的 direct-conv 卡。
  - `query.py "transpose 2d tiled"` 的 top 也是 `api-mctlass-conv`
    （score 19），后面是 `kernel-activation`、`technique-swizzling`；
    没有 transpose 页。
  - `query.py "scatter add atomics duplicates"` 的 top 是
    `pattern-atomic-contention`（22），后面是 MoE imbalance、reduction
    bottleneck、RMSNorm；没有 gather/scatter 的 operator card。
  - `query.py --list-contracts` 没有 conv2d、scatter-add、masked-softmax、
    transpose、rmsnorm-backward 的 contract。
- `wiki/kernels/rmsnorm.md` 只有 `rmsnorm-textbook`、
  `rmsnorm-fused-add`、`rmsnorm-qk-per-head` 三个 forward 合同；
  `grep -i "backward\|grad"` 无结果。round-10 的
  `rmsnorm-backward-bf16` 任务没有可用的 backward 合同。
- `queries/by-kernel-type.md` 没有 conv/scatter/softmax/transpose 条目。

**原因**

Wiki 的 kernel 页主要来自“某个库里已经有的实现”（mcTlass conv、mcoplib
RMSNorm、FlashMLA 等）。这些页回答“库怎么做”，不回答“没有库时从零怎么写”。
agent 在 KDA 任务里要的是后者：一张 stencil 卡（halo、padding、边界、tile）、
一张 gather/scatter 卡（重复索引、原子性、确定性）、一张 transpose 卡
（bank conflict、swizzle、tile），以及 RMSNorm backward 的公式和合同。
缺了这些，agent 只能从 `technique-shared-memory-tiling` 和通用 tiling 原则
自己推导；conv2d 任务确实这么做了，但这正是“模板”应该消除的成本。

**建议**

1. 在 `wiki/templates/kernel-archetypes.md` 增加三张卡：
   - **Stencil / convolution**：2D/1D halo、padding/边界、输出 tile 与输入
     tile 的重叠、shared-memory 复用、tail 形状；reference 要含
     padding 省略、kernel flip、bias 省略三个负例。
   - **Gather / scatter**：重复索引的累加顺序、atomic vs 排序/分段、
     确定性 vs 容差、hot address、输出清零；reference 用 `np.add.at`。
   - **Transpose / layout**：tile+swizzle、bank conflict、读写合并、
     非方形/非 2 的幂、padding。
2. 在 `wiki/kernels/rmsnorm.md` 增加 `rmsnorm-backward` 合同：
   `r_t = sqrt(mean(x^2)+eps)`、`grad_x = (w*gy)/r - x*sum_h(w*gy*x)/(H*r^3)`、
   `grad_weight[j] = sum_t gy[t,j]*x[t,j]/r_t`；列出 bf16/fp32 输出、
   `pending` 字段（eps、reduction dtype、grad_weight dtype）。
3. 增加 operator aliases：`conv2d`/`convolution`/`stencil`、
   `scatter-add`/`index-add`、`masked-softmax`、`transpose`。
4. 至少给一个“从零写”的 worked template（见 3.3），让 card 不总是
   source-only。

**验证**

把这几个查询写进 `data/query-tests.yaml`（含负例/缺口），要求 top-1 落在
新 card / 新 contract 或明确返回“no kernel page”；round-10 的四个任务
（GEMM、masked softmax、RMSNorm backward、cumprod）在 draft 里引用新页面。

### 3.2 检索意图与路由：库 API 页会压过“从零写”的需求

**现象与证据**

- conv2d 的实际命令是
  `query.py "conv2d convolution 3x3 fp32" --chip c500 --compact`；
  top 是 `api-mctlass-conv`。agent 在 draft 里专门解释：
  “`api-mctlass-conv` documents the mcTlass implicit-GEMM path, which is a
  different language/build and is not used here.”
- transpose 查询的 top 也是 `api-mctlass-conv`，与 transpose 无关。
- `query.py` 默认是关键词打分；`--type`/`--language` 是可选过滤，但
  round-8 的实际命令里很少用。`--strict` 只在 contract 查询下 exit 3，
  文本查询找不到 kernel 页时仍 exit 0 并给出一堆 API 页。
- 结果里没有“这些 top hits 是 API 页；没有 kernel/technique 页匹配
  direct-conv”的提示。agent 必须自己从 templates 列表和 draft 推断。

**原因**

Wiki 的 API 页很多、约束文本很长、关键词密度高（`conv`、`tile`、
`layout`、`shared`），在纯关键词打分下会压过通用的 technique/card。
对“复用库”的查询这是对的；对“从零写一个 `.cu`”的查询，它把 agent
送到另一个语言/构建体系，浪费一轮上下文。

**建议**

1. `query.py` 增加意图/路由参数（或对 `--language cuda-cpp` 自动生效）：
   - `--intent write|reuse|debug`；`write` 时对 `wiki-api` 降权，
     对 `wiki-template`/`wiki-technique`/`wiki-kernel` 升权。
   - `--route cuda-cpp|mctlass|tilelang|mctriton`，映射到
     `language` 过滤并对 API 页降权。
2. 文本查询在结果头部加一行诊断：如“top hits are API pages; no
   kernel/technique page matched `direct conv`”。这比让 agent 读 5 个
   API 页再自己否定要省得多。
3. 在 `SKILL.md` 的 “Write a new operator” 路径里明确：
   `query.py "<op>" --type kernel --type technique --language cuda-cpp
   --compact`（或新的 `--intent write`），并先看 archetype card 再看 API。
4. 把 round-8 的 conv2d/transpose/scatter 查询作为回归用例（见 3.3/3.7）。

**验证**

同一组查询在改动后 top-1 应是 card/technique 或明确 no-page 提示；
`eval-queries.py` 增加 top-1 route accuracy 指标。

### 3.3 模板断层：3 个 worked template 都是库原生，standalone 成果没有回流

**现象与证据**

- `wiki/templates/` 只有 3 个 worked tree：`operator-template-mcoplib-moe-gate`、
  `operator-template-mctlass-dense-gemm`、
  `operator-template-mcflashinfer-batch-decode`；全部是库原生（mcoplib /
  mcTlass / McFlashInfer）的 build 体系。
- attention 任务明确拒绝 `template-mcflashinfer-batch-decode`：
  > “it is a paged-KV PyTorch extension (page table, plan/run, JIT-rendered
  > config) while this task is a standalone `.cu` with a contiguous
  > `[S,Hkv,D]` cache and no torch dependency.”
  路径：`.../attention-decode-bf16/docs/draft.md:23-28`。
- swiglu 任务引用 elementwise card，但 card 自己写的是
  “source-evidence only and has no worked template”；draft 原话：
  “the card is source-evidence only and has no worked template.”
  路径：`.../swiglu-bf16/docs/draft.md:18-20`。
- round-8 已经产出 4 个 C500 验证过的 standalone kernel：
  - SwiGLU `vec8_fast`：main 2.979x，3 个 formal run；
  - conv2d tiled：main 8.396x，1 个 formal run；
  - scatter-add hybrid：main 1.381x，1 个 formal run；
  - decode attention grouped split-KV：main 29.182x，2 个 formal run。
  源码、脚本、reference、benchmark.json、STATUS.md 都在
  `metax-eval/round-8/evidence/<task>/`，但 **没有一个进入 Wiki**。
- round-9 的 mcoplib fused MLA 优化（64-bit offset、M-tiled BMM、
  flat rope slots）也只有 REPORT.md 和任务工作区，没有进 Wiki 的
  variant/technique 页。

**原因**

当前 Wiki 模板的定位是“库的落地地图”，不是“语言无关的 kernel 骨架”。
但 KDA 任务几乎都是 standalone `.cu` + cucc；agent 需要的是
build/host I/O/reference/benchmark/evidence 的骨架，再叠 archetype card。
round-8 已经用真实证据把 elementwise、stencil、gather/scatter、attention
的骨架跑通了，但没有回写机制，成果留在 eval archive 里。

**建议**

1. 增加一个 **standalone CUDA-C++ template skeleton**（不是库模板）：
   - cucc 单 TU 构建、runner 的 check/bench 两种模式、输入生成、
     reference 调用、`benchmark.json` 的 canonical 字段；
   - 与 archetype card 组合使用：skeleton 负责 build/host/evidence，
     card 负责 mapping。
   - 直接把 round-8 swiglu 的 `src/kernel.cu` + `scripts/` 作为
     elementwise 的 worked tree（保留 C500 validation record 和
     benchmark 数据）。
2. 增加 `operator-template-standalone-stencil-conv.md`（conv2d round-8）
   和 gather/scatter 的 worked tree；attention 的 standalone split-KV
   可以作为 attention card 的第二个 worked tree（与 McFlashInfer 的
   paged 版本并列，标注适用/不适用）。
3. 更新 `kernel-archetypes.md` 的 “Worked template” 列：把
   elementwise、stencil/conv、gather/scatter 从 “none yet” 改为对应模板；
   在 frontmatter 的 `validated_cards`/`unverified_cards` 里如实更新。
4. 在 `references/agent-usage.md` 的 promotion 段落加一条：
   “standalone KDA 任务通过 correctness+benchmark 后，把
   `src/`+`scripts/`+`benchmark.json` 作为 template 的最小树回写；
   不要求库原生。”

**验证**

新模板必须在 C500 上 build + 跑 reference + 一次 benchmark（或复用
round-8 的 hash/结果）；`get_code.py`/`by-template.md` 能列出；
round-10 的 GEMM/softmax/RMSNorm backward/cumprod 至少有一个从新
skeleton 起步。

### 3.4 知识回写：KDA_ISSUES 里的缺陷没有沉淀到 pattern/variant

**现象与证据**

- `wiki/patterns/int-overflow.md` 已有 4 类溢出：FlashMLA paged-KV、
  sparse top-k、split-K 乘积、INT8 scale；每行有 commit 证据。
- round-9 发现 mcoplib `bmm.cuh` 的 q_input 输出偏移用 `uint32_t`，
  在 `(q_len-1)*heads*576 >= 2^32`（65536×128、1048576×8、1048576×32）
  时损坏，基线 cosine 0.86–0.89；候选改 64-bit 后 margin 0.999。
  但：
  - `pattern-int-overflow.md` 没有这一行；
  - `wiki/kernels/flashmla.md` 的 `mla-mcoplib-fused` 变体 notes 只写了
    `d63f1b4`/`d664aeb` 两次 accuracy fix，没有 overflow；
  - round-9 的 KDA_ISSUES（无 include guard、`PYBIND11_MODULE` stub、
    build log dir 与 build 目录重叠）也没有进 Wiki。
- round-8/9 的 agent 在隔离 workspace 里写 `KDA_ISSUES.md`，没有写 Wiki
  的权限/路径；父会话只在 eval 归档，没有回写。

**原因**

RSI 的 “knowledge reuse” 环节缺一个明确的 task→Wiki 管道。agent 的发现
留在 `metax-eval/round-X/evidence/*/KDA_ISSUES.md`，下一个 agent 不会读到；
同一个 32-bit overflow 可能在下一个 mcoplib 任务里再次踩到。

**建议**

1. 在 task workspace 约定一个 `wiki_candidates.jsonl`（或
   `docs/wiki_candidates.md`），每行：
   `{page_id, kind: variant|pattern|technique, claim, evidence, source_hash,
   shape, chip, sdk}`。AGENT_TASK 要求 agent 在发现可复用缺陷时追加。
2. 父会话在 round archive 时 triage：能直接补的补到
   `pattern-int-overflow`、variant notes、`KDA_ISSUES` 对应页；
   不能补的进 `candidates/` 待复核。
3. 把 round-9 的 mcoplib fused MLA 作为第一个回写样例：
   - 在 `pattern-int-overflow` 加一行 mcoplib `bmm.cuh` q_input offset；
   - 在 `mla-mcoplib-fused` 的 notes 加“known issue: 32-bit q_input
     offset at large q_len; candidate uses int64”；
   - 新建/扩展一个 `technique-mcoplib-porting` 页，记录
     “headers 无 include guard，只能 include 一次；torch cpp_extension
     需要 PYBIND11_MODULE stub”。
4. 在 `references/agent-usage.md` 的 promotion 段落明确这个 schema 和
   triage 责任。

**验证**

下一个 mcoplib/FlashMLA 任务的查询能直接命中新行/notes；
`pattern-int-overflow` 的 sources 增加 round-9 的 exp/benchmark。

### 3.5 计算上限证据：C500 的 dense BF16/FP16 没有“可量化”的上限

**现象与证据**

- round-9 REPORT 原话：
  > “The Wiki has no documented C500 BF16 peak — its only measured dense
  > BF16 entry is 12.1 TFLOPS for torch.matmul at 512³ — so the remaining
  > headroom cannot be quantified without hardware counters.”
  路径：`metax-eval/round-9/evidence/REPORT.md` 的 §8.3 段。
- `wiki/hardware/c500.md` 的 HBM 数据很完整（1843.2 推断、1558 实测读、
  679 单程 copy、1358 读写），但没有 dense BF16/FP16 TFLOPS 的
  “measured ceiling”表。
- `wiki/kernels/dense-gemm.md:326` 和 `wiki/languages/tilelang-maca.md:102`
  里的 `torch.matmul 0.0223 ms / 12.053 TFLOPS` 是 512³ 的小 shape
  库结果；它不是硬件 peak，也没有说明 shape/协议。
- `wiki/hardware/c550.md` 有 “FP16/BF16 ~280 TFLOPS（source-reported）”，
  C500 页面没有对应条目；两者不可直接类比。

**原因**

operator agent 在 compute-bound 形状上需要“我现在 30–38 TF，离上限多远？”
这个分母。只有 HBM 包络不足以判断 BMM/GEMM 的剩余优化空间；12.1 TF
的小 shape 结果会误导（它测的是库开销，不是峰值）。

**建议**

1. 新增 `sources/experiments/exp-c500-dense-bf16-tflops.md`：
   - 用同一个 runner 测 dense BF16/FP16 GEMM 在 512、2048、4096、8192
     的 TFLOPS；记录 shape、block tile、warm-up、clock、SDK/compiler、
     binary hash；
   - 明确“库结果 vs 手写 kernel vs 理论上限”。
2. 在 `wiki/hardware/c500.md` 和 `wiki/hardware/matrix-compute.md`
   增加一行 “measured dense BF16 ceiling (this SDK, this shape)”，
   并给 `torch.matmul 12.1 TF @512³` 标注“library small-shape, not peak”。
3. 在 `dense-gemm.md`/`tilelang-maca.md` 的 12.1 TF 处加同样的 scope 注脚。

**验证**

round-9 的 absorb BMM 30–38 TF 能否用新上限解释；下一个 GEMM 任务的
plan 能引用 measured ceiling 而不是猜。

### 3.6 检索输出体量与“摘要优先”

**现象与证据**

- 页大小：`wiki/api/mctlass-conv.md` 67 KB、`wiki/kernels/rmsnorm.md`
  32 KB、`wiki/kernels/flashmla.md` 28 KB；最大的 source commit 页
  188 KB（`sources/commits/flashattn/b04811c0e4c5.md`）。
- `get_page.py` 只有 `--follow-sources`、`--body-only`、
  `--frontmatter-only`、`--json`、`--list-sources`，没有
  `--summary`/`--max-chars`/按 section 截取。
- `get_page.py api-mctlass-conv` 输出 67 KB；`kernel-flashmla` 28 KB；
  `--follow-sources` 30 KB。
- `query.py ... --compact` 的 conv2d 输出只有 1.6 KB；不带 `--compact`
  时会打印完整 constraints（`api-mctlass-conv` 的 constraints 很长）。
- round-8 的实际命令常用 `--compact | head -60`，说明 agent 已经在
  手动限流；round-9 只需要 HBM 一行，却要读 28 KB 的 flashmla 页。

**原因**

Wiki 的页面是“证据全量”，不是“检索摘要”。对 agent 来说，先给
“这个页解决什么/关键约束/适用条件”，再按需展开，比一次灌 67 KB 更省
context，也更不容易把注意力带偏。

**建议**

1. `get_page.py` 增加：
   - `--summary`（打印 frontmatter + 前 N 行/摘要字段）；
   - `--max-chars N`（截断并提示用 `--section` 看全文）；
   - `--section "<heading>"`（只取某一节）。
2. 对 >20 KB 的页面在 frontmatter 增加 `summary:`（3–5 行）或
   `key_constraints:`；`query.py` 默认输出 summary，`--full` 才展开。
3. `references/agent-usage.md` 的检索段落加“先 summary，再按需
   `get_page --section`”，并给一个大页面例子（mctlass-conv 67 KB）。

**验证**

同一查询的 token 数下降；agent 的 `head -60` 手工限流减少；
`--summary` 的字段与全文不矛盾。

### 3.7 验证与 CI：`validate` 绿不等于链接/覆盖/检索都绿

**现象与证据**

- `python3 scripts/validate.py --skip-git` → `0 error(s), 0 warning(s)`。
- `python3 scripts/check-links.py` → `990 relative link(s), 1 broken`：
  `wiki/templates/operator-template-mctlass-dense-gemm.md:122` 的 epilogue
  链接少了 `api/` 一级，指向了 `wiki/` 下的同名文件，应为
  `wiki/api/mctlass-epilogue.md`。`validate.py` 不检查相对链接。
  （本次已修复；修复后 `check-links.py` 应显示 0 broken。）
- `eval-queries.py` 是手动运行；31 条测试全部是“已知页面”，没有
  “应该返回 no page / 应该返回 card 而不是 API”的负例或缺口用例。
- `queries/` 是生成的，但没有一个“哪些 operator/archetype 没有页面/模板”
  的 coverage-gap 报告；`by-kernel-type.md` 里没有 conv/scatter/softmax/
  transpose，但也不会显式说“缺”。

**原因**

校验分成了“结构校验”和“链接/检索质量”两层，但第二层没有进门禁；
`eval-queries` 的 100% recall 只证明“已知页面能找到”，不证明“新
operator 的查询会落到正确层级”。这正是 round-8 conv2d 查询 top 是
mcTlass API 页的原因。

**建议**

1. 修掉这 1 条 broken link；把 `check-links.py` 加进 `validate.py`
   （或 CI 的必跑项）。
2. `data/query-tests.yaml` 增加负例/缺口用例：
   - `conv2d 3x3 stencil cuda-cpp` → 期望新 stencil card 或
     `template-kernel-archetypes`，且明确“no direct-conv API page”；
   - `scatter add duplicates` → `pattern-atomic-contention` +
     新 gather/scatter card；
   - `transpose 2d tiled` → 新 transpose card；
   - `rmsnorm backward` → 新 `rmsnorm-backward` 合同；
   - `masked softmax` → `kernel-reduction-scan`/新 row-reduction card。
3. `eval-queries.py` 增加指标：top-1 是否落在期望的 type/route；
   负例是否给出 no-page 提示；recall 下降则 CI fail。
4. `generate-indices.py` 增加 `queries/coverage-gaps.md`：
   列出所有 operator contract/archetype 中“无 kernel/template 页”的项，
   作为下一轮写卡片的 backlog。

**验证**

CI 绿；新负例通过；`coverage-gaps.md` 能列出 conv/scatter/transpose/
rmsnorm-backward 等已知缺口。

### 3.8 索引、别名与合同：常见 operator 名字没有入口

**现象与证据**

- `data/aliases.yaml` 有 kernel families（rmsnorm、layernorm、
  flash-attention、flash-mla、paged-attention、grouped-gemm 等），
  但 `grep -iE "conv|scatter|softmax|transpose|gather|cumprod"` 无结果。
- `query.py --list-contracts` 有 rmsnorm、segmented-scan（含 cumprod
  aliases）、grouped/masked-grouped、scaled-gemm；没有 conv2d、
  scatter-add、masked-softmax、transpose、rmsnorm-backward。
- `queries/by-kernel-type.md` 有 `kernel-reduction-scan`（cumprod），
  但没有 conv/scatter/softmax/transpose 的 kernel 条目。

**原因**

别名/合同主要围绕已有页面和库 API 建；新 operator 的常见叫法
（conv2d、scatter-add、masked-softmax、transpose）没有映射，查询只能靠
关键词偶然命中，容易落到 pattern/API 页。

**建议**

1. 在 `aliases.yaml` 增加 operator → 新 card/contract 的映射：
   `conv2d`/`convolution`/`stencil` → `kernel-stencil-conv`（新）；
   `scatter-add`/`index-add` → `kernel-gather-scatter`（新）；
   `masked-softmax` → `kernel-reduction-scan` 或新 row-reduction 页；
   `transpose`/`transpose-2d` → 新 transpose 页。
2. 给新卡/新页写 `contracts:` 块（operator、aliases、semantics、
   variants、match、fields、pending），照 `rmsnorm-textbook` 的格式；
   这样 `--operator ... --contract ... --strict` 也能用。
3. `generate-indices.py` 生成 `queries/by-operator.md`（operator →
   contract → page/variant），和 `by-template.md` 并列。

**验证**

`--list-contracts` 能列出新 operator；`--operator conv2d --contract
layout=NCHW --strict` 不再 exit 3；`by-operator.md` 生成。

## 4. 落地清单（按文件/命令）

| 改动 | 文件/命令 | 具体例子 | 期望效果 |
|---|---|---|---|
| 修 broken link | `wiki/templates/operator-template-mctlass-dense-gemm.md:122` | 相对路径少了 `api/` 一级，应为 `wiki/api/mctlass-epilogue.md` | `check-links` 0 broken |
| 新增 stencil/gather-scatter/transpose 卡 | `wiki/templates/kernel-archetypes.md` | 按现有卡的 mapping/memory/launch/test/benchmark/failure modes 写 | round-8 类任务有卡可依 |
| 新增 RMSNorm backward 合同 | `wiki/kernels/rmsnorm.md` | `contract_id: rmsnorm-backward`，grad_x/grad_weight 公式 | round-10 backward 任务可直接选型 |
| 提升 round-8 standalone kernel | `wiki/templates/operator-template-standalone-*.md` + `artifacts/templates/` | swiglu/conv2d/scatter/attention 的 `src/`+`scripts/`+`benchmark.json` | elementwise/stencil/gather 从 source-only 变 worked |
| 检索意图/路由 | `scripts/query.py` | `--intent write` 或 `--route cuda-cpp`；top-1 诊断行 | conv2d 查询不再首选 mcTlass API |
| 负例/缺口测试 | `data/query-tests.yaml`、`scripts/eval-queries.py` | conv2d/scatter/transpose/rmsnorm-backward 的 expected sets | 100% recall 不再掩盖缺口 |
| 回写 round-9 溢出 | `wiki/patterns/int-overflow.md`、`wiki/kernels/flashmla.md` | mcoplib `bmm.cuh` uint32 q_input offset 行 | 下一个 mcoplib 任务直接看到 |
| task→Wiki 回写 schema | `AGENT_TASK.md`、`references/agent-usage.md` | `wiki_candidates.jsonl` 字段 | KDA_ISSUES 不再留在 eval archive |
| C500 compute ceiling | `sources/experiments/exp-c500-dense-bf16-tflops.md`、`wiki/hardware/c500.md` | 512/2048/4096/8192 的 BF16 TFLOPS | compute-bound 优化有分母 |
| summary-first | `scripts/get_page.py`、大页面 frontmatter | `--summary`、`--max-chars`、`--section` | 检索 token 下降 |
| links/coverage gate | `scripts/validate.py`、`scripts/generate-indices.py` | `check-links` 必跑；`queries/coverage-gaps.md` | 结构/覆盖同时绿 |
| aliases/contracts | `data/aliases.yaml` | conv2d/scatter-add/masked-softmax/transpose | 常见名字有入口 |

## 5. 验证方案

1. **结构**：`python3 scripts/validate.py --skip-git` 0/0；
   `python3 scripts/check-links.py` 0 broken（当前 1）。
2. **检索**：`python3 scripts/eval-queries.py` 现有 31 条 recall@5 不降；
   新增 5–8 条负例/缺口用例通过；top-1 route accuracy 记录在输出里。
3. **实际回放**：用 round-8 的原始查询命令重跑：
   - `query.py "conv2d convolution 3x3 fp32" --chip c500 --compact`
     的 top-1 应是 stencil card/technique，或明确 no-page；
   - `query.py "scatter add atomics duplicates"` 的 top-1 应是
     gather/scatter card + `pattern-atomic-contention`；
   - `query.py "rmsnorm backward gradient"` 应命中新合同。
4. **任务验证**：round-10 的 GEMM/masked softmax/RMSNorm backward/
   cumprod 四个任务在 `docs/draft.md` 引用新页面，且 KDA 证据链
   （`--check-benchmark`、clock、A/A）通过。
5. **模板验证**：新 standalone template 在 C500 上 build + reference +
   一次 benchmark；把 hash/命令/结果写进模板的 validation record。
6. **回写验证**：round-9 的 `pattern-int-overflow` 新行和
   `flashmla.md` notes 能在下一次 mcoplib 任务的查询结果里出现；
   `wiki_candidates.jsonl` 至少有一条被 triage。

## 6. 证据索引（可复跑）

- 页面统计：
  `python3 - <<'PY'`（见本次复盘；269 md，4.0M chars；类型计数）。
- 检索自测：`python3 scripts/eval-queries.py`
  → `tests=31 recall@5=1.000 mrr=0.890`。
- 结构：`python3 scripts/validate.py --skip-git` → 0/0；
  `python3 scripts/check-links.py` → 990 links, 1 broken（模板第 122 行）。
- 缺口查询（本次实际输出）：
  - `conv2d 3x3 stencil convolution` → `api-mctlass-conv`(41)、
    `lang-mctlass`(9)、`api-mctlass-arch-mma`(7)；
  - `transpose 2d tiled` → `api-mctlass-conv`(19)、
    `kernel-activation`(16)、`technique-swizzling`(16)；
  - `scatter add atomics duplicates` → `pattern-atomic-contention`(22)、
    `pattern-moe-expert-imbalance`(20)、`pattern-reduction-bottleneck`(17)；
  - `rmsnorm backward gradient` → `kernel-rmsnorm`(26)（无 backward 合同）。
- round-8 任务引用：
  - `metax-eval/round-8/evidence/conv2d-3x3-fp32/docs/draft.md:31-41`；
  - `.../scatter-add-rows-fp32/docs/draft.md:17-27`；
  - `.../attention-decode-bf16/docs/draft.md:17-32`；
  - `.../swiglu-bf16/docs/draft.md:16-24`。
- round-9 证据：
  - `metax-eval/round-9/evidence/REPORT.md`（§8.3 的 C500 BF16 缺口；
    mcoplib fused MLA 32-bit offset）；
  - `.../KDA_ISSUES.md`（installed extension 差异、无 include guard、
    PYBIND11 stub、A/A 噪声）。
- 大页面：`wiki/api/mctlass-conv.md` 67 KB、`wiki/kernels/rmsnorm.md`
  32 KB、`wiki/kernels/flashmla.md` 28 KB；最大 source commit 页 188 KB。
