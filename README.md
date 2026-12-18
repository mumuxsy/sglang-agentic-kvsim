# sglang-agentic-kvsim

**简体中文** | [English](README_EN.md)

[![Dataset on ModelScope](https://img.shields.io/badge/Dataset-ModelScope-624aff?logo=modelscope)](https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces)
[![Studio on ModelScope](https://img.shields.io/badge/Studio-ModelScope-0d9488)](https://modelscope.cn/studios/mumu0718/sglang-agentic-kvsim)
[![CI](https://github.com/mumuxsy/sglang-agentic-kvsim/actions/workflows/ci.yml/badge.svg)](https://github.com/mumuxsy/sglang-agentic-kvsim/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

给 SGLang 推理工程师和研究者准备的多轮智能体轨迹集、闭环回放器与纯 CPU 离线 KV 缓存仿真工具。不需要租用 GPU 集群，在普通笔记本或 CPU 服务器上就能评估 `lru`、`slru`、`tlru`、`priority` 四种 RadixCache 逐出策略、规划 L1 显存与 L2 内存 HiCache 容量，并在几分钟内给出带时序敏感度预警的部署建议。

- 源码仓库：https://github.com/mumuxsy/sglang-agentic-kvsim
- 魔搭公开数据集（含全量 393 条规范化 Weka 轨迹、真实文本 SWE-bench 切分与 2026 年 12 月实采 DeepSeek-Flash 编码代理轨迹）：https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces
- 魔搭在线交互工作台：https://modelscope.cn/studios/mumu0718/sglang-agentic-kvsim
- 详细技术报告：[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- 上游 SGLang 补丁包（4 份补丁均已在 `sgl-project/sglang` 主干 `70dae2b0` 与 `aac935ce` 上验证通过）：[upstream_prs/PATCH_VERIFICATION.md](upstream_prs/PATCH_VERIFICATION.md)
- 快速上手 Notebook：[notebooks/sglang_agentic_kvsim_quickstart.ipynb](notebooks/sglang_agentic_kvsim_quickstart.ipynb)
- 变更日志与贡献指南：[CHANGELOG.md](CHANGELOG.md) | [CONTRIBUTING.md](CONTRIBUTING.md)

---

## 为什么需要这个工具

在传统存储缓存和单轮静态请求里，拿重用距离跑一遍 Mattson 栈算法或 SHARDS 空间采样（FAST '15），命中率误差通常不到 1 个百分点。但把同样的方法直接套到多轮编码智能体（如 Claude Code、OpenHands）上，离线预测和真实 SGLang 服务器会差出将近 30 个百分点。

原因并不神秘。我们剖析了 SemiAnalysis 公开的 393 条 AgentX Weka 轨迹（2,090 个会话、68,266 轮请求、68.91 亿输入 token）以及 SWE-bench OpenHands 真实文本对话轨迹，发现有四个真实运行机制会同时打破传统缓存假设：

1. **闭环依赖与子代理扇出汇聚**：智能体下一轮什么时候发出，取决于上一轮和所有并行的子代理何时完成，再叠加工具执行的思考时间（子代理占 Weka 语料总请求的 58.33%）。按静态时间戳开环回放会把原本错开的并发工作集挤到一起。
2. **并发锁定与批级淘汰**：正在 prefill 或 decode 的请求会通过 `lock_ref` 锁住前缀树节点，逐出器不能动它们。即便事后抄下真实服务器的精确提交顺序去跑串行 LRU，误差依然高达 4.61 到 6.07 个百分点。
3. **非单调前缀、页对齐与四类真实逐出树**：真实编码会话并非每次都只往末尾追加，14.25% 的相邻主代理轮次会出现分支改写或上下文压缩回退；同时 SGLang 强制保留至少 1 个未命中 token 并按 `page_size` 向下对齐，`slru`、`tlru`、`priority` 的保护队列、高水位裁剪与提示边界拆分只能靠复用 SGLang 生产内核来精确还原。
4. **步级前向耗时决定锁释放次序**：在 chunked prefill 交错执行和 overlap 调度下，每步前向算多慢直接决定谁先完成、谁先释放锁定前缀，从而把不同会话推进完全不同的逐出分支。

![五层受控机理消融与 20 格全矩阵消融对照](docs/figures/fig2_five_level_mechanism_ablation.svg)

在完全相同的 `weka_eval_matrix` 访问流上，五层受控机理消融把每一层误差拆得一清二楚（详细数据见 [reports/mrc_mechanism_ablation.md](reports/mrc_mechanism_ablation.md)，纯 CPU 13 秒可复现）：

| 消融层级（`weka_eval_matrix`, 5 档容量 `lru`） | 相对真机 MAE (pp) | MaxAE (pp) | 暴露出的误差来源 |
| --- | ---: | ---: | --- |
| L1: 精确 Mattson 重用距离 MRC（按到达序） | 29.1370 | 50.9662 | 缺少闭环依赖与并发工作集约束 |
| L2: SHARDS 空间采样（`R=0.10`） | 28.9876 | 50.8614 | 相对 L1 仅差 **0.1494 pp**（采样本身很准，但串行模型失真） |
| L3: 真实服务器提交序串行 LRU（先知顺序） | 4.6112 | 7.8506 | 消除到达序偏差后，并发 `lock_ref` 锁定与批级淘汰仍造成 4.6 pp 误差 |
| L4: 未校准线性耗时闭环 HiSim | 2.3648 | 5.0880 | 接入生产 RadixCache 内核，但未校准步耗时仍未过 2.0/5.0 pp 门禁 |
| L5: 校准步耗时闭环 HiSim | **0.3563** | **0.9884** | 补齐物理骨干 + 残差步耗时后，一举进入 1.0 pp 优秀线 |

---

## 30 秒零门槛上手

核心包采用轻量纯 Python 打包（构建后的 wheel 体积不到 700 KiB），内置了 6 套常用模型与硬件预设（`qwen3-0.6b-rtx4090`、`qwen3-0.6b-rtx4090-sync`、`qwen3-0.6b-rtx4090-overlap-cg`、`qwen3-1.7b-rtx4090`、`qwen3.5-4b-rtx4090`、`qwen3-256k-cpu`）以及 4 份微型样例轨迹（`sample:weka-mini`、`sample:swebench-mini`、`sample:deepseek-flash-mini`、`sample:synthetic`）。安装完成后，在任意目录都能直接运行，不需要克隆仓库或手工指定配置文件路径。

### 官方留出评测 3 步最短复现路径

面向课题 3.2 的核心评测流程（四策略 `lru`/`slru`/`tlru`/`priority` × 多档容量对比真实 SGLang Server 命中率，并以 `kvsim verify` 执行失败关闭的完整性校验）：

```bash
# 1. 核对本地环境与全部已存档数据、配置与报告口径（纯离线，约 2 秒）
kvsim doctor && python scripts/verify_release_manifest.py

# 2. 在固定预设下对任意公开或留出轨迹运行纯 CPU 四策略离线仿真与敏感度扫描
kvsim recommend \
  --preset qwen3-0.6b-rtx4090 \
  --dataset sample:weka-mini \
  --capacities 28672,45056 \
  --policies lru,slru,tlru,priority \
  --workers 4

# 3. 拿到真实 SGLang Server 回放目录与仿真目录后，直接核对逐格误差、完整性门禁与首分叉归因
kvsim diagnose --server-records /path/to/server/records.jsonl --sim-records /path/to/sim/records.jsonl --miss-attribution
```

为帮助维护者直接判断适用边界，除下表主矩阵外，我们也主动保留了两类代表性反例供核查：一是跨页大小与跨分块泛化测试中，排除原校准配置后其余 8 个跨配置格的平均绝对误差为 `0.3086 pp`（10 格整体 `0.2773 pp`）；二是 12 格插件式自定义策略实机验证中，4 格总体命中率为 `0.0000 pp`，其中 2 格逐请求完全一致、另 2 格存在逐请求正负误差抵消（`weka_eval_heldout@28672` 上逐请求绝对差异分别为 `3.62 pp` 与 `4.08 pp`）。

### 1. 基础安装（无需 GPU，立即可跑环境自检、轨迹统计与 MRC 消融）

```bash
pip install git+https://github.com/mumuxsy/sglang-agentic-kvsim.git

kvsim doctor
kvsim presets
kvsim demo --no-hisim --html-report /tmp/kvsim_demo.html
kvsim stats --dataset sample:swebench-mini
```

### 2. 开启完整纯 CPU 闭环仿真与策略推荐

离线闭环仿真在纯 CPU 上调用 SGLang 生产调度器与 `sglang-simulator`（无需 GPU 驱动或真实权重文件，模型结构 JSON 已内置于包内）：

```bash
pip install sglang==1.0.0
git clone https://github.com/sgl-project/sglang.git
pip install -e ./sglang/tools/sglang-simulator

# 一行命令运行闭环仿真（支持逗号或空格分隔的参数，任意工作目录可用）
kvsim simulate \
  --preset qwen3-0.6b-rtx4090 \
  --dataset sample:weka-mini \
  --policy slru \
  --max-total-tokens 45056

# 一行命令在纯 CPU 上试验自定义淘汰策略（通过 SGLang 官方 register_tree_core_backend 接口挂载）
kvsim simulate \
  --preset qwen3-0.6b-rtx4090 \
  --dataset sample:weka-mini \
  --custom-policy ws_srpt \
  --max-total-tokens 45056

# 一行命令对 2026 混合架构 Qwen3.5-4B（24 层线性注意力 + 8 层全注意力）运行离线仿真
kvsim simulate \
  --preset qwen3.5-4b-rtx4090 \
  --dataset sample:deepseek-flash-mini \
  --policy slru \
  --max-total-tokens 45056

# 一行命令定位首分叉、自动归类误差根因，并输出 M0 冷数据 / M1 内存救回 / M2 淘汰浪费拆解
kvsim diagnose \
  --server-records /path/to/server/records.jsonl \
  --sim-records /path/to/sim/records.jsonl \
  --miss-attribution

# 一行命令执行四策略纯 CPU 寻优 + ±5% 时序敏感度风险预警 + 导出离线独立 HTML 报告
kvsim recommend \
  --preset qwen3-0.6b-rtx4090 \
  --dataset sample:swebench-mini \
  --capacities 28672,45056 \
  --policies lru,slru,tlru,priority \
  --workers 4 \
  --html-report /tmp/kvsim_recommendation.html
```

### 3. 在自己的真实 GPU 与业务日志上使用

```bash
# 把 OpenAI/SGLang 代理日志、Anthropic Messages API、ShareGPT 或 SWE-bench 文本对话转为规范化轨迹（需 pip install ".[text]"）
# 注：非严格追加的历史改写与截断轮次会自动清除不一致的 chat messages，保证 /generate 与仿真 token 序列一致
kvsim convert-text-traces \
  --input /path/to/chat_traces.jsonl \
  --output /tmp/my_agentic_trace.jsonl.gz \
  --dataset-name my_coding_agent \
  --tokenizer-path Qwen/Qwen3-0.6B

# 使用零阻塞 CUDA-Event 采集器在目标 GPU 上一键校准（支持原生 overlap + CUDA Graph）
kvsim calibrate-server \
  --model-path /path/to/Qwen3-1.7B \
  --dataset /tmp/my_agentic_trace.jsonl.gz \
  --collector-mode cuda_event \
  --enable-overlap-schedule \
  --enable-cuda-graph \
  --output /tmp/my_model_latency.json

# 开启 L1 显存 + L2 内存 HiCache 联合仿真（附本机 RTX 4090 实测折算 PCIe 带宽参数）
kvsim simulate \
  --preset qwen3-0.6b-rtx4090 \
  --dataset sample:weka-mini \
  --policy slru \
  --max-total-tokens 28672 \
  --enable-hierarchical-cache \
  --hicache-ratio 2.0 \
  --hicache-write-policy write_through \
  --memory-read-bw-gb 15.691043 \
  --memory-write-bw-gb 15.479978 \
  --client-dispatch-gap-ms 0
```

需要核对本地安装环境是否完整时，直接执行 `bash scripts/verify_clean_install.sh` 即可在全新临时虚拟环境中完成端到端自检。

---

## 全景真机验证结果（单机 RTX 4090 累计 236 项真机验证记录，含 197 个策略/配置矩阵格）

全部对照实验均在单台 Linux 工作站（RTX 4090 Laptop GPU 16 GiB、93 GiB 内存、SGLang 1.0.0）上完成。校准集与所有评测切分按原始轨迹索引严格互不相交隔离（完整 SHA-256 与索引清单见 [reports/dataset_manifest.json](reports/dataset_manifest.json)）。全部 236 项真机验证记录由以下实测构成：92 个原有 Weka/1.7B/Overlap 策略矩阵格 + 5 个跨配置场景 + 12 个冻结盲测格 + 12 个 SWE-bench 真实文本格 + 12 个 `Qwen3.5-4B` 混合架构 Weka 格 + 8 个 `Qwen3.5-4B` 实采 `DeepSeek-Flash` 格 + 8 个 `Qwen3.5-4B` 混合检查点与状态池隔离格 + 10 个跨页大小与跨分块大小泛化格 + 30 个插件式自定义淘汰策略实机验证格（12 格自定义策略与 18 格内置对照）+ 10 项 HiCache L1+L2 对照（8 格矩阵与 2 项微门禁）+ 18 次采集器 A/B 实测 + 8 次流式 TTFT A/B 实测（`slru` 4 次与 `ws_srpt` 4 次）+ 3 组精确输出链式对账 + 4 项早期采集器探针 + 2 项 SWE-bench Chat 与官方基准实测 + 1 项 Weka 官方基准实测 + 1 项合成轨迹对账（策略遗憾审计复用既有 92 格矩阵，不重复计数）。

![跨语料、多模型、分层缓存与跨配置泛化全景](docs/figures/fig3_generalization_matrix.svg)

### 1. 固定预设下的完整结果

预测一条新轨迹时只能事先选定一份延迟配置。因此我们选取 11 套标准的策略与容量矩阵，共 136 格，让每份内置预设在其中适用的全部套件上各运行一遍，中途不更换配置，并把没有通过门禁的套件一并列出。误差以每格首次真机运行为准。门禁指平均误差不超过 2 pp 且单格误差不超过 5 pp。

| 固定预设 | 适用的服务端模式 | 套件 / 格数 | MAE (pp) | MaxAE (pp) | 误差不超过 1 pp | 通过门禁的套件 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen3-0.6b-rtx4090-sync` | 0.6B，关闭 overlap 调度 | 6 / 80 | **0.4525** | 2.8230 | 68/80 | 6/6 |
| `qwen3-0.6b-rtx4090`（默认） | 0.6B，关闭 overlap 调度 | 6 / 80 | **0.8569** | 7.2648 | 57/80 | 5/6 |
| `qwen3-0.6b-rtx4090-overlap-cg` | 0.6B，overlap 调度 + CUDA Graph | 1 / 12 | **1.3930** | 7.2721 | 8/12 | 0/1 |
| `qwen3-1.7b-rtx4090` | 1.7B，关闭 overlap 调度 | 2 / 24 | **1.7218** | 5.6593 | 12/24 | 1/2 |
| `qwen3.5-4b-rtx4090` | Qwen3.5-4B 混合注意力 | 2 / 20 | **0.2272** | 0.7883 | 20/20 | 2/2 |

0.6B 使用 `sync` 预设时，136 格合计 MAE 为 `0.7264 pp`；使用默认预设时为 `0.9643 pp`。HiCache、自定义策略、跨页与分块大小、检查点隔离和跨配置验证不计入这张表，结果见下一节。逐格的真机与仿真命中率见 [reports/fixed_preset_audit.md](reports/fixed_preset_audit.md) 及同名 JSON。

阅读这张表时需要注意三点：

- **两份 0.6B 预设的差距只来自两套数据。** `sync` 预设定稿时，我们已经看过主矩阵与留出集的第一版真机结果，表中的真值是定稿后重新采集的。在随后新增的长解码、压缩分叉、盲测和 SWE-bench 四套数据上，两份预设的合计误差基本相同，`sync` 为 0.56 pp，默认预设为 0.57 pp。服务端关闭 overlap 调度时建议先用 `sync` 预设，但不应把主矩阵上的优势直接推广到新轨迹。
- **三个未通过门禁的套件原因不同。** overlap 套件的误差集中在 45K 容量，真机在这里重复三次的结果相差最多 5.35 pp。这一波动可以覆盖 `lru` 和 `priority` 的误差，但 `slru` 和 `tlru` 的仿真值仍比三次真机的最高值高约 2 pp。1.7B 留出集在 45K 和 65K 都有偏差，真机波动只能解释其中一部分。默认预设在留出集 65K 上的四个策略全部偏高 3.6 到 7.3 pp，这一容量的真机只运行过一次，暂时不能归因于真机波动。
- **精度结论对应 SGLang 1.0.0。** 全部真机数据都在该版本上采集，主干版本的情况见文末的局限说明。

### 2. 分套件明细

下表列出每套真机验证的明细，并标明对应的内置预设。0.6B 的主矩阵、留出集和长解码三行以 `sync` 预设的数值为主，括号内是默认预设的数值（`sync` 对应 `qwen3-0.6b-rtx4090-sync`，`event` 对应默认 `qwen3-0.6b-rtx4090`，均使用 `client_dispatch_gap_ms=0`；同套 `event` 与 `sync` 预设在原有七套矩阵上的全量逐格对照见 [reports/causal_ablation_and_reeval.md](reports/causal_ablation_and_reeval.md)）：

| 验证套件 | 模型与预设（`gap=0`） | 语料特征与规模 | 格数 | MAE (pp) | MaxAE (pp) | 策略排序 / Top-1 | 门禁结果 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **`Qwen3.5-4B` 混合架构 × 实采 DeepSeek-Flash** | `Qwen3.5-4B`, `qwen3.5-4b-rtx4090`（零重训） | 2026 年 12 月实采 16 会话、156 轮、1.35M 词元 | 8 | **0.1239** | **0.3078** | 精准复现高并发 45K 抖动（串行误差 `71.53 pp`） | **PASS + 优秀** |
| **L1+L2 HiCache 联合仿真** | `Qwen3-0.6B`, `event` + PCIe 实测 | `weka_eval_heldout`（GPU+DRAM, `ratio=2.0`） | 8 | **0.1916** | **0.4504** | **Spearman 1.00**（`slru→lru` 翻转精确命中） | **PASS + 优秀** |
| **插件式自定义淘汰策略实机验证** | `Qwen3-0.6B`, `event`（`ws_srpt` / `priority_slru`） | Weka 主集、留出集与 SWE-bench 跨三数据集 | 12 | **0.2711** | **0.8698** | **4/12 格总体零误差（2/12 逐请求一致）**；`ws_srpt` 实机领先 LRU `+2.51 pp` | **PASS + 优秀** |
| **主校准矩阵 `weka_eval_matrix`** | `Qwen3-0.6B`, `sync`（`event`: `0.8040`） | 6 条未见轨迹, 163 轮, 2.59M tok | 20 | **0.2731** | **2.0436** | 4/5 档精准匹配 | **PASS + 优秀** |
| **跨页大小与跨分块大小泛化** | `Qwen3-0.6B`, `event`（零重训） | 5 组 `(page, chunk)` × 2 策略（其余 8 格 `0.3086 pp`），0 失败 | 10 | **0.2773** | **0.9190** | **2/10 格零误差 `0.0000 pp`** | **PASS + 优秀** |
| **`Qwen3.5-4B` 混合注意力主矩阵** | `Qwen3.5-4B`, `qwen3.5-4b-rtx4090` | 24 层 GDN 线性 + 8 层全注意力, 28K/45K/60K | 12 | **0.2961** | **0.7883** | **7/12 格零误差 `0.0000 pp`**（串行误差 `62.65 pp`） | **PASS + 优秀** |
| **`Qwen3.5-4B` 检查点与状态池隔离** | `Qwen3.5-4B`, `qwen3.5-4b-rtx4090`（零重训） | `checkpoint_level` 2/3 × `mamba` 32/64/96 | 8 | **0.3178** | **0.9094** | **3/8 格零误差 `0.0000 pp`**；45K 单因素 L2→L3 `+20.56/+25.58 pp` | **PASS + 优秀** |
| **留出泛化 `weka_eval_heldout`** | `Qwen3-0.6B`, `sync`（`event`: `2.1092`） | 4 条未见轨迹, 59 轮, 0.88M tok | 12 | **0.3197** | **0.6974** | 3/3 档近最优 | **PASS + 优秀**（`event` 的 MaxAE 为 `7.2648`，未通过） |
| **真实文本 SWE-bench 零样本** | `Qwen3-0.6B`, `event`（零重训） | 1.27M 真实 token, 7.8K 共享系统提示 | 12 | **0.3513** | **1.7846** | **3/3 Top-1 命中**（`priority`, 0.00 pp 遗憾） | **PASS + 优秀** |
| **长解码 OOD `weka_v3_long_decode`** | `Qwen3-0.6B`, `sync`（`event`: `0.5492`） | 192 tok 输出（6 倍长度）, 32K ctx | 12 | **0.4308** | **1.1850** | 1/3 精确 Top-1（3/3 在 0.62 pp 内近最优） | **PASS + 优秀** |
| **冻结盲测集 `weka_v4_blind_eval`** | `Qwen3-0.6B`, `event`（零重训） | 5 条全新轨迹, 24.0% 上下文回退 | 12 | **0.6376** | **1.4630** | **3/3 Top-1 命中**（`slru`, 0.00 pp 遗憾） | **PASS + 优秀** |
| **高压缩分叉 `weka_v3_compaction_branch`** | `Qwen3-0.6B`, `event`（`sync`: `0.7833`） | 20.8% 回退, 14.3% 分叉, 32K ctx | 12 | **0.7257** | **2.5604** | 零重训直接迁移 | **PASS + 优秀** |
| **第二模型 `Qwen3-1.7B` 主矩阵** | `Qwen3-1.7B`, `event`（`sync`: `1.3939`） | `weka_eval_matrix` 163 轮 | 12 | **0.7442** | **2.5205** | 较 sync 校准误差几乎减半 | **PASS + 优秀** |
| **生产默认 Overlap + CG（非悬崖）** | `Qwen3-0.6B`, `overlap-cg` | `weka_eval_heldout` 28K+64K | 8 | **0.0463** | **0.1889** | **6/8 格绝对误差 0.0000 pp** | **PASS + 优秀** |
| **跨配置鲁棒性 (`lpm`/优先级/`page=1`)** | `Qwen3-0.6B`, `sync` & `event` 一致 | 5 组非默认调度/页配置 | 5 | **1.2861** | **2.9350** | `priority` 调度精确 0.0000 pp | **PASS 门禁** |
| 生产默认 Overlap + CG（全 12 格含 45K 悬崖） | `Qwen3-0.6B`, `overlap-cg` | 45K 处真机自身 3 次幅宽 3.22–5.35 pp | 12 | 1.3930 | 7.2721 | 敏感度检测自动标为 `UNCERTAIN`（4 候选） | 未通过门禁 |
| `Qwen3-1.7B` 留出集（59 轮） | `Qwen3-1.7B`, `event` & `sync` 一致 | 45K 处 `lru` 真机 3 次幅宽达 6.12 pp；65K 四个策略偏高 1.9–3.1 pp | 12 | 2.6995 | 5.6593 | 45K 标为 `UNCERTAIN`（`priority, lru`），65K 未标出 | 未通过门禁 |

注：默认预设在留出集上的误差集中在 65K 容量，四个策略都偏高；`±5%` 敏感度扫描会把这一容量标为 `UNCERTAIN`。

![主矩阵命中率曲线与有符号误差热力图](docs/figures/fig1_matrix_curves_and_heatmap.svg)

### 3. 真实文本语料与上游基准兼容验证

为了排除块哈希合成 token 带来的偏差，我们引入了开源 SWE-bench OpenHands 真实对话语料（`sammshen/lmcache-agentic-traces`，CC-BY-4.0），使用真实 `Qwen3-0.6B` 分词器构建了 6 个并发会话、78 轮（原始 79 轮中 1 轮超长丢弃）、1,265,952 token、带 7,837 token 跨会话共享系统提示词的 `swebench_openhands_eval` 评测集：

- **零样本离线仿真精度**：不重新拟合延迟模型，直接复用 Weka 校准参数跑 4 策略 × 3 容量矩阵，取得 **MAE `0.3513 pp`、MaxAE `1.7846 pp`**（12 格中 5 格完全零误差 `0.0000 pp`，3/3 容量 Top-1 策略全部命中 `priority`），同期串行 LRU 基线误差为 `28.9023 pp`（高出 82 倍）。
- **真实对话接口与官方基准工具验证**：同一批导出语料在真实 SGLang Server 的 `/v1/chat/completions` 接口上完成 78/78 轮回放（实测输入 `1,271,952` token，较离线切分多 `6,000` 实时回复漂移 token；缓存命中率 `60.0123%`，与 Prometheus 计数器增量 15 位有效数字完全一致，后续 5 个会话首轮全部命中 7,824 个共享系统提示 token），并直接通过官方 `python -m sglang.benchmark.serving --backend sglang-oai-chat --dataset-name agentic-trace` 兼容性冒烟实测（12/12 轮退出码 0；注意上游该基准在多轮模式下存在 `total_input_tokens=0` 的已知统计瑕疵，因此缓存精度核算统一以独立回放报告为准，详单见 [reports/swebench_chat_and_upstream_bench.json](reports/swebench_chat_and_upstream_bench.json)）。

### 4. L1 显存 + L2 内存 HiCache 联合仿真与策略翻转捕获

在真实生产部署中，越来越多团队开启 `--enable-hierarchical-cache` 把溢出 KV 卸载到主机 DRAM。我们在 RTX 4090 上实测了真实 PCIe 带宽（H2D `13.34 GB/s`、D2H `13.16 GB/s`），并在 `hicache_ratio=2.0`、`write_through` 条件下跑了 8 格完整 L1+L2 闭环对照（详单见 [reports/hicache_l1_l2_report.md](reports/hicache_l1_l2_report.md)）：

- **总命中率 MAE `0.1916 pp`、MaxAE `0.4504 pp`**（L1 设备层 MAE `0.4695 pp`，L2 内存层 MAE `0.6611 pp`，其中 `slru@28672` 连 L2 主机命中 token 数 `186,240 == 186,240` 都分毫不差）。
- **精确捕获跨容量最优策略翻转**：28K 槽位时 L1+L2 最优策略是 `slru`（`55.28%`，领先 `lru` `+5.22 pp`）；到 45K 槽位时最优策略反转为 `lru`（`71.21%`，领先 `priority` `+7.01 pp`，且比纯 L1 高出 `+26.80 pp`）。仿真器在两档容量上的四策略排序与真机完全一致（`Spearman = 1.0, Kendall = 1.0`）。

![L1 显存与 L2 内存 HiCache 分层命中率与策略翻转对照](docs/figures/fig6_hicache_l1_l2.svg)

### 5. 三项端到端系统收益：零阻塞采集、策略寻优降遗憾与真机 TTFT 加速

![零阻塞采集开销、23 组策略遗憾下降与真机流式 TTFT 提速](docs/figures/fig5_collector_regret_and_ttft.svg)

1. **零阻塞 CUDA-Event 步耗时采集器**（18 次交错真机 A/B 实测，详单见 [reports/cuda_event_collector_ab.md](reports/cuda_event_collector_ab.md)）：上游 `sglang-simulator-collect` 的同步机制（在对照实验中由本地 `sync` 模式复现）在每步前后强制主机同步，eager 下 3 轮触发 5,872 次阻塞同步、拖慢端到端耗时 `+2.00%`，且直接拒绝 `--enable-overlap-schedule`。我们的 `AsyncSchedulerCollectionHook` 通过 64 对预热 `torch.cuda.Event` 与非阻塞 `query()` 异步回收，在原生 **Overlap + CUDA Graph** 下实现 **0 次主动主机同步、881.7/881.7 全量异步回收、0 丢失，三轮平均端到端耗时（`65.215s` vs `65.221s`，`-0.01%`）落在真机测量波动范围内**。
2. **纯 CPU 策略寻优与敏感度混合复核**（23 组策略×容量场景、复用既有 92 格真机对照，详单见 [reports/policy_regret_and_sensitivity.md](reports/policy_regret_and_sensitivity.md)）：线上默认永远选 `lru` 的平均命中率遗憾为 `1.1650 pp`（最大 `3.94 pp`）。**纯 CPU 直接推荐（零 GPU 成本）**用时 `458.4s`（相比 92 格 GPU 全扫 `11,838s` 快 **25.8 倍**），即将平均遗憾压到 `0.4220 pp`（下降 `63.8%`）；若进一步仅对 `±5%` 微扰标出的 14 个 `UNCERTAIN` 组复核其候选集（共 41/92 个真机配置，候选召回率 12/14），回顾性风险调整后平均遗憾可降至 **`0.0931 pp`**（相对默认 `lru` 降低 **`92.0%`**，最大遗憾从 `7.32 pp` 压到 `1.12 pp`，含真机复核耗时按已有运行时间回算仍比全扫快约 `2.02` 倍）。
3. **真机 SSE 流式 A/B 实测 TTFT 提速**（`weka_eval_matrix @ 61,440`，2 轮交错对照，详单见 [reports/live_ab_ttft.md](reports/live_ab_ttft.md)）：纯 CPU `kvsim recommend` 仅用 `37.1s`（相比按实测两策略耗时估算的 4 策略 GPU 扫描约快 `19.8` 倍）即推荐切到 `slru`。上真机做真实流式 SSE 回放验证，`slru` 两轮全部胜出：缓存命中率提升 **`+2.59 pp`**（`57.54% -> 60.13%`），**平均 TTFT 下降 `3.57%`**（`5558 -> 5360 ms`），P50 TTFT 下降 `2.63%`，平均端到端延迟下降 `3.87%`，整体吞吐提升 **`+3.37%`**（`17,034 -> 17,608 tok/s`）。

### 6. 2026 混合架构 `Qwen3.5-4B` 与插件式自定义淘汰策略实机验证

![Qwen3.5-4B 混合注意力精度与插件式自定义淘汰策略真机验证](docs/figures/fig7_hybrid_qwen35_and_custom_policies.svg)

1. **2026 混合注意力架构实机校准（`Qwen3.5-4B`，24 层 Gated DeltaNet 线性注意力加 8 层全注意力）**：我们在仿真器与采集器中补齐了 SGLang 统一前缀树的混合状态池参数（`max_mamba_cache_size`、`mamba_ssm_dtype` 与 `mamba_track_interval`）。在 RTX 4090 上零同步异步采集 5,099 步前向耗时（预填充验证误差 `0.78%`），并在 Weka 主集 28K / 45K / 60K 三档物理容量下完成 12 格矩阵验证，平均绝对误差低至 **`0.2961 pp`**（7/12 格零误差 `0.0000 pp`，传统串行仿真器误差为 `62.65 pp`，未校准线性仿真器误差为 `1.62 pp`，详见 [reports/qwen3_5_4b_matrix_4x3_report.md](reports/qwen3_5_4b_matrix_4x3_report.md)）。
2. **2026 年 12 月实采 `DeepSeek-Flash` 编程代理语料与工作集扩展规律**：我们在本地只读代码审计工具环境中调用真实编程模型接口采集了 16 个多轮会话（156 轮请求、1,351,506 输入词元；原始回复含 138 条工具调用、共 258 次工具调用，转换后有 125 轮输入携带结构化工具调用历史，使用 `Qwen3.5-4B` 真实分词器转换，Apache-2.0 协议）。由于本地工具执行较快（轮间等待中位数 `0.685 ms`，P90 `24.71 ms`），16 个并发会话的峰值长度之和达 `239,729` 词元（各会话平均长度之和 `137,135` 词元），在 45K 容量下真实命中率降到 `1.17%`，而我们的混合架构仿真器零重训复现误差仅 **`0.1239 pp`**（详见 [reports/qwen3_5_4b_deepseek_flash_4x2_report.md](reports/qwen3_5_4b_deepseek_flash_4x2_report.md)）。进一步的纯 CPU 扩展对照（45K 至 262K 槽位，详见 [reports/qwen3_5_hybrid_working_set_scaling.md](reports/qwen3_5_hybrid_working_set_scaling.md)）显示：容量跨过 164K 至 262K 门槛后，全注意力 `Qwen3-0.6B` 恢复至 `72.58%`（零容量淘汰 M2），而混合架构 `Qwen3.5-4B` 为 `61.62%`（Weka 上为 `72.82%` 对比 `84.40%`），在 262K 槽位下存在 `10.95–11.58 pp` 命中率差值（混合架构此时仍存在 `1.61%` 与 `10.89%` 的 M2 未命中）。由于两组曲线同时改变了模型、延迟模型、最大并发与状态池配置，这一差值反映的是混合状态检查点与前缀复用约束的共同作用，本节第 5 条的受控真机与 262K 隔离实验进一步证实其主导原因来自默认的二级混合检查点。
3. **跨页大小与跨分块预填充大小零重训泛化**：沿用 `page_size=16, chunked_prefill_size=2048` 校准的单套耗时模型，在 5 组参数组合（`p1/c2048`、`p16/c1024`、`p16/c2048`、`p16/c4096`、`p64/c2048`）× 2 策略（`lru`/`slru`）共 10 格真实显卡配置下取得 **总体 MAE `0.2773 pp`、MaxAE `0.9190 pp`**（不含原校准配置的其余 8 个跨配置格 MAE 为 `0.3086 pp`；其中 `p16_c4096_lru` 首次运行曾因 1 次短暂 `ServerDisconnectedError` 失败，经自动根因定位后已完整重跑 163/163 零失败，详见 [reports/page_and_chunk_generalization.md](reports/page_and_chunk_generalization.md)）。
4. **插件式自定义淘汰策略试验台与实机增益**：针对 SGLang 原生 `SLRU` 只检查叶节点命中数（导致多轮活跃会话最新一轮永远落在淘汰优先级最高的 0 命中段）以及并发超载时的循环抖动问题，我们基于 SGLang 官方 `register_tree_core_backend` 接口内置了 `ws_srpt`、`priority_slru`、`trunk_slru`、`invested_ws` 四套策略，先用纯 CPU 筛选（48 组），再直接挂载进真实 RTX 4090 服务端完成 30 格对照验证（12 格自定义策略与 18 格 `lru`/`slru`/`priority` 原生对照，详见 [reports/custom_policy_prototyping.md](reports/custom_policy_prototyping.md)）：
   - 12 组自定义策略实机验证的仿真平均绝对误差仅 **`0.2711 pp`**，其中 **4/12 格总体命中率零误差 `0.0000 pp`**（2 格逐请求完全一致，2 格存在逐请求正负抵消）。
   - 在 Weka 主集 45K 容量下，不依赖任何客户端优先级标签的 `ws_srpt` 非流式实机命中率达到 **`52.68%`**，超过本组实测的三种原生对照策略（领先 `lru` **`+2.51 pp`**、领先 `slru` `+1.36 pp`、领先 `priority` `+3.43 pp`），并将真实单请求平均端到端延迟从 `8004.0 ms` 降至 **`7814.5 ms`**（降低 `189.5 ms`）。进一步在 45K 容量上执行 2 轮交错 SSE 流式 A/B 实测（`lru` / `ws_srpt` / `ws_srpt` / `lru`，0 失败，详见 [reports/live_ab_ws_srpt_ttft.md](reports/live_ab_ws_srpt_ttft.md)），`ws_srpt` 两轮全部胜出：缓存命中率提升 **`+3.15 pp`**（`49.43%` 到 `52.57%`），**P50 TTFT 下降 `12.62%`**（`5522` 到 `4825 ms`，快 `697 ms`），平均 TTFT 下降 **`3.49%`**，平均 E2E 下降 **`3.58%`**，整体吞吐提升 **`+5.17%`**（同时如实报告 P90 TTFT 略增 `+1.27%` 的尾部权衡）。
   - 在 Weka 留出集 28K（`35.69%`，领先 `lru` `+4.60 pp`、领先 `priority` `+1.16 pp`，总体误差 `0.0000 pp`）与 SWE-bench 28K（`52.89%`，全场第一）上，融合优先级与复用保护的 `priority_slru` 均拿下实机最高命中率。
5. **受控真机隔离验证：混合检查点级别与 Mamba 状态池容量效应**（详见 [reports/qwen3_5_hybrid_checkpoint_isolation.md](reports/qwen3_5_hybrid_checkpoint_isolation.md)）：为检验前述 262K 架构差值并排除多因素混杂，我们在 `Qwen3.5-4B` 上固定模型、校准器、请求并发上限（24）和分页配置，围绕 `--hybrid-cache-checkpoints-level`（2 对比 3）与 `--max-mamba-cache-size`（32/64/96）完成 8 组真机实测与 6 组纯 CPU 262K 对照：
   - 8 格真机零重训仿真 **MAE `0.3178 pp`、MaxAE `0.9094 pp`**（3/8 格精确 `0.0000 pp`，0 失败请求）。
   - 严格单因素对照（固定 45K KV、96 槽位 Mamba 状态池、并发上限 24）下，将 SGLang 默认二级检查点切至三级检查点后，真机命中率在 `45K lru` 上跃升 **`+25.58 pp`**（`22.30%` 到 `47.87%`，平均 E2E 从 `19.54s` 降至 `13.89s`，降幅 `28.9%`），在 `45K slru` 上跃升 **`+20.56 pp`**（`28.23%` 到 `48.80%`，E2E 降 `27.8%`）；在 `60K slru` 联合对比（二级 96 槽位对比三级 64 槽位）中，真机命中率提升 **`+29.62 pp`**（`27.22%` 到 `56.84%`，E2E 降 `35.7%`）。纯 CPU 262K 单因素对照中，`level 2 -> 3` 将混合架构与全注意力的差值从 `10.95–11.58 pp` 缩小至仅 `0.69–0.95 pp`，而 `mamba_track_interval`（256 对比 64）在短解码场景下无差异（`0.00 pp`）。
   - 三级检查点下，缩小 Mamba 状态池还会触发 SGLang 自动将有效并发上限缩减为 `max_mamba_cache_size // 4`（`m=32` 对应 8、`m=64` 对应 16）：在 `60K slru` 上将 `--max-mamba-cache-size` 从 `32` 增至 `64`，状态池扩容与有效并发放宽共同使真机命中率再升 **`+4.45 pp`**（`52.39%` 到 `56.84%`，E2E 再降 `821.7 ms`）。

![Qwen3.5-4B 混合检查点受控真机隔离与 WS-SRPT 真机流式 TTFT 对照](docs/figures/fig8_hybrid_checkpoint_and_ws_srpt_ab.svg)

### 7. 256K 超长上下文与百万槽位纯 CPU 扩展性

在不占用 8 卡 HBM 集群的情况下，使用内置的 `qwen3-256k-cpu` 预设即可在单核 CPU 上对 167 轮未截断超长智能体对话（单轮最长 214,464 token、总计 1,198 万 token）完成 262K 到 1,048K 槽位仿真（等效 `Qwen3-32B` 256 GiB 显存 KV 池），单次耗时仅约 **16.0 秒**，主机内存稳定在 **1.41 GiB**（详单见 [reports/scale_256k_cpu.json](reports/scale_256k_cpu.json)）。

![256K 超长上下文与百万槽位纯 CPU 扩展性](docs/figures/fig4_256k_cpu_scaling.svg)

---

## 系统架构与上游贡献

```mermaid
flowchart LR
    Src["Weka 块哈希 / SWE-bench 文本轨迹"] --> Trace["trace: 规范化 DAG、紧凑编码与分词转换"]
    Trace --> Replay["replay: 确定性闭环回放、SSE TTFT 与配置回读"]
    Trace --> Sim["simulator: 纯 CPU HiSim（L1/L2 HiCache、Overlap、EXACT_OUTPUT）"]
    Replay --> Collect["async_collector: 零阻塞 CUDA-Event 步耗时采集与拟合"]
    Collect --> Sim
    Replay --> Eval["evaluation: 失败关闭矩阵评测、首分叉诊断、MRC 消融与敏感度推荐"]
    Sim --> Eval
```

我们将工程中最具通用性的四项底层能力提炼成了 4 份独立、最小侵入的上游补丁，在 `sgl-project/sglang` 主干 `70dae2b0` 与 `aac935ce` 的源码上均通过 `git apply --check`、联合堆叠应用与 CPU 单元测试（GPU 真机指标则基于本仓库独立模块实测，详见 [upstream_prs/PATCH_VERIFICATION.md](upstream_prs/PATCH_VERIFICATION.md)）：

1. [01_bench_serving_agentic_trace.patch](upstream_prs/01_bench_serving_agentic_trace.patch)：向后兼容地扩展 `AgenticTraceDataset` 首轮元数据（`output_tokens`、`arrival_time_s`、`session_id`、`priority`）并提供 `extract_turn_schedule` 逐轮解析辅助函数（接口原型，待后续接入 `server_traffic.py` 逐轮消费）。
2. [02_hisim_closed_loop_dispatcher.patch](upstream_prs/02_hisim_closed_loop_dispatcher.patch)：为 `tools/sglang-simulator` 补充支持子代理 DAG 汇聚、环路失败关闭检测与单步异步往返因果护栏的 `ClosedLoopDispatcher` 及 `ReqDispatcher` 挂载入口（核心模块与单测，完整生产调度集成见本仓库 `simulator/hisim_hooks.py`）。
3. [03_hisim_async_cuda_event_collector.patch](upstream_prs/03_hisim_async_cuda_event_collector.patch)：为 `sglang-simulator-collect` 新增 `--collector-mode cuda_event` 非阻塞采集模式，在 `model_worker.forward_batch_generation` 的活跃前向 CUDA 流上打点并解除 `--enable-overlap-schedule` 的硬拒绝限制。
4. [04_hisim_hybrid_mamba_pool_sizing.patch](upstream_prs/04_hisim_hybrid_mamba_pool_sizing.patch)：修复 `tools/sglang-simulator` 在纯 CPU `--max-total-tokens` 约束路径下未指定 `--max-mamba-cache-size` 时运行混合线性注意力模型（如 `Qwen3.5`）触发空值整除崩溃的问题，自动按 `max_running_requests * _calculate_mamba_ratio()` 推导状态池容量并已通过单测与 `Qwen3.5-4B` 端到端离线验证。

---

## 已知局限与透明边界

1. **官方隐藏评测集**：本仓库全部指标来自上述公开与自建切分在 RTX 4090 上的实测结果，主办方隐藏轨迹子集的最终成绩以官方评测为准。
2. **容量相变悬崖**：当 KV 容量恰好落在某几个并发长会话抢占的临界点（如 59 轮短轨迹在 45K 槽位处）时，真实 GPU 服务器自身在不同运行之间也会因毫秒级波动产生 `3–6 pp` 命中率跳变。仿真器无法消除物理硬件的固有随机性，因此我们在 `kvsim recommend` 中引入了 `±5%` 步耗时微扰扫描，主动把这类脆弱点标为 `UNCERTAIN` 并输出仅包含潜在胜出者的真机复核候选集（从 2 个策略到极端四方混战时的 4 个策略，23 组中 14 个不确定组共覆盖 41/92 个配置）。
3. **SGLang 版本**：精度数据只对应 SGLang 1.0.0。仿真器也能在 2026 年 12 月 18 日的主干 `aac935ce` 上运行：0.6B 留出集在关闭与开启 overlap 调度两种模式下，24 格命中率与 1.0.0 完全相同；1.7B 主矩阵有 4/12 格、`Qwen3.5-4B` 主矩阵有 9/12 格不同，最大相差 2.14 pp。替换测试表明差异来自 SGLang 主包，与 `sglang-simulator` 的版本无关。1.0.0 之后上游修改了定长输出请求的准入估算和混合架构的检查点处理，仿真器会直接调用这些代码，差异可能由此产生，我们没有逐项验证。主干版本尚未做真机对照，需要复现本仓库的精度时请安装 `sglang==1.0.0`。
4. **硬件覆盖范围**：真机校准目前覆盖单机 RTX 4090（`TP=1`、`Qwen3-0.6B`/`Qwen3-1.7B`/`Qwen3.5-4B` 混合架构、L1 GPU + L2 Host DRAM HiCache）。多卡 `TP/DP/PP` 通信开销与 L3 NVMe 磁盘卸载尚未在多卡集群上实机验证，可在目标节点运行 `kvsim calibrate-server` 重新拟合后使用。
5. **开源数据许可说明**：本仓库代码、自研脚本与实采 `DeepSeek-Flash` 编程代理语料（`live_deepseek_flash_eval` 与 `sample:deepseek-flash-mini`）采用 **Apache-2.0** 协议；AgentX Weka 衍生切分源自 `semianalysisai/cc-traces-weka-062126-256k`；SWE-bench OpenHands 真实文本切分（`swebench_openhands_eval` 与内置 `sample:swebench-mini`）衍生自 `sammshen/lmcache-agentic-traces`（固定版本 `6e043b9e`），遵循上游 **CC-BY-4.0** 协议并在元数据中完整保留署名。
