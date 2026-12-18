# sglang-agentic-kvsim

[![Dataset on ModelScope](https://img.shields.io/badge/Dataset-ModelScope-624aff?logo=modelscope)](https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces)
[![Studio on ModelScope](https://img.shields.io/badge/Studio-ModelScope-0d9488)](https://modelscope.cn/studios/mumu0718/sglang-agentic-kvsim)
[![CI](https://github.com/mumuxsy/sglang-agentic-kvsim/actions/workflows/ci.yml/badge.svg)](https://github.com/mumuxsy/sglang-agentic-kvsim/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

给 SGLang 推理工程师和研究者准备的多轮智能体轨迹集、闭环回放器与纯 CPU 离线 KV 缓存仿真工具。不需要租用 GPU 集群，在普通笔记本或 CPU 服务器上就能评估 `lru`、`slru`、`tlru`、`priority` 四种 RadixCache 逐出策略、规划 L1 显存与 L2 内存 HiCache 容量，并在几分钟内给出带时序敏感度预警的部署建议。

- 源码仓库：https://github.com/mumuxsy/sglang-agentic-kvsim
- 魔搭公开数据集（含全量 393 条规范化 Weka 轨迹与真实文本 SWE-bench 切分）：https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces
- 魔搭在线交互工作台：https://modelscope.cn/studios/mumu0718/sglang-agentic-kvsim
- 详细技术报告：[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- 上游 SGLang 补丁包（均已在 `sgl-project/sglang@26453563` 验证通过）：[upstream_prs/PATCH_VERIFICATION.md](upstream_prs/PATCH_VERIFICATION.md)
- 快速上手 Notebook：[notebooks/sglang_agentic_kvsim_quickstart.ipynb](notebooks/sglang_agentic_kvsim_quickstart.ipynb)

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

核心包采用轻量纯 Python 打包（构建后的 wheel 不到 500 KB），内置了 4 套常用模型与硬件预设（`qwen3-0.6b-rtx4090`、`qwen3-0.6b-rtx4090-overlap-cg`、`qwen3-1.7b-rtx4090`、`qwen3-256k-cpu`）以及 3 份微型样例轨迹（`sample:weka-mini`、`sample:swebench-mini`、`sample:synthetic`）。安装完成后，在任意目录都能直接运行，不需要克隆仓库或手工指定配置文件路径。

### 1. 基础安装（无需 GPU，立即可跑环境自检、轨迹统计与 MRC 消融）

```bash
pip install git+https://github.com/mumuxsy/sglang-agentic-kvsim.git

kvsim doctor
kvsim presets
kvsim demo --no-hisim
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

# 一行命令执行四策略纯 CPU 寻优 + ±5% 时序敏感度风险预警
kvsim recommend \
  --preset qwen3-0.6b-rtx4090 \
  --dataset sample:swebench-mini \
  --capacities 28672,45056 \
  --policies lru,slru,tlru,priority \
  --workers 4
```

### 3. 在自己的真实 GPU 与业务日志上使用

```bash
# 把任意 OpenAI / LMCache / SWE-bench 文本对话日志转为标准多轮轨迹（需 pip install ".[text]"）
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

# 开启 L1 显存 + L2 内存 HiCache 联合仿真
kvsim simulate \
  --preset qwen3-0.6b-rtx4090 \
  --dataset sample:weka-mini \
  --policy slru \
  --max-total-tokens 28672 \
  --enable-hierarchical-cache \
  --hicache-ratio 2.0 \
  --hicache-write-policy write_through
```

需要核对本地安装环境是否完整时，直接执行 `bash scripts/verify_clean_install.sh` 即可在全新临时虚拟环境中完成端到端自检。

---

## 全景真机验证结果（单机 RTX 4090 累计 164 次真机实测）

全部对照实验均在单台 Linux 工作站（RTX 4090 Laptop GPU 16 GiB、93 GiB 内存、SGLang 1.0.0）上完成。校准集与所有评测切分按原始轨迹索引严格互不相交隔离（完整 SHA-256 与索引清单见 [reports/dataset_manifest.json](reports/dataset_manifest.json)）。我们在 2 款不同规模模型（`Qwen3-0.6B`、`Qwen3-1.7B`）、2 套独立真实语料（AgentX Weka 块哈希轨迹与 SWE-bench OpenHands 真实文本轨迹）、4 种逐出策略、L1+L2 分层缓存、原生 overlap + CUDA Graph 调度、非默认调度与页大小配置以及端到端流式 TTFT 对照中，共完成了 **164 次真机验证**。

![跨语料、多模型、分层缓存与跨配置泛化全景](docs/figures/fig3_generalization_matrix.svg)

### 1. 跨语料、多模型与分层缓存精度总表

| 验证套件 | 模型与执行模式 | 语料特征与规模 | 格数 | 校准方式 | MAE (pp) | MaxAE (pp) | 策略排序 / Top-1 | 门禁结果 |
| --- | --- | --- | ---: | --- | ---: | ---: | --- | --- |
| **L1+L2 HiCache 联合仿真** | `Qwen3-0.6B`, `ratio=2.0` | `weka_eval_heldout`（GPU+DRAM） | 8 | PCIe 实测 + 零重训 | **0.1916** | **0.4504** | **Spearman 1.00**（`slru→lru` 翻转精确命中） | **PASS + 优秀** |
| **真实文本 SWE-bench 零样本** | `Qwen3-0.6B`, eager | 1.27M 真实 token, 7.8K 共享系统提示 | 12 | **Weka 校准零重训** | **0.3513** | **1.7846** | **3/3 Top-1 命中**（`priority`, 0.00 pp 遗憾） | **PASS + 优秀** |
| **主校准矩阵 `weka_eval_matrix`** | `Qwen3-0.6B`, eager | 6 条未见轨迹, 163 轮, 2.59M tok | 20 | 仅校准集拟合 | **0.2731** | **2.0436** | 4/5 档精准匹配 | **PASS + 优秀** |
| **留出泛化 `weka_eval_heldout`** | `Qwen3-0.6B`, eager | 4 条未见轨迹, 59 轮, 0.88M tok | 12 | 零重训复用 | **0.3197** | **0.6974** | 3/3 档近最优 | **PASS + 优秀** |
| **冻结盲测集 `weka_v4_blind_eval`** | `Qwen3-0.6B`, eager | 5 条全新轨迹, 24.0% 上下文回退 | 12 | 零重训复用 | **0.6376** | **1.4630** | **3/3 Top-1 命中**（`slru`, 0.00 pp 遗憾） | **PASS + 优秀** |
| **长解码 OOD `weka_v3_long_decode`** | `Qwen3-0.6B`, eager | 192 tok 输出（6 倍长度）, 32K ctx | 12 | 零重训复用 | **0.4308** | **1.1850** | 3/3 档稳定 | **PASS + 优秀** |
| **高压缩分叉 `weka_v3_compaction_branch`** | `Qwen3-0.6B`, CUDA-Event | 20.8% 回退, 14.3% 分叉, 32K ctx | 12 | 零重训复用 | **0.7257** | **2.5600** | 较 sync 校准再降 0.06 pp | **PASS + 优秀** |
| **第二模型 `Qwen3-1.7B`（3 倍参数）** | `Qwen3-1.7B`, CUDA-Event | `weka_eval_matrix` 163 轮 | 12 | `kvsim` 一键采集 | **0.7442** | **2.5205** | 较 sync 校准（1.39 pp）几乎腰斩 | **PASS + 优秀** |
| **生产默认 Overlap + CUDA Graph（非悬崖）** | `Qwen3-0.6B`, 原生默认 | `weka_eval_heldout` 28K+64K | 8 | CUDA-Event 原生采集 | **0.0462** | **0.1890** | **6/8 格绝对误差 0.0000 pp** | **PASS + 优秀** |
| **跨配置鲁棒性 (`lpm`/优先级/`page=1`)** | `Qwen3-0.6B`, eager | 5 组非默认调度/页配置 | 5 | 零重训复用 | **1.2861** | **2.9350** | `priority` 调度精确 0.0000 pp | **PASS 门禁** |
| 生产默认 Overlap + CG（含 45K 悬崖） | `Qwen3-0.6B`, 原生默认 | 全 12 格（45K 真机自身波动 3.2–5.4 pp） | 12 | CUDA-Event 原生采集 | 1.3930 | 7.2724 | 敏感度检测自动标为 `UNCERTAIN` | 物理悬崖预警 |

![主矩阵命中率曲线与有符号误差热力图](docs/figures/fig1_matrix_curves_and_heatmap.svg)

### 2. 真实文本语料与上游基准兼容验证

为了排除块哈希合成 token 带来的偏差，我们引入了开源 SWE-bench OpenHands 真实对话语料（`sammshen/lmcache-agentic-traces`，CC-BY-4.0），使用真实 `Qwen3-0.6B` 分词器构建了 6 个并发会话、78 轮、126.6 万 token、带 7,837 token 跨会话共享系统提示词的 `swebench_openhands_eval` 评测集：

- **零样本离线仿真精度**：不重新拟合延迟模型，直接复用 Weka 校准参数跑 4 策略 × 3 容量矩阵，取得 **MAE `0.3513 pp`、MaxAE `1.7846 pp`**（12 格中 5 格完全零误差 `0.0000 pp`，3/3 容量 Top-1 策略全部命中 `priority`），同期串行 LRU 基线误差为 `28.9023 pp`（高出 82 倍）。
- **真实对话接口与官方基准工具验证**：同一批导出语料在真实 SGLang Server 的 `/v1/chat/completions` 接口上完成 78/78 轮回放（实测命中率 `60.0123%`，与 Prometheus 计数器增量 15 位有效数字完全一致，后续 5 个会话首轮全部命中 7,824 个共享系统提示 token），并直接通过官方 `python -m sglang.benchmark.serving --backend sglang-oai-chat --dataset-name agentic-trace` 冒烟实测（12/12 轮退出码 0，详单见 [reports/swebench_chat_and_upstream_bench.json](reports/swebench_chat_and_upstream_bench.json)）。

### 3. L1 显存 + L2 内存 HiCache 联合仿真与策略翻转捕获

在真实生产部署中，越来越多团队开启 `--enable-hierarchical-cache` 把溢出 KV 卸载到主机 DRAM。我们在 RTX 4090 上实测了真实 PCIe 带宽（H2D `13.34 GB/s`、D2H `13.16 GB/s`），并在 `hicache_ratio=2.0`、`write_through` 条件下跑了 8 格完整 L1+L2 闭环对照（详单见 [reports/hicache_l1_l2_report.md](reports/hicache_l1_l2_report.md)）：

- **总命中率 MAE `0.1916 pp`、MaxAE `0.4504 pp`**（L1 设备层 MAE `0.4695 pp`，L2 内存层 MAE `0.6611 pp`，其中 `slru@28672` 连 L2 主机命中 token 数 `186,240 == 186,240` 都分毫不差）。
- **精确捕获跨容量最优策略翻转**：28K 槽位时 L1+L2 最优策略是 `slru`（`55.28%`，领先 `lru` `+5.22 pp`）；到 45K 槽位时最优策略反转为 `lru`（`71.21%`，领先 `priority` `+7.01 pp`，且比纯 L1 高出 `+26.80 pp`）。仿真器在两档容量上的四策略排序与真机完全一致（`Spearman = 1.0, Kendall = 1.0`）。

![L1 显存与 L2 内存 HiCache 分层命中率与策略翻转对照](docs/figures/fig6_hicache_l1_l2.svg)

### 4. 三项端到端系统收益：零阻塞采集、策略寻优降遗憾与真机 TTFT 加速

![零阻塞采集开销、23 组策略遗憾下降与真机流式 TTFT 提速](docs/figures/fig5_collector_regret_and_ttft.svg)

1. **零阻塞 CUDA-Event 步耗时采集器**（18 次交错真机 A/B 实测，详单见 [reports/cuda_event_collector_ab.md](reports/cuda_event_collector_ab.md)）：上游 `sglang-simulator-collect` 在每步前后强制主机同步（eager 下 3 轮触发 5,872 次阻塞同步，拖慢端到端耗时 `+2.00%`，并直接拒绝 `--enable-overlap-schedule`）。我们的 `AsyncSchedulerCollectionHook` 通过 64 对预热 `torch.cuda.Event` 与非阻塞 `query()` 异步回收，在原生 **Overlap + CUDA Graph** 下实现 **`-0.01%` 端到端开销（`65.215s` vs `65.221s`）、`0` 次阻塞同步、`881.7/881.7` 全量异步回收、`0` 丢失**。
2. **带时序敏感度预警的离线策略寻优**（23 组策略×容量场景、92 次真机对照，详单见 [reports/policy_regret_and_sensitivity.md](reports/policy_regret_and_sensitivity.md)）：线上默认永远选 `lru` 的平均命中率遗憾为 `1.1650 pp`（最大 `3.94 pp`）。纯 CPU `kvsim recommend` 用时 `458.4s`（比 GPU 全扫 `197.3 GPU-min` 快 **25.8 倍**且不占显卡），直接选型将平均遗憾降到 `0.4220 pp`（下降 `63.8%`）；叠加 `±5%` 步耗时微扰对 45K 悬崖等临界点自动标出 `UNCERTAIN` 与最小真机复核集后，风险调整后平均遗憾进一步降到 **`0.0931 pp`**（相对默认 `lru` 降低 **`92.0%`**，最大遗憾从 `7.32 pp` 压到 `1.12 pp`）。
3. **真机 SSE 流式 A/B 实测 TTFT 提速**（`weka_eval_matrix @ 61,440`，2 轮交错对照，详单见 [reports/live_ab_ttft.md](reports/live_ab_ttft.md)）：纯 CPU `kvsim recommend` 仅用 `37.1s`（比 4 策略 GPU 实测快 `19.8` 倍）即推荐切到 `slru`。上真机做真实流式 SSE 回放验证，`slru` 两轮全部胜出：缓存命中率提升 **`+2.59 pp`**（`57.54% -> 60.13%`），**平均 TTFT 下降 `3.57%`**（`5558 -> 5360 ms`），P50 TTFT 下降 `2.63%`，平均端到端延迟下降 `3.87%`，整体吞吐提升 **`+3.37%`**（`17,034 -> 17,608 tok/s`）。

### 5. 256K 超长上下文与百万槽位纯 CPU 扩展性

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

我们将工程中最具通用性的三项底层能力提炼成了 3 份独立、最小侵入的上游补丁，并已全部在 `sgl-project/sglang@26453563` 的干净工作树上通过单独应用与联合堆叠测试（详单见 [upstream_prs/PATCH_VERIFICATION.md](upstream_prs/PATCH_VERIFICATION.md)）：

1. [01_bench_serving_agentic_trace.patch](upstream_prs/01_bench_serving_agentic_trace.patch)：向后兼容地扩展 `AgenticTraceDataset`，保留多轮 `output_tokens`、`arrival_time_s`、`session_id`、`priority` 与 `think_time_s` 元数据。
2. [02_hisim_closed_loop_dispatcher.patch](upstream_prs/02_hisim_closed_loop_dispatcher.patch)：为 `tools/sglang-simulator` 补充支持子代理 DAG 汇聚、环路失败关闭检测与单步异步往返因果护栏的 `ClosedLoopDispatcher`。
3. [03_hisim_async_cuda_event_collector.patch](upstream_prs/03_hisim_async_cuda_event_collector.patch)：为 `sglang-simulator-collect` 新增 `--collector-mode cuda_event` 非阻塞采集模式，并解除 `--enable-overlap-schedule` 的硬拒绝限制。

---

## 已知局限与透明边界

1. **官方隐藏评测集**：本仓库全部指标来自上述公开与自建切分在 RTX 4090 上的实测结果，主办方隐藏轨迹子集的最终成绩以官方评测为准。
2. **容量相变悬崖**：当 KV 容量恰好落在某几个并发长会话抢占的临界点（如 59 轮短轨迹在 45K 槽位处）时，真实 GPU 服务器自身在不同运行之间也会因毫秒级波动产生 `3–6 pp` 命中率跳变。仿真器无法消除物理硬件的固有随机性，因此我们在 `kvsim recommend` 中引入了 `±5%` 步耗时微扰扫描，主动把这类脆弱点标为 `UNCERTAIN` 并输出仅含 2 个候选策略的最小真机复核清单。
3. **硬件覆盖范围**：真机校准目前覆盖单机 RTX 4090（`TP=1`、`Qwen3-0.6B`/`Qwen3-1.7B`、L1 GPU + L2 Host DRAM HiCache）。多卡 `TP/DP/PP` 通信开销与 L3 NVMe 磁盘卸载尚未在多卡集群上实机验证，可在目标节点运行 `kvsim calibrate-server` 重新拟合后使用。
4. **开源数据许可说明**：本仓库代码与自研脚本采用 **Apache-2.0** 协议；AgentX Weka 衍生切分源自 `semianalysisai/cc-traces-weka-062126-256k`；SWE-bench OpenHands 真实文本切分（`swebench_openhands_eval` 与内置 `sample:swebench-mini`）衍生自 `sammshen/lmcache-agentic-traces`（固定版本 `6e043b9e`），遵循上游 **CC-BY-4.0** 协议并在元数据中完整保留署名。
