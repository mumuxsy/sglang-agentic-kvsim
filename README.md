# sglang-agentic-kvsim

[![Dataset on ModelScope](https://img.shields.io/badge/Dataset-ModelScope-624aff?logo=modelscope)](https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces)
[![Studio on ModelScope](https://img.shields.io/badge/Studio-ModelScope-0d9488)](https://modelscope.cn/studios/mumu0718/sglang-agentic-kvsim)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

面向 SGLang 智能体多轮与子代理负载的规范化轨迹集、闭环回放器与纯 CPU 离线 KV 缓存仿真器。

本项目基于 SGLang 1.0.0 生产调度内核与 HiSim (`tools/sglang-simulator`) 扩展构建，用于在不占用 GPU 集群的前提下，对多轮对话、子代理扇出汇聚、非单调上下文压缩、长解码输出及不同调度器配置下的智能体工作负载开展离线前缀缓存命中率预测、逐出策略选型 (`lru`、`slru`、`tlru`、`priority`) 与 KV 槽位容量规划。

- 开源协议：Apache-2.0（详见 [LICENSE](LICENSE)）
- GitHub 源码仓库：https://github.com/mumuxsy/sglang-agentic-kvsim
- 魔搭社区公开数据集（含全量 393 条规范化 Weka 语料与多形态切分）：https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces
- 魔搭社区在线交互创空间：https://modelscope.cn/studios/mumu0718/sglang-agentic-kvsim
- 纯 CPU 快速上手 Notebook：[notebooks/sglang_agentic_kvsim_quickstart.ipynb](notebooks/sglang_agentic_kvsim_quickstart.ipynb)
- 上游社区改进提案：[upstream_prs/01_bench_serving_agentic_trace.md](upstream_prs/01_bench_serving_agentic_trace.md)、[upstream_prs/02_hisim_closed_loop_dispatcher.md](upstream_prs/02_hisim_closed_loop_dispatcher.md)

## 问题背景与学术定位

在传统存储与单轮静态缓存领域，基于重用距离的缺失率曲线 (Mattson Stack Algorithm) 与空间采样算法 SHARDS (FAST '15) 可以在 1% 以内的误差下估计缓存命中率；在 LLM 推理场景中，RadixAttention (NeurIPS '24)、CachedAttention (ATC '24)、Mooncake (FAST '25) 与 Vidur (MLSys '24) 分别揭示了前缀树共享、分层卸载与执行耗时建模的重要性。但在真实多轮编码智能体负载下，只依赖经典重用距离或开环串行仿真会出现超过 29 个百分点的系统性失真。

我们对 SemiAnalysis 公开的 Claude Code AgentX Weka 轨迹 (`semianalysisai/cc-traces-weka-062126-256k`，全量 393 条原始轨迹、2,090 个会话、68,266 次请求、68.91 亿输入 token，完整规范化版本已发布于魔搭数据集 `splits/weka_canonical_393.jsonl.gz`，统计详见 [reports/weka_corpus_stats.json](reports/weka_corpus_stats.json)) 进行全量剖析后，将离线仿真与真实 SGLang Server 的误差来源拆解为四个正交层级：

1. **闭环依赖与子代理 DAG 耦合**：智能体下一轮提交时刻取决于前置轮次与汇聚子代理完成时刻再叠加工厂工具思考间隔 (`submit(t) = max(finish(parents)) + think_time`)，子代理占全语料请求的 58.33%。静态时间戳开环回放会严重扭曲并发工作集窗口。
2. **并发 KV 锁定与批级淘汰语义**：活跃请求在 prefill 与 decode 期间通过 `lock_ref` 锁定前缀节点且不可被逐出；即使采用真实服务器事后提交顺序跑精确串行 LRU，仍会产生 4.61 至 6.07 pp 的残余误差（单格最高 12.20 pp）。
3. **非单调前缀、页对齐与真实逐出树行为**：在 28,051 组相邻主代理轮次中，14.25% 存在非严格追加（部分分叉、零重叠或上下文压缩回退）；SGLang 前缀匹配强制保留至少 1 个未命中 token (`max_prefix_len = input_len - 1`) 并按 `page_size` 向下对齐，`UnifiedRadixCache` 在 `slru`、`tlru` 与 `priority` 下的保护计数、高水位尾部裁剪与提示边界拆分只能通过复用生产内核精确复现。
4. **步级前向耗时与生产调度模式耦合**：在 chunked prefill 并发交错下，每步前向耗时决定各会话释放锁定前缀的先后顺序，开启 overlap schedule 与 CUDA Graph 更会直接改变请求跨越抢占边界的时序。

![五层受控机理消融与 20 格全矩阵消融对照](docs/figures/fig2_five_level_mechanism_ablation.svg)

在完全相同的 `lru` (`page_size=16`) 访问流上开展的五层受控机理消融 ([reports/mrc_mechanism_ablation.md](reports/mrc_mechanism_ablation.md)) 清晰验证了上述因果链：

| 消融层级 (`weka_eval_matrix`, 5 档容量 `lru`) | 对照真机 MAE (pp) | MaxAE (pp) | 隔离出的核心误差来源 |
| --- | ---: | ---: | --- |
| L1: 精确 Mattson 重用距离 MRC (到达序) | 29.1370 | 50.9662 | 忽略闭环并发交错与活跃前缀锁定 |
| L2: SHARDS 空间采样 (`R=0.10`, 到达序) | 28.9876 | 50.8614 | 空间哈希采样自身相对 L1 仅差 **0.1494 pp**（符合 FAST '15 < 1% 结论），但整体仍受限于串行模型 |
| L3: 真实服务器提交序精确串行 LRU (事后先知顺序) | 4.6112 | 7.8506 | 消除顺序漂移后，残余误差主要来自并发 `lock_ref` 锁定、批级逐出时机及生产前缀保留末 token 规则（仍未过 2.0/5.0 pp 门禁） |
| L4: 未校准线性耗时闭环 HiSim (`linear`) | 2.3648 | 5.0880 | 引入真实 RadixCache 与并发调度后，残余误差来自步耗时失真（仍未过门禁） |
| L5: 校准步耗时闭环 HiSim (`calibrated_ml`) | **0.3563** | **0.9884** | 补齐物理骨干与残差步耗时建模后直接达标优秀线 |

在未见轨迹 `weka_eval_heldout`（3 档容量 `lru`）上呈现完全一致的衰减轨迹：L1 `30.4056 pp` -> L2 SHARDS `30.0029 pp`（相对 L1 仅 `0.4027 pp`）-> L3 先知提交序串行 `6.0734 pp` (`MaxAE 12.2049 pp`) -> L4 线性 HiSim `1.8791 pp` -> L5 校准 HiSim **`0.3875 pp` (`MaxAE 0.6974 pp`)**。

## 系统架构

```mermaid
flowchart LR
    Weka["AgentX Weka 原始轨迹 (64-token 块哈希)"] --> Conv["trace: 规范化 Schema、紧凑编码与 exact-output 构造"]
    Conv --> Replay["replay: 确定性闭环回放、配置回读与输出录制"]
    Conv --> Sim["simulator: 纯 CPU 闭环 HiSim (支持 overlap 与 EXACT_OUTPUT)"]
    Conv --> Export["export-sglang: bench_serving agentic-trace 格式导出"]
    Replay --> Calib["kvsim calibrate-server: Ridge-5 + GBR-50 + 步间开销 + 环境指纹"]
    Calib --> Sim
    Replay --> Eval["evaluation: 矩阵 MAE、请求级 D_req、首分叉诊断与容量规划"]
    Sim --> Eval
```

四个核心子包职责单一、边界清晰：

- `sglang_agentic_kvsim.trace`：定义包含主/子代理 DAG 依赖的规范化轨迹格式，支持 64-token 块哈希紧凑存储、`ms://<owner>/<repo>/<file>` 魔搭 Hub URI 自动拉取、`build_exact_output_dataset` 精确多轮输出链式构造，以及向 SGLang `bench_serving --dataset-name agentic-trace` 格式导出。
- `sglang_agentic_kvsim.replay`：支持 `/generate` (`input_ids`) 与 `/v1/chat/completions` 双路径闭环异步回放；内置确定性同时刻调度协调器 (`deterministic_dispatch=True`) 与预编码逻辑以消除客户端协程竞态；自动从 `/get_server_info` 回读有效配置（含 `attention_backend`、`disable_overlap_schedule`、prefill/decode CUDA Graph 开关与 `enable_mixed_chunk`），可选录制逐轮真实 `output_token_ids`，并同时核对逐请求精确加权命中率与 Prometheus 计数器增量。
- `sglang_agentic_kvsim.simulator`：在独立子进程中执行真实 SGLang `Scheduler`、`PrefillAdder`、`TokenToKVPoolAllocator` 与 `UnifiedRadixCache`。支持关闭与开启 overlap schedule（通过 `result.output_reqs` 与在途未提交批计数精确同步采样步索引），支持 `FIXED_HISTORY` 与 `EXACT_OUTPUT` (`strict_exact_output=True` 严格失败关闭) 双输出对账模式，提供 `kvsim calibrate-server` 一键真机采样拟合命令，新校准产物写入硬件/后端/计算图环境指纹并支持手动/程序化兼容性检查 (`check_artifact_compatibility`；CUDA Graph 耗时模型在关闭 overlap 的采集环境拟合)。
- `sglang_agentic_kvsim.evaluation`：实现策略乘容量矩阵 MAE / MaxAE（对失败请求或请求数不等严格失败关闭）、请求级绝对误差 `D_req` 与正负抵消缺口 `cancellation_gap`、Mattson MRC 与 SHARDS 受控消融器、首分叉定位器 (First-Divergence Locator) 以及按目标命中率推荐最小 KV 槽位与最优策略的容量规划器。

## 安装方式

### 1. 基础安装（纯 CPU 轨迹处理、回放、MRC/SHARDS 消融与核心单测，无需 GPU）

```bash
pip install -e ".[dev]"
bash scripts/verify_clean_install.sh
```

### 2. 完整纯 CPU HiSim 仿真环境

离线仿真依赖 SGLang 1.0.0 与其仓库内附的 `sglang-simulator` 包（纯 CPU 运行，无需 GPU 驱动或模型权重，仓库已在 `configs/models/` 内置 1 KB 级 `Qwen3-0.6B`、`Qwen3-1.7B` 与 256K 架构配置）：

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang && git checkout a0646f11 && cd ..

pip install sglang==1.0.0
pip install -e ./sglang/tools/sglang-simulator
pip install -e ".[dev]"

# 运行包含纯 CPU HiSim 四策略、overlap 调度与 MRC 消融在内的完整单测
pytest -q
```

## 快速上手

仓库在 `data/sample/` 内置了确定性合成对账集 (`synthetic_reconciliation.json`)、四类压力原型集 (`synthetic_stress_suite.json`，涵盖压缩风暴、深层扇出汇聚、高优抢占与容量悬崖) 以及 3 条脱敏真实 Weka 轨迹 (`weka_mini.jsonl.gz`)：

```bash
# 查看轨迹统计（支持本地路径或魔搭 Hub ms:// URI）
kvsim stats --dataset data/sample/weka_mini.jsonl.gz
kvsim stats --dataset ms://mumu0718/sglang-agentic-kvsim-traces/sample/weka_mini.jsonl.gz

# 导出为 SGLang 官方 bench_serving agentic-trace 格式
kvsim export-sglang \
  --dataset data/sample/weka_mini.jsonl.gz \
  --output /tmp/weka_mini_sglang.json

# 纯 CPU 运行 HiSim 闭环仿真（支持 --enable-overlap-schedule 与 --output-mode exact_output）
kvsim simulate \
  --dataset data/sample/weka_mini.jsonl.gz \
  --model-path configs/models/qwen3_0_6b \
  --policy slru \
  --policy-config '{"protected_threshold": 2}' \
  --max-total-tokens 45056 \
  --page-size 16 \
  --chunked-prefill-size 2048 \
  --predictor-kind calibrated_ml \
  --predictor-artifact configs/qwen3_0_6b_rtx4090_latency.json \
  --output-dir /tmp/sim_slru_45k

# 在任意目标模型与 GPU 上一键采集并拟合带环境指纹的延迟模型
kvsim calibrate-server \
  --model-path /path/to/Qwen3-1.7B \
  --dataset ./datasets/weka_calib_train.jsonl.gz \
  --capacities 32768 65536 \
  --output configs/qwen3_1_7b_rtx4090_latency.json \
  --metrics-output configs/qwen3_1_7b_rtx4090_latency_metrics.json

# 针对真实 SGLang Server 执行闭环回放并定位首个缓存分叉点
kvsim replay \
  --dataset data/sample/weka_mini.jsonl.gz \
  --base-url http://127.0.0.1:30000 \
  --record-output-token-ids \
  --output-dir /tmp/server_slru_45k

kvsim diagnose \
  --server-records /tmp/server_slru_45k/records.jsonl \
  --sim-records /tmp/sim_slru_45k/records.jsonl
```

## 全景真机实测结果（单机 RTX 4090：97 策略/配置对照格 + 3 组精确输出实验）

全部真机实验在单台 Linux 工作站（NVIDIA GeForce RTX 4090 Laptop GPU 16 GiB、93 GiB 内存、SGLang 1.0.0）上完成；校准集与四套标准评测切分按原始轨迹索引严格互不相交隔离（轻量快速上手样例 `weka_mini` 抽自索引 `[182, 360, 148]`，完整索引清单见 [reports/dataset_manifest.json](reports/dataset_manifest.json)）。我们在 2 款真实模型 (`Qwen3-0.6B` 与 3 倍参数量 `Qwen3-1.7B`)、6 套独立工作负载、4 种逐出策略、3 类调度与页大小配置、生产默认 overlap+CUDA Graph 模式以及精确输出对账链路上累计完成 **97 个策略/配置对照格与 3 组精确输出链式实验（共 100 项真机对照，含 20 余次重复性验证，累计 120 余次完整 SGLang Server 实测）**。

![多形态、多模型与跨配置真机泛化总览](docs/figures/fig3_v3_generalization_matrix.svg)

| 实测套件 | 模型与模式 | 轨迹规模与特征 | 格数 | 校准方式 | MAE (pp) | MaxAE (pp) | 均值请求级 `D_req` (pp) | 门禁 / 优秀线 |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| 主校准矩阵 `weka_eval_matrix` | `Qwen3-0.6B`, eager | 6 条未见轨迹, 163 轮, 2.59M tok | 20 | 仅校准集拟合 | **0.2731** | **2.0436** | 3.3021 | **PASS + 优秀 + 0.3 冲击** |
| 留出泛化 `weka_eval_heldout` | `Qwen3-0.6B`, eager | 4 条未见轨迹, 59 轮, 0.88M tok | 12 | 零重训复用 | **0.3197** | **0.6974** | 4.9728 | **PASS + 优秀** |
| 长解码分布外 `weka_v3_long_decode` | `Qwen3-0.6B`, eager | 4 条新轨迹, 192 tok 输出 (6x), 32K ctx | 12 | 零重训复用 | **0.4308** | **1.1850** | 1.1202 | **PASS + 优秀** |
| 高压缩高分叉 `weka_v3_compaction_branch` | `Qwen3-0.6B`, eager | 4 条新轨迹, 20.8% 回退, 14.3% 分叉, 32K | 12 | 零重训复用 | **0.7833** | **2.8230** | 1.5543 | **PASS + 优秀** |
| **标准多形态 56 格汇总** | `Qwen3-0.6B`, eager | 4 套互不重叠 Weka 切分 | **56** | **同一套模型零重训** | **0.4262** | **2.8230** | **2.8180** | **全部 4 套 PASS + 优秀** |
| 跨配置鲁棒性 (`lpm`/优先级/`page=1`) | `Qwen3-0.6B`, eager | 5 组非默认调度/页配置 | 5 | 零重训复用 | **1.2861** | **2.9350** | - | **PASS 门禁 (`prio=0.000`)** |
| 生产默认模式 (非悬崖 28K+64K) | `Qwen3-0.6B`, overlap+CG | `weka_eval_heldout` (28K 全 4 策略 0.000) | 8 | CUDA Graph 校准 | **0.3060** | **0.9953** | 5.4677 | **PASS + 优秀** |
| 生产默认模式 (12 格，45K 四格 3 次均值) | `Qwen3-0.6B`, overlap+CG | 45K `lru/slru/prio` 3 次幅宽 3.22 至 5.35 pp (`tlru` 0.00) | 12 | CUDA Graph 校准 | 1.0861 (单次 1.5952) | 5.5406 (单次 7.2721) | 7.1334 (首次运行) | 45K 真机波动（`slru` 均值仍超 5 pp） |
| 第二真实模型主矩阵 | `Qwen3-1.7B` (3x 参数) | `weka_eval_matrix`, 163 轮, 2.59M tok | 12 | `kvsim calibrate-server` | **1.3939** | **3.2347** | 4.1014 | **PASS 门禁 (77K 仅 0.218 pp)** |
| 第二真实模型留出集 (59 轮悬崖) | `Qwen3-1.7B` (3x 参数) | `weka_eval_heldout`, 45K 真机波动 6.12 pp | 12 | 同一 1.7B 模型 | 2.6995 | 5.6593 | 8.9956 | 45K 1.9ms 竞态波动（见下文） |

### 1. 主校准矩阵与四档消融 (`weka_eval_matrix`, 4 策略 × 5 容量)

![主校准矩阵曲线与有符号误差热力图](docs/figures/fig1_matrix_curves_and_heatmap.svg)

步级耗时模型仅在独立校准集 `weka_calib_train`（5 条轨迹、45 会话、126 轮）上拟合一次：剔除 4 个冷启动 Triton JIT 异常步后基于 4,487 个稳态步训练 `Ridge-5 + GBR-50 + 步间开销` 模型，折内 80/20 验证 MAPE 为 `extend` 1.69%、`decode` 4.23%（[configs/qwen3_0_6b_rtx4090_latency_metrics.json](configs/qwen3_0_6b_rtx4090_latency_metrics.json)）。完整 20 格结果见 [reports/matrix_weka_4x5_report.md](reports/matrix_weka_4x5_report.md) 与 [reports/matrix_weka_4x5_telemetry.json](reports/matrix_weka_4x5_telemetry.json)：

- **20 格全矩阵指标（零失败）**：**MAE = 0.2731 pp，MaxAE = 2.0436 pp**；分策略 MAE：`slru` **0.0726 pp**、`tlru` **0.2234 pp**、`lru` **0.3563 pp**、`priority` **0.4399 pp**；20 格中有 5 格零误差，6 格低于 0.003 pp，16 格低于 0.25 pp。
- **双口径核对与规划器一致性**：全部 20 格逐请求加权命中率与 Prometheus 计数器增量最大差值为 `0.000000 pp`；5 档容量中 4 档最优策略与真机完全一致（28K、61K、77K 三档达成 **Spearman = 1.0000 / Kendall = 1.0000**），50% 与 70% 命中率最小 KV 槽位推荐与真机 2/2 完全一致（45,056 与 94,208）。

| 仿真方案 (`weka_eval_matrix` 同一 20 格真机基准) | MAE (pp) | MaxAE (pp) | 2.0/5.0 pp 门禁 | 1.0 pp 优秀线 | 0.3 pp 冲击线 |
| --- | ---: | ---: | :---: | :---: | :---: |
| Tier 1: 串行页级 LRU 基线 (`baseline-serial`) | 28.8369 | 50.9662 | 否 | 否 | 否 |
| Tier 2: 未校准线性耗时闭环 HiSim (`linear`) | 1.9188 | 5.2313 | 否（单格超 5.0 pp） | 否 | 否 |
| Tier 3: 真机校准近邻插值闭环 HiSim (`replay_knn`, `k=5`) | 0.8912 | 2.3599 | 是 | 是 | 否 |
| Tier 4: `Ridge-5 + GBR-50 + 步间开销` 闭环 HiSim (`calibrated_ml`) | **0.2731** | **2.0436** | **是** | **是** | **是** |

### 2. 多形态分布外零重训泛化 (`weka_eval_heldout`、`weka_v3_long_decode`、`weka_v3_compaction_branch`)

直接复用同一份在短解码 (`max_output=32`, 24K ctx) 校准集上训练的耗时模型，不进行任何重新校准，在三套完全未见且形态迥异的新轨迹上测试 36 格真机对照：

- **`weka_eval_heldout`（12 格，[reports/heldout_weka_4x3_report.md](reports/heldout_weka_4x3_report.md)）**：**MAE = 0.3197 pp，MaxAE = 0.6974 pp**，12 格全部低于 0.70 pp（对照线性 HiSim 2.0777 pp 未过门禁）。与主矩阵合并 32 格直接平均总 MAE = **0.2905 pp**。
- **`weka_v3_long_decode`（12 格，输出长度放大 6 倍至 192 token、32K 上下文、20.0% 长度回退，[reports/v3_long_decode_4x3_report.md](reports/v3_long_decode_4x3_report.md)）**：**MAE = 0.4308 pp，MaxAE = 1.1850 pp**，请求级均值 `D_req` 仅 **1.1202 pp**；53,248 槽位四策略全员与 `lru@73728` 共 5 格达到 **0.0000 pp 零误差**（对照串行 LRU 13.8925 pp，线性 HiSim 0.9665 pp）。
- **`weka_v3_compaction_branch`（12 格，20.8% 长度回退、14.3% 部分分叉、严格追加仅占 9.1%、32K 上下文，[reports/v3_compaction_branch_4x3_report.md](reports/v3_compaction_branch_4x3_report.md)）**：**MAE = 0.7833 pp，MaxAE = 2.8230 pp**，请求级均值 `D_req` 仅 **1.5543 pp**；36K 三策略与 `tlru@53K` 共 4 格零误差，`slru@53K` 三次真机复现标准差 `0.0000 pp`（对照串行 LRU 19.4221 pp）。

### 3. 上游采集器同步开销发现与默认生产模式 (`overlap + CUDA Graph`) 实测

在将离线仿真扩展到 SGLang 默认生产模式（同时开启 `--enable-overlap-schedule` 与 prefill/decode CUDA Graph）的过程中，我们通过四组同条件 A/B/C/D 真机受控探测 ([reports/collector_sync_probe.json](reports/collector_sync_probe.json)) 定位出两项关键系统机理：

1. **上游 `sglang-simulator-collect` 采样同步耗时偏移**：在关闭 overlap 与 CUDA Graph 时，普通服务器 `A` 首轮完成于 `1.652s`，开启采样后的 `sglang-simulator-collect` (`C`) 首轮完成时刻增加约 **28.1%** 至 `2.116s`（上游 `hooks.py` 在每个 `run_batch` 前后各调用一次 `_synchronize_device()` 打断异步内核流水是可能的重要诱因）；而我们的校准模型预测值为 **`2.117s`（与未舍入记录相差约 1.3 ms）**，说明早期的细微步时差异主要源自采集态观测偏移而非回归欠拟合。
2. **默认 `overlap + CUDA Graph` 跨越抢占边界的 +3.65 pp 命中率跳变**：使用 `kvsim calibrate-server --enable-cuda-graph`（采集时保持关闭 overlap）拟合后，decode 基础截距由 `14.07 ms` 降至 **`2.25 ms`**（80/20 验证 decode MAE 仅 **0.13 ms / MAPE 1.27%**，详见 [configs/qwen3_0_6b_rtx4090_cg_latency_metrics.json](configs/qwen3_0_6b_rtx4090_cg_latency_metrics.json)）。由于首轮请求 (`main:0`, 960 输入 / 23 输出) 在 `0.101s` 即可完成，成功避开了 `0.150s` 到达的长提示 `e465` (17,472 token) 的分块抢占，使其子代理提前 1.55 秒扇出并使 `lru@45056` 真实命中率由 `44.41%` 跃升至 `48.06%`（+3.65 pp）；我们的 overlap 闭环仿真在 `0.116s` 精确复现了这一抢占边界穿越。

在完整默认生产模式 4×3 矩阵 ([reports/v3_default_overlap_cg_4x3_report.md](reports/v3_default_overlap_cg_4x3_report.md) 与 [reports/v3_default_overlap_cg_repeat_analysis.json](reports/v3_default_overlap_cg_repeat_analysis.json)) 中：
- **非悬崖 8 格（28K 与 64K 全四策略，均为单次真机运行）**：**MAE = 0.3060 pp，MaxAE = 0.9953 pp**，28,672 档位四策略全部 **0.0000 pp 精确命中**；65,536 档整体命中率误差低于 1 pp，但同批请求间存在正负抵消（8 格均值 `D_req = 5.4677 pp`）。
- **45,056 悬崖档位真实服务器自身重复运行波动**：我们在 45,056 档四个策略上各连续执行 3 次相同运行（其余 8 格为单次运行）。实测显示 `tlru@45056` 三次完全一致（幅宽 `0.0000 pp`），但其余三策略均出现显著波动：`lru@45056` 在 `48.06%` 与 `51.28%` 间摆动（幅宽 `3.22 pp`，SD `1.86 pp`，仿真 `50.71%` 落入区间内），`priority@45056` 在 `42.41%` 至 `47.77%` 间摆动（幅宽 `5.35 pp`，SD `2.89 pp`，仿真 `47.03%` 落入区间内），`slru@45056` 因首轮完成时刻在 `0.448s`、`0.399s` 与 `0.100s` 间跨越抢占边界自身跳变 `5.19 pp`。将 45K 四格替换为 3 次真机均值、其余 8 格沿用单次结果时，12 格 MAE 为 **1.0861 pp**（单次运行 MAE `1.5952 pp`，但该口径下 `slru@45056` 误差为 `5.5406 pp` 仍超过 5 pp 单格门禁）。这一实证直接说明在开启异步 overlap 调度时，评测基准需要报告多次重复真机方差，避免将服务端自身重复波动全部归咎于离线仿真。

### 4. 第二款更大规模真实模型 (`Qwen3-1.7B`, 3 倍参数量) 与跨配置验证

为了验证方法论不依赖单一小模型，我们使用 `kvsim calibrate-server` 在 `Qwen/Qwen3-1.7B`（隐藏维度与 FFN 宽度均为 0.6B 的 2 倍、权重 3.8 GB）上端到端自动完成延迟采样与拟合（零冷启动剔除，80/20 验证 `extend` MAPE **1.40%**、`decode` MAPE **1.83%**，[configs/qwen3_1_7b_rtx4090_latency_metrics.json](configs/qwen3_1_7b_rtx4090_latency_metrics.json)）：

- **163 轮主矩阵 `weka_eval_matrix`（4×3，2.59M token，[reports/v3_qwen3_1_7b_matrix_4x3_report.md](reports/v3_qwen3_1_7b_matrix_4x3_report.md)）**：**MAE = 1.3939 pp，MaxAE = 3.2347 pp（通过官方 2.0/5.0 pp 门禁）**；77,824 槽位四策略 MAE 仅 **0.218 pp**（`priority@77824` 为 **0.0000 pp**），`slru@61440` 三次真机标准差 `0.0285 pp`，全矩阵端到端时长比落在 `0.93x` 至 `1.01x`。
- **59 轮留出集 `weka_eval_heldout`（4×3，[reports/v3_qwen3_1_7b_4x3_report.md](reports/v3_qwen3_1_7b_4x3_report.md)）**：28K 四策略误差 `0.49` 至 `1.06 pp`；但在 45K 档位中，一组主代理与子代理在真机上恰好落入约 **1.9 ms 碰撞窗口** (`9.4221s` vs `9.4240s`)，重复运行中观察到提交顺序翻转，导致真实 `Qwen3-1.7B` 服务器自身 3 次重复运行即在 `39.35%` 至 `45.47%` 间摆动 **6.12 pp**（仿真 `39.81%` 落在真机区间内，单次 12 格 MAE `2.6995 pp`）。
- **跨配置鲁棒性（`lpm`、优先级调度、`page_size=1`，5 场景零重训，[reports/cross_config_verification.md](reports/cross_config_verification.md)）**：**MAE = 1.2861 pp，MaxAE = 2.9350 pp（PASS）**，其中无参单步队列因果守卫 (`now + 1e-6 if waiting_queue else now`) 将 `--enable-priority-scheduling` 误差从 `-16.29 pp` 归零至 **`0.0000 pp`**，且 32 组 FCFS 核心矩阵零变动（0/32）。

### 5. 端到端官方交付链路验证 (`EXACT_OUTPUT` + 上游 `bench_serving` + 无 GPU 干净安装)

全部交付闭环均在真实 RTX 4090 与干净虚拟环境中自动化实测归档 ([reports/e2e_delivery_verification.md](reports/e2e_delivery_verification.md))：

| 精确输出链式对账 (`EXACT_OUTPUT, strict=True`) | 轮数 | 真机命中率 | 仿真命中率 | 绝对误差 (pp) | 请求级 `D_req` (pp) | 输入失配 | 仿真 vs 录制输出哈希 | 真机并发 BF16 贪心一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `synthetic_reconciliation` | 16 | 78.99% | 78.21% | **0.7782** | 0.7782 | 0 | **16/16** | 14/16 |
| `synthetic_stress_suite` | 29 | 70.50% | 70.50% | **0.0000** | **0.0000** | 0 | **29/29** | 27/29 |
| `weka_mini_exact` | 39 | 63.15% | 63.62% | **0.4637** | 5.3081 | 0 | **39/39** | 35/39 |

- **上游官方基准直接联调**：导出的 `data/sample/weka_mini_sglang_agentic_trace.json` 直接送入 `python -m sglang.benchmark.serving --backend sglang-oai-chat --dataset-name agentic-trace`，返回码 `0` (`PASS`，15/15 多轮对话请求成功，生成 240 token)。
- **无 GPU 干净环境自检**：`bash scripts/verify_clean_install.sh --with-hisim-python <venv_py>` 在 `CUDA_VISIBLE_DEVICES=""` 下全新 `pip install` 并通过 66 项纯 CPU 核心单测与纯 CPU HiSim CLI 仿真校验。

### 6. 纯 CPU 256K 超长上下文与百万级 KV 槽位扩展性 (`weka_256k_cpu_scale`)

![纯 CPU 256K 超长上下文与百万槽位扩展曲线](docs/figures/fig4_256k_cpu_scaling.svg)

在 4 条原始 256K Weka 轨迹（167 轮单轮不截断、最长 214,464 token、总输入 1,197.7 万 token，完整数据见 [reports/scale_256k_cpu.json](reports/scale_256k_cpu.json)）上，单核纯 CPU 仅需约 **16 至 17 秒** 与 **1.41 GiB** 峰值内存即可完成等效 256 GiB GPU KV 显存（1,048,576 槽位）的闭环策略仿真，并捕捉到 262K 到 524K 槽位间 **41.54 个百分点** 的命中率跃升拐点（注：百万槽位规模超出单卡 16 GiB 物理显存，本项为纯 CPU 离线扩展性基准）。

## 一键复现命令

```bash
# 1. 静态检查与全量测试
ruff check src tests scripts studio
pytest -q

# 2. 从魔搭 Hub 拉取全部切分与全量 393 条规范化语料
pip install modelscope
mkdir -p datasets
modelscope download \
  --dataset mumu0718/sglang-agentic-kvsim-traces \
  --local_dir ./ms_traces
cp ./ms_traces/splits/*.jsonl.gz ./datasets/

# 3. 端到端真机校准、主矩阵与留出矩阵（均开启 --run-ablations）
kvsim calibrate-server \
  --model-path /path/to/Qwen3-0.6B \
  --dataset ./datasets/weka_calib_train.jsonl.gz \
  --capacities 32768 65536 \
  --output configs/qwen3_0_6b_rtx4090_latency.json \
  --metrics-output configs/qwen3_0_6b_rtx4090_latency_metrics.json

python scripts/run_matrix_benchmark.py \
  --model-path /path/to/Qwen3-0.6B \
  --sim-model-path configs/models/qwen3_0_6b \
  --dataset ./datasets/weka_eval_matrix.jsonl.gz \
  --predictor-artifact configs/qwen3_0_6b_rtx4090_latency.json \
  --policies lru slru tlru priority \
  --capacities 28672 45056 61440 77824 94208 \
  --repeat-cells lru@45056 slru@45056 priority@61440 \
  --repeat-count 3 \
  --run-ablations \
  --output-dir ./runs/matrix_weka_4x5

python scripts/run_matrix_benchmark.py \
  --model-path /path/to/Qwen3-0.6B \
  --sim-model-path configs/models/qwen3_0_6b \
  --dataset ./datasets/weka_eval_heldout.jsonl.gz \
  --predictor-artifact configs/qwen3_0_6b_rtx4090_latency.json \
  --policies lru slru tlru priority \
  --capacities 28672 45056 65536 \
  --repeat-cells lru@45056 slru@45056 \
  --repeat-count 3 \
  --run-ablations \
  --output-dir ./runs/heldout_weka_4x3

# 4. 基于上述主矩阵与留出矩阵运行产物复现五层 Mattson/SHARDS MRC 受控消融（纯 CPU）
python scripts/run_mrc_ablation.py \
  --matrix-dataset ./datasets/weka_eval_matrix.jsonl.gz \
  --heldout-dataset ./datasets/weka_eval_heldout.jsonl.gz \
  --matrix-runs ./runs/matrix_weka_4x5 \
  --heldout-runs ./runs/heldout_weka_4x3 \
  --report-json reports/mrc_mechanism_ablation.json \
  --report-md reports/mrc_mechanism_ablation.md

# 5. 重绘全部四幅矢量图表
python scripts/generate_figures.py --reports-dir reports --out-dir docs/figures
```

## 已知边界与诚实说明

1. **临界容量处的真机竞态与重复运行波动**：当多个共享前缀请求在同一逻辑时刻附近并发到达且 KV 池处于临界容量（如 `45,056`）时，真实 SGLang 服务器自身受 FastAPI/ZMQ 微秒级入队顺序与异步 overlap 流水影响，在连续 3 次相同运行中即观察到明显的重复运行波动（例如 `Qwen3-0.6B` 默认 overlap 模式下 `lru`/`slru`/`priority` 在 45K 档幅宽为 `3.22` 至 `5.35 pp`、`tlru` 为 `0.00 pp`，`Qwen3-1.7B` `lru@45056` 幅宽达 `6.12 pp`）。这也是我们在评估报告中同时给出请求级 `D_req` 与多次重复均值和标准差的原因。
2. **持续满载下的移动端 GPU 温控频漂与采集器同步开销**：在 16 GiB 移动端 RTX 4090 上连续跑 200 至 300 秒 `Qwen3-1.7B` 满载测试时，后段持续功耗会带来约 2% 至 5% 的时钟漂移；此外，在 eager 模式下激活上游 `sglang-simulator-collect` 后首轮完成时间增加约 28.1%，步前后双同步是重要诱因。后续向数据中心定频 GPU 迁移或在上游改用 CUDA Event 异步计时可进一步收紧步时残差。
3. **BF16 并发批大小导致的贪心采样微小分歧**：即使在 `temperature=0.0` 下，单请求录制 (`bs=1`) 与并发闭环回放 (`bs>=2`) 之间的 BF16 矩阵乘归约顺序差异仍会在约 9.5% 的轮次上翻转个别 token（如 `EXACT_OUTPUT` 测试中真机贪心一致率为 76/84，而仿真器与录制输出哈希为 84/84 完全一致）。
4. **已验证范围与未覆盖项**：当前 97 个策略/配置对照格与 3 组精确输出链式实验均基于单卡单机环境 (`Qwen3-0.6B`、`Qwen3-1.7B`、纯 GPU 设备 KV 池) 完成，最终比赛排名仍须以主办方隐藏轨迹集在官方评测环境中的实测结果为准。多卡张量并行 (TP/PP)、HiCache L2 主机内存/磁盘卸载以及多副本 Router 会话亲和路由属于后续扩展方向，暂未计入本次真机误差结论。
