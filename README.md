# sglang-agentic-kvsim

[![Dataset on ModelScope](https://img.shields.io/badge/Dataset-ModelScope-624aff?logo=modelscope)](https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces)
[![Studio on ModelScope](https://img.shields.io/badge/Studio-ModelScope-0d9488)](https://modelscope.cn/studios/mumu0718/sglang-agentic-kvsim)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

面向 SGLang 智能体多轮与子代理负载的规范化轨迹集、闭环回放器与纯 CPU 离线 KV 缓存仿真器。

本项目基于 SGLang 1.0.0 生产调度内核与 HiSim (`tools/sglang-simulator`) 扩展实现，用于在不占用 GPU 集群的前提下，对多轮对话、子代理扇出汇聚、非单调上下文压缩等典型智能体负载进行离线前缀缓存命中率预测、逐出策略选型 (`lru`、`slru`、`tlru`、`priority`) 与 KV 槽位容量规划。

- 开源协议：Apache-2.0（详见 [LICENSE](LICENSE)）
- GitHub 源码仓库：https://github.com/mumuxsy/sglang-agentic-kvsim
- 魔搭社区公开数据集：https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces
- 魔搭社区在线交互创空间：https://modelscope.cn/studios/mumu0718/sglang-agentic-kvsim
- 纯 CPU 快速上手 Notebook：[notebooks/sglang_agentic_kvsim_quickstart.ipynb](notebooks/sglang_agentic_kvsim_quickstart.ipynb)
- 对应上游改进提案：[upstream_prs/01_bench_serving_agentic_trace.md](upstream_prs/01_bench_serving_agentic_trace.md)、[upstream_prs/02_hisim_closed_loop_dispatcher.md](upstream_prs/02_hisim_closed_loop_dispatcher.md)

## 背景与核心问题

多轮编码与工具调用型智能体负载在 SGLang 中表现出一系列传统单轮静态基准无法覆盖的缓存行为特征。我们对 SemiAnalysis 公开的 Claude Code AgentX Weka 轨迹 (`semianalysisai/cc-traces-weka-062126-256k`，393 条会话轨迹、68,266 次模型请求，详见 [reports/weka_corpus_stats.json](reports/weka_corpus_stats.json)) 进行全量实证统计后，定位出导致离线仿真与真实 SGLang Server 命中率偏离的四类关键因素：

1. **闭环时序耦合**：智能体下一轮请求的提交时刻取决于全部前置轮次与等待子代理完成后再加上思考间隔 (`submit(t) = max(finish(parents)) + think_time`)，子代理还存在父轮触发扇出与主会话汇聚等待。若只按静态时间戳开环回放，并发工作集重叠窗口会严重失真。
2. **非单调前缀与页对齐截断**：在 28,051 组相邻主代理轮次中，约 14.25% 并非严格前缀追加（含 5.42% 部分分叉、6.51% 零重叠与 6.24% 长度回退），子代理请求占全部 68,266 次模型请求的 58.33%；同时 SGLang 匹配前缀时强制保留至少 1 个未命中 token (`max_prefix_len = input_len - 1`) 并按 `page_size` 向下对齐。
3. **真实调度器与逐出树状态**：`UnifiedRadixCache` 在压力分配路径直接调用内部 `_evict`，`slru` 仅在插入重叠时累加保护计数，`tlru` 依赖历史高水位长度判断可安全裁剪尾部，`priority` 会在提示词边界拆分叶节点并对提示词段抬升优先级。简化的串行页级 LRU 无法复现上述行为。
4. **步级前向耗时校准**：在 chunked prefill 并发交错下，预填充与解码步耗时直接决定不同会话的完成先后顺序与淘汰受害者。未校准的线性耗时假设在真实长上下文轨迹上会产生显著的时序偏差。

## 系统架构

```mermaid
flowchart LR
    Weka["AgentX Weka 原始轨迹 (64-token 块哈希)"] --> Conv["trace: 紧凑规范化与确定性词表编码"]
    Conv --> Replay["replay: 闭环异步真机回放器与指标核验"]
    Conv --> Sim["simulator: 纯 CPU 闭环 HiSim 仿真引擎"]
    Conv --> Export["export-sglang: bench_serving 格式导出"]
    Replay --> Calib["predictor: Ridge-5 物理骨干 + GBR-50 残差与步间调度开销"]
    Calib --> Sim
    Replay --> Eval["evaluation: 误差矩阵、首分叉定位与容量规划"]
    Sim --> Eval
```

四个核心子包职责单一、边界清晰：

- `sglang_agentic_kvsim.trace`：定义包含主/子代理 DAG 依赖的规范化 Schema，支持块哈希紧凑存储与按需展开，原生支持 `ms://<owner>/<repo>/<file>` 魔搭 Hub URI 自动拉取，并支持单向导出为 SGLang `bench_serving --dataset-name agentic-trace` 兼容格式（精确块级缓存对账采用 `/generate` 的 `input_ids` 路径）。
- `sglang_agentic_kvsim.replay`：同时支持 `/generate` (基于 `input_ids`) 与 `/v1/chat/completions` 的闭环回放器，自动读取 `/get_server_info` 有效运行配置，执行 `/flush_cache` 重试保护，并同时记录逐请求精确汇总与 Prometheus 计数器增量以规避瞬时 Gauge 失真。
- `sglang_agentic_kvsim.simulator`：在独立子进程中运行真实 SGLang `Scheduler`、`PrefillAdder`、`TokenToKVPoolAllocator` 与 `UnifiedRadixCache`，补齐闭环事件堆、确定性防碰撞输出采样 (`FIXED_HISTORY` / `EXACT_OUTPUT`)、`_evict` 诊断统计，以及经真机步耗时拟合的 `Ridge-5` 物理骨干 + `GBR-50` 残差树 + 活跃步间调度开销预测器（纯 JSON 序列化，超域时通过指数衰减平滑过渡至非负 `Ridge-5` 物理外推段，消除边界断层）。
- `sglang_agentic_kvsim.evaluation`：计算策略与容量全矩阵 MAE / MaxAE（对失败或缺失请求严格失败关闭）、多层消融基线、首分叉请求定位器 (First-Divergence Locator) 以及按命中率目标推荐最小 KV 槽位与最优策略的容量规划器。

## 安装方式

### 1. 基础安装（纯 CPU 轨迹处理、回放、基线评估与核心单测，无需 GPU）

```bash
pip install -e ".[dev]"
```

执行基础安装与无 GPU 核心单测验证（不运行依赖 SGLang HiSim 的仿真测试）：

```bash
bash scripts/verify_clean_install.sh
```

### 2. 完整纯 CPU HiSim 仿真环境

离线仿真依赖 SGLang 1.0.0 与其仓库内附的 `sglang-simulator` 包（无需 GPU 驱动或下载模型权重，本仓库已在 `configs/models/` 内置 1 KB 级 `Qwen3-0.6B` 与 256K 架构配置）：

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang && git checkout a0646f11 && cd ..

pip install sglang==1.0.0
pip install -e ./sglang/tools/sglang-simulator
pip install -e ".[dev]"

# 运行包含纯 CPU HiSim 四策略全量闭环仿真在内的完整测试集
pytest -q
```

## 快速上手

仓库在 `data/sample/` 中内置了确定性合成对账样例 (`synthetic_reconciliation.json`) 与 3 条脱敏真实 Weka 轨迹 (`weka_mini.jsonl.gz`)，可直接体验完整命令链路：

```bash
# 查看内置真实轨迹统计特征（同样支持直接读取魔搭 Hub 的 ms:// URI）
kvsim stats --dataset data/sample/weka_mini.jsonl.gz
kvsim stats --dataset ms://mumu0718/sglang-agentic-kvsim-traces/sample/weka_mini.jsonl.gz

# 导出为 SGLang bench_serving agentic-trace 格式
kvsim export-sglang \
  --dataset data/sample/weka_mini.jsonl.gz \
  --output /tmp/weka_mini_sglang.json

# 纯 CPU 运行 HiSim 闭环仿真（无需权重文件，使用仓库内置模型配置与校准耗时模型）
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

# 针对正在运行的真实 SGLang Server 执行闭环回放
kvsim replay \
  --dataset data/sample/weka_mini.jsonl.gz \
  --base-url http://127.0.0.1:30000 \
  --output-dir /tmp/server_slru_45k

# 定位真机与仿真首个缓存命中分叉请求
kvsim diagnose \
  --server-records /tmp/server_slru_45k/records.jsonl \
  --sim-records /tmp/sim_slru_45k/records.jsonl
```

## 实测校准与消融结果

全部真机对照实验均在单台 Linux 工作站（NVIDIA GeForce RTX 4090 Laptop GPU 16 GiB、93 GiB 内存）上使用真实 `Qwen/Qwen3-0.6B` 权重与 `SGLang 1.0.0` (`--attention-backend triton --disable-overlap-schedule --disable-decode-cuda-graph --disable-prefill-cuda-graph --page-size 16 --chunked-prefill-size 2048`) 实测完成。

实验严格隔离原始轨迹索引（清单见 [reports/dataset_manifest.json](reports/dataset_manifest.json)）。步级耗时模型仅在 `weka_calib_train`（5 条独立轨迹、45 个会话、126 轮请求）上采集拟合一次：原始采集 4,491 步，经通用冷启动异常过滤规则 (`actual_ms > 4.0 * initial_ridge_pred_ms`) 剔除 4 个冷启动 Triton JIT 步后，使用 4,487 个稳态步完成拟合。当前提交已将步耗时模型由基础 5 特征非负 Ridge（80/20 验证 MAPE：`extend` 3.85%、`decode` 5.25%）升级为 `Ridge-5` 物理骨干 + 50 棵 `GBR` 残差树 + 活跃步间调度开销模型：在训练折内独立过滤冷启动异常后的校准集 80/20 随机步验证 MAPE 降至 `extend` **1.69%**、`decode` **4.23%**，按采集轮次隔离（32K 训练预测 64K 独立运行）的跨运行验证 MAPE 为 `extend` **1.88%**、`decode` **6.16%**，且在 `weka_calib_train` 闭环时长回放上的平均相对误差由 `3.03%` 降至 `1.50%`（全部实测细节归档于 [configs/qwen3_0_6b_rtx4090_latency_metrics.json](configs/qwen3_0_6b_rtx4090_latency_metrics.json)）。下方主表继续完整保留已归档的全量 32 组真机实测对照基线。

### 1. 主校准矩阵：`weka_eval_matrix`（4 策略 × 5 档容量，共 20 组真实 Weka 对照）

评测集包含 6 条完全未见于校准集的原始 Weka 轨迹（31 个会话、含 25 个真实子代理、163 轮请求、2,589,952 真实输入 token，保留原始 64-token 块结构）。完整报告与逐组遥测见 [reports/matrix_weka_4x5_report.md](reports/matrix_weka_4x5_report.md) 与 [reports/matrix_weka_4x5_telemetry.json](reports/matrix_weka_4x5_telemetry.json)。

- 全矩阵 20 组指标（零失败请求）：**MAE = 0.4475 pp，MaxAE = 1.3813 pp**（满足 2.0 pp / 5.0 pp 及格门槛与 1.0 pp 优秀线）
- 分策略 MAE：`slru` **0.1799 pp**、`priority` **0.4715 pp**、`tlru` **0.5619 pp**、`lru` **0.5768 pp**
- 分容量 MAE：`28,672` **0.1248 pp**、`77,824` **0.1050 pp**、`94,208` **0.4213 pp**、`61,440` **0.6999 pp**、`45,056` **0.8865 pp**
- 逐组遥测核对：全部 20 组真机运行的逐请求加权命中率与 Prometheus 计数器增量最大差值为 `0.000000 pp`；仿真总时长与真机实测总时长相对偏差落在 `0.02%` 至 `5.11%` 之间。
- 主矩阵策略与容量规划器表现：5 档容量中有 3 档选出与真机完全一致的最优策略（28,672、61,440、77,824，其中 77,824 档位 Spearman = 1.0000 / Kendall = 1.0000）；45,056 与 94,208 两档真机首轮为 `lru` 而仿真推荐 `slru`（其中 `lru@45056` 稳态后两次复测均稳定于 49.65%，低于 `slru@45056` 的 51.13%）；达到 50% 与 70% 命中率目标的最小 KV 槽位推荐与真机 2/2 一致（分别为 45,056 与 94,208 槽位）。

| 策略 | KV 槽位 | 真机命中率 | 仿真命中率 | 有符号误差 (pp) | 绝对误差 (pp) | 3 次真机复现样本标准差 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lru | 28,672 | 32.73% | 32.64% | -0.0914 | 0.0914 | - |
| slru | 28,672 | 33.30% | 33.15% | -0.1507 | 0.1507 | - |
| tlru | 28,672 | 32.99% | 32.82% | -0.1705 | 0.1705 | - |
| priority | 28,672 | 32.98% | 33.07% | +0.0865 | 0.0865 | - |
| lru | 45,056 | 51.29% | 49.92% | -1.3715 | 1.3715 | 0.9473 (后两次均 49.65%) |
| slru | 45,056 | 51.13% | 51.45% | +0.3163 | 0.3163 | 0.0000 |
| tlru | 45,056 | 51.11% | 50.26% | -0.8501 | 0.8501 | - |
| priority | 45,056 | 50.38% | 49.37% | -1.0082 | 1.0082 | - |
| lru | 61,440 | 58.78% | 58.20% | -0.5758 | 0.5758 | - |
| slru | 61,440 | 61.00% | 61.09% | +0.0890 | 0.0890 | - |
| tlru | 61,440 | 58.00% | 59.38% | +1.3813 | 1.3813 | - |
| priority | 61,440 | 58.72% | 59.47% | +0.7537 | 0.7537 | 0.0000 |
| lru | 77,824 | 64.78% | 64.56% | -0.2199 | 0.2199 | - |
| slru | 77,824 | 65.01% | 64.95% | -0.0568 | 0.0568 | - |
| tlru | 77,824 | 64.07% | 64.08% | +0.0148 | 0.0148 | - |
| priority | 77,824 | 63.77% | 63.90% | +0.1285 | 0.1285 | - |
| lru | 94,208 | 70.85% | 70.22% | -0.6252 | 0.6252 | - |
| slru | 94,208 | 70.51% | 70.80% | +0.2866 | 0.2866 | - |
| tlru | 94,208 | 70.27% | 70.66% | +0.3929 | 0.3929 | - |
| priority | 94,208 | 69.59% | 69.97% | +0.3805 | 0.3805 | - |

### 2. 四档同条件消融对照（同一 20 组真机基准）

Tier 1、Tier 2 与 Tier 4 结果归档在 [reports/matrix_weka_4x5_report.json](reports/matrix_weka_4x5_report.json)，Tier 3 近邻插值结果归档在 [reports/matrix_weka_4x5_knn_k5.json](reports/matrix_weka_4x5_knn_k5.json)。

| 仿真方案 | 20 组 MAE (pp) | 20 组 MaxAE (pp) | 是否通过 2.0/5.0 pp 及格线 | 是否达到 1.0 pp 优秀线 |
| --- | ---: | ---: | :---: | :---: |
| Tier 1: 串行页级 LRU 基线 (`baseline-serial`) | 28.5990 | 50.8748 | 否 | 否 |
| Tier 2: 未校准线性耗时闭环 HiSim (`linear`) | 1.8861 | 5.1226 | 否（单组超 5.0 pp） | 否 |
| Tier 3: 真机校准近邻插值闭环 HiSim (`replay_knn`, `knn_k=5`) | 0.8641 | 2.3871 | 是 | 是 |
| Tier 4: 物理特征非负岭回归闭环 HiSim (`calibrated_ml`) | **0.4475** | **1.3813** | **是** | **是** |

### 3. 未见轨迹零重训泛化验证：`weka_eval_heldout`（4 策略 × 3 档容量，共 12 组）

在第三组完全独立的真实 Weka 轨迹（4 条未见轨迹、20 个会话、59 轮请求、880,960 输入 token）上直接复用同一份耗时模型，不做重新校准或参数微调（详细报告见 [reports/heldout_weka_4x3_report.md](reports/heldout_weka_4x3_report.md)）：

- **Calibrated ML 闭环 HiSim**：**MAE = 0.5891 pp，MaxAE = 1.0098 pp**（零失败；`lru@45056` 与 `slru@45056` 3 次真机复现样本标准差均为 `0.0000 pp`）
- 对照基线：未校准线性 HiSim MAE = `1.9476 pp` (MaxAE `4.2281 pp`)；串行页级 LRU MAE = `29.8299 pp` (MaxAE `40.6320 pp`)
- **容量与策略选型一致性**：在 28,672、45,056、65,536 三档容量上，仿真器选出的最优策略与真机实测 **3/3 完全一致**（28,672 选 `priority` 且 Spearman = 1.0000 / Kendall = 1.0000；45,056 与 65,536 选 `lru` 且 Spearman = 0.8000）；达到 50% 命中率目标的最小容量建议同样完全一致（65,536 槽位 + `lru`）。

> 版本一致性说明：上述 32 组历史矩阵在提交 `0ef86c8` 上完成采集。此后我们在终审中发现回放器对子代理汇聚轮次先执行思考休眠再等待依赖，与仿真器先等依赖再计思考时间的语义存在先后差异，并已在当前版本统一两端为先等待全部依赖完成再执行思考休眠。对统一后的实现我们在 `weka_eval_heldout` 的 `slru@65536` 单元与 `synthetic_reconciliation.json` 上完成了真机复核（见 [reports/join_fix_spotcheck.json](reports/join_fix_spotcheck.json) 与 [reports/synthetic_reconciliation_check.json](reports/synthetic_reconciliation_check.json)）：`slru@65536` 真机命中率 60.64%（Prometheus 60.64%）、仿真 59.51%（绝对误差 1.1260 pp）；16 轮小长度合成基准（256 至 512 token，复用 24K 长序列耗时模型）14/16 轮逐条精确一致、总命中率 17.39% 对 19.57%（首分叉点位于 `main:2`，误差 64 token）。

### 4. 纯 CPU 256K 超长上下文与百万级 KV 槽位扩展性验证 (`weka_256k_cpu_scale`)

在 4 条原始 256K Weka 轨迹中按每会话最多 12 轮抽样（保留 167/317 次请求、单轮输入不截断，实测最高输入长度 214,464 token、P99 为 206,715 token、总输入 11,976,704 token）运行纯 CPU 闭环仿真（完整输出见 [reports/scale_256k_cpu.json](reports/scale_256k_cpu.json)）：

| 策略 | KV 槽位 | 纯 CPU 仿真命中率 | 墙钟耗时 (s) | 累计子进程内存高水位 (MiB) | 等效 Qwen3-0.6B KV 显存 | 等效 Qwen3-32B KV 显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lru | 262,144 | 42.27% | 16.84 | 1,430 | 28.0 GiB | 64.0 GiB |
| slru | 262,144 | 42.19% | 17.07 | 1,430 | 28.0 GiB | 64.0 GiB |
| lru | 524,288 | 83.81% | 16.06 | 1,436 | 56.0 GiB | 128.0 GiB |
| slru | 524,288 | 82.31% | 16.33 | 1,436 | 56.0 GiB | 128.0 GiB |
| lru | 1,048,576 | 85.47% | 16.01 | 1,442 | 112.0 GiB | 256.0 GiB |
| slru | 1,048,576 | 85.87% | 16.17 | 1,442 | 112.0 GiB | 256.0 GiB |

单核纯 CPU 仅需约 16 至 17 秒与约 1.41 GiB 内存（`RUSAGE_CHILDREN.ru_maxrss` 累计高水位）即可完成等效 256 GiB GPU KV 显存规模的百万槽位仿真；仿真曲线在 262K 到 524K 槽位间呈现 41.54 个百分点的命中率跃升（注：该百万槽位规模超出单卡 16 GiB 物理显存上限，本节为纯 CPU 离线仿真扩展性验证，未与 256 GiB 集群真机对照）。

## 一键复现实验流程

```bash
# 1. 运行全量单元测试与静态检查
ruff check src tests scripts
pytest -q

# 2. 直接从魔搭 Hub 拉取已切分好的四套脱敏数据集（或从公开原始 Weka traces.jsonl 本地重建）
pip install modelscope
modelscope download \
  --dataset mumu0718/sglang-agentic-kvsim-traces \
  --local_dir ./ms_traces
cp ./ms_traces/splits/*.jsonl.gz ./datasets/

# 如需从原始 SemiAnalysis Weka traces.jsonl 自行重建：
python scripts/build_benchmark_datasets.py \
  --raw-weka /path/to/cc-traces-weka-062126-256k/traces.jsonl \
  --out-dir ./datasets \
  --sample-dir ./data/sample

# 3. 在单卡 GPU 上仅用 weka_calib_train 采集步耗时并拟合延迟模型
python scripts/collect_latency_profile.py \
  --model-path /path/to/Qwen3-0.6B \
  --dataset ./datasets/weka_calib_train.jsonl.gz \
  --capacities 32768 65536 \
  --steps-output ./runs/calib_profile/schedule_batch_steps.jsonl \
  --model-output configs/qwen3_0_6b_rtx4090_latency.json \
  --metrics-output configs/qwen3_0_6b_rtx4090_latency_metrics.json

# 4. 运行 4 策略 x 5 容量主校准矩阵、消融与真机复现波动测试
python scripts/run_matrix_benchmark.py \
  --model-path /path/to/Qwen3-0.6B \
  --sim-model-path configs/models/qwen3_0_6b \
  --dataset ./datasets/weka_eval_matrix.jsonl.gz \
  --predictor-artifact configs/qwen3_0_6b_rtx4090_latency.json \
  --predictor-kind calibrated_ml \
  --policies lru slru tlru priority \
  --capacities 28672 45056 61440 77824 94208 \
  --repeat-cells lru@45056 slru@45056 priority@61440 \
  --repeat-count 3 \
  --run-ablations \
  --output-dir ./runs/matrix_weka_4x5

# 5. 运行未见轨迹 4 策略 x 3 容量留出泛化测试（零重训复用同一耗时模型）
python scripts/run_matrix_benchmark.py \
  --model-path /path/to/Qwen3-0.6B \
  --sim-model-path configs/models/qwen3_0_6b \
  --dataset ./datasets/weka_eval_heldout.jsonl.gz \
  --predictor-artifact configs/qwen3_0_6b_rtx4090_latency.json \
  --predictor-kind calibrated_ml \
  --policies lru slru tlru priority \
  --capacities 28672 45056 65536 \
  --repeat-cells lru@45056 slru@45056 \
  --repeat-count 3 \
  --run-ablations \
  --output-dir ./runs/heldout_weka_4x3

# 6. 运行纯 CPU 256K 百万槽位扩展性基准（无需 GPU）
python scripts/run_256k_cpu_scale.py \
  --dataset ./datasets/weka_256k_cpu_scale.jsonl.gz \
  --model-path configs/models/qwen3_256k \
  --output-json reports/scale_256k_cpu.json
```

## 已知边界与残余误差分析

1. **已观测到的并发竞态与时序敏感点**：首分叉定位器在主矩阵与留出矩阵上均反复捕获到同一类早期分叉现象，即多个子代理在同一逻辑时刻 (`spawn_delay_s = 0`) 并发提交时，FastAPI 与本地 TCP 套接字的毫秒级入队顺序差异会交换共享前缀子代理的首命中归属；此外，历史基线步级耗时预测误差（`Ridge-5` 为 3.85% 至 5.25% MAPE，新版 `Ridge-5 + GBR-50` 校准集折内过滤后 80/20 验证已降至 1.69% 至 4.23% MAPE）与极短长度跨分布外推也会在内存紧张的淘汰边界放大单轮命中差异。
2. **真机内核预热与移动端 GPU 睿频波动**：在 Triton 注意力后端下，未预热的首次大长度前缀扩展会触发数百毫秒级内核 JIT 编译；移动端 GPU 在冷启动首轮也可能出现短暂睿频波动（如 `lru@45056` 首轮 51.29%，随后两轮稳定于 49.65%）。建议真机校准前始终执行带前缀扩展轮次的预热。
3. **当前已验证范围与未覆盖项**：本仓库全部真机校准基于单卡 `Qwen3-0.6B`、`disable_overlap_schedule=True` 与纯 GPU 设备 KV 池完成，隐藏测试集最终成绩须由官方评测环境实测确认。开启 overlap schedule、多卡张量并行 (TP/PP)、HiCache L2 主机内存/磁盘卸载以及跨集群 Router 会话亲和调度属于后续扩展方向，暂未计入本次实测结论。
