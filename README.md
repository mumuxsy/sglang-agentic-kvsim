# sglang-agentic-kvsim

面向 SGLang 智能体多轮与子代理负载的规范化轨迹集、闭环回放器与纯 CPU 离线 KV 缓存仿真器。

本项目基于 SGLang 1.0.0 生产调度内核与 HiSim (`tools/sglang-simulator`) 扩展实现，用于在不占用 GPU 集群的前提下，对多轮对话、子代理扇出汇聚、非单调上下文压缩等典型智能体负载进行离线前缀缓存命中率预测、逐出策略选型 (`lru`、`slru`、`tlru`、`priority`) 与 KV 槽位容量规划。

- 开源协议：Apache-2.0（详见 [LICENSE](LICENSE)）
- 双向仓库链接（发布后同步）：GitHub 仓库与魔搭社区项目页互附链接
- 对应上游改进提案：[upstream_prs/01_bench_serving_agentic_trace.md](upstream_prs/01_bench_serving_agentic_trace.md)、[upstream_prs/02_hisim_closed_loop_dispatcher.md](upstream_prs/02_hisim_closed_loop_dispatcher.md)

## 背景与核心问题

多轮编码与工具调用型智能体负载在 SGLang 中表现出一系列传统单轮静态基准无法覆盖的缓存行为特征。我们对 SemiAnalysis 公开的 Claude Code AgentX Weka 轨迹 (`semianalysisai/cc-traces-weka-062126-256k`，393 条会话轨迹、98,827 次请求) 进行实证统计后，定位出导致离线仿真与真实 SGLang Server 命中率偏离的四类关键因素：

1. **闭环时序耦合**：智能体下一轮请求的提交时刻取决于上一轮完成时刻加上工具执行与思考间隔 (`submit(t_{k+1}) = finish(t_k) + think_time_k`)，子代理还存在父轮触发扇出与主会话汇聚等待。若只按静态时间戳开环回放，并发工作集重叠窗口会彻底失真。
2. **非单调前缀与页对齐截断**：相邻主轮次中约 11.0% 存在上下文压缩回退或部分分叉，子代理占比达 37%；同时 SGLang 在匹配前缀时强制保留至少 1 个未命中 token (`max_prefix_len = input_len - 1`) 并按 `page_size` 向下对齐。
3. **真实调度器与逐出树状态**：`UnifiedRadixCache` 在压力分配路径直接调用内部 `_evict`，`slru` 仅在插入重叠时累加保护计数，`tlru` 依赖历史高水位长度判断可安全裁剪尾部，`priority` 会在提示词边界拆分叶节点并对提示词段抬升优先级。简化的串行页级 LRU 无法复现上述行为。
4. **步级前向耗时校准**：在 chunked prefill 并发交错下，预填充与解码步耗时直接决定不同会话的完成先后顺序与淘汰受害者。未校准的线性耗时假设在真实长上下文轨迹上会产生数倍的时序偏差。

## 系统架构

```mermaid
flowchart LR
    Weka["AgentX Weka 原始轨迹 (64-token 块哈希)"] --> Conv["trace: 紧凑规范化与确定性词表编码"]
    Conv --> Replay["replay: 闭环异步真机回放器与指标核验"]
    Conv --> Sim["simulator: 纯 CPU 闭环 HiSim 仿真引擎"]
    Conv --> Export["export-sglang: bench_serving 兼容导出"]
    Replay --> Calib["predictor: 非负 Ridge + KDTree 步级耗时校准"]
    Calib --> Sim
    Replay --> Eval["evaluation: 误差矩阵、首分叉定位与容量规划"]
    Sim --> Eval
```

四个核心子包职责单一、边界清晰：

- `sglang_agentic_kvsim.trace`：定义包含主/子代理 DAG 依赖的规范化 Schema，支持块哈希紧凑存储与按需展开，提供与 SGLang `bench_serving --dataset-name agentic-trace` 双向兼容的导出器。
- `sglang_agentic_kvsim.replay`：同时支持 `/generate` (基于 `input_ids`) 与 `/v1/chat/completions` 的闭环回放器，自动读取 `/get_server_info` 有效运行配置，执行 `/flush_cache` 重试保护，并同时记录逐请求精确汇总与 Prometheus 计数器增量以规避瞬时 Gauge 失真。
- `sglang_agentic_kvsim.simulator`：在独立子进程中运行真实 SGLang `Scheduler`、`PrefillAdder`、`TokenToKVPoolAllocator` 与 `UnifiedRadixCache`，补齐闭环事件堆、确定性防碰撞输出采样 (`FIXED_HISTORY` / `EXACT_OUTPUT`)、`_evict` 诊断统计以及经真机步耗时拟合的五特征非负岭回归预测器。
- `sglang_agentic_kvsim.evaluation`：计算策略与容量全矩阵 MAE / MaxAE、三层消融基线、首分叉请求定位器 (First-Divergence Locator) 以及按命中率目标推荐最小 KV 槽位与最优策略的容量规划器。

## 安装方式

### 基础安装（纯 CPU 轨迹处理、回放、基线评估与核心单测，无需 GPU）

```bash
pip install -e ".[dev]"
```

### 完整纯 CPU HiSim 仿真环境

离线仿真依赖 SGLang 与其仓库内附的 `sglang-simulator` 包（无需安装 GPU 驱动或下载模型权重，本仓库已在 `configs/models/` 内置 1 KB 级 `Qwen3-0.6B` 与 256K 架构配置）：

```bash
pip install sglang==1.0.0
pip install -e /path/to/sglang/tools/sglang-simulator
pip install -e ".[dev]"
```

### 一键验证洁净无 GPU 安装

```bash
bash scripts/verify_clean_install.sh
```

## 快速上手

仓库在 `data/sample/` 中内置了确定性合成对账样例 (`synthetic_reconciliation.json`) 与 3 条脱敏真实 Weka 轨迹 (`weka_mini.jsonl.gz`)，可直接体验完整命令链路：

```bash
# 查看内置真实轨迹统计特征
kvsim stats --dataset data/sample/weka_mini.jsonl.gz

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

实验严格隔离原始轨迹索引，延迟模型仅在 `weka_calib_train`（5 条独立轨迹、45 个会话、126 轮请求、4,487 个稳态步耗时；80/20 留出步级验证 MAPE：`extend` 3.85%，`decode` 5.25%）上拟合一次，未在任何评测集上微调。数据集详情与重建命令见 [data/README.md](data/README.md)。

### 1. 确定性合成对账基准 (`synthetic_reconciliation.json`)

在包含双子代理扇出汇聚、非单调压缩与高内存压力 (`max_total_tokens=1024`, `page_size=16`) 的 16 轮基准上，真机命中率为 `19.5652%` (1152/5888，Prometheus 增量完全一致)，纯 CPU 闭环 HiSim 命中率为 `19.5652%` (1152/5888)，绝对误差 `0.0000 pp`，16 轮请求逐条零分叉。

### 2. 主校准矩阵：`weka_eval_matrix`（4 策略 × 5 档容量，共 20 组真实 Weka 对照）

评测集包含 6 条完全未见于校准集的原始 Weka 轨迹（31 个会话、含 25 个真实子代理、163 轮请求、2,589,952 真实输入 token，保留原始 64-token 块结构，未做任何块长缩放）。详细报告见 [reports/matrix_weka_4x5_report.md](reports/matrix_weka_4x5_report.md)。

- 全矩阵 20 组指标：**MAE = 0.4475 pp，MaxAE = 1.3813 pp**（远优于 2.0 pp / 5.0 pp 及格门槛与 1.0 pp 优秀线）
- 分策略 MAE：`slru` **0.1799 pp**、`priority` **0.4715 pp**、`tlru` **0.5619 pp**、`lru` **0.5768 pp**
- 分容量 MAE：`28,672` **0.1248 pp**、`77,824` **0.1050 pp**、`94,208` **0.4213 pp**、`61,440` **0.6999 pp**、`45,056` **0.8865 pp**
- 全部 20 组真机运行中，逐请求加权命中率与 Prometheus 计数器增量命中率在小数点后两位完全一致；仿真总时长与真机实测总时长偏差落在 0.02% 至 5.11% 之间。

| 策略 | KV 槽位 | 真机命中率 | 仿真命中率 | 有符号误差 (pp) | 绝对误差 (pp) | 3 次真机复现标准差 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lru | 28,672 | 32.73% | 32.64% | -0.0914 | 0.0914 | - |
| slru | 28,672 | 33.30% | 33.15% | -0.1507 | 0.1507 | - |
| tlru | 28,672 | 32.99% | 32.82% | -0.1705 | 0.1705 | - |
| priority | 28,672 | 32.98% | 33.07% | +0.0865 | 0.0865 | - |
| lru | 45,056 | 51.29% | 49.92% | -1.3715 | 1.3715 | 0.9473 (稳态后 2 次均 49.65%) |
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

### 3. 四档同条件消融对照（同一 20 组真机基准）

| 仿真方案 | 20 组 MAE (pp) | 20 组 MaxAE (pp) | 是否通过 2.0/5.0 pp 及格线 | 是否达到 1.0 pp 优秀线 |
| --- | ---: | ---: | :---: | :---: |
| Tier 1: 串行页级 LRU 基线 (`baseline-serial`) | 28.5990 | 50.8748 | 否 | 否 |
| Tier 2: 未校准线性耗时闭环 HiSim (`linear`) | 1.8861 | 5.1226 | 否（单组超 5.0 pp） | 否 |
| Tier 3: 真机校准近邻插值闭环 HiSim (`replay_knn`, k=5) | 0.8641 | 2.3871 | 是 | 是 |
| Tier 4: 物理特征非负岭回归闭环 HiSim (`calibrated_ml`) | **0.4475** | **1.3813** | **是** | **是** |

### 4. 未见轨迹零重训泛化验证：`weka_eval_heldout`（4 策略 × 3 档容量，共 12 组）

在第三组完全独立的真实 Weka 轨迹（4 条未见轨迹、20 个会话、59 轮请求、880,960 输入 token）上直接复用同一份耗时模型，不做任何重新校准或参数微调（详细报告见 [reports/heldout_weka_4x3_report.md](reports/heldout_weka_4x3_report.md)）：

- **Calibrated ML 闭环 HiSim**：**MAE = 0.5891 pp，MaxAE = 1.0098 pp**（`lru@45056` 与 `slru@45056` 3 次真机复现标准差均为 `0.0000 pp`）
- 对照基线：未校准线性 HiSim MAE = `1.9476 pp` (MaxAE `4.2281 pp`)；串行页级 LRU MAE = `29.8299 pp` (MaxAE `40.6320 pp`)
- **容量与策略选型一致性**：在 28,672、45,056、65,536 三档容量上，仿真器选出的最优策略与真机实测 **3/3 完全一致**（28,672 选 `priority` 且 Spearman = 1.0000 / Kendall = 1.0000；45,056 与 65,536 选 `lru` 且 Spearman = 0.8000）；达到 50% 命中率目标的最小容量建议同样完全一致（65,536 槽位 + `lru`）。

### 5. 纯 CPU 256K 长上下文与百万级 KV 槽位扩展性验证 (`weka_256k_cpu_scale`)

在 4 条未截断的完整 256K 上下文 Weka 轨迹（21 个会话、167 轮请求、11,976,704 输入 token、P99 长度 206,715 token）上运行纯 CPU 闭环仿真（完整输出见 [reports/scale_256k_cpu.json](reports/scale_256k_cpu.json)）：

| 策略 | KV 槽位 | 仿真命中率 | 纯 CPU 耗时 (s) | 峰值进程内存 (MiB) | 等效 Qwen3-0.6B KV 显存 | 等效 Qwen3-32B KV 显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lru | 262,144 | 42.27% | 16.84 | 1,430 | 28.0 GiB | 64.0 GiB |
| slru | 262,144 | 42.19% | 17.07 | 1,430 | 28.0 GiB | 64.0 GiB |
| lru | 524,288 | 83.81% | 16.06 | 1,436 | 56.0 GiB | 128.0 GiB |
| slru | 524,288 | 82.31% | 16.33 | 1,436 | 56.0 GiB | 128.0 GiB |
| lru | 1,048,576 | 85.47% | 16.01 | 1,442 | 112.0 GiB | 256.0 GiB |
| slru | 1,048,576 | 85.87% | 16.17 | 1,442 | 112.0 GiB | 256.0 GiB |

单核纯 CPU 仅需约 16 秒与 1.44 GiB 内存即可完成等效 256 GiB GPU KV 显存规模的百万槽位策略仿真，并准确捕捉 262K 到 524K 之间高达 41.54 个百分点的容量拐点。

## 一键复现实验流程

```bash
# 1. 运行全量单元测试与代码检查
ruff check src tests
pytest -q

# 2. 从公开原始 Weka traces.jsonl 重建四套严格隔离的数据集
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

# 4. 运行 4 策略 x 5 容量主校准矩阵、三层消融与真机复现波动测试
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

# 5. 运行纯 CPU 256K 百万槽位扩展性基准（无需 GPU）
python scripts/run_256k_cpu_scale.py \
  --dataset ./datasets/weka_256k_cpu_scale.jsonl.gz \
  --model-path configs/models/qwen3_256k \
  --output-json reports/scale_256k_cpu.json
```

## 已知边界与残余误差分析

1. **同时刻子代理竞态导致的残余偏差**：通过首分叉定位器审计全部 32 组真机对照发现，0.45 至 0.59 pp 的残余误差并非缓存算法差异，而是源于真实轨迹中多个子代理在同一逻辑时刻 (`spawn_delay_s = 0`) 并发到达时，FastAPI 与本地 TCP 套接字存在 1 至 5 毫秒的非确定性入队微竞态，可能交换共享前缀子代理的首命中归属。
2. **真机内核预热与移动端 GPU 睿频漂移**：在 Triton 注意力后端下，未预热的首次大长度前缀扩展会触发数百毫秒级内核 JIT 编译；移动端 GPU 在冷启动首轮也可能出现短暂睿频波动（如 `lru@45056` 首轮 51.29% 而随后两轮稳定于 49.65%）。建议真机校准前始终执行包含带前缀扩展轮次的预热流程。
3. **当前已验证范围与未覆盖项**：本仓库全部真机校准基于单卡 `Qwen3-0.6B`、`disable_overlap_schedule=True`、纯 GPU 设备 KV 池完成。开启 overlap schedule、多卡张量并行 (TP/PP)、HiCache L2 主机内存/磁盘卸载以及跨集群 Router 会话亲和调度属于下一步可扩展方向，暂未计入本次实测结论。
