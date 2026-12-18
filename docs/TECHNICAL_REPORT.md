# sglang-agentic-kvsim 技术报告

本报告记录 `sglang-agentic-kvsim` 在真实多轮智能体负载下的建模原理、误差分解、零阻塞采集器设计、策略推荐与风险预警机制、L1+L2 分层缓存验证以及完整复现路径。全部实测指标直接对应仓库 `reports/` 目录下的结构化 JSON 原件；涉及全扫成本回算（如 4 策略 GPU 扫描估算耗时）处均显式标注估算口径。

## 1. 为什么传统缓存仿真器在多轮智能体上失真

我们在 SemiAnalysis 公开的 393 条 Claude Code AgentX Weka 轨迹（68,266 轮请求、68.91 亿输入 token）上统计出三个关键结构特征：

- **子代理密集扇出汇聚**：主代理会话占 393 个，子代理会话达 1,697 个，子代理请求占全部请求的 `58.33%`。
- **非单调上下文演化**：在 28,051 组相邻主代理轮次中，有 `14.25%` 并非严格前缀追加，包含工具报错重试分支、局部改写和上下文压缩回退。
- **跨会话系统提示共享**：在真实文本语料 SWE-bench OpenHands（`swebench_openhands_eval`）中，6 个并发会话共享 `7,837` token 的系统提示词前缀，总输入 token 达 `1,265,952`。

在这类负载上，传统离线方法之所以误差高达 `28–30 pp`，是因为它们同时遗漏了四个耦合机制：

1. **闭环时序耦合**：`submit(t_{k+1}) = max(finish(parents)) + think_time`。任何按静态到达时间戳回放的模型都会改变活跃会话重叠窗口。
2. **并发 `lock_ref` 锁定与批级逐出**：SGLang 在请求执行期间锁定对应 RadixTree 节点禁止逐出；即使事后把真实服务器精确提交顺序喂给串行 LRU，误差依然停留在 `4.61–6.07 pp`（`MaxAE 7.85–12.20 pp`）。
3. **生产前缀树语义**：SGLang 前缀匹配强制保留至少 1 个未命中 token，按 `page_size` 向下对齐，`UnifiedRadixCache` 在 `slru`/`tlru`/`priority` 下的保护段晋升、高水位尾部裁剪和提示边界拆分逻辑必须直接运行生产代码才能无偏差复现。
4. **步耗时决定锁释放边界**：chunked prefill 交错执行期间，步耗时预测偏差会改变完成顺序，触发不同逐出分支。

完整五层受控机理消融中，L1/L2/L3 可在纯 CPU 上约 13 秒从头重算复现（`--from-reference` 默认复用已存档的 L4/L5 HiSim 结果以节省时间，如需端到端重跑 L4/L5 可加 `--recompute-hisim`）：

```bash
python scripts/run_mrc_ablation.py \
  --matrix-dataset /path/to/weka_eval_matrix.jsonl.gz \
  --heldout-dataset /path/to/weka_eval_heldout.jsonl.gz \
  --from-reference reports/mrc_reference_orders.json \
  --report-json /tmp/mrc_repro.json \
  --report-md /tmp/mrc_repro.md
```

## 2. 系统核心设计

### 2.1 闭环 DAG 调度与单步异步往返护栏

`ClosedLoopAgenticEngine` 使用确定性最小堆 `(ready_time, seq, session_id, turn_index)` 驱动多轮依赖与子代理汇聚。开启 `--enable-priority-scheduling` 或 `--schedule-policy lpm` 时，我们在请求完成释放后继轮次处加入了一个零参数的单步往返因果护栏（`release_now = now + 1e-6 if waiting_queue else now`）：当等待队列非空时，零思考时间的后继轮次不可能在物理上绕过 HTTP/ZMQ 往返抢先进入当前同一调度步。这一 2 行不变式将优先级调度误差从 `-16.29 pp` 压到 `0.0000 pp`，同时在全部 32 个 FCFS 基准格上保持命中率逐位不变。

### 2.2 零阻塞 CUDA-Event 步耗时采集与混合预测器

上游 `sglang-simulator-collect` 在每次 `Scheduler.run_batch` 前后插入两次阻塞式 `current_platform.synchronize()`，导致两个问题：一是 eager 模式下 3 轮触发 5,872 次同步，拖慢端到端耗时 `+2.00%` 并放大早期请求延迟 `+6.64%`；二是直接禁止在 SGLang 生产默认 `--enable-overlap-schedule` 模式下采集。

我们的 `AsyncSchedulerCollectionHook`（`src/sglang_agentic_kvsim/simulator/async_collector.py`）做了三项改进：

1. **64 对预热 CUDA Event 池与非阻塞回收**：在 `model_worker.forward_batch_generation` 的当前 CUDA 流上打点，每步通过非阻塞 `end_ev.query()` 回收已完成的 GPU 耗时，仅在 `/stop_profile` 排空最后几步。
2. **原生 Overlap + CUDA Graph 支持**：在 1-step overlap 调度下，精确提取未重叠的调度器 CPU 尾开销 `max(0, wall(k+1,k) - gpu_ms(k-1))`，避免与 GPU 前向时间重复计数。RTX 4090 上 18 次交错 A/B 实测证实，Overlap + CUDA Graph 下端到端采集开销为 **`-0.01%`**（`65.215 ± 0.031s` vs `65.221 ± 0.013s`）、`0` 次同步、`881.7/881.7` 全量异步回收、`0` 丢失。
3. **物理骨干 + 树模型残差外推**：预填充与解码分开拟合非负 `Ridge-5` 物理骨干与 50 棵树 `GBR` 残差，并对校准边界外的残差输入做平滑指数衰减 `exp(-dist)`，兼顾区间内高精度与边界外单调物理外推，纯 JSON 序列化无 pickle 风险。

### 2.3 L1 GPU + L2 Host DRAM HiCache 联合建模

我们把 `--enable-hierarchical-cache`、`--hicache-ratio`、`--hicache-size`、`--hicache-write-policy` 以及 PCIe 读写带宽完整接入了闭环回放器与纯 CPU HiSim 仿真器，并逐请求区分记录 `cached_tokens_device`（L1 显存命中）与 `cached_tokens_host`（L2 内存命中）。在 RTX 4090 上以 `64 MB` 固定页缓冲实测得到真实 PCIe 有效带宽 H2D `13.34 GB/s`、D2H `13.16 GB/s`（按 HiSim 内部 `0.85` 效率系数折算为名义 `15.69 / 15.48 GB/s` 输入），在 8 格真实 Weka 矩阵上实现 **总命中率 MAE `0.1916 pp`、MaxAE `0.4504 pp`**、L1 MAE `0.4695 pp`、L2 MAE `0.6611 pp`，完整还原 `28K` 槽位 `slru` 胜出到 `45K` 槽位 `lru` 反超的真实策略翻转。

### 2.4 敏感度风险预警与最小真机复核集（`kvsim recommend`）

在真实服务中，部分容量区间处于多会话抢占悬崖，真实 GPU 自身多次运行都会出现 `3–6 pp` 波动。针对这一物理特性，`kvsim recommend` 对每个容量同时在 `0.95x / 1.00x / 1.05x` 步耗时尺度下并行扫描候选策略：

- 全部配置由 `run_simulations` 在一个预先加载 SGLang 的进程中派生子进程执行，避免每次仿真重复导入。在 AMD Ryzen 9 7945HX 上用 8 个并行进程运行 36 次留出集仿真，耗时从 74.5–94.7 秒降到 23.3–25.0 秒，命中率逐位一致。
- 若冠军策略在微扰下发生翻转、或前两名差距小于 `0.5 pp`、或任一策略最大摆幅超过 `1.0 pp`（悬崖阈值），即标记为 `UNCERTAIN` 并输出仅包含潜在胜出者的真机复核候选集（2 至 4 个策略，23 组中 14 个不确定组共需复核 41/92 个配置，候选召回率 12/14）。
- 在 23 个策略×容量组（复用既有 92 格 RTX 4090 真机对照）上，**纯 CPU 直接推荐（零 GPU）**扫描快 `25.8` 倍（`458.4s` vs `11,838s`），将平均遗憾从默认 Always-LRU 的 `1.1650 pp` 降至 `0.4220 pp`（`-63.8%`）；若在 14 个不确定组中叠加真机复核其 41 个候选配置，回顾性风险调整平均遗憾进一步压至 **`0.0931 pp`**（`-92.0%`，最大遗憾 `1.1188 pp`，总耗时按既有运行回算仍比全扫快约 `2.02` 倍）。

### 2.5 混合注意力状态池建模、自动误差归因与插件式自定义淘汰策略

1. **2026 混合架构 `Qwen3.5-4B` 支持与受控真机隔离**：针对 24 层 Gated DeltaNet 线性注意力加 8 层全注意力的混合结构，我们在配置回读、采集器和仿真器中打通了 `max_mamba_cache_size`、`mamba_ssm_dtype`、`mamba_track_interval` 与 `hybrid_cache_checkpoints_level` 参数，使纯 CPU HiSim 同步还原全注意力 KV 池与线性注意力状态检查点池。RTX 4090 上 12 格 Weka 矩阵取得 **MAE `0.2961 pp`**（7/12 格 `0.0000 pp`），8 格实采 `DeepSeek-Flash` 矩阵取得 **MAE `0.1239 pp`**；8 格受控隔离实验（MAE **`0.3178 pp`**，3/8 格 `0.0000 pp`）进一步证明在固定 45K KV 与 96 槽位 Mamba 池的严格单因素对照下，将 `--hybrid-cache-checkpoints-level` 从默认 `2` 调至 `3` 可将多轮代理真机命中率提升 `+20.56` 至 `+25.58 pp`（E2E 下降 `27.8%–28.9%`），60K 联合配置对比（`L2 m96` 对比 `L3 m64`）提升 `+29.62 pp`（E2E 下降 `35.7%`）；在 `60K slru` 三级检查点下，将 Mamba 状态池从 `32` 增至 `64`（同时使 SGLang 自动计算的有效并发上限 `mamba_slots // 4` 从 `8` 放宽至 `16`）带来 `+4.45 pp` 命中率提升与 `821.7 ms` E2E 下降。
2. **自动误差归因与 M0/M1/M2 失配拆解**：`kvsim diagnose --miss-attribution` 将任意真机与仿真差异自动划分为七类状态与根因（`EXACT_MATCH`、`WITHIN_TOLERANCE`、`NO_VALID_TURNS`、`INPUT_OR_CONTRACT_MISMATCH`、`CAPACITY_CLIFF_BOUNDARY`、`TIMING_RACE_CONCURRENCY`、`EVICTION_TIE_OR_POLICY_ORDER`），并按精确词元守恒拆解冷启动必然未命中（M0）、主机内存救回（M1）与基于相邻前缀估计的容量逐出未命中（M2，同时报告 `lcp_coverage_ratio` 与归因说明）。
3. **插件式自定义淘汰策略试验台**：通过 SGLang 官方 `register_tree_core_backend` 接口，无需改动 SGLang 源码即可在纯 CPU 仿真与真实 GPU 服务端运行同一套自定义 `EvictionStrategy` 代码（内置 `ws_srpt`、`priority_slru`、`trunk_slru`、`invested_ws`），在 RTX 4090 上直接验证了 `ws_srpt` 无优先级标签下的非流式 **`+2.51 pp`** 命中率增益（领先本组三种原生对照策略 LRU/SLRU/Priority）与 `-189.5 ms` 端到端加速，并在 2 轮交错 SSE 流式 A/B 实测中进一步验证 **`+3.15 pp`** 命中率、**`-12.62%` P50 TTFT**、**`-3.49%` Mean TTFT** 与 **`+5.17%`** 吞吐增益（P90 TTFT `+1.27%`），12 格自定义策略仿真 MAE `0.2711 pp`（4/12 总体零误差、2/12 逐请求一致）。

## 3. 完整评测清单与对应报告索引

| 实验维度 | 报告文件 | 关键实测指标 |
| --- | --- | --- |
| 固定预设审计（11 套、136 格） | [reports/fixed_preset_audit.md](../reports/fixed_preset_audit.md) | 0.6B 用 `sync` 预设合计 MAE `0.7264 pp`，用默认预设 `0.9643 pp`；含 3 套未通过门禁的数据 |
| 五层 Mattson/SHARDS 机理消融 | [reports/mrc_mechanism_ablation.md](../reports/mrc_mechanism_ablation.md) | `29.14 -> 4.61 -> 2.36 -> 0.36 pp` |
| 主 4×5 Weka 校准矩阵（20 格） | [reports/matrix_weka_4x5_report.md](../reports/matrix_weka_4x5_report.md) | `sync` 预设 MAE `0.2731 pp`, MaxAE `2.0436 pp`（默认预设 `0.8040 / 2.3599`） |
| 留出 4×3 Weka 零重训（12 格） | [reports/heldout_weka_4x3_report.md](../reports/heldout_weka_4x3_report.md) | `sync` 预设 MAE `0.3197 pp`, MaxAE `0.6974 pp`（默认预设 `2.1092 / 7.2648`，未通过门禁） |
| 冻结盲测 4×3 Weka 零重训（12 格） | [reports/blind_weka_4x3_report.md](../reports/blind_weka_4x3_report.md) | MAE `0.6376 pp`, `3/3` Top-1 命中 |
| 真实文本 SWE-bench 零样本（12 格） | [reports/swebench_text_4x3_report.md](../reports/swebench_text_4x3_report.md) | MAE `0.3513 pp`, `5/12` 格零误差 |
| `/v1/chat/completions` 与官方 bench_serving | [reports/swebench_chat_and_upstream_bench.json](../reports/swebench_chat_and_upstream_bench.json) | `78/78` ok (`60.0123%` 精确对账), 官方基准 exit 0 |
| 长解码 192-tok OOD（12 格） | [reports/long_decode_4x3_report.md](../reports/long_decode_4x3_report.md) | `sync` 预设 MAE `0.4308 pp`, MaxAE `1.1850 pp`（默认预设 `0.5492 / 1.1850`） |
| 高压缩高分叉 OOD（12 格） | [reports/compaction_branch_4x3_report.md](../reports/compaction_branch_4x3_report.md) | CUDA-Event MAE `0.7257 pp` |
| 第二模型 `Qwen3-1.7B` 与因果重评（97 格） | [reports/causal_ablation_and_reeval.md](../reports/causal_ablation_and_reeval.md) | 1.7B 主矩阵 `1.39 -> 0.7442 pp`（留出集 `2.6995 pp`，未通过门禁）；Overlap 非悬崖 `0.0463 pp` |
| L1+L2 HiCache 分层缓存（8 格 + 微测试） | [reports/hicache_l1_l2_report.md](../reports/hicache_l1_l2_report.md) | 总 MAE `0.1916 pp`, MaxAE `0.4504 pp`, Spearman `1.0` |
| 零阻塞 CUDA-Event 采集器 A/B（18 次） | [reports/cuda_event_collector_ab.md](../reports/cuda_event_collector_ab.md) | Overlap+CG `0` 次同步，端到端 `-0.01%`（测量波动内） |
| 23 组策略遗憾与敏感度审计（复用 92 格） | [reports/policy_regret_and_sensitivity.md](../reports/policy_regret_and_sensitivity.md) | 纯 CPU `0.422 pp`（`-63.8%`, `25.8x`）；混合 41 候选 `0.093 pp`（`-92.0%`, 约 `2.02x`） |
| 真机流式 SSE A/B TTFT 提速（4 次） | [reports/live_ab_ttft.md](../reports/live_ab_ttft.md) | `+2.59 pp` 命中, `-3.57%` TTFT, `+3.37%` 吞吐（4 策略 GPU 耗时为估算） |
| 跨配置鲁棒性 (`lpm`/优先级/`page=1`) | [reports/cross_config_verification.md](../reports/cross_config_verification.md) | MAE `1.2861 pp`, `priority=0.0000 pp` |
| 精确输出对账链（3 套真机） | [reports/e2e_delivery_verification.md](../reports/e2e_delivery_verification.md) | 仿真 vs 记录 84/84 SHA-256 吻合（并发真机贪心重跑 76/84） |
| 256K 超长上下文与 1M 槽位纯 CPU 扩展 | [reports/scale_256k_cpu.json](../reports/scale_256k_cpu.json) | 16.0s, `1.41 GiB` 内存模拟 `256 GiB` HBM |
| `Qwen3.5-4B` 混合架构 Weka 4×3（12 格） | [reports/qwen3_5_4b_matrix_4x3_report.md](../reports/qwen3_5_4b_matrix_4x3_report.md) | MAE `0.2961 pp`, MaxAE `0.7883 pp`, `7/12` 格零误差 |
| `Qwen3.5-4B` × 实采 `DeepSeek-Flash`（8 格） | [reports/qwen3_5_4b_deepseek_flash_4x2_report.md](../reports/qwen3_5_4b_deepseek_flash_4x2_report.md) | MAE `0.1239 pp`, MaxAE `0.3078 pp`（串行误差 `71.53 pp`） |
| 混合注意力与全注意力工作集扩展对照（CPU） | [reports/qwen3_5_hybrid_working_set_scaling.md](../reports/qwen3_5_hybrid_working_set_scaling.md) | 45K–262K 揭示并发工作集门槛与 262K 下 `10.95–11.58 pp` 架构差值 |
| 跨页大小（1/16/64）与分块大小（1K–4K）泛化（10 格） | [reports/page_and_chunk_generalization.md](../reports/page_and_chunk_generalization.md) | 5 组合 × 2 策略，MAE `0.2773 pp`（8 格跨配置 `0.3086 pp`），0 失败 |
| 插件式自定义淘汰策略筛选与实机验证（48 CPU + 30 GPU） | [reports/custom_policy_prototyping.md](../reports/custom_policy_prototyping.md) | 自定义 12 格 MAE `0.2711 pp`（4/12 总体零误差）；`ws_srpt` `+2.51 pp` / `-189.5 ms` E2E |
| `Qwen3.5-4B` 混合检查点与状态池隔离（8 GPU + 6 CPU） | [reports/qwen3_5_hybrid_checkpoint_isolation.md](../reports/qwen3_5_hybrid_checkpoint_isolation.md) | MAE `0.3178 pp`（`3/8` 零误差）；45K 单因素 L2→L3 `+20.56/+25.58 pp`（E2E `-27.8/-28.9%`），60K 联合 `+29.62 pp` |
| 插件策略 `ws_srpt` 真机流式 SSE A/B（4 次交错） | [reports/live_ab_ws_srpt_ttft.md](../reports/live_ab_ws_srpt_ttft.md) | `+3.15 pp` 命中, `-12.62%` P50 TTFT, `-3.49%` Mean TTFT, `+5.17%` 吞吐 |
