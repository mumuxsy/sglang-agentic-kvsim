# 数据集说明与构造规范

本目录存放 `sglang-agentic-kvsim` 随附的轻量化样例轨迹，便于无外网或单机环境下的快速复现、单元测试和格式兼容性验证。完整的评测与校准切分托管于魔搭公开数据集（https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces），并可通过 `scripts/build_benchmark_datasets.py` 或 `kvsim convert-text-traces` 确定性重建；所有切分的索引范围与 SHA-256 校验和归档于 [reports/dataset_manifest.json](../reports/dataset_manifest.json)。

## 三语料来源与许可协议

1. **AgentX Weka 块哈希轨迹**：衍生自 SemiAnalysis 公开的 Claude Code AgentX Weka 语料 `semianalysisai/cc-traces-weka-062126-256k`（Apache-2.0）。全量 393 条原始轨迹包含 2,090 个会话、68,266 次请求（子代理占 58.33%）、68.91 亿输入 token；28,051 组相邻主代理轮次中 14.25% 存在非单调上下文回退或分支改写（统计见 [reports/weka_corpus_stats.json](../reports/weka_corpus_stats.json)）。全部内容已完成块哈希脱敏（64 token/块），不含用户明文或凭据。
2. **SWE-bench OpenHands 真实文本轨迹**：衍生自 `sammshen/lmcache-agentic-traces`（固定版本 `6e043b9e89865df3aec19fd5679286b683bfd70e`，**CC-BY-4.0**）。经真实 `Qwen3-0.6B` 分词器构建，完整保留工具调用对话、7,837 token 跨会话共享系统提示词、真实轮间间隔与真实输出长度，并在元数据中保留完整署名与协议声明。
3. **2026 年 12 月实采 `DeepSeek-Flash` 编程代理轨迹**：通过 `scripts/collect_live_agent_traces.py` 在只读代码审计工具环境中调用真实编程模型接口采集得到（**Apache-2.0**），经 `Qwen3.5-4B` 真实分词器构建，包含 16 个会话、156 轮请求、1,351,506 输入 token（原始回复含 138 条工具调用、共 258 次工具调用，转换后 125 轮输入携带结构化工具调用历史；轮间等待中位数 `0.685 ms`，P90 `24.71 ms`），用于混合架构零重训验证与高并发工作集扩展分析。

## 内置微型样例

除了本目录 `data/sample/`，包内 `src/sglang_agentic_kvsim/assets/sample/` 也随 wheel 打包了微型样例，安装后可在任意目录通过 `sample:*` URI 直接引用：

| 样例 | URI / 路径 | 规模与用途 |
| --- | --- | --- |
| `weka_mini.jsonl.gz` | `sample:weka-mini` | 3 条 Weka 轨迹（13 会话、39 轮、595,264 token），用于快速上手与精确输出对账 |
| `swebench_mini.jsonl.gz` | `sample:swebench-mini` | 2 条真实 `Qwen3-0.6B` 分词 SWE-bench 会话（12 轮、127,051 token，CC-BY-4.0） |
| `deepseek_flash_mini.jsonl.gz` | `sample:deepseek-flash-mini` | 3 条 2026 年 12 月实采 `DeepSeek-Flash` 编码代理会话（15 轮、77,749 token，Qwen3.5-4B 分词，Apache-2.0） |
| `synthetic_reconciliation.json` | `sample:synthetic` | 4 会话、16 轮确定性合成集（扇出汇聚、压缩回退、L1/L2 HiCache 微门禁） |
| `synthetic_stress_suite.json` | `data/sample/synthetic_stress_suite.json` | 四类压力原型集（压缩风暴、深层扇出汇聚、高优抢占、容量悬崖） |
| `weka_mini_sglang_agentic_trace.json` | `data/sample/weka_mini_sglang_agentic_trace.json` | 已通过上游 `sglang.benchmark.serving --dataset-name agentic-trace` 验证的导出样例 |

## 严格按轨迹隔离的公开评测切分

校准训练集与所有 Weka 评测切分按原始轨迹索引严格互不相交，避免步耗时校准与命中率评测之间发生任何泄漏：

| 切分名称 | 来源 / 轨迹索引 | 会话数（主/子） | 轮数 | 总输入 token | 用途与构造特征 |
| --- | --- | --- | ---: | ---: | --- |
| `weka_canonical_393` | Weka 全量 0..392 | 2,090（393/1,697） | 68,266 | 6,891,228,864 | 全量规范化语料（约 18 MiB） |
| `weka_calib_train` | `[111, 52, 128, 137, 210]` | 45（5/40） | 126 | 2,177,664 | 仅用于真机步耗时采集与预测器拟合 |
| `weka_eval_matrix` | `[4, 183, 154, 58, 148, 215]` | 31（6/25） | 163 | 2,589,952 | 4 策略 × 5 容量主矩阵、`Qwen3-1.7B` 与流式 TTFT 对照 |
| `weka_eval_heldout` | `[182, 360, 155, 6]` | 20（4/16） | 59 | 880,960 | 零重训留出、L1+L2 HiCache、跨配置与原生 Overlap+CG 对照 |
| `weka_v4_blind_eval` | `[98, 366, 7, 204, 323]` | 20（5/15） | 95 | 874,944 | 冻结盲测切分（24.0% 上下文回退，零重训） |
| `swebench_openhands_eval` | SWE-bench OpenHands (CC-BY-4.0) | 6（6/0） | 78 | 1,265,952 | 真实文本分词零样本跨语料 4×3 对照与 `/v1/chat/completions` 验证 |
| `live_deepseek_flash_eval` | 实采 DeepSeek-Flash (Apache-2.0) | 16（16/0） | 156 | 1,351,506 | 2026 年 12 月实采工具调用语料，`Qwen3.5-4B` 混合架构验证 |
| `weka_v3_long_decode` | `[376, 71, 174, 252]` | 29（4/25） | 94 | 1,145,024 | 192 tok 长解码（6 倍输出），32K 上下文 OOD |
| `weka_v3_compaction_branch` | `[203, 290, 41, 193]` | 15（4/11） | 92 | 1,072,320 | 20.8% 回退、14.3% 分叉、32K 上下文 OOD |
| `weka_256k_cpu_scale` | `[0, 2, 3, 5]` | 21（4/17） | 167 | 11,976,704 | 不截断超长上下文（最高 214,464 token），纯 CPU 1M 槽位扩展 |

## 获取与重建

可直接通过 `ms://` URI 读取（需安装 `sglang-agentic-kvsim[modelscope]`）：

```bash
kvsim stats --dataset ms://mumu0718/sglang-agentic-kvsim-traces/splits/swebench_openhands_eval.jsonl.gz
```

或下载整库并在本地确定性重建：

```bash
modelscope download --dataset mumu0718/sglang-agentic-kvsim-traces --local_dir ./ms_traces

python scripts/build_benchmark_datasets.py \
  --raw-weka /path/to/cc-traces-weka-062126-256k/traces.jsonl \
  --out-dir ./datasets \
  --sample-dir ./data/sample
```
