# 数据集说明与构造规范

本目录存放 `sglang-agentic-kvsim` 仓库随附的轻量化样例轨迹，用于无外网或单机环境下的快速复现、单元测试以及 SGLang 格式兼容性检查。大规模评测与校准所使用的完整切分，均可通过 `scripts/build_benchmark_datasets.py` 从公开原始轨迹确定性重建，脱敏后的切分清单已归档在 [reports/dataset_manifest.json](../reports/dataset_manifest.json)。

## 数据来源与开源许可

本项目的真实智能体轨迹源自 SemiAnalysis 在 Hugging Face 公开发布的 Claude Code AgentX Weka 轨迹集 `semianalysisai/cc-traces-weka-062126-256k`，遵循 Apache-2.0 许可协议。经对本地完整原始文件全量统计（见 [reports/weka_corpus_stats.json](../reports/weka_corpus_stats.json)），原始语料包含 393 条会话轨迹、68,266 次模型请求（其中主代理请求 28,444 次，1,697 个子代理组共产生 39,822 次子代理请求，子代理占全部模型请求的 58.33%），块长为 64 token。原始数据已完成内容脱敏，仅保留局部作用域内的块哈希序列、输入输出长度、时间戳、思考间隔以及子代理调用结构，不含用户明文对话或凭据信息。

## 仓库内置样例 (`data/sample/`)

| 文件 | 规模 | 用途 |
| --- | --- | --- |
| `synthetic_reconciliation.json` | 4 个会话、16 轮请求、5,888 输入 token | 确定性合成对账样例，覆盖主会话续写、双子代理扇出与汇聚、上下文压缩回退以及内存压力逐出 |
| `weka_mini.jsonl.gz` | 3 条真实 Weka 轨迹（13 个会话、39 轮请求、595,264 输入 token） | 从原始 Weka 轨迹抽取的轻量化真实样例，支持开箱执行 CPU 仿真与真机回放 |
| `weka_mini_sglang_agentic_trace.json` | 13 段对话、39 轮请求 | 由 `weka_mini.jsonl.gz` 单向导出的 SGLang `bench_serving --dataset-name agentic-trace` 格式样例 |

## 严格按轨迹隔离的四套实验切分

使用 `scripts/build_benchmark_datasets.py` 处理完整 `traces.jsonl` 时，脚本会强制断言校准训练集、主评测矩阵集与留出泛化集三者的原始轨迹索引完全不相交，避免延迟模型拟合与命中率评测之间出现数据泄漏。所有切分保留原始 64 token 块结构与真实前缀重叠关系，未做块长缩放。

| 切分名称 | 原始轨迹索引 | 会话数（主/子） | 保留请求轮数 | 总输入 token | 轮数与上下文规则 | 用途 |
| --- | --- | --- | ---: | ---: | --- | --- |
| `weka_calib_train` | 111, 52, 128, 137, 210 | 45（5/40） | 126 | 2,177,664 | 每会话最多 10 轮，上限 24,576，`max_think_time_s=0.3` | 仅用于真机采集步级耗时并拟合离线延迟模型 |
| `weka_eval_matrix` | 4, 183, 154, 58, 148, 215 | 31（6/25） | 163 | 2,589,952 | 每会话最多 10 轮，上限 24,576，`max_think_time_s=0.3` | 四策略乘五档容量的主校准矩阵、消融与真机复现波动测量 |
| `weka_eval_heldout` | 182, 360, 155, 6 | 20（4/16） | 59 | 880,960 | 每会话最多 10 轮，上限 24,576，`max_think_time_s=0.3` | 零重训零调参的未见轨迹泛化验证 |
| `weka_256k_cpu_scale` | 0, 2, 3, 5 | 21（4/17） | 167（原始 317） | 11,976,704 | 每会话最多 12 轮，单轮输入不截断（实测最高 214,464），`max_think_time_s=0.5` | 纯 CPU 环境下超长上下文与百万级 KV 槽位扩展性压力验证 |

## 转换与脱敏规则

1. **块级紧凑存储与惰性展开**：规范化轨迹仅持久化整数 `hash_ids` 列表与 `input_len`，在构造请求时再按确定性编码器展开为互不冲突的合法词表 token ID。相同 `trace_id` 内的主会话与子代理共享同一局部哈希作用域，跨 `trace_id` 强制隔离，避免不同会话产生虚假前缀命中。
2. **上下文窗口过滤**：面向单卡 16GB GPU 与 `Qwen3-0.6B`（上下文上限 40,960）校准的切分统一设置 `max_context_tokens=24576`，采用 `drop_turn` 策略跳过超长单轮请求，确保最小容量档位（28,672 KV 槽位）下所有请求均可正常调度而不触发长度拒单。`weka_256k_cpu_scale` 不设上下文上限，仅按每会话最多 12 轮抽样，保留单轮原始长度（最高 214,464 token）。
3. **输出长度与思考间隔**：真实轨迹中的 `out=0` 轮次按 `min_output_tokens=1` 保底并设置 `max_output_tokens=32` 控制单卡回放耗时；思考间隔统一按 `time_scale=0.05` 缩放，其中 24K 校准与评测切分设 `max_think_time_s=0.3`，256K CPU 扩展切分设 `max_think_time_s=0.5`。
4. **优先级分配**：24K 校准与评测切分采用 `session_tiered` 模式按会话循环赋予 0、1、2 三档整数优先级，使 `priority` 逐出策略能够真实区分不同优先级会话与提示词边界；`weka_256k_cpu_scale` 采用 `role_based` 模式。

## 获取与重建方式

四套严格按轨迹索引隔离的脱敏切分已同步托管至魔搭社区公开数据集（Apache-2.0）：https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces

可通过魔搭 CLI 或 Python SDK 直接下载：

```bash
modelscope download --dataset mumu0718/sglang-agentic-kvsim-traces --local_dir ./ms_traces
```

也可以从公开原始 Weka `traces.jsonl` 本地确定性重建：

```bash
python scripts/build_benchmark_datasets.py \
  --raw-weka /path/to/cc-traces-weka-062126-256k/traces.jsonl \
  --out-dir ./datasets \
  --sample-dir ./data/sample
```
