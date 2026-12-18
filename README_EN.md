# sglang-agentic-kvsim

**English** | [简体中文](README.md)

[![Dataset on ModelScope](https://img.shields.io/badge/Dataset-ModelScope-624aff?logo=modelscope)](https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces)
[![Studio on ModelScope](https://img.shields.io/badge/Studio-ModelScope-0d9488)](https://modelscope.cn/studios/mumu0718/sglang-agentic-kvsim)
[![CI](https://github.com/mumuxsy/sglang-agentic-kvsim/actions/workflows/ci.yml/badge.svg)](https://github.com/mumuxsy/sglang-agentic-kvsim/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Multi-turn agentic trace datasets, deterministic closed-loop replayer, and pure-CPU offline KV cache simulator for SGLang. Evaluate `lru`, `slru`, `tlru`, `priority`, and plug-in custom `EvictionStrategy` implementations, size L1 GPU + L2 host DRAM HiCache tiers, and audit hybrid linear+full attention models (`Qwen3.5-4B`) on a laptop or CPU server without provisioning GPU clusters.

- GitHub Repository: https://github.com/mumuxsy/sglang-agentic-kvsim
- ModelScope Dataset (393 canonical AgentX Weka traces, real-text SWE-bench OpenHands splits, and Dec-2026 live DeepSeek-Flash coding traces): https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces
- Live Interactive Studio: https://modelscope.cn/studios/mumu0718/sglang-agentic-kvsim
- Chinese Documentation & Full Technical Report: [README.md](README.md) | [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- Verified Upstream SGLang Patches (`sgl-project/sglang@70dae2b0`): [upstream_prs/PATCH_VERIFICATION.md](upstream_prs/PATCH_VERIFICATION.md)
- Pure-CPU Quickstart Notebook: [notebooks/sglang_agentic_kvsim_quickstart.ipynb](notebooks/sglang_agentic_kvsim_quickstart.ipynb)

---

## Why Classic Cache Simulators Fail on Coding Agents

Classic stack-distance MRC (Mattson) and SHARDS spatial sampling achieve sub-1 percentage point accuracy on single-turn or storage traces, yet miss real SGLang Server hit rates by nearly **30 percentage points** on multi-turn coding agents (Claude Code, OpenHands, live tool-calling loops). Across 393 AgentX Weka traces (2,090 sessions, 68,266 requests, 6.89B input tokens), four coupled serving mechanisms break open-loop serial models:

1. **Closed-loop subagent DAGs**: Next turns wait on prior turns plus fanned-out subagents (58.33% of Weka requests) and tool execution time. Open-loop replay compresses active working sets artificially.
2. **Concurrent `lock_ref` pinning and batch eviction**: Active requests pin RadixCache prefixes against eviction. Even an oracle serial LRU fed the exact post-hoc server submission order still exhibits 4.61–6.07 pp MAE.
3. **Non-monotonic prefixes, page alignment, and production eviction trees**: 14.25% of adjacent main-agent turns rewrite or roll back history. SGLang also reserves at least 1 uncached token, aligns hits to `page_size`, and executes `slru`/`tlru`/`priority` promotion and clipping directly inside `UnifiedRadixCache`.
4. **Step-level forward latency determines lock release order**: Under chunked prefill and overlap scheduling, step latency determines which session finishes and unpins first.

| Controlled Ablation Level (`weka_eval_matrix`, 5 capacities, `lru`) | MAE vs Live GPU (pp) | MaxAE (pp) | Isolated Error Mechanism |
| --- | ---: | ---: | --- |
| L1: Exact Mattson Reuse-Distance MRC (arrival order) | 29.1370 | 50.9662 | Missing closed-loop DAG and concurrent working-set limits |
| L2: SHARDS Spatial Sampling (`R=0.10`) | 28.9876 | 50.8614 | Sampling itself is tight (`0.1494 pp` vs L1), serial model is wrong |
| L3: Oracle Submission-Order Serial LRU | 4.6112 | 7.8506 | Concurrent `lock_ref` pinning and batch-level eviction gap |
| L4: Uncalibrated Linear-Latency Closed-Loop HiSim | 2.3648 | 5.0880 | Production RadixCache hooked, but uncalibrated step times fail 2.0/5.0 pp gate |
| L5: Calibrated Closed-Loop HiSim | **0.3563** | **0.9884** | Physics backbone + residual latency enters sub-1.0 pp excellence band |

---

## 30-Second Quickstart

The core wheel is pure Python (< 700 KiB) with 6 bundled model/hardware presets (`qwen3-0.6b-rtx4090`, `qwen3-0.6b-rtx4090-sync`, `qwen3-0.6b-rtx4090-overlap-cg`, `qwen3-1.7b-rtx4090`, `qwen3.5-4b-rtx4090`, `qwen3-256k-cpu`) and 4 bundled sample traces (`sample:weka-mini`, `sample:swebench-mini`, `sample:deepseek-flash-mini`, `sample:synthetic`). After installation it runs from any directory with no repository clone required.

```bash
pip install git+https://github.com/mumuxsy/sglang-agentic-kvsim.git

kvsim doctor
kvsim presets
kvsim demo --no-hisim --html-report /tmp/kvsim_demo.html
kvsim stats --dataset sample:swebench-mini
```

Enable full pure-CPU closed-loop HiSim simulation (no GPU weights required — config-only model JSONs are bundled inside the wheel):

```bash
pip install sglang==1.0.0
git clone https://github.com/sgl-project/sglang.git
pip install -e ./sglang/tools/sglang-simulator

# Simulate built-in policies or plug-in custom strategies (via SGLang's register_tree_core_backend)
kvsim simulate --preset qwen3-0.6b-rtx4090 --dataset sample:weka-mini --policy slru --max-total-tokens 45056
kvsim simulate --preset qwen3-0.6b-rtx4090 --dataset sample:weka-mini --custom-policy ws_srpt --max-total-tokens 45056

# Simulate 2026 hybrid attention (Qwen3.5-4B: 24 Gated DeltaNet linear + 8 full-attention layers)
kvsim simulate --preset qwen3.5-4b-rtx4090 --dataset sample:deepseek-flash-mini --policy slru --max-total-tokens 45056 --hybrid-cache-checkpoints-level 3

# Run 4-policy CPU sweep with ±5% timing-cliff risk detection and standalone offline HTML report
kvsim recommend \
  --preset qwen3-0.6b-rtx4090 \
  --dataset sample:weka-mini \
  --capacities 28672,45056,65536 \
  --policies lru,slru,tlru,priority \
  --workers 4 \
  --html-report /tmp/kvsim_recommendation.html

# Locate first divergence, classify root cause, and decompose M0 cold / M1 host / M2 eviction misses
kvsim diagnose --server-records /path/to/server/records.jsonl --sim-records /path/to/sim/records.jsonl --miss-attribution
```

---

## Live RTX 4090 Ground-Truth Summary (236 Live Records / 197 Matrix Cells)

All live benchmarks were executed on a single RTX 4090 Laptop GPU (16 GiB) with SGLang `1.0.0`, using strictly disjoint trace-index train/eval splits ([reports/dataset_manifest.json](reports/dataset_manifest.json)).

| Verification Suite | Model & Preset (`gap=0`) | Cells | MAE (pp) | MaxAE (pp) | Highlights |
| --- | --- | ---: | ---: | ---: | --- |
| **`Qwen3.5-4B` Hybrid × Live DeepSeek-Flash** | `Qwen3.5-4B`, `qwen3.5-4b-rtx4090` (zero retrain) | 8 | **0.1239** | **0.3078** | Dec-2026 live coding-agent corpus (serial baseline `71.53 pp`) |
| **L1 GPU + L2 Host DRAM HiCache** | `Qwen3-0.6B`, `event` + measured PCIe BW | 8 | **0.1916** | **0.4504** | Exact `28K slru -> 45K lru` winner flip (`Spearman = 1.0`) |
| **Plug-in Custom Eviction Policies** | `Qwen3-0.6B`, `event` (`ws_srpt` / `priority_slru`) | 12 | **0.2711** | **0.8698** | `4/12` agg-zero (`2/12` per-req exact); live SSE `ws_srpt` `+3.15 pp` hit, `-12.62%` P50 TTFT, `+5.17%` throughput (`+1.27%` P90 TTFT trade-off) |
| **Primary 4×5 Weka Matrix** | `Qwen3-0.6B`, `sync` (`event`: `0.8040`) | 20 | **0.2731** | **2.0436** | `4/5` capacities exact top-1 match |
| **Multi-Page (1/16/64) & Multi-Chunk (1K–4K)** | `Qwen3-0.6B`, `event` (zero retrain) | 10 | **0.2773** | **0.9190** | 5 configs × 2 policies (`0.3086 pp` on 8 non-calib cells, `0` failed) |
| **`Qwen3.5-4B` Hybrid Attention (Weka 4×3)** | `Qwen3.5-4B`, `qwen3.5-4b-rtx4090` | 12 | **0.2961** | **0.7883** | `7/12` exact `0.0000 pp` (serial baseline `62.65 pp`) |
| **`Qwen3.5-4B` Checkpoint & Mamba Isolation** | `Qwen3.5-4B`, `qwen3.5-4b-rtx4090` (zero retrain) | 8 | **0.3178** | **0.9094** | `3/8` exact; 45K single-factor L2→L3 `+20.56/+25.58 pp` (E2E `-27.8/-28.9%`); 60K joint L2(m96)→L3(m64) `+29.62 pp`; 60K m32→m64 `+4.45 pp` (eff. conc. `8→16`) |
| **Zero-Retraining Held-out Weka** | `Qwen3-0.6B`, `sync` (`event`: `2.1092`) | 12 | **0.3197** | **0.6974** | `3/3` near-optimal (`event` 65K cliff flagged `UNCERTAIN`) |
| **Real-Text SWE-bench OpenHands (Zero-Shot)** | `Qwen3-0.6B`, `event` (zero retrain) | 12 | **0.3513** | **1.7846** | `5/12` exact, `3/3` top-1 match (`priority`), `/v1/chat` & `bench_serving` verified |
| **Long-Decode (192 tok) & Compaction OOD** | `Qwen3-0.6B`, `sync` / `event` (zero retrain) | 24 | **0.43–0.73** | **1.19–2.56** | Zero-retrain transfer across 6× decode length and 20.8% rollbacks |
| **Frozen Blind Weka (24% rollbacks)** | `Qwen3-0.6B`, `event` (zero retrain) | 12 | **0.6376** | **1.4630** | `3/3` top-1 match (`slru`, `0.00 pp` regret) |
| **Second Model (`Qwen3-1.7B`, CUDA-Event)** | `Qwen3-1.7B`, `event` | 12 | **0.7442** | **2.5205** | Halved error vs sync collector (`1.3939 pp`) |
| **Default Overlap + CUDA Graph (Non-Cliff)** | `Qwen3-0.6B`, `overlap-cg` | 8 | **0.0463** | **0.1889** | `6/8` exact `0.0000 pp`; async CUDA-Event collector adds `0` sync calls (`-0.01%` wall diff) |
| **Known Cliff Counterexamples (Disclosed)** | `overlap-cg` 12c / `1.7B` held-out 12c | 24 | 1.39 / 2.70 | 7.27 / 7.27 | Live GPU itself swings `3.22–6.12 pp` at 45K; flagged `UNCERTAIN` by `kvsim recommend` |

---

## Upstream SGLang Contributions (`upstream_prs/`)

Four minimal, standalone patches verified with `git apply --check`, combined stack apply, and CPU tests against `sgl-project/sglang@70dae2b0` ([upstream_prs/PATCH_VERIFICATION.md](upstream_prs/PATCH_VERIFICATION.md)):

1. `01_bench_serving_agentic_trace.patch`: Preserves per-turn metadata (`output_tokens`, `arrival_time_s`, `session_id`, `priority`) and adds `extract_turn_schedule` in `agentic_trace.py`.
2. `02_hisim_closed_loop_dispatcher.patch`: Adds subagent DAG `ClosedLoopDispatcher` with cycle detection and single-step async-turnaround causality guard to `sglang-simulator`.
3. `03_hisim_async_cuda_event_collector.patch`: Adds non-blocking `--collector-mode cuda_event` on the active worker CUDA stream, enabling native `--enable-overlap-schedule` profiling.
4. `04_hisim_hybrid_mamba_pool_sizing.patch`: Auto-sizes `max_mamba_cache_size` in `C_KVCacheConfiguratorHook.config_from_budget` when simulating hybrid linear+full models (`Qwen3.5`, `Nemotron-H`, `Qwen3-Next`) under token-constrained CPU budgets.

## Licenses & Transparency

- Source code, scripts, Weka derived splits, and Dec-2026 live-collected `DeepSeek-Flash` coding traces (`live_deepseek_flash_eval`, `sample:deepseek-flash-mini`) are released under **Apache-2.0**.
- Real-text SWE-bench OpenHands splits (`swebench_openhands_eval`, `sample:swebench-mini`) derive from `sammshen/lmcache-agentic-traces` (pinned commit `6e043b9e`) and preserve upstream **CC-BY-4.0** attribution in both top-level and nested metadata.
- Full offline reproducibility & anti-drift verification: `python scripts/verify_release_manifest.py` and `bash scripts/verify_clean_install.sh`.
