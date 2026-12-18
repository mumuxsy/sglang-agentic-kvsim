# Changelog

All notable changes to `sglang-agentic-kvsim` are documented in this file.

## 0.1.0

### Trace Pipeline & Datasets
- Added canonical multi-turn agentic trace schema supporting main/subagent DAG dependencies, strict-append / partial-branch / length-rollback detection, and deterministic `FIXED_HISTORY` / `EXACT_OUTPUT` token reconciliation.
- Added AgentX Weka block-hash converter (`kvsim convert-weka`), real chat-log tokenizer converter (`kvsim convert-text-traces`, supporting OpenAI/SGLang proxy logs, Anthropic Messages API content blocks, ShareGPT conversations, and OpenHands SWE-bench Lite trajectories under CC-BY-4.0), and SGLang `bench_serving` exporter (`kvsim export-sglang`).
- Bundled lightweight sample datasets (`sample:weka-mini`, `sample:swebench-mini`, `sample:deepseek-flash-mini`, `sample:synthetic`) and built-in hardware presets (`kvsim presets`, including `qwen3.5-4b-rtx4090` hybrid GDN+Full attention) for zero-argument evaluation from any directory.

### Closed-Loop Replay & Pure-CPU HiSim Simulator
- Built deterministic closed-loop HTTP replayer supporting `/generate` (with token-ID exactness and `priority` headers) and `/v1/chat/completions`, plus Prometheus metrics scraping.
- Integrated SGLang HiSim (`sglang-simulator`) with true closed-loop agentic turn dispatch, `lru` / `slru` / `tlru` / `priority` eviction policies, overlap scheduling, and L1 GPU + L2 Host DRAM HiCache simulation.
- Built non-intrusive async CUDA-Event latency collector (`kvsim calibrate-server --collector-mode cuda_event`) eliminating `torch.cuda.synchronize()` distortion during step-latency profiling and natively supporting `--enable-overlap-schedule`.
- Added plug-in custom `EvictionStrategy` prototyping harness (`priority_slru`, `trunk_slru`, `ws_srpt`, `invested_ws`) wired through SGLang's official `register_tree_core_backend` API for both offline CPU simulation and live GPU SGLang servers.

### Diagnostics, Capacity Planning & Upstream Patches
- Added exact LRU and SHARDS miss-ratio curves (`kvsim demo --no-hisim --html-report`), timing-perturbation sensitivity risk flagging with standalone offline HTML reports (`kvsim recommend --html-report`, including one-click copy buttons), first-divergence locator with automated root-cause classification, and M0/M1/M2 miss attribution (`kvsim diagnose --miss-attribution`).
- Added `--hybrid-cache-checkpoints-level` support across `SimulationConfig`, `kvsim simulate`, `kvsim recommend`, and controlled live RTX 4090 isolation benchmarks on `Qwen3.5-4B`.
- Prepared 4 upstream-ready `.patch` bundles (`upstream_prs/`) for `sgl-project/sglang` verified against upstream `main@70dae2b0` (including `04_hisim_hybrid_mamba_pool_sizing.patch`).
