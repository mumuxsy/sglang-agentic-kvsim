# Upstream SGLang Patch Verification Report

All four patch bundles in this directory were generated and verified cleanly against upstream `sgl-project/sglang` `origin/main` at commit `70dae2b0` using an isolated temporary `git worktree` (no live PRs opened on `sgl-project/sglang` prior to mentor review).

## Patch Inventory

| Patch File | Target Subsystem & Scope | Standalone `git apply --check` | Unit & E2E Verification |
|---|---|---|---|
| `01_bench_serving_agentic_trace.patch` | `python/sglang/benchmark/datasets/agentic_trace.py` (first-turn metadata + `extract_turn_schedule` helper prototype) | PASS (`70dae2b0`) | `test/registered/unit/bench/test_agentic_trace_dataset.py` (1 passed) |
| `02_hisim_closed_loop_dispatcher.patch` | `tools/sglang-simulator/.../simulation/sglang/{closed_loop,scheduler}.py` (DAG dispatcher + `ReqDispatcher` integration interface) | PASS (`70dae2b0`) | `tools/sglang-simulator/test/test_closed_loop_dispatcher.py` (3 passed) |
| `03_hisim_async_cuda_event_collector.patch` | `tools/sglang-simulator/.../tools/collect_baseline/{hooks,collect}.py` (worker-forward CUDA-Event stream hook + overlap CLI support) | PASS (`70dae2b0`) | `tools/sglang-simulator/test/test_async_cuda_event_collector.py` (2 passed) |
| `04_hisim_hybrid_mamba_pool_sizing.patch` | `tools/sglang-simulator/.../simulation/sglang/model_runner.py` (auto-size `max_mamba_cache_size` in token-constrained CPU HiSim for hybrid linear+full models such as `Qwen3.5`) | PASS (`70dae2b0`) | `tools/sglang-simulator/test/test_hybrid_mamba_pool_sizing.py` (2 passed) + live E2E `Qwen3.5-4B` CPU HiSim with `max_mamba_cache_size=None` (`0` failed turns) |
| **Combined Stack (01 + 02 + 03 + 04)** | All four targets applied together | PASS (`70dae2b0`) | Combined HiSim CPU suite (`7 passed`) |

Re-verified on `origin/main` at `aac935ce` (2026-12-18): all four patches pass `git apply --check`, apply as a combined stack, and pass the same 8 CPU tests.

Scope note: Verification above covers clean `git apply --check`, `git apply`, CPU unit tests, and an end-to-end weight-free `Qwen3.5-4B` CPU simulation (`max_mamba_cache_size=None`) on `origin/main@70dae2b0`. Live RTX 4090 GPU experiments in `reports/` were executed with this repository's standalone modules (`src/sglang_agentic_kvsim/simulator/{hisim_hooks,async_collector}.py`).

## Reproducible Verification Commands

From a clean `sgl-project/sglang` checkout at `70dae2b0` (or compatible `main`):

```bash
git apply --check \
  /path/to/sglang-agentic-kvsim/upstream_prs/01_bench_serving_agentic_trace.patch \
  /path/to/sglang-agentic-kvsim/upstream_prs/02_hisim_closed_loop_dispatcher.patch \
  /path/to/sglang-agentic-kvsim/upstream_prs/03_hisim_async_cuda_event_collector.patch \
  /path/to/sglang-agentic-kvsim/upstream_prs/04_hisim_hybrid_mamba_pool_sizing.patch

git apply \
  /path/to/sglang-agentic-kvsim/upstream_prs/01_bench_serving_agentic_trace.patch \
  /path/to/sglang-agentic-kvsim/upstream_prs/02_hisim_closed_loop_dispatcher.patch \
  /path/to/sglang-agentic-kvsim/upstream_prs/03_hisim_async_cuda_event_collector.patch \
  /path/to/sglang-agentic-kvsim/upstream_prs/04_hisim_hybrid_mamba_pool_sizing.patch

PYTHONPATH=tools/sglang-simulator/src pytest -q \
  tools/sglang-simulator/test/test_closed_loop_dispatcher.py \
  tools/sglang-simulator/test/test_async_cuda_event_collector.py \
  tools/sglang-simulator/test/test_hybrid_mamba_pool_sizing.py
```

Note on Patch 01 environment dependency: `origin/main` imports `meteorjson` inside `sglang/srt/utils/common.py`. On an upstream `main` dev environment where `meteorjson` is installed, run `pytest -q test/registered/unit/bench/test_agentic_trace_dataset.py` directly.
