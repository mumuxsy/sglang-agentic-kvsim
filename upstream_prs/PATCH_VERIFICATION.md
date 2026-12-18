# Upstream SGLang Patch Verification Report

All three patch bundles in this directory were generated and verified cleanly against upstream `sgl-project/sglang` `origin/main` at commit `26453563` using an isolated temporary `git worktree` (no live PRs opened on `sgl-project/sglang` prior to mentor review).

## Patch Inventory

| Patch File | Target Subsystem & Scope | Standalone `git apply --check` | Unit Test Verification |
|---|---|---|---|
| `01_bench_serving_agentic_trace.patch` | `python/sglang/benchmark/datasets/agentic_trace.py` (first-turn metadata + `extract_turn_schedule` helper prototype) | PASS (`26453563`) | `test/registered/unit/bench/test_agentic_trace_dataset.py` (1 passed) |
| `02_hisim_closed_loop_dispatcher.patch` | `tools/sglang-simulator/.../simulation/sglang/{closed_loop,scheduler}.py` (DAG dispatcher + `ReqDispatcher` integration interface) | PASS (`26453563`) | `tools/sglang-simulator/test/test_closed_loop_dispatcher.py` (3 passed) |
| `03_hisim_async_cuda_event_collector.patch` | `tools/sglang-simulator/.../tools/collect_baseline/{hooks,collect}.py` (worker-forward CUDA-Event stream hook + overlap CLI support) | PASS (`26453563`) | `tools/sglang-simulator/test/test_async_cuda_event_collector.py` (2 passed) |
| **Combined Stack (01 + 02 + 03)** | All three targets applied together | PASS (`26453563`) | Combined HiSim CPU suite (5 passed) |

Scope note: Verification above covers clean `git apply --check`, `git apply`, and CPU unit tests on `origin/main@26453563`. Live RTX 4090 GPU experiments in `reports/` were executed with this repository's standalone modules (`src/sglang_agentic_kvsim/simulator/{hisim_hooks,async_collector}.py`).

## Reproducible Verification Commands

From a clean `sgl-project/sglang` checkout at `26453563` (or compatible `main`):

```bash
git apply --check \
  /path/to/sglang-agentic-kvsim/upstream_prs/01_bench_serving_agentic_trace.patch \
  /path/to/sglang-agentic-kvsim/upstream_prs/02_hisim_closed_loop_dispatcher.patch \
  /path/to/sglang-agentic-kvsim/upstream_prs/03_hisim_async_cuda_event_collector.patch

git apply \
  /path/to/sglang-agentic-kvsim/upstream_prs/01_bench_serving_agentic_trace.patch \
  /path/to/sglang-agentic-kvsim/upstream_prs/02_hisim_closed_loop_dispatcher.patch \
  /path/to/sglang-agentic-kvsim/upstream_prs/03_hisim_async_cuda_event_collector.patch

PYTHONPATH=tools/sglang-simulator/src pytest -q \
  tools/sglang-simulator/test/test_closed_loop_dispatcher.py \
  tools/sglang-simulator/test/test_async_cuda_event_collector.py
```

Note on Patch 01 environment dependency: `origin/main` at `26453563` imports `meteorjson` inside `sglang/srt/utils/common.py`. On an upstream `main` dev environment where `meteorjson` is installed, run `pytest -q test/registered/unit/bench/test_agentic_trace_dataset.py` directly.
