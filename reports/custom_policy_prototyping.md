# Plug-in Custom `EvictionStrategy` Prototyping & Live RTX 4090 Verification

Offline pure-CPU HiSim prototyping across 4 built-in SGLang policies and 4 plug-in agentic strategies using SGLang's official `register_tree_core_backend` API, followed by live RTX 4090 SGLang verification.

## 1. Pure-CPU Policy Sweep

| Dataset | Capacity | Policy | Kind | Sim Hit (%) | Sim M2 Evict (%) | vs LRU (pp) |
|:---|---:|:---|:---|---:|---:|---:|
| `weka_eval_matrix` | `28672` | `lru` | `builtin` | 32.64% | 47.80% | +0.00 |
| `weka_eval_matrix` | `28672` | `slru` | `builtin` | 33.15% | 47.45% | +0.51 |
| `weka_eval_matrix` | `28672` | `tlru` | `builtin` | 32.82% | 47.70% | +0.18 |
| `weka_eval_matrix` | `28672` | `priority` | `builtin` | 33.07% | 47.55% | +0.43 |
| `weka_eval_matrix` | `28672` | `priority_slru` | `custom` | 33.38% | 47.24% | +0.74 |
| `weka_eval_matrix` | `28672` | `trunk_slru` | `custom` | 33.21% | 47.31% | +0.57 |
| `weka_eval_matrix` | `28672` | `ws_srpt` | `custom` | 34.83% | 45.69% | +2.19 |
| `weka_eval_matrix` | `28672` | `invested_ws` | `custom` | 33.32% | 47.13% | +0.68 |
| `weka_eval_matrix` | `45056` | `lru` | `builtin` | 49.92% | 31.95% | +0.00 |
| `weka_eval_matrix` | `45056` | `slru` | `builtin` | 51.37% | 30.50% | +1.45 |
| `weka_eval_matrix` | `45056` | `tlru` | `builtin` | 50.26% | 31.53% | +0.34 |
| `weka_eval_matrix` | `45056` | `priority` | `builtin` | 49.30% | 31.88% | -0.62 |
| `weka_eval_matrix` | `45056` | `priority_slru` | `custom` | 50.94% | 30.85% | +1.02 |
| `weka_eval_matrix` | `45056` | `trunk_slru` | `custom` | 51.09% | 30.59% | +1.17 |
| `weka_eval_matrix` | `45056` | `ws_srpt` | `custom` | 52.36% | 29.83% | +2.44 |
| `weka_eval_matrix` | `45056` | `invested_ws` | `custom` | 50.77% | 31.22% | +0.85 |
| `weka_eval_heldout` | `28672` | `lru` | `builtin` | 33.34% | 35.72% | +0.00 |
| `weka_eval_heldout` | `28672` | `slru` | `builtin` | 34.63% | 34.89% | +1.29 |
| `weka_eval_heldout` | `28672` | `tlru` | `builtin` | 33.57% | 35.49% | +0.23 |
| `weka_eval_heldout` | `28672` | `priority` | `builtin` | 34.76% | 34.30% | +1.42 |
| `weka_eval_heldout` | `28672` | `priority_slru` | `custom` | 35.69% | 33.83% | +2.35 |
| `weka_eval_heldout` | `28672` | `trunk_slru` | `custom` | 33.80% | 35.26% | +0.46 |
| `weka_eval_heldout` | `28672` | `ws_srpt` | `custom` | 34.06% | 34.99% | +0.73 |
| `weka_eval_heldout` | `28672` | `invested_ws` | `custom` | 33.34% | 35.72% | +0.00 |
| `weka_eval_heldout` | `45056` | `lru` | `builtin` | 43.71% | 26.04% | +0.00 |
| `weka_eval_heldout` | `45056` | `slru` | `builtin` | 43.15% | 26.84% | -0.57 |
| `weka_eval_heldout` | `45056` | `tlru` | `builtin` | 43.32% | 26.67% | -0.39 |
| `weka_eval_heldout` | `45056` | `priority` | `builtin` | 43.04% | 26.71% | -0.67 |
| `weka_eval_heldout` | `45056` | `priority_slru` | `custom` | 43.28% | 26.71% | -0.43 |
| `weka_eval_heldout` | `45056` | `trunk_slru` | `custom` | 44.08% | 25.91% | +0.36 |
| `weka_eval_heldout` | `45056` | `ws_srpt` | `custom` | 42.59% | 27.40% | -1.12 |
| `weka_eval_heldout` | `45056` | `invested_ws` | `custom` | 42.67% | 27.32% | -1.04 |
| `swebench_openhands_eval` | `28672` | `lru` | `builtin` | 51.08% | 42.38% | +0.00 |
| `swebench_openhands_eval` | `28672` | `slru` | `builtin` | 51.23% | 42.24% | +0.14 |
| `swebench_openhands_eval` | `28672` | `tlru` | `builtin` | 51.39% | 42.08% | +0.31 |
| `swebench_openhands_eval` | `28672` | `priority` | `builtin` | 52.70% | 40.77% | +1.61 |
| `swebench_openhands_eval` | `28672` | `priority_slru` | `custom` | 52.71% | 40.76% | +1.63 |
| `swebench_openhands_eval` | `28672` | `trunk_slru` | `custom` | 51.27% | 42.20% | +0.18 |
| `swebench_openhands_eval` | `28672` | `ws_srpt` | `custom` | 51.27% | 42.20% | +0.18 |
| `swebench_openhands_eval` | `28672` | `invested_ws` | `custom` | 51.08% | 42.39% | -0.00 |
| `swebench_openhands_eval` | `45056` | `lru` | `builtin` | 57.02% | 36.45% | +0.00 |
| `swebench_openhands_eval` | `45056` | `slru` | `builtin` | 57.03% | 36.43% | +0.02 |
| `swebench_openhands_eval` | `45056` | `tlru` | `builtin` | 57.96% | 35.50% | +0.95 |
| `swebench_openhands_eval` | `45056` | `priority` | `builtin` | 58.86% | 34.61% | +1.84 |
| `swebench_openhands_eval` | `45056` | `priority_slru` | `custom` | 58.84% | 34.62% | +1.83 |
| `swebench_openhands_eval` | `45056` | `trunk_slru` | `custom` | 57.02% | 36.45% | +0.00 |
| `swebench_openhands_eval` | `45056` | `ws_srpt` | `custom` | 57.02% | 36.45% | +0.00 |
| `swebench_openhands_eval` | `45056` | `invested_ws` | `custom` | 57.49% | 35.98% | +0.47 |

## 2. Live RTX 4090 Verification (Sim-to-Real & Real E2E Latency Impact)

| Dataset | Capacity | Policy | Live GPU Hit (%) | Offline Sim Hit (%) | Abs Err (pp) | Live Mean E2E (ms) | Live M2 Evict (%) |
|:---|---:|:---|---:|---:|---:|---:|---:|
| `weka_eval_matrix` | `28672` | `lru` | 32.64% | 32.64% | 0.0000 | 9920.2 | 47.80% |
| `weka_eval_matrix` | `28672` | `slru` | 33.15% | 33.15% | 0.0000 | 9895.7 | 47.45% |
| `weka_eval_matrix` | `28672` | `priority` | 33.07% | 33.07% | 0.0000 | 9854.7 | 47.55% |
| `weka_eval_matrix` | `28672` | `ws_srpt` | 33.96% | 34.83% | 0.8698 | 10004.1 | 46.56% |
| `weka_eval_matrix` | `28672` | `priority_slru` | 33.31% | 33.38% | 0.0717 | 9920.8 | 47.31% |
| `weka_eval_matrix` | `45056` | `lru` | 50.18% | 49.92% | 0.2545 | 8004.0 | 31.30% |
| `weka_eval_matrix` | `45056` | `slru` | 51.32% | 51.37% | 0.0494 | 7997.3 | 30.55% |
| `weka_eval_matrix` | `45056` | `priority` | 49.25% | 49.30% | 0.0494 | 8129.4 | 31.93% |
| `weka_eval_matrix` | `45056` | `ws_srpt` | 52.68% | 52.36% | 0.3237 | 7814.5 | 29.50% |
| `weka_eval_matrix` | `45056` | `priority_slru` | 51.28% | 50.94% | 0.3361 | 7993.9 | 30.83% |
| `weka_eval_heldout` | `28672` | `lru` | 31.09% | 33.34% | 2.2448 | 8966.3 | 37.84% |
| `weka_eval_heldout` | `28672` | `slru` | 34.63% | 34.63% | 0.0000 | 8584.2 | 34.89% |
| `weka_eval_heldout` | `28672` | `priority` | 34.53% | 34.76% | 0.2325 | 8579.3 | 34.53% |
| `weka_eval_heldout` | `28672` | `ws_srpt` | 34.06% | 34.06% | 0.0000 | 8619.1 | 34.99% |
| `weka_eval_heldout` | `28672` | `priority_slru` | 35.69% | 35.69% | 0.0000 | 8615.4 | 33.83% |
| `weka_eval_heldout` | `45056` | `lru` | 44.41% | 43.71% | 0.6974 | 6757.0 | 25.35% |
| `weka_eval_heldout` | `45056` | `slru` | 43.84% | 43.15% | 0.6974 | 6934.8 | 26.15% |
| `weka_eval_heldout` | `45056` | `priority` | 43.51% | 43.04% | 0.4649 | 6983.1 | 26.25% |
| `weka_eval_heldout` | `45056` | `ws_srpt` | 43.41% | 42.59% | 0.8137 | 7129.1 | 26.58% |
| `weka_eval_heldout` | `45056` | `priority_slru` | 43.75% | 43.28% | 0.4649 | 6986.2 | 26.24% |
| `swebench_openhands_eval` | `28672` | `lru` | 51.08% | 51.08% | 0.0000 | 8970.2 | 42.38% |
| `swebench_openhands_eval` | `28672` | `slru` | 51.23% | 51.23% | 0.0000 | 8995.4 | 42.24% |
| `swebench_openhands_eval` | `28672` | `priority` | 52.76% | 52.70% | 0.0619 | 8936.3 | 40.71% |
| `swebench_openhands_eval` | `28672` | `ws_srpt` | 51.27% | 51.27% | 0.0000 | 8981.3 | 42.20% |
| `swebench_openhands_eval` | `28672` | `priority_slru` | 52.89% | 52.71% | 0.1769 | 8882.6 | 40.58% |
| `swebench_openhands_eval` | `45056` | `lru` | 56.97% | 57.02% | 0.0455 | 6847.4 | 36.50% |
| `swebench_openhands_eval` | `45056` | `slru` | 56.92% | 57.03% | 0.1163 | 6871.1 | 36.55% |
| `swebench_openhands_eval` | `45056` | `priority` | 58.74% | 58.86% | 0.1125 | 6728.9 | 34.72% |
| `swebench_openhands_eval` | `45056` | `ws_srpt` | 57.02% | 57.02% | 0.0000 | 6875.4 | 36.45% |
| `swebench_openhands_eval` | `45056` | `priority_slru` | 58.65% | 58.84% | 0.1959 | 6654.4 | 34.82% |
