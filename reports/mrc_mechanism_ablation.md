# Five-Level LRU Mechanism Ablation (Mattson MRC / SHARDS / Ordered Serial / Closed-Loop HiSim)

Same-policy (`lru`, `page_size=16`) controlled decomposition isolating (1) serial arrival-order exact Mattson reuse-distance MRC, (2) SHARDS (FAST '15, spatial sampling rate `0.10`) sampling error on the identical access stream, (3) post-hoc real server submit-order serial LRU (isolating concurrent pinned-prefix, batch eviction, and production prefix boundary semantics), (4) closed-loop HiSim with uncalibrated linear timing, and (5) closed-loop HiSim with calibrated `Ridge-5 + GBR-50 + overhead` timing.

## Split: `weka_eval_matrix` (5 capacities, `lru`)

| Mechanism Level | MAE vs Real SGLang (pp) | MaxAE (pp) | What It Isolates |
| --- | ---: | ---: | --- |
| L1: Exact Mattson MRC (arrival order) | 29.1370 | 50.9662 | Pure serial reuse-distance without concurrency or turn interleaving |
| L2: SHARDS Spatial Sampling (`R=0.10`) | 28.9876 | 50.8614 | Adds spatial hash sampling (vs L1 gap MAE 0.1494 pp) |
| L3: Exact Serial LRU (real server submit order, post-hoc) | 4.6112 | 7.8506 | Removes ordering drift; residual error reflects concurrent KV pinning, batch eviction, and production prefix retention rules |
| L4: Closed-Loop HiSim (`linear`, uncalibrated) | 2.3648 | 5.0880 | Adds real RadixCache concurrency, pinning & eviction; residual is step-latency timing error |
| L5: Closed-Loop HiSim (`calibrated_ml`) | **0.3563** | **0.9884** | Full calibrated discrete-event closed-loop simulator |

| KV Slots | Real SGLang LRU | L1 Exact Mattson | L2 SHARDS (0.10) | L3 Real-Order Serial | L4 HiSim Linear | L5 HiSim Calibrated |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28,672 | 32.64% | 83.60% (50.97 pp) | 83.50% (50.86 pp) | 24.79% (7.85 pp) | 36.21% (3.57 pp) | **32.64% (0.00 pp)** |
| 45,056 | 48.93% | 83.78% (34.85 pp) | 83.69% (34.75 pp) | 43.72% (5.21 pp) | 49.70% (0.77 pp) | **49.92% (0.99 pp)** |
| 61,440 | 57.93% | 84.47% (26.54 pp) | 84.29% (26.36 pp) | 51.99% (5.94 pp) | 59.24% (1.30 pp) | **58.14% (0.21 pp)** |
| 77,824 | 64.81% | 84.47% (19.66 pp) | 84.29% (19.48 pp) | 63.25% (1.56 pp) | 63.72% (1.09 pp) | **64.56% (0.25 pp)** |
| 94,208 | 70.81% | 84.47% (13.66 pp) | 84.29% (13.48 pp) | 68.32% (2.50 pp) | 65.72% (5.09 pp) | **70.47% (0.34 pp)** |

## Split: `weka_eval_heldout` (3 capacities, `lru`)

| Mechanism Level | MAE vs Real SGLang (pp) | MaxAE (pp) | What It Isolates |
| --- | ---: | ---: | --- |
| L1: Exact Mattson MRC (arrival order) | 30.4056 | 41.6055 | Pure serial reuse-distance without concurrency or turn interleaving |
| L2: SHARDS Spatial Sampling (`R=0.10`) | 30.0029 | 41.0628 | Adds spatial hash sampling (vs L1 gap MAE 0.4027 pp) |
| L3: Exact Serial LRU (real server submit order, post-hoc) | 6.0734 | 12.2049 | Removes ordering drift; residual error reflects concurrent KV pinning, batch eviction, and production prefix retention rules |
| L4: Closed-Loop HiSim (`linear`, uncalibrated) | 1.8791 | 3.9956 | Adds real RadixCache concurrency, pinning & eviction; residual is step-latency timing error |
| L5: Closed-Loop HiSim (`calibrated_ml`) | **0.3875** | **0.6974** | Full calibrated discrete-event closed-loop simulator |

| KV Slots | Real SGLang LRU | L1 Exact Mattson | L2 SHARDS (0.10) | L3 Real-Order Serial | L4 HiSim Linear | L5 HiSim Calibrated |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28,672 | 33.11% | 74.71% (41.61 pp) | 74.17% (41.06 pp) | 31.29% (1.82 pp) | 34.61% (1.50 pp) | **33.34% (0.23 pp)** |
| 45,056 | 44.41% | 76.16% (31.75 pp) | 75.83% (31.42 pp) | 32.20% (12.20 pp) | 40.41% (4.00 pp) | **43.71% (0.70 pp)** |
| 65,536 | 58.31% | 76.16% (17.86 pp) | 75.83% (17.52 pp) | 54.11% (4.20 pp) | 58.45% (0.14 pp) | **58.07% (0.23 pp)** |
