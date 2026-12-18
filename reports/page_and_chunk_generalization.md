# Multi-`page_size` & Multi-`chunked_prefill_size` Zero-Retraining Generalization Report

- **Dataset**: `weka_eval_matrix`
- **Capacity**: `45056` KV slots
- **Predictor (trained at page_size=16, chunk=2048)**: `qwen3_0_6b_rtx4090_event_latency.json`
- **Cells**: `10` (5 parameter combos x 2 policies) | **Overall MAE**: `0.2773 pp` | **Non-Calibration 8-Cell MAE**: `0.3086 pp` | **Max |Err|**: `0.9190 pp` | **Gate**: `PASS` | **Integrity**: `OK` (0 failed turns; `p16_c4096_lru` had 1 transient `ServerDisconnectedError` on initial attempt and was rerun cleanly 163/163)

| `page_size` | `chunked_prefill_size` | Policy | Server Hit (%) | Sim Hit (%) | Signed Diff (pp) | Abs Err (pp) | Root Cause | Server M0 Cold (%) | Server M2 Evict (%) |
|---:|---:|:---|---:|---:|---:|---:|:---|---:|---:|
| `1` | `2048` | `lru` | 50.90% | 49.99% | -0.9190 | 0.9190 | `CAPACITY_CLIFF_BOUNDARY` | 17.62% | 31.48% |
| `1` | `2048` | `slru` | 51.60% | 51.39% | -0.2055 | 0.2055 | `TIMING_RACE_CONCURRENCY` | 17.38% | 31.02% |
| `16` | `1024` | `lru` | 51.00% | 50.33% | -0.6647 | 0.6647 | `TIMING_RACE_CONCURRENCY` | 17.38% | 31.62% |
| `16` | `1024` | `slru` | 51.92% | 51.62% | -0.2965 | 0.2965 | `TIMING_RACE_CONCURRENCY` | 17.18% | 30.90% |
| `16` | `2048` | `lru` | 50.18% | 49.92% | -0.2545 | 0.2545 | `TIMING_RACE_CONCURRENCY` | 18.52% | 31.30% |
| `16` | `2048` | `slru` | 51.32% | 51.37% | +0.0494 | 0.0494 | `TIMING_RACE_CONCURRENCY` | 18.14% | 30.55% |
| `16` | `4096` | `lru` | 49.46% | 49.39% | -0.0667 | 0.0667 | `TIMING_RACE_CONCURRENCY` | 18.79% | 31.75% |
| `16` | `4096` | `slru` | 50.49% | 50.49% | +0.0000 | 0.0000 | `EXACT_MATCH` | 18.49% | 31.02% |
| `64` | `2048` | `lru` | 52.01% | 51.70% | -0.3163 | 0.3163 | `TIMING_RACE_CONCURRENCY` | 17.52% | 30.47% |
| `64` | `2048` | `slru` | 52.85% | 52.85% | +0.0000 | 0.0000 | `EXACT_MATCH` | 17.23% | 29.92% |
