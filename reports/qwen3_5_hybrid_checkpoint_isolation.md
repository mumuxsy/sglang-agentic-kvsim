# `Qwen3.5-4B` Hybrid Attention Single-Factor Causal Isolation Report (Live RTX 4090)

Controlled ablation on `Qwen/Qwen3.5-4B` (24 Gated DeltaNet linear + 8 full-attention layers, zero latency-model retraining), isolating SGLang 1.0.0's `--hybrid-cache-checkpoints-level` (2 vs 3 at fixed 45K KV / 96 Mamba / 24 reqs) and testing `--max-mamba-cache-size` scaling (32 vs 64 at 60K SLRU; note SGLang auto-caps effective concurrency to `mamba_slots // 4`: 8 at m=32 and 16 at m=64) while holding model, predictor, requested `--max-running-requests 24`, `page_size=16`, and `chunked_prefill_size=2048` fixed.

- **Dataset**: `weka_eval_matrix`
- **Live GPU Cells**: `8` | **Overall MAE**: `0.3178 pp` | **Max |Err|**: `0.9094 pp` | **Gate**: `PASS` | **Failed Turns**: `0`

## 1. Live RTX 4090 Controlled Single-Factor Matrix (`weka_eval_matrix`)

| KV Slots | Checkpoint Level | Mamba Slots | Track Interval | Policy | Live GPU Hit (%) | Offline HiSim Hit (%) | Abs Err (pp) | Live Mean E2E (ms) | Live Wall (s) | Root Cause |
|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|:---|
| `45056` | `3` | `96` | `256` | `lru` | 47.87% | 47.49% | 0.3805 | 13892.4 | 301.01 | `TIMING_RACE_CONCURRENCY` |
| `45056` | `2` | `96` | `256` | `lru` | 22.30% | 23.08% | 0.7784 | 19535.5 | 429.32 | `TIMING_RACE_CONCURRENCY` |
| `45056` | `3` | `96` | `256` | `slru` | 48.80% | 48.80% | 0.0000 | 13723.6 | 297.21 | `EXACT_MATCH` |
| `45056` | `2` | `96` | `256` | `slru` | 28.23% | 28.23% | 0.0000 | 18999.9 | 416.61 | `EXACT_MATCH` |
| `60048` | `2` | `96` | `256` | `slru` | 27.22% | 27.22% | 0.0000 | 18690.6 | 398.39 | `EXACT_MATCH` |
| `60048` | `3` | `32` | `256` | `slru` | 52.39% | 51.48% | 0.9094 | 12837.6 | 274.13 | `CAPACITY_CLIFF_BOUNDARY` |
| `60048` | `3` | `64` | `256` | `slru` | 56.84% | 56.99% | 0.1532 | 12015.9 | 255.22 | `TIMING_RACE_CONCURRENCY` |
| `60048` | `3` | `96` | `256` | `lru` | 57.07% | 56.75% | 0.3212 | 11963.5 | 251.92 | `TIMING_RACE_CONCURRENCY` |

## 2. Pure-CPU 262K Single-Factor Isolation (`Qwen3.5-4B`, `mamba_slots=384`, `lru`)

| Dataset | KV Slots | Checkpoint Level | Track Interval | Sim Hit (%) | M0 Cold (%) | M2 Evict (%) |
|:---|---:|---:|---:|---:|---:|---:|
| `weka_eval_matrix` | `262144` | `2` | `256` | 72.82% | 25.57% | 1.61% |
| `weka_eval_matrix` | `262144` | `3` | `256` | 83.45% | 16.24% | 0.31% |
| `weka_eval_matrix` | `262144` | `3` | `64` | 83.45% | 16.24% | 0.31% |
| `live_deepseek_flash_eval` | `262144` | `2` | `256` | 61.62% | 27.49% | 10.89% |
| `live_deepseek_flash_eval` | `262144` | `3` | `256` | 71.89% | 27.43% | 0.68% |
| `live_deepseek_flash_eval` | `262144` | `3` | `64` | 71.89% | 27.43% | 0.68% |
