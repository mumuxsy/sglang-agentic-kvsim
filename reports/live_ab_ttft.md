# V4 Live RTX 4090 Deployment Benefit Proof (Offline `kvsim recommend` vs Default `lru`)

- Model: `Qwen3-0.6B` on `NVIDIA GeForce RTX 4090 Laptop GPU` (SGLang `1.0.0`)
- Dataset: `weka_eval_matrix.jsonl.gz`, `max_total_tokens=61440`, `rounds=2` (interleaved SSE streaming)
- Offline `kvsim recommend` decision (`12` pure-CPU sims across 4 policies × 3 timing scales in **`37.06s`**, 0 GPU): recommended **`slru`** (status `UNCERTAIN`, predicted `59.31%` vs `lru` `57.24%`, expected gain `+2.07 pp`)

## Live Server A/B Result (Streaming TTFT, E2E, Throughput & Hit Rate)

| Metric | Default `lru` | Recommended `slru` | Delta / Improvement |
|---|---:|---:|---:|
| Cache Hit Rate (%) | 57.54% | 60.13% | **`+2.59 pp`** |
| Mean TTFT (ms) | 5558.3 | 5360.0 | **`-3.57%`** |
| P50 TTFT (ms) | 3786.4 | 3686.9 | **`-2.63%`** |
| P90 TTFT (ms) | 13848.6 | 13697.9 | **`-1.09%`** |
| Mean E2E (ms) | 7040.0 | 6767.7 | **`-3.87%`** |
| Replay Wall Time (s) | 152.25 | 147.10 | **`-3.38%`** |
| Prompt Throughput (tok/s) | 17,034 | 17,608 | **`+3.37%`** |

## Decision Cost Comparison

- Estimated full 4-policy live GPU sweep at this single capacity: **`733.4s` (`12.2 GPU-min`)**
- Pure-CPU `kvsim recommend` (4 policies × 3 timing scales = 12 sims): **`37.06s`** -> **`19.8x` faster with zero GPU allocation**
