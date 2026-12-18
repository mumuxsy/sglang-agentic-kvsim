# Live RTX 4090 Streaming A/B Proof (TTFT, E2E, Throughput & Hit Rate)

- Model: `Qwen3-0.6B` on `NVIDIA GeForce RTX 4090 Laptop GPU` (SGLang `1.0.0`)
- Dataset: `weka_eval_matrix.jsonl.gz`, `max_total_tokens=45056`, `rounds=2` (interleaved SSE streaming)
- Offline decision (`2` pure-CPU sims in **`33.71s`**, 0 GPU): selected **`ws_srpt`** (status `CUSTOM_SELECTED`, predicted `52.36%` vs `lru` `49.92%`, expected gain `+2.44 pp`)

## Live Server A/B Result (Streaming TTFT, E2E, Throughput & Hit Rate)

| Metric | Default `lru` | Recommended `ws_srpt` | Delta / Improvement |
|---|---:|---:|---:|
| Cache Hit Rate (%) | 49.43% | 52.57% | **`+3.15 pp`** |
| Mean TTFT (ms) | 6879.7 | 6639.6 | **`-3.49%`** |
| P50 TTFT (ms) | 5522.2 | 4825.2 | **`-12.62%`** |
| P90 TTFT (ms) | 15670.4 | 15869.6 | **`+1.27%`** |
| Mean E2E (ms) | 8159.4 | 7867.5 | **`-3.58%`** |
| Replay Wall Time (s) | 178.94 | 170.15 | **`-4.91%`** |
| Prompt Throughput (tok/s) | 14,474 | 15,222 | **`+5.17%`** |

## Decision Cost Comparison

- Measured 2-policy (`lru` vs manual candidate `ws_srpt`) single-round live GPU A/B time: **`414.5s` (`6.9 GPU-min`)**
- Pure-CPU 2-policy offline screening (`2` sims): **`33.71s`** -> **`12.30x` faster with zero GPU allocation**
