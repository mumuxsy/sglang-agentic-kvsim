# Non-Blocking CUDA-Event Collector Overhead Benchmark

- Model: `Qwen3-0.6B` on `NVIDIA GeForce RTX 4090 Laptop GPU` (SGLang `1.0.0`)
- Dataset: `weka_eval_heldout.jsonl.gz`, `max_total_tokens=45056`, `page_size=16`, `rounds=3` (interleaved)

| Arm | Mode | Overlap+CG | Duration (s) | E2E Overhead (%) | First-5 E2E Bias (%) | Hit Rate (%) | Hit Delta (pp) | Sync Calls | Dropped Events |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `normal_eager` | `none` | no | 73.277 ± 1.265 | +0.00% | +0.00% | 44.56% | +0.00 | 0 | 0 |
| `sync_collector_eager` | `sync` | no | 74.742 ± 0.466 | +2.00% | +6.64% | 44.56% | +0.00 | 5872 | 0 |
| `metadata_only_eager` | `metadata_only` | no | 74.547 ± 0.846 | +1.73% | -2.19% | 44.61% | +0.04 | 0 | 0 |
| `cuda_event_eager` | `cuda_event` | no | 74.177 ± 0.406 | +1.23% | +5.39% | 44.56% | +0.00 | 0 | 0 |
| `normal_overlap_cg` | `none` | yes | 65.221 ± 0.013 | +0.00% | +0.00% | 47.53% | +0.00 | 0 | 0 |
| `cuda_event_overlap_cg` | `cuda_event` | yes | 65.215 ± 0.031 | -0.01% | +0.05% | 47.60% | +0.08 | 0 | 0 |

## Step Latency & Non-Overlapped CPU Overhead Extraction

| Arm | Extend Median (ms) | Decode Median (ms) | Extracted Extend OH (ms) | Extracted Decode OH (ms) | Async Harvest / Recorded | CUDA Graph Steps |
|---|---:|---:|---:|---:|---:|---:|
| `sync_collector_eager` | 238.281 | 15.531 | 2.362 | 0.659 | 0.0 / 0.0 | 0.0 |
| `cuda_event_eager` | 238.280 | 15.265 | 2.172 | 0.589 | 979.0 / 979.0 | 0.0 |
| `cuda_event_overlap_cg` | 233.758 | 12.030 | 0.027 | 0.010 | 881.7 / 881.7 | 881.7 |
