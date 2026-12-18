# V4 Causal Ablation (CUDA-Event Collector × Client Dispatch Gap) & Full Re-Evaluation

## Part 1: 2×2 Causal Ablation on Cross-Config (`lpm`, `priority_scheduling`, `page_size=1`)

| Arm | Predictor | Dispatch Gap (ms) | MAE (pp) | MaxAE (pp) | Mean D_req (pp) | Gate | Excellence |
|---|---|---:|---:|---:|---:|---|---|
| `A00_sync_nogap` | `qwen3_0_6b_rtx4090_latency.json` | 0.000 | 1.2861 | 2.9350 | 9.2047 | PASS | FAIL |
| `A10_event_nogap` | `qwen3_0_6b_rtx4090_event_latency.json` | 0.000 | 1.2861 | 2.9350 | 9.2047 | PASS | FAIL |
| `A01_sync_gap` | `qwen3_0_6b_rtx4090_latency.json` | 1.581 | 1.2861 | 2.9350 | 9.2047 | PASS | FAIL |
| `A11_event_gap` | `qwen3_0_6b_rtx4090_event_latency.json` | 1.581 | 1.2861 | 2.9350 | 9.2047 | PASS | FAIL |

### Per-Cell Breakdown (Cross-Config 2×2)

| Cell | A00 Sync+0ms (pp) | A10 Event+0ms (pp) | A01 Sync+Gap (pp) | A11 Event+Gap (pp) |
|---|---:|---:|---:|---:|
| `lpm_lru_45056` | 2.0995 | 2.0995 | 2.0995 | 2.0995 |
| `lpm_slru_45056` | 2.9350 | 2.9350 | 2.9350 | 2.9350 |
| `page1_lru_45056` | 0.6984 | 0.6984 | 0.6984 | 0.6984 |
| `page1_slru_45056` | 0.6974 | 0.6974 | 0.6974 | 0.6974 |
| `prio_sched_priority_45056` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Part 2: Full Archived Suite Re-Evaluation (Legacy Sync vs CUDA-Event)

| Suite | Cells | Legacy MAE / MaxAE (pp) | Legacy D_req (pp) | Event+0ms MAE / MaxAE (pp) | Event+0ms D_req (pp) | Event+Gap MAE / MaxAE (pp) | Event+Gap D_req (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `weka_eval_matrix_0_6b` | 20 | 0.2731 / 2.0436 | 3.3021 | 0.8040 / 2.3599 | 5.9777 | 0.8040 / 2.3599 | 5.9777 |
| `weka_eval_heldout_0_6b` | 12 | 0.3197 / 0.6974 | 4.9728 | 2.1092 / 7.2648 | 7.0808 | 2.1274 / 7.3375 | 7.1110 |
| `weka_v3_long_decode_0_6b` | 12 | 0.4308 / 1.1850 | 1.1202 | 0.5492 / 1.1850 | 1.3792 | 0.5492 / 1.1850 | 1.3792 |
| `weka_v3_compaction_0_6b` | 12 | 0.7833 / 2.8230 | 1.5543 | 0.7257 / 2.5604 | 1.5244 | 0.7341 / 2.4053 | 1.5418 |
| `default_overlap_cg_0_6b` | 12 | 1.5952 / 7.2721 | 7.1334 | 1.3930 / 7.2721 | 3.5567 | 1.4433 / 7.2721 | 3.7050 |
| `qwen3_1_7b_matrix` | 12 | 1.3939 / 3.2347 | 4.1014 | 0.7442 / 2.5205 | 2.2940 | 0.7442 / 2.5205 | 2.2940 |
| `qwen3_1_7b_heldout` | 12 | 2.6995 / 5.6593 | 8.9956 | 2.6995 / 5.6593 | 8.9956 | 2.6995 / 5.6593 | 8.9956 |
