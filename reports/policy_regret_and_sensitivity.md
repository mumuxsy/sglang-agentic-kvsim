# V4 Policy-Selection Regret & Timing-Perturbation Sensitivity Audit

- Complete 4-policy groups audited: `23` (`92` live RTX 4090 runs)
- Perturbation scales: `0.95x, 1.00x, 1.05x`
- Top-1 exact policy match: `16/23` (`69.57%`); near-optimal (<= 0.25 pp): `20/23` (`86.96%`)
- Mean policy-selection regret: **`0.4220 pp`** vs Always-LRU **`1.1650 pp`** (**`63.8%`** regret reduction)
- Sensitivity risk flagging (`UNCERTAIN` groups): `14/23`, candidate-set recall of true best = `85.7%` -> Risk-adjusted mean regret: **`0.0931 pp`**, max regret: **`1.1188 pp`**
- Compute savings: total live RTX 4090 sweep wall time = `197.3 GPU-min` (`11838.0s`, excluding server boot/warmup) vs pure-CPU sensitivity sweep (`276` sims) = `458.4s` (`25.8x` faster with zero GPU!)

## Per-Group Decision & Risk-Flagging Table

| Group | Server Best | Sim Best | Sim Regret (pp) | Always-LRU Regret (pp) | Spread (pp) | Status | GPU Verify Set | Risk-Adj Regret (pp) |
|---|---|---|---:|---:|---:|---|---|---:|
| `default_overlap_cg_0_6b@28672` | `priority` (35.54%) | `priority` (35.54%) | 0.0000 | 2.3247 | 2.32 | `CONFIDENT` | `priority` | 0.0000 |
| `default_overlap_cg_0_6b@45056` | `tlru` (49.47%) | `tlru` (51.63%) | 0.0000 | 1.4021 | 7.05 | `UNCERTAIN` | `tlru, slru, lru, priority` | 0.0000 |
| `default_overlap_cg_0_6b@65536` | `slru` (65.35%) | `slru` (65.35%) | 0.0000 | 0.7410 | 3.03 | `CONFIDENT` | `slru` | 0.0000 |
| `qwen3_1_7b_heldout@28672` | `priority` (34.76%) | `priority` (34.27%) | 0.0000 | 1.4239 | 1.42 | `CONFIDENT` | `priority` | 0.0000 |
| `qwen3_1_7b_heldout@45056` | `lru` (45.47%) | `priority` (43.25%) | 7.3229 | 0.0000 | 7.32 | `UNCERTAIN` | `priority, lru` | 0.0000 |
| `qwen3_1_7b_heldout@65536` | `slru` (61.97%) | `slru` (63.90%) | 0.0000 | 1.8017 | 2.47 | `CONFIDENT` | `slru` | 0.0000 |
| `qwen3_1_7b_matrix@28672` | `lru` (35.49%) | `lru` (35.35%) | 0.0000 | 0.0000 | 2.68 | `CONFIDENT` | `lru` | 0.0000 |
| `qwen3_1_7b_matrix@61440` | `slru` (59.21%) | `slru` (59.31%) | 0.0000 | 2.4316 | 3.06 | `UNCERTAIN` | `slru, priority, lru, tlru` | 0.0000 |
| `qwen3_1_7b_matrix@77824` | `slru` (64.95%) | `slru` (65.10%) | 0.0000 | 0.1409 | 0.90 | `CONFIDENT` | `slru` | 0.0000 |
| `weka_eval_heldout_0_6b@28672` | `slru` (34.63%) | `priority` (34.76%) | 0.1017 | 1.5256 | 1.53 | `UNCERTAIN` | `priority, slru` | 0.0000 |
| `weka_eval_heldout_0_6b@45056` | `lru` (44.41%) | `lru` (43.71%) | 0.0000 | 0.0000 | 0.91 | `UNCERTAIN` | `lru, tlru` | 0.0000 |
| `weka_eval_heldout_0_6b@65536` | `tlru` (59.82%) | `slru` (65.96%) | 1.1188 | 1.5111 | 2.42 | `UNCERTAIN` | `slru, lru` | 1.1188 |
| `weka_eval_matrix_0_6b@28672` | `slru` (32.95%) | `slru` (33.15%) | 0.0000 | 0.3163 | 0.32 | `UNCERTAIN` | `slru, priority, tlru` | 0.0000 |
| `weka_eval_matrix_0_6b@45056` | `priority` (51.34%) | `slru` (51.37%) | 0.0222 | 2.4093 | 2.41 | `CONFIDENT` | `slru` | 0.0222 |
| `weka_eval_matrix_0_6b@61440` | `slru` (60.51%) | `slru` (59.31%) | 0.0000 | 2.5798 | 2.76 | `UNCERTAIN` | `slru, priority, lru, tlru` | 0.0000 |
| `weka_eval_matrix_0_6b@77824` | `slru` (64.95%) | `lru` (67.17%) | 0.1409 | 0.1409 | 1.05 | `UNCERTAIN` | `lru, slru, tlru, priority` | 0.0000 |
| `weka_eval_matrix_0_6b@94208` | `slru` (70.90%) | `slru` (70.80%) | 0.0000 | 0.0914 | 0.93 | `UNCERTAIN` | `slru, tlru, lru` | 0.0000 |
| `weka_v3_compaction_0_6b@36864` | `priority` (36.69%) | `priority` (36.69%) | 0.0000 | 1.1221 | 1.12 | `UNCERTAIN` | `priority, slru, tlru` | 0.0000 |
| `weka_v3_compaction_0_6b@53248` | `priority` (48.05%) | `priority` (47.63%) | 0.0000 | 3.9391 | 4.01 | `UNCERTAIN` | `priority, tlru, lru, slru` | 0.0000 |
| `weka_v3_compaction_0_6b@73728` | `priority` (51.24%) | `priority` (53.80%) | 0.0000 | 0.1671 | 0.52 | `CONFIDENT` | `priority` | 0.0000 |
| `weka_v3_long_decode_0_6b@36864` | `priority` (47.29%) | `slru` (46.87%) | 0.1118 | 0.4080 | 0.41 | `UNCERTAIN` | `slru, lru` | 0.1118 |
| `weka_v3_long_decode_0_6b@53248` | `tlru` (54.11%) | `tlru` (54.11%) | 0.0000 | 1.4309 | 1.43 | `UNCERTAIN` | `tlru, priority` | 0.0000 |
| `weka_v3_long_decode_0_6b@73728` | `tlru` (59.63%) | `lru` (59.82%) | 0.8887 | 0.8887 | 0.89 | `CONFIDENT` | `lru` | 0.8887 |
