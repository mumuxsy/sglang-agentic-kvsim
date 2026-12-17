# Cross-Configuration Robustness Verification

- Dataset: `weka_eval_heldout.jsonl.gz` (SHA256 `f2cd3f648c2d`)
- Predictor artifact: `qwen3_0_6b_rtx4090_latency.json` (SHA256 `776398dd2399`)
- Scenarios tested: `5`
- Mean Absolute Error (`MAE_pp`): **`1.2861 pp`**
- Max Single-Scenario Error (`MaxAE_pp`): **`2.9350 pp`**
- Integrity & Config Readback Check: **`PASS`**
- Gate status (`MAE <= 2.0 pp`, `MaxAE <= 5.0 pp`, full integrity): **`PASS`**

| Scenario | Scheduler | Priority Sched | Page Size | Eviction | Eff Cap | Server Hit % | Sim Hit % | Abs Error (pp) | Dur Ratio | Gate |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `lpm_lru_45056` | `lpm` | `False` | 16 | `lru` | 45,056 | 60.66% | 58.56% | 2.0995 | 1.1266 | PASS |
| `lpm_slru_45056` | `lpm` | `False` | 16 | `slru` | 45,056 | 60.15% | 63.08% | 2.9350 | 1.0419 | PASS |
| `prio_sched_priority_45056` | `fcfs` | `True` | 16 | `priority` | 45,056 | 51.22% | 51.22% | 0.0000 | 1.0166 | PASS |
| `page1_lru_45056` | `fcfs` | `False` | 1 | `lru` | 45,056 | 44.42% | 43.72% | 0.6984 | 1.0782 | PASS |
| `page1_slru_45056` | `fcfs` | `False` | 1 | `slru` | 45,056 | 43.85% | 43.16% | 0.6974 | 1.0953 | PASS |
