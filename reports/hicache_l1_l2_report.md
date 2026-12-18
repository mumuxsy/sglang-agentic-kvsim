# V4 L1 GPU + L2 Host DRAM HiCache Closed-Loop Validation

- Model: `Qwen3-0.6B` on `NVIDIA GeForce RTX 4090 Laptop GPU` (SGLang `1.0.0`)
- Measured RTX 4090 pinned PCIe bandwidth: H2D `13.34 GB/s`, D2H `13.16 GB/s` (passed nominal `15.69` / `15.48 GB/s` to account for HiSim's 0.85 factor)

## Gate 0: Deterministic Micro-Trace (`synthetic_reconciliation.json`, L2 Off vs L2 On)

| Case | L2 HiCache | Server Total / L1 / L2 (%) | Sim Total / L1 / L2 (%) | Total Err (pp) | L1 Err (pp) | L2 Err (pp) | Server L2 Tokens | Sim L2 Tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `micro_l2_off` | OFF | 19.57 / 19.57 / 0.00 | 19.57 / 19.57 / 0.00 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| `micro_l2_on` | ON | 20.65 / 19.57 / 1.09 | 20.65 / 19.57 / 1.09 | 0.0000 | 0.0000 | 0.0000 | 64 | 64 |

## Real Weka L1+L2 HiCache Matrix (`weka_eval_heldout.jsonl.gz`, `hicache_ratio=2.0`, `write_through`)

- Total Hit Rate MAE: **`0.1916 pp`** (MaxAE `0.4504 pp`, Gate: `PASS`, Excellence: `PASS`)
- L1 Device Hit Rate MAE: **`0.4695 pp`** | L2 Host Hit Rate MAE: **`0.6611 pp`** | Mean `D_req`: `5.5167 pp`

| Policy | L1 KV Slots | Server Total / L1 / L2 (%) | Sim Total / L1 / L2 (%) | Total Err (pp) | L1 Err (pp) | L2 Err (pp) | Server L2 Tokens | Sim L2 Tokens |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `lru` | 28672 | 50.06 / 33.44 / 16.62 | 50.51 / 33.44 / 17.07 | 0.4504 | 0.0000 | 0.4504 | 146,432 | 150,400 |
| `slru` | 28672 | 55.28 / 34.14 / 21.14 | 55.28 / 34.14 / 21.14 | 0.0000 | 0.0000 | 0.0000 | 186,240 | 186,240 |
| `tlru` | 28672 | 52.58 / 33.67 / 18.91 | 52.63 / 33.44 / 19.19 | 0.0509 | 0.2325 | 0.2833 | 166,592 | 169,088 |
| `priority` | 28672 | 54.22 / 34.83 / 19.38 | 54.22 / 35.07 / 19.15 | 0.0000 | 0.2325 | 0.2325 | 170,752 | 168,704 |
| `lru` | 45056 | 71.21 / 44.34 / 26.87 | 71.65 / 43.88 / 27.77 | 0.4432 | 0.4649 | 0.9081 | 236,672 | 244,672 |
| `slru` | 45056 | 69.63 / 44.53 / 25.09 | 69.63 / 43.84 / 25.79 | 0.0000 | 0.6974 | 0.6974 | 221,056 | 227,200 |
| `tlru` | 45056 | 68.02 / 44.08 / 23.94 | 68.18 / 43.03 / 25.15 | 0.1598 | 1.0534 | 1.2132 | 210,880 | 221,568 |
| `priority` | 45056 | 64.20 / 42.00 / 22.20 | 64.63 / 40.92 / 23.71 | 0.4286 | 1.0752 | 1.5038 | 195,584 | 208,832 |
