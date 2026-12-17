# End-to-End Official Delivery Verification (`EXACT_OUTPUT` + Upstream `sglang.benchmark.serving`)

## 1. Live RTX 4090 Strict `EXACT_OUTPUT` Recorded-Assistant Reconciliation

| Case | Turns | KV Slots | Server Hit % | Sim Hit % | Abs Error (pp) | Req-Level `D_req` (pp) | Input Mismatch | Sim vs Recorded Hash | Live BF16 Greedy Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `synthetic_reconciliation` | 16 | 45,056 | 78.99% | 78.21% | **0.7782** | 0.7782 | 0 | 16/16 | 14/16 |
| `synthetic_stress_suite` | 29 | 45,056 | 70.50% | 70.50% | **0.0000** | 0.0000 | 0 | 29/29 | 27/29 |
| `weka_mini_exact` | 39 | 45,056 | 63.15% | 63.62% | **0.4637** | 5.3081 | 0 | 39/39 | 35/39 |

## 2. Live Upstream `sglang.benchmark.serving --dataset-name agentic-trace` Compatibility

- Return code: `0` (`PASS`)
- Successful multi-turn chat requests: `15`
- Total input tokens: `0`
- Total generated tokens: `240`
