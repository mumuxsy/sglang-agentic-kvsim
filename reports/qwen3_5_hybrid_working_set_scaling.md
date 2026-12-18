# Hybrid GDN+Full (`Qwen3.5-4B`) vs Full-Attention (`Qwen3-0.6B`) Working-Set Scaling (Pure CPU)

Quantifies why concurrent fast-tool-response coding agents (`live_deepseek_flash_eval`, 16 sessions, median inter-turn wait 0.685 ms, sum of per-session peak prompts 239,729 tokens / mean prompts 137,135 tokens) collapse at 45K KV slots under both architectures, and where hit rate recovers as KV capacity crosses the concurrent working-set knee. Because model, predictor, concurrency cap, and hybrid state pool all vary across the two curves, the 10.95-11.58 pp gap at 262K reflects combined hybrid-state checkpoint and prefix-reuse constraints rather than a single isolated factor.

| Dataset | Architecture | KV Slots | Mamba Slots | Sim Hit (%) | M0 Cold (%) | M2 Evict (%) |
|:---|:---|---:|---:|---:|---:|---:|
| `weka_eval_matrix` | `qwen3_0_6b_full_attn` | `45056` | `N/A` | 49.92% | 18.13% | 31.95% |
| `weka_eval_matrix` | `qwen3_5_4b_hybrid_gdn` | `45056` | `384` | 23.08% | 26.66% | 50.26% |
| `weka_eval_matrix` | `qwen3_0_6b_full_attn` | `98304` | `N/A` | 71.86% | 17.01% | 11.12% |
| `weka_eval_matrix` | `qwen3_5_4b_hybrid_gdn` | `98304` | `384` | 53.06% | 26.47% | 20.47% |
| `weka_eval_matrix` | `qwen3_0_6b_full_attn` | `163840` | `N/A` | 83.82% | 16.18% | 0.00% |
| `weka_eval_matrix` | `qwen3_5_4b_hybrid_gdn` | `163840` | `384` | 69.53% | 24.87% | 5.60% |
| `weka_eval_matrix` | `qwen3_0_6b_full_attn` | `262144` | `N/A` | 84.40% | 15.60% | 0.00% |
| `weka_eval_matrix` | `qwen3_5_4b_hybrid_gdn` | `262144` | `384` | 72.82% | 25.57% | 1.61% |
| `live_deepseek_flash_eval` | `qwen3_0_6b_full_attn` | `45056` | `N/A` | 1.66% | 27.42% | 70.92% |
| `live_deepseek_flash_eval` | `qwen3_5_4b_hybrid_gdn` | `45056` | `384` | 1.07% | 27.49% | 71.44% |
| `live_deepseek_flash_eval` | `qwen3_0_6b_full_attn` | `98304` | `N/A` | 6.12% | 27.42% | 66.46% |
| `live_deepseek_flash_eval` | `qwen3_5_4b_hybrid_gdn` | `98304` | `384` | 4.03% | 27.49% | 68.48% |
| `live_deepseek_flash_eval` | `qwen3_0_6b_full_attn` | `163840` | `N/A` | 33.80% | 27.42% | 38.78% |
| `live_deepseek_flash_eval` | `qwen3_5_4b_hybrid_gdn` | `163840` | `384` | 22.10% | 27.49% | 50.42% |
| `live_deepseek_flash_eval` | `qwen3_0_6b_full_attn` | `262144` | `N/A` | 72.58% | 27.42% | 0.00% |
| `live_deepseek_flash_eval` | `qwen3_5_4b_hybrid_gdn` | `262144` | `384` | 61.62% | 27.49% | 10.89% |
