# 固定预设审计

本审计覆盖 11 套标准的策略与容量矩阵，共 136 格。每份预设都在其中适用的全部套件上运行，中途不更换延迟配置。`Qwen3-0.6B` 关闭 overlap 调度时有两份可用的延迟配置，这里分别列出两份配置在全部 6 套数据上的结果。真值取每一格的首次真机运行；真机波动是同一格重复运行三次的最大差值。

## 按预设汇总

| 固定预设 | 套件数 | 格数 | MAE (pp) | MaxAE (pp) | 误差不超过 1 pp | 通过 2/5 pp 门禁的套件 |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3-0.6b-rtx4090` | 6 | 80 | 0.8569 | 7.2648 | 57/80 | 5/6 |
| `qwen3-0.6b-rtx4090-sync` | 6 | 80 | 0.4525 | 2.8230 | 68/80 | 6/6 |
| `qwen3-0.6b-rtx4090-overlap-cg` | 1 | 12 | 1.3930 | 7.2721 | 8/12 | 0/1 |
| `qwen3-1.7b-rtx4090` | 2 | 24 | 1.7218 | 5.6593 | 12/24 | 1/2 |
| `qwen3.5-4b-rtx4090` | 2 | 20 | 0.2272 | 0.7883 | 20/20 | 2/2 |

- `Qwen3-0.6B` 固定使用 `qwen3-0.6b-rtx4090` 时，全部 136 格合计 MAE 0.9643 pp，MaxAE 7.2721 pp，97/136 格误差不超过 1 pp。
- `Qwen3-0.6B` 固定使用 `qwen3-0.6b-rtx4090-sync` 时，全部 136 格合计 MAE 0.7264 pp，MaxAE 7.2721 pp，108/136 格误差不超过 1 pp。

## 逐套结果

| 真机套件 | 数据集 | 固定预设 | 格数 | MAE (pp) | MaxAE (pp) | 误差不超过 1 pp | 真机最大波动 (pp) | 2/5 pp 门禁 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `v2_uncontended_matrix_4x5` | `weka_eval_matrix` | `qwen3-0.6b-rtx4090` | 20 | 0.8040 | 2.3599 | 12/20 | 1.20 | 通过 |
| `v2_uncontended_heldout_4x3` | `weka_eval_heldout` | `qwen3-0.6b-rtx4090` | 12 | 2.1092 | 7.2648 | 8/12 | 0.70 | 未通过 |
| `v3_long_decode_4x3` | `weka_v3_long_decode` | `qwen3-0.6b-rtx4090` | 12 | 0.5492 | 1.1850 | 9/12 | 1.25 | 通过 |
| `v3_compaction_branch_4x3` | `weka_v3_compaction_branch` | `qwen3-0.6b-rtx4090` | 12 | 0.7257 | 2.5604 | 9/12 | 0.00 | 通过 |
| `v4_blind_weka_4x3` | `weka_v4_blind_eval` | `qwen3-0.6b-rtx4090` | 12 | 0.6376 | 1.4630 | 9/12 | 未重复 | 通过 |
| `v4_swebench_text_4x3` | `swebench_openhands_eval` | `qwen3-0.6b-rtx4090` | 12 | 0.3513 | 1.7846 | 10/12 | 未重复 | 通过 |
| `v2_uncontended_matrix_4x5` | `weka_eval_matrix` | `qwen3-0.6b-rtx4090-sync` | 20 | 0.2731 | 2.0436 | 19/20 | 1.20 | 通过 |
| `v2_uncontended_heldout_4x3` | `weka_eval_heldout` | `qwen3-0.6b-rtx4090-sync` | 12 | 0.3197 | 0.6974 | 12/12 | 0.70 | 通过 |
| `v3_long_decode_4x3` | `weka_v3_long_decode` | `qwen3-0.6b-rtx4090-sync` | 12 | 0.4308 | 1.1850 | 10/12 | 1.25 | 通过 |
| `v3_compaction_branch_4x3` | `weka_v3_compaction_branch` | `qwen3-0.6b-rtx4090-sync` | 12 | 0.7833 | 2.8230 | 8/12 | 0.00 | 通过 |
| `v4_blind_weka_4x3` | `weka_v4_blind_eval` | `qwen3-0.6b-rtx4090-sync` | 12 | 0.6376 | 1.4630 | 9/12 | 未重复 | 通过 |
| `v4_swebench_text_4x3` | `swebench_openhands_eval` | `qwen3-0.6b-rtx4090-sync` | 12 | 0.3904 | 1.5305 | 10/12 | 未重复 | 通过 |
| `v3_default_overlap_cg_4x3` | `weka_eval_heldout` | `qwen3-0.6b-rtx4090-overlap-cg` | 12 | 1.3930 | 7.2721 | 8/12 | 5.35 | 未通过 |
| `v3_qwen3_1_7b_matrix_4x3` | `weka_eval_matrix` | `qwen3-1.7b-rtx4090` | 12 | 0.7442 | 2.5205 | 9/12 | 0.05 | 通过 |
| `v3_qwen3_1_7b_4x3` | `weka_eval_heldout` | `qwen3-1.7b-rtx4090` | 12 | 2.6995 | 5.6593 | 3/12 | 6.12 | 未通过 |
| `qwen3_5_4b_matrix_4x3` | `weka_eval_matrix` | `qwen3.5-4b-rtx4090` | 12 | 0.2961 | 0.7883 | 12/12 | 未重复 | 通过 |
| `qwen3_5_4b_deepseek_flash_4x2` | `live_deepseek_flash_eval` | `qwen3.5-4b-rtx4090` | 8 | 0.1239 | 0.3078 | 8/8 | 未重复 | 通过 |
