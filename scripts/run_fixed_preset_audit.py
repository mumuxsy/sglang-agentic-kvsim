from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from run_matrix_benchmark import load_saved_run, sim_config_from_server

from sglang_agentic_kvsim.presets import resolve_preset
from sglang_agentic_kvsim.simulator import PredictorConfig, PredictorKind, run_simulations
from sglang_agentic_kvsim.trace import load_dataset

EVENT = "qwen3-0.6b-rtx4090"
SYNC = "qwen3-0.6b-rtx4090-sync"
OVERLAP = "qwen3-0.6b-rtx4090-overlap-cg"
MEDIUM = "qwen3-1.7b-rtx4090"
HYBRID = "qwen3.5-4b-rtx4090"

EAGER_SUITES = (
    ("v2_uncontended_matrix_4x5", "weka_eval_matrix"),
    ("v2_uncontended_heldout_4x3", "weka_eval_heldout"),
    ("v3_long_decode_4x3", "weka_v3_long_decode"),
    ("v3_compaction_branch_4x3", "weka_v3_compaction_branch"),
    ("v4_blind_weka_4x3", "weka_v4_blind_eval"),
    ("v4_swebench_text_4x3", "swebench_openhands_eval"),
)
SUITES = (
    *((run, dataset, EVENT) for run, dataset in EAGER_SUITES),
    *((run, dataset, SYNC) for run, dataset in EAGER_SUITES),
    ("v3_default_overlap_cg_4x3", "weka_eval_heldout", OVERLAP),
    ("v3_qwen3_1_7b_matrix_4x3", "weka_eval_matrix", MEDIUM),
    ("v3_qwen3_1_7b_4x3", "weka_eval_heldout", MEDIUM),
    ("qwen3_5_4b_matrix_4x3", "weka_eval_matrix", HYBRID),
    ("qwen3_5_4b_deepseek_flash_4x2", "live_deepseek_flash_eval", HYBRID),
)


def audit_suite(run_dir: Path, dataset_path: Path, preset_name: str, workers: int) -> dict[str, Any]:
    preset = resolve_preset(preset_name)
    predictor = PredictorConfig(
        kind=PredictorKind.CALIBRATED_ML, artifact_path=preset["predictor_artifact"]
    )
    cells = sorted(path.parent.parent for path in run_dir.glob("*/server/summary.json"))
    servers = [load_saved_run(cell / "server")[1] for cell in cells]
    configs = [
        sim_config_from_server(
            sim_model_path=preset["model_path"],
            server_summary=server,
            send_priority=server.policy == "priority",
            max_prefill_tokens=16384,
            predictor=predictor,
        )
        for server in servers
    ]
    rows = []
    results = run_simulations(load_dataset(dataset_path), configs, workers=workers)
    for cell, server, (_, sim) in zip(cells, servers, results, strict=True):
        observed = [server.token_weighted_hit_rate * 100.0] + [
            load_saved_run(path)[1].token_weighted_hit_rate * 100.0
            for path in sorted(cell.glob("server_repeat_*"))
        ]
        simulated = sim.token_weighted_hit_rate * 100.0
        rows.append(
            {
                "cell": cell.name,
                "policy": server.policy,
                "max_total_tokens": server.max_total_tokens,
                "server_hit_pct": observed,
                "sim_hit_pct": simulated,
                "abs_err_pp": abs(simulated - observed[0]),
                "server_range_pp": max(observed) - min(observed) if len(observed) > 1 else None,
            }
        )
    return {"run": run_dir.name, "dataset": dataset_path.name, "preset": preset_name, **score(rows), "cells": rows}


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    errors = [row["abs_err_pp"] for row in rows]
    mae, worst = fmean(errors), max(errors)
    return {
        "num_cells": len(errors),
        "mae_pp": mae,
        "max_ae_pp": worst,
        "cells_within_1pp": sum(error <= 1.0 for error in errors),
        "passes_gate": mae <= 2.0 and worst <= 5.0,
    }


def summarize(suites: list[dict[str, Any]]) -> dict[str, Any]:
    by_preset = {
        preset: {
            **score([row for suite in suites if suite["preset"] == preset for row in suite["cells"]]),
            "num_suites": sum(suite["preset"] == preset for suite in suites),
            "suites_passing_gate": sum(
                suite["preset"] == preset and suite["passes_gate"] for suite in suites
            ),
        }
        for preset in dict.fromkeys(suite["preset"] for suite in suites)
    }
    overall = {
        eager: score([row for suite in suites if suite["preset"] != other for row in suite["cells"]])
        for eager, other in ((EVENT, SYNC), (SYNC, EVENT))
    }
    return {"overall_by_eager_preset": overall, "by_preset": by_preset, "suites": suites}


def render(payload: dict[str, Any]) -> str:
    lines = [
        "# 固定预设审计",
        "",
        (
            "本审计覆盖 11 套标准的策略与容量矩阵，共 136 格。每份预设都在其中适用的全部套件上运行，中途不更换延迟配置。`Qwen3-0.6B` 关闭 overlap 调度时有"
            "两份可用的延迟配置，这里分别列出两份配置在全部 6 套数据上的结果。真值取每一格的首次真机运行；"
            "真机波动是同一格重复运行三次的最大差值。"
        ),
        "",
        "## 按预设汇总",
        "",
        "| 固定预设 | 套件数 | 格数 | MAE (pp) | MaxAE (pp) | 误差不超过 1 pp | 通过 2/5 pp 门禁的套件 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for preset, total in payload["by_preset"].items():
        lines.append(
            f"| `{preset}` | {total['num_suites']} | {total['num_cells']} | {total['mae_pp']:.4f} "
            f"| {total['max_ae_pp']:.4f} | {total['cells_within_1pp']}/{total['num_cells']} "
            f"| {total['suites_passing_gate']}/{total['num_suites']} |"
        )
    lines.append("")
    for eager, total in payload["overall_by_eager_preset"].items():
        lines.append(
            f"- `Qwen3-0.6B` 固定使用 `{eager}` 时，全部 {total['num_cells']} 格合计 "
            f"MAE {total['mae_pp']:.4f} pp，MaxAE {total['max_ae_pp']:.4f} pp，"
            f"{total['cells_within_1pp']}/{total['num_cells']} 格误差不超过 1 pp。"
        )
    lines += [
        "",
        "## 逐套结果",
        "",
        "| 真机套件 | 数据集 | 固定预设 | 格数 | MAE (pp) | MaxAE (pp) | 误差不超过 1 pp | 真机最大波动 (pp) | 2/5 pp 门禁 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for suite in payload["suites"]:
        ranges = [c["server_range_pp"] for c in suite["cells"] if c["server_range_pp"] is not None]
        spread = f"{max(ranges):.2f}" if ranges else "未重复"
        lines.append(
            f"| `{suite['run']}` | `{suite['dataset'].split('.')[0]}` | `{suite['preset']}` | {suite['num_cells']} "
            f"| {suite['mae_pp']:.4f} | {suite['max_ae_pp']:.4f} | {suite['cells_within_1pp']}/{suite['num_cells']} "
            f"| {spread} | {'通过' if suite['passes_gate'] else '未通过'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Score every archived server matrix with each applicable preset held fixed.")
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--datasets-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    suites = [
        audit_suite(args.runs_dir / run, args.datasets_dir / f"{dataset}.jsonl.gz", preset, args.workers)
        for run, dataset, preset in SUITES
    ]
    payload = summarize(suites)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output_md.write_text(render(payload), encoding="utf-8")
    print(args.output_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
