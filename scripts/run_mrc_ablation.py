from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from sglang_agentic_kvsim.evaluation import (
    compute_exact_lru_mrc,
    compute_shards_mrc,
    run_ordered_serial_lru_baseline,
)
from sglang_agentic_kvsim.replay import RequestExecutionRecord, RunSummary
from sglang_agentic_kvsim.trace import load_dataset


def _load_records(path: Path) -> list[RequestExecutionRecord]:
    return [
        RequestExecutionRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_summary(path: Path) -> RunSummary:
    return RunSummary.model_validate_json(path.read_text(encoding="utf-8"))


def analyze_split(
    name: str,
    dataset_path: Path,
    runs_dir: Path,
    capacities: list[int],
    *,
    page_size: int = 16,
    shards_rate: float = 0.1,
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    exact_arrival_pts = {
        pt.max_total_tokens: pt
        for pt in compute_exact_lru_mrc(dataset, capacities, page_size=page_size)
    }
    shards_arrival_res = compute_shards_mrc(
        dataset, capacities, page_size=page_size, sampling_rate=shards_rate
    )
    shards_arrival_pts = {pt.max_total_tokens: pt for pt in shards_arrival_res.points}

    rows: list[dict[str, Any]] = []
    for cap in capacities:
        cell_dir = runs_dir / f"lru_{cap}"
        srv_recs = _load_records(cell_dir / "server/records.jsonl")
        srv_sum = _load_summary(cell_dir / "server/summary.json")
        lin_sum = _load_summary(cell_dir / "sim_linear/summary.json")
        cal_sum = _load_summary(cell_dir / "sim_calibrated_ml/summary.json")

        srv_order = [r.turn_id for r in sorted(srv_recs, key=lambda r: r.submit_time_s)]
        _, ordered_sum = run_ordered_serial_lru_baseline(
            dataset, max_total_tokens=cap, page_size=page_size, turn_order=srv_order
        )
        shards_srv_res = compute_shards_mrc(
            dataset, [cap], page_size=page_size, sampling_rate=shards_rate, turn_order=srv_order
        )

        srv_hr = srv_sum.token_weighted_hit_rate * 100.0
        exact_arr_hr = exact_arrival_pts[cap].hit_rate * 100.0
        shards_arr_hr = shards_arrival_pts[cap].hit_rate * 100.0
        ordered_hr = ordered_sum.token_weighted_hit_rate * 100.0
        shards_srv_hr = shards_srv_res.points[0].hit_rate * 100.0
        lin_hr = lin_sum.token_weighted_hit_rate * 100.0
        cal_hr = cal_sum.token_weighted_hit_rate * 100.0

        rows.append(
            {
                "max_total_tokens": cap,
                "server_lru_pct": round(srv_hr, 4),
                "level1_exact_mattson_arrival_pct": round(exact_arr_hr, 4),
                "level1_abs_err_pp": round(abs(exact_arr_hr - srv_hr), 4),
                "level2_shards_arrival_pct": round(shards_arr_hr, 4),
                "level2_abs_err_pp": round(abs(shards_arr_hr - srv_hr), 4),
                "level2_shards_vs_exact_pp": round(abs(shards_arr_hr - exact_arr_hr), 4),
                "level3_ordered_serial_lru_pct": round(ordered_hr, 4),
                "level3_abs_err_pp": round(abs(ordered_hr - srv_hr), 4),
                "level3_shards_ordered_pct": round(shards_srv_hr, 4),
                "level3_shards_ordered_vs_exact_pp": round(abs(shards_srv_hr - ordered_hr), 4),
                "level4_hisim_linear_pct": round(lin_hr, 4),
                "level4_abs_err_pp": round(abs(lin_hr - srv_hr), 4),
                "level5_hisim_calibrated_pct": round(cal_hr, 4),
                "level5_abs_err_pp": round(abs(cal_hr - srv_hr), 4),
            }
        )

    def _agg(field: str) -> dict[str, float]:
        vals = [r[field] for r in rows]
        return {"mae_pp": round(fmean(vals), 4), "max_ae_pp": round(max(vals), 4)}

    return {
        "split": name,
        "policy": "lru",
        "page_size": page_size,
        "shards_sampling_rate": shards_rate,
        "capacities": capacities,
        "summary": {
            "level1_exact_mattson_arrival": _agg("level1_abs_err_pp"),
            "level2_shards_arrival": _agg("level2_abs_err_pp"),
            "level2_shards_sampling_gap": _agg("level2_shards_vs_exact_pp"),
            "level3_real_order_serial_lru": _agg("level3_abs_err_pp"),
            "level4_closed_loop_hisim_linear": _agg("level4_abs_err_pp"),
            "level5_closed_loop_hisim_calibrated": _agg("level5_abs_err_pp"),
        },
        "rows": rows,
    }


def _render_md(payload: dict[str, Any]) -> str:
    lines = [
        "# Five-Level LRU Mechanism Ablation (Mattson MRC / SHARDS / Ordered Serial / Closed-Loop HiSim)",
        "",
        "Same-policy (`lru`, `page_size=16`) controlled decomposition isolating (1) serial arrival-order exact Mattson reuse-distance MRC, (2) SHARDS (FAST '15, spatial sampling rate `0.10`) sampling error on the identical access stream, (3) post-hoc real server submit-order serial LRU (isolating concurrent pinned-prefix and batch-eviction semantics), (4) closed-loop HiSim with uncalibrated linear timing, and (5) closed-loop HiSim with calibrated `Ridge-5 + GBR-50 + overhead` timing.",
        "",
    ]
    for split_res in payload["splits"]:
        s = split_res["summary"]
        lines.extend(
            [
                f"## Split: `{split_res['split']}` ({len(split_res['capacities'])} capacities, `lru`)",
                "",
                "| Mechanism Level | MAE vs Real SGLang (pp) | MaxAE (pp) | What It Isolates |",
                "| --- | ---: | ---: | --- |",
                f"| L1: Exact Mattson MRC (arrival order) | {s['level1_exact_mattson_arrival']['mae_pp']:.4f} | {s['level1_exact_mattson_arrival']['max_ae_pp']:.4f} | Pure serial reuse-distance without concurrency or turn interleaving |",
                f"| L2: SHARDS Spatial Sampling (`R=0.10`) | {s['level2_shards_arrival']['mae_pp']:.4f} | {s['level2_shards_arrival']['max_ae_pp']:.4f} | Adds spatial hash sampling (vs L1 gap MAE {s['level2_shards_sampling_gap']['mae_pp']:.4f} pp) |",
                f"| L3: Exact Serial LRU (real server submit order, post-hoc) | {s['level3_real_order_serial_lru']['mae_pp']:.4f} | {s['level3_real_order_serial_lru']['max_ae_pp']:.4f} | Removes ordering drift; residual error is purely concurrent KV pinning & batch eviction timing |",
                f"| L4: Closed-Loop HiSim (`linear`, uncalibrated) | {s['level4_closed_loop_hisim_linear']['mae_pp']:.4f} | {s['level4_closed_loop_hisim_linear']['max_ae_pp']:.4f} | Adds real RadixCache concurrency, pinning & eviction; residual is step-latency timing error |",
                f"| L5: Closed-Loop HiSim (`calibrated_ml`) | **{s['level5_closed_loop_hisim_calibrated']['mae_pp']:.4f}** | **{s['level5_closed_loop_hisim_calibrated']['max_ae_pp']:.4f}** | Full calibrated discrete-event closed-loop simulator |",
                "",
                "| KV Slots | Real SGLang LRU | L1 Exact Mattson | L2 SHARDS (0.10) | L3 Real-Order Serial | L4 HiSim Linear | L5 HiSim Calibrated |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in split_res["rows"]:
            lines.append(
                f"| {r['max_total_tokens']:,} | {r['server_lru_pct']:.2f}% | "
                f"{r['level1_exact_mattson_arrival_pct']:.2f}% ({r['level1_abs_err_pp']:.2f} pp) | "
                f"{r['level2_shards_arrival_pct']:.2f}% ({r['level2_abs_err_pp']:.2f} pp) | "
                f"{r['level3_ordered_serial_lru_pct']:.2f}% ({r['level3_abs_err_pp']:.2f} pp) | "
                f"{r['level4_hisim_linear_pct']:.2f}% ({r['level4_abs_err_pp']:.2f} pp) | "
                f"**{r['level5_hisim_calibrated_pct']:.2f}% ({r['level5_abs_err_pp']:.2f} pp)** |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 5-level LRU MRC/SHARDS/HiSim mechanism ablation.")
    parser.add_argument("--matrix-dataset", required=True)
    parser.add_argument("--matrix-runs", required=True)
    parser.add_argument("--heldout-dataset", required=True)
    parser.add_argument("--heldout-runs", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--report-md", required=True)
    args = parser.parse_args()

    payload = {
        "splits": [
            analyze_split(
                "weka_eval_matrix",
                Path(args.matrix_dataset),
                Path(args.matrix_runs),
                [28672, 45056, 61440, 77824, 94208],
            ),
            analyze_split(
                "weka_eval_heldout",
                Path(args.heldout_dataset),
                Path(args.heldout_runs),
                [28672, 45056, 65536],
            ),
        ]
    }
    Path(args.report_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = _render_md(payload)
    Path(args.report_md).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
