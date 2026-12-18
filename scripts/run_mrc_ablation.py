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
from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import load_dataset


def _load_records(path: Path) -> list[RequestExecutionRecord]:
    return [
        RequestExecutionRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_summary(path: Path) -> RunSummary:
    return RunSummary.model_validate_json(path.read_text(encoding="utf-8"))


def extract_reference_split(
    name: str,
    runs_dir: Path,
    capacities: list[int],
) -> dict[str, Any]:
    entries: dict[str, Any] = {}
    for cap in capacities:
        cell_dir = runs_dir / f"lru_{cap}"
        srv_recs = _load_records(cell_dir / "server/records.jsonl")
        srv_sum = _load_summary(cell_dir / "server/summary.json")
        lin_sum = _load_summary(cell_dir / "sim_linear/summary.json")
        cal_sum = _load_summary(cell_dir / "sim_calibrated_ml/summary.json")
        entries[str(cap)] = {
            "max_total_tokens": cap,
            "server_submit_order": [
                r.turn_id for r in sorted(srv_recs, key=lambda r: r.submit_time_s)
            ],
            "server_lru_hit_rate": srv_sum.token_weighted_hit_rate,
            "hisim_linear_hit_rate": lin_sum.token_weighted_hit_rate,
            "hisim_calibrated_hit_rate": cal_sum.token_weighted_hit_rate,
        }
    return {"split": name, "capacities": list(capacities), "cells": entries}


def analyze_split(
    name: str,
    dataset_path: str | Path,
    capacities: list[int],
    *,
    runs_dir: Path | None = None,
    reference_split: dict[str, Any] | None = None,
    rerun_hisim: bool = False,
    sim_model_path: str | None = None,
    predictor_artifact: str | None = None,
    page_size: int = 16,
    shards_rate: float = 0.1,
) -> dict[str, Any]:
    if runs_dir is None and reference_split is None:
        raise ValueError("Either runs_dir or reference_split is required")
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
        if reference_split is not None:
            ref = reference_split["cells"][str(cap)]
            srv_order = list(ref["server_submit_order"])
            srv_hr = float(ref["server_lru_hit_rate"]) * 100.0
            lin_hr = float(ref["hisim_linear_hit_rate"]) * 100.0
            cal_hr = float(ref["hisim_calibrated_hit_rate"]) * 100.0
        else:
            assert runs_dir is not None
            cell_dir = runs_dir / f"lru_{cap}"
            srv_recs = _load_records(cell_dir / "server/records.jsonl")
            srv_sum = _load_summary(cell_dir / "server/summary.json")
            lin_sum = _load_summary(cell_dir / "sim_linear/summary.json")
            cal_sum = _load_summary(cell_dir / "sim_calibrated_ml/summary.json")
            srv_order = [r.turn_id for r in sorted(srv_recs, key=lambda r: r.submit_time_s)]
            srv_hr = srv_sum.token_weighted_hit_rate * 100.0
            lin_hr = lin_sum.token_weighted_hit_rate * 100.0
            cal_hr = cal_sum.token_weighted_hit_rate * 100.0

        if rerun_hisim:
            if not sim_model_path or not predictor_artifact:
                raise ValueError("--rerun-hisim requires --sim-model-path and --predictor-artifact")
            lin_cfg = SimulationConfig(
                model_path=sim_model_path,
                eviction_policy=EvictionPolicy.LRU,
                max_total_tokens=cap,
                page_size=page_size,
                chunked_prefill_size=2048,
                max_prefill_tokens=16384,
                max_running_requests=64,
                disable_overlap_schedule=True,
                predictor=PredictorConfig(kind=PredictorKind.LINEAR),
            )
            cal_cfg = lin_cfg.model_copy(
                update={
                    "predictor": PredictorConfig(
                        kind=PredictorKind.CALIBRATED_ML, artifact_path=predictor_artifact
                    )
                }
            )
            _, lin_re = run_closed_loop_simulation(dataset, lin_cfg)
            _, cal_re = run_closed_loop_simulation(dataset, cal_cfg)
            lin_hr = lin_re.token_weighted_hit_rate * 100.0
            cal_hr = cal_re.token_weighted_hit_rate * 100.0

        _, ordered_sum = run_ordered_serial_lru_baseline(
            dataset, max_total_tokens=cap, page_size=page_size, turn_order=srv_order
        )
        shards_srv_res = compute_shards_mrc(
            dataset, [cap], page_size=page_size, sampling_rate=shards_rate, turn_order=srv_order
        )

        exact_arr_hr = exact_arrival_pts[cap].hit_rate * 100.0
        shards_arr_hr = shards_arrival_pts[cap].hit_rate * 100.0
        ordered_hr = ordered_sum.token_weighted_hit_rate * 100.0
        shards_srv_hr = shards_srv_res.points[0].hit_rate * 100.0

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
        "hisim_recomputed": rerun_hisim,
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
        "Same-policy (`lru`, `page_size=16`) controlled decomposition isolating (1) serial arrival-order exact Mattson reuse-distance MRC, (2) SHARDS (FAST '15, spatial sampling rate `0.10`) sampling error on the identical access stream, (3) post-hoc real server submit-order serial LRU (isolating concurrent pinned-prefix, batch eviction, and production prefix boundary semantics), (4) closed-loop HiSim with uncalibrated linear timing, and (5) closed-loop HiSim with calibrated `Ridge-5 + GBR-50 + overhead` timing.",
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
                f"| L3: Exact Serial LRU (real server submit order, post-hoc) | {s['level3_real_order_serial_lru']['mae_pp']:.4f} | {s['level3_real_order_serial_lru']['max_ae_pp']:.4f} | Removes ordering drift; residual error reflects concurrent KV pinning, batch eviction, and production prefix retention rules |",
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
    parser.add_argument("--heldout-dataset", required=True)
    parser.add_argument("--matrix-runs", default=None)
    parser.add_argument("--heldout-runs", default=None)
    parser.add_argument("--from-reference", default=None)
    parser.add_argument("--export-reference", default=None)
    parser.add_argument("--rerun-hisim", action="store_true")
    parser.add_argument("--sim-model-path", default=None)
    parser.add_argument("--predictor-artifact", default=None)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--report-md", required=True)
    args = parser.parse_args()

    mat_caps = [28672, 45056, 61440, 77824, 94208]
    held_caps = [28672, 45056, 65536]

    if args.from_reference:
        ref = json.loads(Path(args.from_reference).read_text(encoding="utf-8"))
        splits = [
            analyze_split(
                "weka_eval_matrix",
                args.matrix_dataset,
                mat_caps,
                reference_split=ref["weka_eval_matrix"],
                rerun_hisim=args.rerun_hisim,
                sim_model_path=args.sim_model_path,
                predictor_artifact=args.predictor_artifact,
            ),
            analyze_split(
                "weka_eval_heldout",
                args.heldout_dataset,
                held_caps,
                reference_split=ref["weka_eval_heldout"],
                rerun_hisim=args.rerun_hisim,
                sim_model_path=args.sim_model_path,
                predictor_artifact=args.predictor_artifact,
            ),
        ]
    else:
        if not args.matrix_runs or not args.heldout_runs:
            raise ValueError("Provide --matrix-runs and --heldout-runs, or --from-reference")
        if args.export_reference:
            ref_payload = {
                "weka_eval_matrix": extract_reference_split(
                    "weka_eval_matrix", Path(args.matrix_runs), mat_caps
                ),
                "weka_eval_heldout": extract_reference_split(
                    "weka_eval_heldout", Path(args.heldout_runs), held_caps
                ),
            }
            Path(args.export_reference).write_text(
                json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8"
            )
        splits = [
            analyze_split(
                "weka_eval_matrix",
                args.matrix_dataset,
                mat_caps,
                runs_dir=Path(args.matrix_runs),
                rerun_hisim=args.rerun_hisim,
                sim_model_path=args.sim_model_path,
                predictor_artifact=args.predictor_artifact,
            ),
            analyze_split(
                "weka_eval_heldout",
                args.heldout_dataset,
                held_caps,
                runs_dir=Path(args.heldout_runs),
                rerun_hisim=args.rerun_hisim,
                sim_model_path=args.sim_model_path,
                predictor_artifact=args.predictor_artifact,
            ),
        ]

    payload = {"splits": splits}
    Path(args.report_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md = _render_md(payload)
    Path(args.report_md).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
