from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import fmean
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_matrix_benchmark import DEFAULT_POLICIES, _run_server_cell, _sim_config_from_server

from sglang_agentic_kvsim.evaluation import (
    compare_runs,
    compute_miss_attribution,
    locate_first_divergence,
)
from sglang_agentic_kvsim.simulator import (
    PredictorConfig,
    PredictorKind,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import load_dataset


def _parse_sweep_specs(raw_specs: list[str]) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for item in raw_specs:
        parts = [p.strip() for p in item.split(":")]
        if len(parts) != 3:
            raise ValueError(
                f"Sweep spec '{item}' must have format page_size:chunked_prefill_size:policy"
            )
        out.append((int(parts[0]), int(parts[1]), parts[2].lower()))
    return out


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Multi-`page_size` & Multi-`chunked_prefill_size` Zero-Retraining Generalization Report",
        "",
        f"- **Dataset**: `{payload['dataset_name']}`",
        f"- **Capacity**: `{payload['max_total_tokens']}` KV slots",
        f"- **Predictor (trained at page_size=16, chunk=2048)**: `{payload['predictor_artifact']}`",
        (
            f"- **Cells**: `{payload['num_cells']}` ({payload.get('config_combos', 5)} parameter combos x 2 policies) | "
            f"**Overall MAE**: `{payload['overall_mae_pp']:.4f} pp` | "
            f"**Non-Calibration 8-Cell MAE**: `{payload['non_calibration_8cell_mae_pp']:.4f} pp` | "
            f"**Max |Err|**: `{payload['overall_max_abs_err_pp']:.4f} pp` | "
            f"**Gate**: `{'PASS' if payload.get('passes_gate') else 'FAIL'}` | "
            f"**Integrity**: `{'OK' if payload.get('all_integrity_ok') else 'FAIL'}` (0 failed turns)"
        ),
        "",
        "| `page_size` | `chunked_prefill_size` | Policy | Server Hit (%) | Sim Hit (%) | Signed Diff (pp) | Abs Err (pp) | Root Cause | Server M0 Cold (%) | Server M2 Evict (%) |",
        "|---:|---:|:---|---:|---:|---:|---:|:---|---:|---:|",
    ]
    for row in payload["cells"]:
        m = row["server_miss_attribution"]
        lines.append(
            f"| `{row['page_size']}` | `{row['chunked_prefill_size']}` | `{row['policy']}` | "
            f"{row['server_hit_rate'] * 100:.2f}% | {row['sim_hit_rate'] * 100:.2f}% | "
            f"{row['signed_diff_pp']:+.4f} | {row['abs_err_pp']:.4f} | "
            f"`{row['root_cause']['category']}` | "
            f"{m['compulsory_miss_rate'] * 100:.2f}% | {m['capacity_miss_rate'] * 100:.2f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark zero-retraining generalization across page_size and chunked_prefill_size."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--predictor-artifact", required=True)
    parser.add_argument("--max-total-tokens", type=int, default=45056)
    parser.add_argument(
        "--specs",
        nargs="+",
        default=[
            "1:2048:lru",
            "1:2048:slru",
            "16:1024:lru",
            "16:1024:slru",
            "16:2048:lru",
            "16:2048:slru",
            "16:4096:lru",
            "16:4096:slru",
            "64:2048:lru",
            "64:2048:slru",
        ],
    )
    parser.add_argument("--max-prefill-tokens", type=int, default=16384)
    parser.add_argument("--max-running-requests", type=int, default=64)
    parser.add_argument("--mem-fraction-static", type=float, default=0.85)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--report-md", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    dataset = load_dataset(args.dataset)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    predictor = PredictorConfig(
        kind=PredictorKind.CALIBRATED_ML,
        artifact_path=args.predictor_artifact,
    )
    sweep_specs = _parse_sweep_specs(args.specs)
    cells_eval = []
    rows: list[dict[str, Any]] = []

    for page_size, chunk_size, policy in sweep_specs:
        spec = DEFAULT_POLICIES[policy]
        aligned_cap = (args.max_total_tokens // page_size) * page_size
        tag = f"p{page_size}_c{chunk_size}_{policy}_cap{aligned_cap}"
        cell_dir = work_dir / tag
        srv_recs, srv_sum, _ = _run_server_cell(
            model_path=args.model_path,
            dataset=dataset,
            policy=policy,
            policy_config=spec["policy_config"],
            send_priority=spec["send_priority"],
            max_total_tokens=aligned_cap,
            page_size=page_size,
            chunked_prefill_size=chunk_size,
            max_prefill_tokens=args.max_prefill_tokens,
            max_running_requests=args.max_running_requests,
            mem_fraction_static=args.mem_fraction_static,
            enable_overlap_schedule=False,
            enable_cuda_graph=False,
            cell_dir=cell_dir,
            repeats=1,
        )
        sim_cfg = _sim_config_from_server(
            sim_model_path=args.model_path,
            server_summary=srv_sum,
            send_priority=spec["send_priority"],
            max_prefill_tokens=args.max_prefill_tokens,
            predictor=predictor,
        )
        sim_recs, sim_sum = run_closed_loop_simulation(
            dataset, sim_cfg, output_dir=cell_dir / "sim"
        )
        cell_metric = compare_runs(
            srv_sum,
            sim_sum,
            server_records=srv_recs,
            sim_records=sim_recs,
        )
        cells_eval.append(cell_metric)
        div = locate_first_divergence(srv_recs, sim_recs)
        srv_attr = compute_miss_attribution(srv_recs, page_size=page_size)
        sim_attr = compute_miss_attribution(sim_recs, page_size=page_size)
        rows.append(
            {
                "tag": tag,
                "page_size": page_size,
                "chunked_prefill_size": chunk_size,
                "policy": policy,
                "max_total_tokens": aligned_cap,
                "server_hit_rate": srv_sum.token_weighted_hit_rate,
                "sim_hit_rate": sim_sum.token_weighted_hit_rate,
                "signed_diff_pp": round(cell_metric.signed_error_pp, 6),
                "abs_err_pp": round(cell_metric.abs_error_pp, 6),
                "request_level_abs_diff_pp": div.request_level_abs_diff_pp,
                "divergent_turn_count": div.divergent_turn_count,
                "root_cause": div.root_cause.to_dict() if div.root_cause else None,
                "server_miss_attribution": srv_attr.to_dict(),
                "sim_miss_attribution": sim_attr.to_dict(),
                "server_failed_turns": srv_sum.failed_turns,
                "sim_failed_turns": sim_sum.failed_turns,
                "integrity_ok": cell_metric.integrity_ok,
                "server_wall_s": round(srv_sum.wall_time_s, 3),
                "sim_wall_s": round(sim_sum.wall_time_s, 3),
            }
        )
        print(
            f"[generalization] {tag}: srv={srv_sum.token_weighted_hit_rate*100:.2f}% "
            f"sim={sim_sum.token_weighted_hit_rate*100:.2f}% "
            f"err={cell_metric.abs_error_pp:.4f} pp "
            f"cause={div.root_cause.category if div.root_cause else 'NONE'}",
            flush=True,
        )

    seen_keys: set[tuple[int, int, str, int]] = set()
    duplicate_keys: list[tuple[int, int, str, int]] = []
    for r in rows:
        ckey = (int(r["page_size"]), int(r["chunked_prefill_size"]), str(r["policy"]), int(r["max_total_tokens"]))
        if ckey in seen_keys:
            duplicate_keys.append(ckey)
        seen_keys.add(ckey)

    overall_mae = fmean(float(r["abs_err_pp"]) for r in rows) if rows else 0.0
    overall_max = max((float(r["abs_err_pp"]) for r in rows), default=0.0)
    non_calib = [r for r in rows if not (int(r["page_size"]) == 16 and int(r["chunked_prefill_size"]) == 2048)]
    non_calib_mae = fmean(float(r["abs_err_pp"]) for r in non_calib) if non_calib else overall_mae
    all_integrity_ok = all(bool(r.get("integrity_ok", True)) for r in rows)
    total_failed_turns = sum(int(r.get("server_failed_turns", 0)) + int(r.get("sim_failed_turns", 0)) for r in rows)
    passes_gate = (
        bool(rows)
        and not duplicate_keys
        and all_integrity_ok
        and total_failed_turns == 0
        and overall_mae <= 2.0
        and overall_max <= 5.0
    )
    passes_excellence = passes_gate and overall_mae <= 1.0
    payload = {
        "dataset_name": dataset.metadata.dataset_name,
        "max_total_tokens": args.max_total_tokens,
        "predictor_artifact": Path(args.predictor_artifact).name,
        "num_cells": len(rows),
        "config_combos": len({(int(r["page_size"]), int(r["chunked_prefill_size"])) for r in rows}),
        "overall_mae_pp": round(overall_mae, 6),
        "non_calibration_8cell_mae_pp": round(non_calib_mae, 6),
        "overall_max_abs_err_pp": round(overall_max, 6),
        "exact_zero_cells": sum(1 for r in rows if float(r["abs_err_pp"]) == 0.0),
        "all_integrity_ok": all_integrity_ok,
        "total_failed_turns": total_failed_turns,
        "duplicate_config_keys": [list(k) for k in duplicate_keys],
        "passes_gate": passes_gate,
        "passes_excellence": passes_excellence,
        "mean_request_level_abs_diff_pp": round(
            fmean(r["request_level_abs_diff_pp"] for r in rows), 6
        ),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "cells": rows,
    }
    out_json = Path(args.report_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md = Path(args.report_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"Wrote {out_json} and {out_md} (MAE={overall_mae:.4f} pp, gate={passes_gate})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
