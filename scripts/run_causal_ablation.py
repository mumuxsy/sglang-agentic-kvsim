from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean
from typing import Any

from sglang_agentic_kvsim.evaluation import (
    compare_runs,
    evaluate_matrix,
    locate_first_divergence,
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
    rows: list[RequestExecutionRecord] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            s = line.strip()
            if s:
                rows.append(RequestExecutionRecord.model_validate_json(s))
    return rows


def _read_dispatch_gap_ms(artifact_path: Path) -> float:
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    meta = payload.get("metadata") or {}
    return float(meta.get("client_dispatch_gap_ms", 0.0))


def _eval_suite(
    *,
    suite_name: str,
    run_dir: Path,
    dataset_path: Path,
    model_path: str,
    artifact_path: Path,
    client_dispatch_gap_ms: float,
    cell_names: list[str] | None = None,
    max_workers: int = 12,
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    cell_dirs = sorted(
        p for p in run_dir.iterdir() if p.is_dir() and (p / "server" / "summary.json").is_file()
    )
    if cell_names is not None:
        allowed = set(cell_names)
        cell_dirs = [p for p in cell_dirs if p.name in allowed]

    def _run_cell(cell_dir: Path) -> tuple[Any, dict[str, Any]]:
        srv_summary = RunSummary.model_validate_json(
            (cell_dir / "server" / "summary.json").read_text(encoding="utf-8")
        )
        srv_recs = _load_records(cell_dir / "server" / "records.jsonl")
        scfg = srv_summary.server_config
        if scfg is None:
            raise ValueError(f"Missing server_config in {cell_dir}")
        pol = EvictionPolicy(scfg.radix_eviction_policy)
        send_prio = (pol == EvictionPolicy.PRIORITY) or bool(scfg.enable_priority_scheduling)
        sim_cfg = SimulationConfig(
            model_path=model_path,
            eviction_policy=pol,
            eviction_policy_config=scfg.radix_eviction_policy_config,
            max_total_tokens=scfg.max_total_tokens,
            page_size=scfg.page_size,
            chunked_prefill_size=scfg.chunked_prefill_size,
            max_prefill_tokens=scfg.max_prefill_tokens,
            max_running_requests=scfg.max_running_requests,
            schedule_policy=scfg.schedule_policy,
            schedule_conservativeness=scfg.schedule_conservativeness,
            enable_priority_scheduling=scfg.enable_priority_scheduling,
            send_priority=send_prio,
            disable_overlap_schedule=scfg.disable_overlap_schedule,
            enable_session_radix_cache=scfg.enable_session_radix_cache,
            client_dispatch_gap_ms=client_dispatch_gap_ms,
            record_cache_diagnostics=True,
            predictor=PredictorConfig(
                kind=PredictorKind.CALIBRATED_ML,
                artifact_path=str(artifact_path),
            ),
        )
        sim_recs, sim_summary = run_closed_loop_simulation(dataset, sim_cfg)
        cell_res = compare_runs(
            srv_summary,
            sim_summary,
            server_records=srv_recs,
            sim_records=sim_recs,
            expected_turn_ids={t.turn_id for s in dataset.sessions for t in s.turns},
        )
        div = locate_first_divergence(srv_recs, sim_recs)
        return cell_res, {
            "cell": cell_dir.name,
            "policy": cell_res.policy,
            "max_total_tokens": cell_res.max_total_tokens,
            "server_hit_pct": cell_res.server_hit_rate * 100.0,
            "sim_hit_pct": cell_res.sim_hit_rate * 100.0,
            "signed_err_pp": cell_res.signed_error_pp,
            "abs_err_pp": cell_res.abs_error_pp,
            "d_req_pp": div.request_level_abs_diff_pp,
            "divergent_turns": div.divergent_turn_count,
            "first_div_turn": div.first_divergence.turn_id if div.first_divergence else None,
            "server_dur_s": srv_summary.duration_s,
            "sim_dur_s": sim_summary.duration_s,
        }

    cells = []
    per_cell: list[dict[str, Any]] = []
    if max_workers > 1 and len(cell_dirs) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for cell_res, row in pool.map(_run_cell, cell_dirs):
                cells.append(cell_res)
                per_cell.append(row)
    else:
        for cell_dir in cell_dirs:
            cell_res, row = _run_cell(cell_dir)
            cells.append(cell_res)
            per_cell.append(row)

    all_d_req = [c["d_req_pp"] for c in per_cell]
    if len({(c.policy, c.max_total_tokens) for c in cells}) == len(cells):
        mat = evaluate_matrix(cells)
        mae_pp = mat.mae_pp
        max_ae_pp = mat.max_abs_error_pp
        passes_gate = mat.passes_gate
        passes_exc = mat.passes_excellence
    else:
        abs_errs = [c.abs_error_pp for c in cells]
        mae_pp = fmean(abs_errs)
        max_ae_pp = max(abs_errs)
        passes_gate = mae_pp <= 2.0 and max_ae_pp <= 5.0
        passes_exc = mae_pp <= 1.0 and max_ae_pp <= 5.0

    return {
        "suite": suite_name,
        "artifact": artifact_path.name,
        "client_dispatch_gap_ms": client_dispatch_gap_ms,
        "num_cells": len(per_cell),
        "mae_pp": mae_pp,
        "max_ae_pp": max_ae_pp,
        "mean_d_req_pp": fmean(all_d_req) if all_d_req else 0.0,
        "passes_gate": passes_gate,
        "passes_excellence": passes_exc,
        "cells": per_cell,
    }


def _render_md(payload: dict[str, Any]) -> str:
    lines = [
        "# V4 Causal Ablation (CUDA-Event Collector × Client Dispatch Gap) & Full Re-Evaluation",
        "",
        "## Part 1: 2×2 Causal Ablation on Cross-Config (`lpm`, `priority_scheduling`, `page_size=1`)",
        "",
        "| Arm | Predictor | Dispatch Gap (ms) | MAE (pp) | MaxAE (pp) | Mean D_req (pp) | Gate | Excellence |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for arm_name, res in payload["cross_config_2x2"].items():
        lines.append(
            f"| `{arm_name}` | `{res['artifact']}` | {res['client_dispatch_gap_ms']:.3f} "
            f"| {res['mae_pp']:.4f} | {res['max_ae_pp']:.4f} | {res['mean_d_req_pp']:.4f} "
            f"| {'PASS' if res['passes_gate'] else 'FAIL'} | {'PASS' if res['passes_excellence'] else 'FAIL'} |"
        )
    lines.extend(["", "### Per-Cell Breakdown (Cross-Config 2×2)", ""])
    lines.append("| Cell | A00 Sync+0ms (pp) | A10 Event+0ms (pp) | A01 Sync+Gap (pp) | A11 Event+Gap (pp) |")
    lines.append("|---|---:|---:|---:|---:|")
    arms_order = ["A00_sync_nogap", "A10_event_nogap", "A01_sync_gap", "A11_event_gap"]
    cell_map: dict[str, dict[str, float]] = {}
    for arm in arms_order:
        for c in payload["cross_config_2x2"][arm]["cells"]:
            cell_map.setdefault(c["cell"], {})[arm] = c["abs_err_pp"]
    for cname, vals in sorted(cell_map.items()):
        lines.append(
            f"| `{cname}` | {vals['A00_sync_nogap']:.4f} | {vals['A10_event_nogap']:.4f} "
            f"| {vals['A01_sync_gap']:.4f} | {vals['A11_event_gap']:.4f} |"
        )

    lines.extend(["", "## Part 2: Full Archived Suite Re-Evaluation (Legacy Sync vs CUDA-Event)", ""])
    lines.append(
        "| Suite | Cells | Legacy MAE / MaxAE (pp) | Legacy D_req (pp) | Event+0ms MAE / MaxAE (pp) | Event+0ms D_req (pp) | Event+Gap MAE / MaxAE (pp) | Event+Gap D_req (pp) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for sname, comp in payload["suite_comparison"].items():
        leg = comp["legacy_sync"]
        ev0 = comp["cuda_event_nogap"]
        evg = comp["cuda_event_gap"]
        lines.append(
            f"| `{sname}` | {leg['num_cells']} "
            f"| {leg['mae_pp']:.4f} / {leg['max_ae_pp']:.4f} | {leg['mean_d_req_pp']:.4f} "
            f"| {ev0['mae_pp']:.4f} / {ev0['max_ae_pp']:.4f} | {ev0['mean_d_req_pp']:.4f} "
            f"| {evg['mae_pp']:.4f} / {evg['max_ae_pp']:.4f} | {evg['mean_d_req_pp']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 2x2 causal ablation and archived-suite re-evaluation.")
    parser.add_argument("--outer-root", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    outer = Path(args.outer_root)
    repo = Path(args.repo_root)
    models = outer / "models"
    datasets = outer / "datasets"
    runs = outer / "runs"
    cfgs = repo / "configs"

    art_06_sync = cfgs / "qwen3_0_6b_rtx4090_latency.json"
    art_06_event = cfgs / "qwen3_0_6b_rtx4090_event_latency.json"
    art_06_cg_sync = cfgs / "qwen3_0_6b_rtx4090_cg_latency.json"
    art_06_ov_event = cfgs / "qwen3_0_6b_rtx4090_overlap_cg_event_latency.json"
    art_17_sync = cfgs / "qwen3_1_7b_rtx4090_latency.json"
    art_17_event = cfgs / "qwen3_1_7b_rtx4090_event_latency.json"

    gap_06 = _read_dispatch_gap_ms(art_06_event)
    gap_06_ov = _read_dispatch_gap_ms(art_06_ov_event)
    gap_17 = _read_dispatch_gap_ms(art_17_event)

    print(f"Calibrated client_dispatch_gap_ms: 0.6B={gap_06:.3f}ms, 0.6B_ov={gap_06_ov:.3f}ms, 1.7B={gap_17:.3f}ms", flush=True)

    cross_2x2 = {
        "A00_sync_nogap": _eval_suite(
            suite_name="cross_config",
            run_dir=runs / "v2_uncontended_cross_config",
            dataset_path=datasets / "weka_eval_heldout.jsonl.gz",
            model_path=str(models / "Qwen3-0.6B"),
            artifact_path=art_06_sync,
            client_dispatch_gap_ms=0.0,
        ),
        "A10_event_nogap": _eval_suite(
            suite_name="cross_config",
            run_dir=runs / "v2_uncontended_cross_config",
            dataset_path=datasets / "weka_eval_heldout.jsonl.gz",
            model_path=str(models / "Qwen3-0.6B"),
            artifact_path=art_06_event,
            client_dispatch_gap_ms=0.0,
        ),
        "A01_sync_gap": _eval_suite(
            suite_name="cross_config",
            run_dir=runs / "v2_uncontended_cross_config",
            dataset_path=datasets / "weka_eval_heldout.jsonl.gz",
            model_path=str(models / "Qwen3-0.6B"),
            artifact_path=art_06_sync,
            client_dispatch_gap_ms=gap_06,
        ),
        "A11_event_gap": _eval_suite(
            suite_name="cross_config",
            run_dir=runs / "v2_uncontended_cross_config",
            dataset_path=datasets / "weka_eval_heldout.jsonl.gz",
            model_path=str(models / "Qwen3-0.6B"),
            artifact_path=art_06_event,
            client_dispatch_gap_ms=gap_06,
        ),
    }

    suite_specs = [
        ("weka_eval_matrix_0_6b", runs / "v2_uncontended_matrix_4x5", datasets / "weka_eval_matrix.jsonl.gz", models / "Qwen3-0.6B", art_06_sync, art_06_event, gap_06),
        ("weka_eval_heldout_0_6b", runs / "v2_uncontended_heldout_4x3", datasets / "weka_eval_heldout.jsonl.gz", models / "Qwen3-0.6B", art_06_sync, art_06_event, gap_06),
        ("weka_v3_long_decode_0_6b", runs / "v3_long_decode_4x3", datasets / "weka_v3_long_decode.jsonl.gz", models / "Qwen3-0.6B", art_06_sync, art_06_event, gap_06),
        ("weka_v3_compaction_0_6b", runs / "v3_compaction_branch_4x3", datasets / "weka_v3_compaction_branch.jsonl.gz", models / "Qwen3-0.6B", art_06_sync, art_06_event, gap_06),
        ("default_overlap_cg_0_6b", runs / "v3_default_overlap_cg_4x3", datasets / "weka_eval_heldout.jsonl.gz", models / "Qwen3-0.6B", art_06_cg_sync, art_06_ov_event, gap_06_ov),
        ("qwen3_1_7b_matrix", runs / "v3_qwen3_1_7b_matrix_4x3", datasets / "weka_eval_matrix.jsonl.gz", models / "Qwen3-1.7B", art_17_sync, art_17_event, gap_17),
        ("qwen3_1_7b_heldout", runs / "v3_qwen3_1_7b_4x3", datasets / "weka_eval_heldout.jsonl.gz", models / "Qwen3-1.7B", art_17_sync, art_17_event, gap_17),
    ]

    suite_comparison: dict[str, dict[str, Any]] = {}
    for sname, rdir, dpath, mpath, leg_art, ev_art, gap_ms in suite_specs:
        print(f"Evaluating suite {sname} ...", flush=True)
        suite_comparison[sname] = {
            "legacy_sync": _eval_suite(
                suite_name=sname,
                run_dir=rdir,
                dataset_path=dpath,
                model_path=str(mpath),
                artifact_path=leg_art,
                client_dispatch_gap_ms=0.0,
            ),
            "cuda_event_nogap": _eval_suite(
                suite_name=sname,
                run_dir=rdir,
                dataset_path=dpath,
                model_path=str(mpath),
                artifact_path=ev_art,
                client_dispatch_gap_ms=0.0,
            ),
            "cuda_event_gap": _eval_suite(
                suite_name=sname,
                run_dir=rdir,
                dataset_path=dpath,
                model_path=str(mpath),
                artifact_path=ev_art,
                client_dispatch_gap_ms=gap_ms,
            ),
        }

    payload = {
        "calibrated_dispatch_gaps_ms": {
            "qwen3_0_6b_eager": gap_06,
            "qwen3_0_6b_overlap_cg": gap_06_ov,
            "qwen3_1_7b_eager": gap_17,
        },
        "cross_config_2x2": cross_2x2,
        "suite_comparison": suite_comparison,
    }
    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
