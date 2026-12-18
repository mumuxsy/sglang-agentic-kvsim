from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
from sglang_agentic_kvsim.replay import RequestExecutionRecord, RunSummary
from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import load_dataset


def _parse_cell_specs(raw_specs: list[str]) -> list[tuple[int, int, int, int, str]]:
    out: list[tuple[int, int, int, int, str]] = []
    for item in raw_specs:
        parts = [p.strip() for p in item.split(":")]
        if len(parts) != 5:
            raise ValueError(
                f"Spec '{item}' must use capacity:checkpoint_level:mamba_slots:track_interval:policy"
            )
        out.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), parts[4].lower()))
    return out


def _run_cpu_262k_point(
    *,
    dataset,
    model_path: str,
    predictor: PredictorConfig,
    kv_slots: int,
    mamba_slots: int,
    checkpoint_level: int,
    track_interval: int,
) -> dict[str, Any]:
    cfg = SimulationConfig(
        model_path=model_path,
        eviction_policy=EvictionPolicy.LRU,
        max_total_tokens=kv_slots,
        page_size=16,
        chunked_prefill_size=2048,
        max_running_requests=24,
        max_mamba_cache_size=mamba_slots,
        mamba_ssm_dtype="bfloat16",
        mamba_track_interval=track_interval,
        hybrid_cache_checkpoints_level=checkpoint_level,
        disable_overlap_schedule=True,
        predictor=predictor,
    )
    recs, summary = run_closed_loop_simulation(dataset, cfg)
    attr = compute_miss_attribution(recs, page_size=16)
    return {
        "dataset_name": dataset.metadata.dataset_name,
        "kv_slots": kv_slots,
        "mamba_slots": mamba_slots,
        "hybrid_cache_checkpoints_level": checkpoint_level,
        "mamba_track_interval": track_interval,
        "sim_hit_rate": summary.token_weighted_hit_rate,
        "compulsory_miss_rate": attr.compulsory_miss_rate,
        "capacity_miss_rate": attr.capacity_miss_rate,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# `Qwen3.5-4B` Hybrid Attention Single-Factor Causal Isolation Report (Live RTX 4090)",
        "",
        (
            "Controlled ablation on `Qwen/Qwen3.5-4B` (24 Gated DeltaNet linear + "
            "8 full-attention layers, zero latency-model retraining), isolating SGLang 1.0.0's "
            "`--hybrid-cache-checkpoints-level` (2 vs 3 at fixed 45K KV / 96 Mamba / 24 reqs) "
            "and testing `--max-mamba-cache-size` scaling (32 vs 64 at 60K SLRU; note SGLang "
            "auto-caps effective concurrency to `mamba_slots // 4`: 8 at m=32 and 16 at m=64) "
            "while holding model, predictor, requested `--max-running-requests 24`, `page_size=16`, "
            "and `chunked_prefill_size=2048` fixed."
        ),
        "",
        f"- **Dataset**: `{payload['dataset_name']}`",
        f"- **Live GPU Cells**: `{payload['num_cells']}` | **Overall MAE**: `{payload['overall_mae_pp']:.4f} pp` | **Max |Err|**: `{payload['overall_max_abs_err_pp']:.4f} pp` | **Gate**: `{'PASS' if payload['passes_gate'] else 'FAIL'}` | **Failed Turns**: `{payload['total_failed_turns']}`",
        "",
        "## 1. Live RTX 4090 Controlled Single-Factor Matrix (`weka_eval_matrix`)",
        "",
        "| KV Slots | Checkpoint Level | Mamba Slots | Track Interval | Policy | Live GPU Hit (%) | Offline HiSim Hit (%) | Abs Err (pp) | Live Mean E2E (ms) | Live Wall (s) | Root Cause |",
        "|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|:---|",
    ]
    for r in payload["cells"]:
        cause = (r.get("root_cause") or {}).get("category", "N/A")
        lines.append(
            f"| `{r['max_total_tokens']}` | `{r['hybrid_cache_checkpoints_level']}` | "
            f"`{r['max_mamba_cache_size']}` | `{r['mamba_track_interval']}` | `{r['policy']}` | "
            f"{r['server_hit_rate']*100:.2f}% | {r['sim_hit_rate']*100:.2f}% | "
            f"{r['abs_err_pp']:.4f} | {r['server_mean_e2e_ms']:.1f} | "
            f"{r['server_wall_s']:.2f} | `{cause}` |"
        )
    if payload.get("cpu_262k_isolation"):
        lines.extend(
            [
                "",
                "## 2. Pure-CPU 262K Single-Factor Isolation (`Qwen3.5-4B`, `mamba_slots=384`, `lru`)",
                "",
                "| Dataset | KV Slots | Checkpoint Level | Track Interval | Sim Hit (%) | M0 Cold (%) | M2 Evict (%) |",
                "|:---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for p in payload["cpu_262k_isolation"]:
            lines.append(
                f"| `{p['dataset_name']}` | `{p['kv_slots']}` | "
                f"`{p['hybrid_cache_checkpoints_level']}` | `{p['mamba_track_interval']}` | "
                f"{p['sim_hit_rate']*100:.2f}% | {p['compulsory_miss_rate']*100:.2f}% | "
                f"{p['capacity_miss_rate']*100:.2f}% |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run single-factor live RTX 4090 hybrid checkpoint and Mamba pool isolation on Qwen3.5-4B."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sim-model-path", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cpu-extra-dataset", default=None)
    parser.add_argument("--predictor-artifact", required=True)
    parser.add_argument(
        "--specs",
        nargs="+",
        default=[
            "45056:3:96:256:lru",
            "45056:2:96:256:lru",
            "45056:3:96:256:slru",
            "45056:2:96:256:slru",
            "60048:2:96:256:slru",
            "60048:3:32:256:slru",
            "60048:3:64:256:slru",
            "60048:3:96:256:lru",
        ],
    )
    parser.add_argument("--max-running-requests", type=int, default=24)
    parser.add_argument("--mem-fraction-static", type=float, default=0.85)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--report-md", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    dataset = load_dataset(args.dataset)
    sim_model = args.sim_model_path or args.model_path
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    predictor = PredictorConfig(
        kind=PredictorKind.CALIBRATED_ML,
        artifact_path=args.predictor_artifact,
    )
    specs = _parse_cell_specs(args.specs)
    rows: list[dict[str, Any]] = []

    for cap, lvl, mamba_slots, track_interval, policy in specs:
        pspec = DEFAULT_POLICIES[policy]
        tag = f"cap{cap}_lvl{lvl}_m{mamba_slots}_ti{track_interval}_{policy}"
        cell_dir = work_dir / tag
        srv_sum_path = cell_dir / "server" / "summary.json"
        srv_rec_path = cell_dir / "server" / "records.jsonl"
        reused = False
        if args.resume and srv_sum_path.is_file() and srv_rec_path.is_file():
            loaded_sum = RunSummary.model_validate_json(srv_sum_path.read_text(encoding="utf-8"))
            if loaded_sum.num_failed == 0 and loaded_sum.num_requests > 0:
                srv_sum = loaded_sum
                srv_recs = [
                    RequestExecutionRecord.model_validate_json(line)
                    for line in srv_rec_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                reused = True
        if not reused:
            srv_recs, srv_sum, _ = _run_server_cell(
                model_path=args.model_path,
                dataset=dataset,
                policy=policy,
                policy_config=pspec["policy_config"],
                send_priority=pspec["send_priority"],
                max_total_tokens=cap,
                page_size=16,
                chunked_prefill_size=2048,
                max_prefill_tokens=16384,
                max_running_requests=args.max_running_requests,
                mem_fraction_static=args.mem_fraction_static,
                enable_overlap_schedule=False,
                enable_cuda_graph=False,
                cell_dir=cell_dir,
                repeats=1,
                max_mamba_cache_size=mamba_slots,
                mamba_ssm_dtype="bfloat16",
                mamba_track_interval=track_interval,
                hybrid_cache_checkpoints_level=lvl,
            )
        sim_cfg = _sim_config_from_server(
            sim_model_path=sim_model,
            server_summary=srv_sum,
            send_priority=pspec["send_priority"],
            max_prefill_tokens=16384,
            predictor=predictor,
        )
        if sim_cfg.hybrid_cache_checkpoints_level is None:
            sim_cfg = sim_cfg.model_copy(update={"hybrid_cache_checkpoints_level": lvl})
        if sim_cfg.max_mamba_cache_size is None:
            sim_cfg = sim_cfg.model_copy(update={"max_mamba_cache_size": mamba_slots})
        if sim_cfg.mamba_track_interval is None:
            sim_cfg = sim_cfg.model_copy(update={"mamba_track_interval": track_interval})
        sim_recs, sim_sum = run_closed_loop_simulation(
            dataset, sim_cfg, output_dir=cell_dir / "sim"
        )
        cell_metric = compare_runs(
            srv_sum,
            sim_sum,
            server_records=srv_recs,
            sim_records=sim_recs,
        )
        div = locate_first_divergence(srv_recs, sim_recs)
        srv_attr = compute_miss_attribution(srv_recs, page_size=16)
        sim_attr = compute_miss_attribution(sim_recs, page_size=16)
        e2es = [r.e2e_latency_s * 1000.0 for r in srv_recs if r.success]
        rows.append(
            {
                "tag": tag,
                "max_total_tokens": srv_sum.server_config.max_total_tokens if srv_sum.server_config else cap,
                "requested_max_total_tokens": cap,
                "hybrid_cache_checkpoints_level": lvl,
                "max_mamba_cache_size": mamba_slots,
                "mamba_track_interval": track_interval,
                "policy": policy,
                "server_hit_rate": srv_sum.token_weighted_hit_rate,
                "sim_hit_rate": sim_sum.token_weighted_hit_rate,
                "signed_diff_pp": round(cell_metric.signed_error_pp, 6),
                "abs_err_pp": round(cell_metric.abs_error_pp, 6),
                "request_level_abs_diff_pp": div.request_level_abs_diff_pp,
                "divergent_turn_count": div.divergent_turn_count,
                "server_mean_e2e_ms": round(fmean(e2es), 3) if e2es else None,
                "server_wall_s": round(srv_sum.duration_s, 3),
                "sim_wall_s": round(sim_sum.wall_time_s, 3),
                "server_failed_turns": srv_sum.num_failed,
                "sim_failed_turns": sim_sum.num_failed,
                "integrity_ok": cell_metric.integrity_ok,
                "root_cause": div.root_cause.to_dict() if div.root_cause else None,
                "server_miss_attribution": srv_attr.to_dict(),
                "sim_miss_attribution": sim_attr.to_dict(),
            }
        )
        print(
            f"[hybrid-iso] {tag}: srv={srv_sum.token_weighted_hit_rate*100:.2f}% "
            f"sim={sim_sum.token_weighted_hit_rate*100:.2f}% "
            f"err={cell_metric.abs_error_pp:.4f} pp e2e={rows[-1]['server_mean_e2e_ms']:.1f}ms",
            flush=True,
        )

    cpu_datasets = [dataset]
    if args.cpu_extra_dataset:
        cpu_datasets.append(load_dataset(args.cpu_extra_dataset))
    cpu_jobs = [
        (ds, 262144, 384, lvl, ti)
        for ds in cpu_datasets
        for (lvl, ti) in ((2, 256), (3, 256), (3, 64))
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [
            pool.submit(
                _run_cpu_262k_point,
                dataset=ds,
                model_path=sim_model,
                predictor=predictor,
                kv_slots=kv,
                mamba_slots=ms,
                checkpoint_level=lv,
                track_interval=ti,
            )
            for ds, kv, ms, lv, ti in cpu_jobs
        ]
        cpu_262k = [f.result() for f in futs]

    overall_mae = fmean(float(r["abs_err_pp"]) for r in rows) if rows else 0.0
    overall_max = max((float(r["abs_err_pp"]) for r in rows), default=0.0)
    all_integrity_ok = all(bool(r["integrity_ok"]) for r in rows)
    total_failed = sum(int(r["server_failed_turns"]) + int(r["sim_failed_turns"]) for r in rows)
    passes_gate = bool(rows) and all_integrity_ok and total_failed == 0 and overall_mae <= 2.0 and overall_max <= 5.0
    payload = {
        "dataset_name": dataset.metadata.dataset_name,
        "model_name": Path(args.model_path).name,
        "predictor_artifact": Path(args.predictor_artifact).name,
        "num_cells": len(rows),
        "overall_mae_pp": round(overall_mae, 6),
        "overall_max_abs_err_pp": round(overall_max, 6),
        "exact_zero_cells": sum(1 for r in rows if float(r["abs_err_pp"]) == 0.0),
        "all_integrity_ok": all_integrity_ok,
        "total_failed_turns": total_failed,
        "passes_gate": passes_gate,
        "passes_excellence": passes_gate and overall_mae <= 1.0,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "cells": rows,
        "cpu_262k_isolation": cpu_262k,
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
