from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

from run_matrix_benchmark import (
    _free_port,
    _sim_config_from_server,
    _stop_server,
    _wait_ready,
    _warmup_server,
)

from sglang_agentic_kvsim.evaluation import compare_runs, locate_first_divergence
from sglang_agentic_kvsim.replay import ClosedLoopReplayer, ReplayConfig
from sglang_agentic_kvsim.simulator import (
    PredictorConfig,
    PredictorKind,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import load_dataset

SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "name": "lpm_lru_45056",
        "description": "Longest-Prefix-Match scheduler (lpm) with LRU eviction",
        "policy": "lru",
        "policy_config": None,
        "send_priority": False,
        "max_total_tokens": 45056,
        "page_size": 16,
        "schedule_policy": "lpm",
        "enable_priority_scheduling": False,
    },
    {
        "name": "lpm_slru_45056",
        "description": "Longest-Prefix-Match scheduler (lpm) with SLRU eviction",
        "policy": "slru",
        "policy_config": {"protected_threshold": 2},
        "send_priority": False,
        "max_total_tokens": 45056,
        "page_size": 16,
        "schedule_policy": "lpm",
        "enable_priority_scheduling": False,
    },
    {
        "name": "prio_sched_priority_45056",
        "description": "Priority scheduling enabled alongside Priority eviction",
        "policy": "priority",
        "policy_config": None,
        "send_priority": True,
        "max_total_tokens": 45056,
        "page_size": 16,
        "schedule_policy": "fcfs",
        "enable_priority_scheduling": True,
    },
    {
        "name": "page1_lru_45056",
        "description": "Token-level RadixCache (page_size=1) with LRU eviction",
        "policy": "lru",
        "policy_config": None,
        "send_priority": False,
        "max_total_tokens": 45056,
        "page_size": 1,
        "schedule_policy": "fcfs",
        "enable_priority_scheduling": False,
    },
    {
        "name": "page1_slru_45056",
        "description": "Token-level RadixCache (page_size=1) with SLRU eviction",
        "policy": "slru",
        "policy_config": {"protected_threshold": 2},
        "send_priority": False,
        "max_total_tokens": 45056,
        "page_size": 1,
        "schedule_policy": "fcfs",
        "enable_priority_scheduling": False,
    },
)


def _run_scenario(
    *,
    scenario: dict[str, Any],
    model_path: str,
    sim_model_path: str,
    dataset,
    predictor: PredictorConfig,
    chunked_prefill_size: int,
    max_prefill_tokens: int,
    max_running_requests: int,
    mem_fraction_static: float,
    out_dir: Path,
) -> dict[str, Any]:
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    cell_dir = out_dir / scenario["name"]
    cell_dir.mkdir(parents=True, exist_ok=True)
    log_path = cell_dir / "server.log"

    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--attention-backend",
        "triton",
        "--disable-overlap-schedule",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--page-size",
        str(scenario["page_size"]),
        "--chunked-prefill-size",
        str(chunked_prefill_size),
        "--max-prefill-tokens",
        str(max_prefill_tokens),
        "--max-running-requests",
        str(max_running_requests),
        "--max-total-tokens",
        str(scenario["max_total_tokens"]),
        "--mem-fraction-static",
        str(mem_fraction_static),
        "--radix-eviction-policy",
        scenario["policy"],
        "--schedule-policy",
        scenario["schedule_policy"],
        "--enable-metrics",
        "--log-level",
        "warning",
    ]
    if scenario["policy_config"] is not None:
        cmd.extend(["--radix-eviction-policy-config", json.dumps(scenario["policy_config"])])
    if scenario["enable_priority_scheduling"]:
        cmd.append("--enable-priority-scheduling")

    replayer = ClosedLoopReplayer(
        ReplayConfig(
            base_url=url,
            backend="sglang_generate",
            flush_before_run=True,
            send_priority=scenario["send_priority"],
            scrape_metrics=True,
        )
    )
    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            _wait_ready(url, proc, log_path)
            _warmup_server(url, scenario["max_total_tokens"])
            srv_records, srv_summary = asyncio.run(
                replayer.run(dataset, output_dir=cell_dir / "server")
            )
        finally:
            _stop_server(proc)

    sim_cfg = _sim_config_from_server(
        sim_model_path=sim_model_path,
        server_summary=srv_summary,
        send_priority=scenario["send_priority"],
        max_prefill_tokens=max_prefill_tokens,
        predictor=predictor,
    )
    sim_records, sim_summary = run_closed_loop_simulation(
        dataset, sim_cfg, output_dir=cell_dir / "sim_calibrated_ml"
    )
    cell = compare_runs(srv_summary, sim_summary)
    div = locate_first_divergence(srv_records, sim_records)
    prom_pct = (
        srv_summary.prometheus_delta_hit_rate * 100.0
        if srv_summary.prometheus_delta_hit_rate is not None
        else None
    )
    row = {
        "name": scenario["name"],
        "description": scenario["description"],
        "policy": scenario["policy"],
        "max_total_tokens": scenario["max_total_tokens"],
        "page_size": scenario["page_size"],
        "schedule_policy": scenario["schedule_policy"],
        "enable_priority_scheduling": scenario["enable_priority_scheduling"],
        "server_hit_rate_pct": round(cell.server_hit_rate * 100.0, 4),
        "prometheus_delta_hit_rate_pct": round(prom_pct, 4) if prom_pct is not None else None,
        "sim_hit_rate_pct": round(cell.sim_hit_rate * 100.0, 4),
        "abs_error_pp": round(cell.abs_error_pp, 4),
        "signed_error_pp": round(cell.signed_error_pp, 4),
        "server_duration_s": round(srv_summary.duration_s, 3),
        "sim_duration_s": round(sim_summary.duration_s, 3),
        "duration_ratio": round(sim_summary.duration_s / max(srv_summary.duration_s, 1e-6), 4),
        "server_failed": cell.server_failed,
        "sim_failed": cell.sim_failed,
        "first_divergence_turn": div.first_divergence.turn_id if div.first_divergence else None,
    }
    print(
        f"[{row['name']:26s}] server={row['server_hit_rate_pct']:6.2f}% "
        f"| sim={row['sim_hit_rate_pct']:6.2f}% "
        f"| err={row['signed_error_pp']:+6.3f}pp (abs={row['abs_error_pp']:.3f}pp) "
        f"| dur_ratio={row['duration_ratio']:.4f}",
        flush=True,
    )
    return row


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Cross-Configuration Robustness Verification",
        "",
        f"- Dataset: `{payload['dataset']}` (zero predictor retraining; calibrated strictly on `weka_calib_train` with `page_size=16, fcfs`)",
        f"- Scenarios tested: `{payload['num_scenarios']}`",
        f"- Mean Absolute Error (`MAE_pp`): **`{payload['mae_pp']:.4f} pp`**",
        f"- Max Single-Scenario Error (`MaxAE_pp`): **`{payload['max_error_pp']:.4f} pp`**",
        f"- Gate status (`MAE <= 2.0 pp`, `MaxAE <= 5.0 pp`, zero failures): **`{'PASS' if payload['passes_gate'] else 'FAIL'}`**",
        "",
        "| Scenario | Scheduler | Priority Sched | Page Size | Eviction | Server Hit % | Sim Hit % | Abs Error (pp) | Dur Ratio |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in payload["results"]:
        lines.append(
            f"| `{r['name']}` | `{r['schedule_policy']}` | `{r['enable_priority_scheduling']}` | "
            f"{r['page_size']} | `{r['policy']}` | {r['server_hit_rate_pct']:.2f}% | "
            f"{r['sim_hit_rate_pct']:.2f}% | {r['abs_error_pp']:.3f} | {r['duration_ratio']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify simulator fidelity across non-default SGLang server configurations."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sim-model-path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--predictor-artifact", required=True)
    parser.add_argument("--chunked-prefill-size", type=int, default=2048)
    parser.add_argument("--max-prefill-tokens", type=int, default=16384)
    parser.add_argument("--max-running-requests", type=int, default=64)
    parser.add_argument("--mem-fraction-static", type=float, default=0.88)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--report-md", required=True)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    predictor = PredictorConfig(
        kind=PredictorKind.CALIBRATED_ML,
        artifact_path=args.predictor_artifact,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [
        _run_scenario(
            scenario=sc,
            model_path=args.model_path,
            sim_model_path=args.sim_model_path,
            dataset=dataset,
            predictor=predictor,
            chunked_prefill_size=args.chunked_prefill_size,
            max_prefill_tokens=args.max_prefill_tokens,
            max_running_requests=args.max_running_requests,
            mem_fraction_static=args.mem_fraction_static,
            out_dir=out_dir,
        )
        for sc in SCENARIOS
    ]
    abs_errs = [r["abs_error_pp"] for r in results]
    mae_pp = fmean(abs_errs)
    max_err_pp = max(abs_errs)
    zero_failures = all(r["server_failed"] == 0 and r["sim_failed"] == 0 for r in results)
    payload = {
        "dataset": Path(args.dataset).name,
        "num_scenarios": len(results),
        "mae_pp": round(mae_pp, 4),
        "max_error_pp": round(max_err_pp, 4),
        "passes_gate": bool(zero_failures and mae_pp <= 2.0 and max_err_pp <= 5.0),
        "passes_excellence": bool(zero_failures and mae_pp <= 1.0 and max_err_pp <= 5.0),
        "results": results,
    }
    Path(args.report_json).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    Path(args.report_md).write_text(_render_markdown(payload), encoding="utf-8")
    print(
        f"Cross-config summary: MAE={payload['mae_pp']:.4f}pp, "
        f"MaxAE={payload['max_error_pp']:.4f}pp, passes_gate={payload['passes_gate']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
