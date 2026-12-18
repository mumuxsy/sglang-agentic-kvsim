from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_matrix_benchmark import (
    DEFAULT_POLICIES,
    _free_port,
    _stop_server,
    _wait_ready,
    _warmup_server,
)

from sglang_agentic_kvsim.evaluation import (
    compare_runs,
    compute_miss_attribution,
    locate_first_divergence,
)
from sglang_agentic_kvsim.replay import ClosedLoopReplayer, ReplayConfig
from sglang_agentic_kvsim.simulator import (
    CUSTOM_POLICY_SPECS,
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    prepare_sglang_custom_policy_env,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import load_dataset


def _run_one_cpu_policy(
    *,
    dataset,
    model_path: str,
    predictor: PredictorConfig,
    policy_name: str,
    capacity: int,
    page_size: int,
    chunked_prefill_size: int,
    custom_config: dict[str, Any] | None,
) -> dict[str, Any]:
    is_custom = policy_name in CUSTOM_POLICY_SPECS
    if is_custom:
        base_policy = EvictionPolicy.LRU
        base_cfg = None
        send_priority = policy_name == "priority_slru"
        custom_name = policy_name
        custom_cfg = custom_config
    else:
        spec = DEFAULT_POLICIES[policy_name]
        base_policy = EvictionPolicy(policy_name)
        base_cfg = spec["policy_config"]
        send_priority = bool(spec["send_priority"])
        custom_name = None
        custom_cfg = None

    cfg = SimulationConfig(
        model_path=model_path,
        eviction_policy=base_policy,
        eviction_policy_config=base_cfg,
        custom_eviction_strategy=custom_name,
        custom_eviction_config=custom_cfg,
        max_total_tokens=capacity,
        page_size=page_size,
        chunked_prefill_size=chunked_prefill_size,
        send_priority=send_priority,
        disable_overlap_schedule=True,
        client_dispatch_gap_ms=0.0,
        predictor=predictor,
    )
    records, summary = run_closed_loop_simulation(dataset, cfg)
    attr = compute_miss_attribution(records, page_size=page_size)
    ttfts = [r.ttft_s * 1000.0 for r in records if r.ttft_s is not None]
    return {
        "policy": policy_name,
        "kind": "custom" if is_custom else "builtin",
        "capacity": capacity,
        "sim_hit_rate": summary.token_weighted_hit_rate,
        "sim_mean_ttft_ms": round(fmean(ttfts), 3) if ttfts else None,
        "sim_wall_s": round(summary.wall_time_s, 3),
        "miss_attribution": attr.to_dict(),
    }


def _run_live_gpu_policy(
    *,
    dataset,
    model_path: str,
    policy_name: str,
    capacity: int,
    page_size: int,
    chunked_prefill_size: int,
    mem_fraction_static: float,
    custom_config: dict[str, Any] | None,
    work_dir: Path,
    send_priority: bool,
) -> tuple[list[Any], Any]:
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    cell_dir = work_dir / f"live_{dataset.metadata.dataset_name}_{policy_name}_cap{capacity}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    log_path = cell_dir / "server.log"

    is_custom = policy_name in CUSTOM_POLICY_SPECS
    cli_policy = "lru" if is_custom else policy_name
    cli_policy_cfg = None if is_custom else DEFAULT_POLICIES[policy_name]["policy_config"]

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
        str(page_size),
        "--chunked-prefill-size",
        str(chunked_prefill_size),
        "--max-total-tokens",
        str(capacity),
        "--mem-fraction-static",
        str(mem_fraction_static),
        "--radix-eviction-policy",
        cli_policy,
        "--log-level",
        "warning",
    ]
    if cli_policy_cfg:
        cmd.extend(["--radix-eviction-policy-config", json.dumps(cli_policy_cfg)])

    bootstrap_dir: Path | None = None
    env = os.environ.copy()
    if is_custom:
        env, bootstrap_dir = prepare_sglang_custom_policy_env(
            policy_name,
            custom_config,
            base_env=env,
            bootstrap_dir=cell_dir / "_policy_plugin",
        )
    else:
        env.pop("KVSIM_CUSTOM_EVICTION_POLICY", None)
        env.pop("KVSIM_CUSTOM_EVICTION_CONFIG", None)

    try:
        with log_path.open("wb") as log_file:
            proc = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
        try:
            _wait_ready(url, proc, log_path)
            _warmup_server(url, capacity)
            replay_cfg = ReplayConfig(
                base_url=url,
                backend="sglang_generate",
                flush_before_run=True,
                send_priority=send_priority,
                use_recorded_assistant=True,
                scrape_metrics=True,
                deterministic_dispatch=True,
            )
            replayer = ClosedLoopReplayer(replay_cfg)
            server_out = cell_dir / "server"
            records, summary = asyncio.run(replayer.run(dataset, output_dir=server_out))
            summary.policy = policy_name
            if is_custom:
                summary.extra = {
                    **(summary.extra or {}),
                    "cli_base_policy": cli_policy,
                    "custom_eviction_strategy": policy_name,
                    "custom_eviction_config": custom_config,
                }
            (server_out / "summary.json").write_text(
                summary.model_dump_json(indent=2), encoding="utf-8"
            )
            return records, summary
        finally:
            _stop_server(proc)
    finally:
        if bootstrap_dir is not None and bootstrap_dir.exists():
            shutil.rmtree(bootstrap_dir, ignore_errors=True)


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Plug-in Custom `EvictionStrategy` Prototyping & Live RTX 4090 Verification",
        "",
        (
            "Offline pure-CPU HiSim prototyping across 4 built-in SGLang policies and 4 plug-in "
            "agentic strategies using SGLang's official `register_tree_core_backend` API, followed "
            "by live RTX 4090 SGLang verification."
        ),
        "",
        "## 1. Pure-CPU Policy Sweep",
        "",
        "| Dataset | Capacity | Policy | Kind | Sim Hit (%) | Sim M2 Evict (%) | vs LRU (pp) |",
        "|:---|---:|:---|:---|---:|---:|---:|",
    ]
    for ds_entry in payload["cpu_sweeps"]:
        ds_name = ds_entry["dataset_name"]
        lru_by_cap = {
            r["capacity"]: r["sim_hit_rate"]
            for r in ds_entry["results"]
            if r["policy"] == "lru"
        }
        for r in ds_entry["results"]:
            base = lru_by_cap.get(r["capacity"], r["sim_hit_rate"])
            gain_pp = (r["sim_hit_rate"] - base) * 100.0
            m2 = r["miss_attribution"]["capacity_miss_rate"] * 100.0
            lines.append(
                f"| `{ds_name}` | `{r['capacity']}` | `{r['policy']}` | `{r['kind']}` | "
                f"{r['sim_hit_rate']*100:.2f}% | {m2:.2f}% | {gain_pp:+.2f} |"
            )

    if payload["live_gpu_verifications"]:
        lines.extend(
            [
                "",
                "## 2. Live RTX 4090 Verification (Sim-to-Real & Real E2E Latency Impact)",
                "",
                "| Dataset | Capacity | Policy | Live GPU Hit (%) | Offline Sim Hit (%) | Abs Err (pp) | Live Mean E2E (ms) | Live M2 Evict (%) |",
                "|:---|---:|:---|---:|---:|---:|---:|---:|",
            ]
        )
        for v in payload["live_gpu_verifications"]:
            m2 = v["server_miss_attribution"]["capacity_miss_rate"] * 100.0
            lines.append(
                f"| `{v['dataset_name']}` | `{v['capacity']}` | `{v['policy']}` | "
                f"{v['server_hit_rate']*100:.2f}% | {v['sim_hit_rate']*100:.2f}% | "
                f"{v['abs_err_pp']:.4f} | {v['server_mean_e2e_ms']:.1f} | {m2:.2f}% |"
            )
    lines.append("")
    return "\n".join(lines)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((p / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prototype custom agentic eviction policies on CPU and verify winners on live GPU."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--predictor-artifact", required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[28672, 45056])
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--chunked-prefill-size", type=int, default=2048)
    parser.add_argument("--stale-window", type=float, default=256.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-live-gpu", action="store_true")
    parser.add_argument(
        "--live-policies",
        nargs="+",
        default=["lru", "slru", "priority", "ws_srpt", "priority_slru"],
    )
    parser.add_argument("--live-capacities", type=int, nargs="+", default=[28672, 45056])
    parser.add_argument("--live-model-path", default=None)
    parser.add_argument("--mem-fraction-static", type=float, default=0.85)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--report-md", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    predictor = PredictorConfig(
        kind=PredictorKind.CALIBRATED_ML,
        artifact_path=args.predictor_artifact,
    )
    all_policies = ["lru", "slru", "tlru", "priority", *CUSTOM_POLICY_SPECS.keys()]
    custom_cfg = {"stale_window": args.stale_window, "protected_threshold": 2}
    cpu_sweeps: list[dict[str, Any]] = []
    loaded_datasets = []

    for ds_path in args.datasets:
        ds = load_dataset(ds_path)
        loaded_datasets.append((ds_path, ds))
        jobs = [(pol, cap) for cap in args.capacities for pol in all_policies]
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [
                pool.submit(
                    _run_one_cpu_policy,
                    dataset=ds,
                    model_path=args.model_path,
                    predictor=predictor,
                    policy_name=pol,
                    capacity=cap,
                    page_size=args.page_size,
                    chunked_prefill_size=args.chunked_prefill_size,
                    custom_config=custom_cfg if pol in CUSTOM_POLICY_SPECS else None,
                )
                for pol, cap in jobs
            ]
            results = [f.result() for f in futs]
        cpu_sweeps.append(
            {
                "dataset_name": ds.metadata.dataset_name,
                "results": results,
            }
        )
        for cap in args.capacities:
            cap_rows = sorted(
                (r for r in results if r["capacity"] == cap),
                key=lambda x: x["sim_hit_rate"],
                reverse=True,
            )
            summary_str = ", ".join(
                f"{r['policy']}={r['sim_hit_rate']*100:.2f}%" for r in cap_rows
            )
            print(f"[cpu-sweep] {ds.metadata.dataset_name}@{cap}: {summary_str}", flush=True)

    live_verifications: list[dict[str, Any]] = []
    if args.verify_live_gpu:
        live_model = args.live_model_path or args.model_path
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        for _, ds in loaded_datasets:
            for cap in args.live_capacities:
                for pol in args.live_policies:
                    send_prio = pol in ("priority", "priority_slru")
                    srv_recs, srv_sum = _run_live_gpu_policy(
                        dataset=ds,
                        model_path=live_model,
                        policy_name=pol,
                        capacity=cap,
                        page_size=args.page_size,
                        chunked_prefill_size=args.chunked_prefill_size,
                        mem_fraction_static=args.mem_fraction_static,
                        custom_config=custom_cfg if pol in CUSTOM_POLICY_SPECS else None,
                        work_dir=work_dir,
                        send_priority=send_prio,
                    )
                    is_custom = pol in CUSTOM_POLICY_SPECS
                    sim_cfg = SimulationConfig(
                        model_path=args.model_path,
                        eviction_policy=EvictionPolicy.LRU if is_custom else EvictionPolicy(pol),
                        eviction_policy_config=None if is_custom else DEFAULT_POLICIES[pol]["policy_config"],
                        custom_eviction_strategy=pol if is_custom else None,
                        custom_eviction_config=custom_cfg if is_custom else None,
                        max_total_tokens=cap,
                        page_size=args.page_size,
                        chunked_prefill_size=args.chunked_prefill_size,
                        send_priority=send_prio,
                        disable_overlap_schedule=True,
                        client_dispatch_gap_ms=0.0,
                        predictor=predictor,
                    )
                    sim_recs, sim_sum = run_closed_loop_simulation(ds, sim_cfg)
                    cell = compare_runs(
                        srv_sum,
                        sim_sum,
                        server_records=srv_recs,
                        sim_records=sim_recs,
                    )
                    div = locate_first_divergence(srv_recs, sim_recs)
                    srv_attr = compute_miss_attribution(srv_recs, page_size=args.page_size)
                    ttfts = [r.ttft_s * 1000.0 for r in srv_recs if r.ttft_s is not None]
                    e2es = [r.e2e_latency_s * 1000.0 for r in srv_recs]
                    entry = {
                        "dataset_name": ds.metadata.dataset_name,
                        "capacity": cap,
                        "policy": pol,
                        "kind": "custom" if is_custom else "builtin",
                        "server_hit_rate": srv_sum.token_weighted_hit_rate,
                        "sim_hit_rate": sim_sum.token_weighted_hit_rate,
                        "signed_diff_pp": round(cell.signed_error_pp, 6),
                        "abs_err_pp": round(cell.abs_error_pp, 6),
                        "server_mean_ttft_ms": round(fmean(ttfts), 3) if ttfts else None,
                        "server_p95_ttft_ms": round(_percentile(ttfts, 95.0), 3) if ttfts else None,
                        "server_mean_e2e_ms": round(fmean(e2es), 3) if e2es else None,
                        "server_miss_attribution": srv_attr.to_dict(),
                        "root_cause": div.root_cause.to_dict() if div.root_cause else None,
                    }
                    live_verifications.append(entry)
                    print(
                        f"[live-verify] {ds.metadata.dataset_name}@{cap} {pol}: "
                        f"srv={srv_sum.token_weighted_hit_rate*100:.2f}% "
                        f"sim={sim_sum.token_weighted_hit_rate*100:.2f}% "
                        f"err={cell.abs_error_pp:.4f} pp "
                        f"e2e={entry['server_mean_e2e_ms']:.1f} ms",
                        flush=True,
                    )

    payload = {
        "predictor_artifact": Path(args.predictor_artifact).name,
        "stale_window": args.stale_window,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "cpu_sweeps": cpu_sweeps,
        "live_gpu_verifications": live_verifications,
    }
    out_json = Path(args.report_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md = Path(args.report_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
