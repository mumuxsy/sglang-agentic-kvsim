from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from sglang_agentic_kvsim.evaluation import (
    build_capacity_plan,
    compare_runs,
    evaluate_matrix,
    locate_first_divergence,
    run_naive_serial_lru_baseline,
    write_report_bundle,
)
from sglang_agentic_kvsim.replay import (
    ClosedLoopReplayer,
    ReplayConfig,
    RequestExecutionRecord,
    RunSummary,
)
from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import load_dataset

DEFAULT_POLICIES: dict[str, dict[str, Any]] = {
    "lru": {"policy_config": None, "send_priority": False},
    "slru": {"policy_config": {"protected_threshold": 2}, "send_priority": False},
    "tlru": {"policy_config": {"threshold": 6144, "next_prompt_estimate": 1024}, "send_priority": False},
    "priority": {"policy_config": None, "send_priority": True},
}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, proc: subprocess.Popen[bytes], log_path: Path, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"SGLang server exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/get_server_info", timeout=2) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
    raise TimeoutError(f"Timed out waiting for SGLang server:\n{tail}")


def _warmup_server(url: str, max_total_tokens: int) -> None:
    chunk = min(2048, max(64, (max_total_tokens // 4 // 16) * 16))
    short = min(256, chunk)
    prompts = (
        ([100] * short, 4),
        ([200] * chunk, 4),
        ([200] * chunk + [300] * chunk, 4),
    )
    for input_ids, out_len in prompts:
        payload = json.dumps(
            {
                "input_ids": input_ids,
                "sampling_params": {"max_new_tokens": out_len, "ignore_eos": True, "temperature": 0.0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url.rstrip("/") + "/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"Warmup request failed with HTTP {resp.status}")
    time.sleep(0.3)


def _stop_server(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        if proc.poll() is None:
            proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    except ProcessLookupError:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def _load_saved_run(run_dir: Path) -> tuple[list[RequestExecutionRecord], RunSummary]:
    summary = RunSummary.model_validate_json((run_dir / "summary.json").read_text(encoding="utf-8"))
    records = [
        RequestExecutionRecord.model_validate_json(line)
        for line in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return records, summary


def _run_server_cell(
    *,
    model_path: str,
    dataset,
    policy: str,
    policy_config: dict[str, Any] | None,
    send_priority: bool,
    max_total_tokens: int,
    page_size: int,
    chunked_prefill_size: int,
    max_prefill_tokens: int,
    max_running_requests: int,
    mem_fraction_static: float,
    enable_overlap_schedule: bool,
    enable_cuda_graph: bool,
    cell_dir: Path,
    repeats: int,
    max_mamba_cache_size: int | None = None,
    mamba_ssm_dtype: str | None = None,
    mamba_track_interval: int | None = None,
    hybrid_cache_checkpoints_level: int | None = None,
) -> tuple[list[RequestExecutionRecord], RunSummary, list[RunSummary]]:
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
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
        *([] if enable_overlap_schedule else ["--disable-overlap-schedule"]),
        *(
            []
            if enable_cuda_graph
            else ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
        ),
        "--page-size",
        str(page_size),
        "--chunked-prefill-size",
        str(chunked_prefill_size),
        "--max-prefill-tokens",
        str(max_prefill_tokens),
        "--max-running-requests",
        str(max_running_requests),
        "--max-total-tokens",
        str(max_total_tokens),
        "--mem-fraction-static",
        str(mem_fraction_static),
        "--radix-eviction-policy",
        policy,
        "--enable-metrics",
        "--log-level",
        "warning",
    ]
    if max_mamba_cache_size is not None:
        cmd.extend(["--max-mamba-cache-size", str(max_mamba_cache_size)])
    if mamba_ssm_dtype is not None:
        cmd.extend(["--mamba-ssm-dtype", mamba_ssm_dtype])
    if mamba_track_interval is not None:
        cmd.extend(["--mamba-track-interval", str(mamba_track_interval)])
    if hybrid_cache_checkpoints_level is not None:
        cmd.extend(["--hybrid-cache-checkpoints-level", str(hybrid_cache_checkpoints_level)])
    if policy_config is not None:
        cmd.extend(["--radix-eviction-policy-config", json.dumps(policy_config)])

    replayer = ClosedLoopReplayer(
        ReplayConfig(
            base_url=url,
            backend="sglang_generate",
            flush_before_run=True,
            send_priority=send_priority,
            scrape_metrics=True,
        )
    )
    repeat_summaries: list[RunSummary] = []
    primary_records: list[RequestExecutionRecord] = []
    primary_summary: RunSummary | None = None

    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            _wait_ready(url, proc, log_path)
            _warmup_server(url, max_total_tokens)
            for idx in range(repeats):
                out_dir = cell_dir / "server" if idx == 0 else cell_dir / f"server_repeat_{idx}"
                records, summary = asyncio.run(replayer.run(dataset, output_dir=out_dir))
                repeat_summaries.append(summary)
                if idx == 0:
                    primary_records = records
                    primary_summary = summary
        finally:
            _stop_server(proc)

    assert primary_summary is not None
    return primary_records, primary_summary, repeat_summaries


def _sim_config_from_server(
    *,
    sim_model_path: str,
    server_summary: RunSummary,
    send_priority: bool,
    max_prefill_tokens: int,
    predictor: PredictorConfig,
) -> SimulationConfig:
    sc = server_summary.server_config
    assert sc is not None
    return SimulationConfig(
        model_path=sim_model_path,
        eviction_policy=EvictionPolicy(sc.radix_eviction_policy),
        eviction_policy_config=sc.radix_eviction_policy_config,
        max_total_tokens=sc.max_total_tokens,
        page_size=sc.page_size,
        chunked_prefill_size=sc.chunked_prefill_size,
        max_prefill_tokens=getattr(sc, "max_prefill_tokens", max_prefill_tokens),
        max_running_requests=sc.max_running_requests,
        schedule_policy=sc.schedule_policy,
        schedule_conservativeness=sc.schedule_conservativeness,
        enable_priority_scheduling=sc.enable_priority_scheduling,
        send_priority=send_priority,
        disable_overlap_schedule=sc.disable_overlap_schedule,
        enable_session_radix_cache=sc.enable_session_radix_cache,
        max_mamba_cache_size=sc.max_mamba_cache_size,
        mamba_ssm_dtype=sc.mamba_ssm_dtype,
        mamba_track_interval=sc.mamba_track_interval,
        hybrid_cache_checkpoints_level=sc.hybrid_cache_checkpoints_level,
        predictor=predictor,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full policy x capacity calibration matrix.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sim-model-path", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--predictor-artifact", required=True)
    parser.add_argument("--predictor-kind", choices=["calibrated_ml", "replay_knn"], default="calibrated_ml")
    parser.add_argument("--knn-k", type=int, default=3)
    parser.add_argument("--policies", nargs="+", default=["lru", "slru", "tlru", "priority"])
    parser.add_argument("--capacities", type=int, nargs="+", default=[28672, 40960, 57344, 73728, 90112])
    parser.add_argument("--repeat-cells", nargs="*", default=["lru@28672", "slru@40960", "priority@40960"])
    parser.add_argument("--repeat-count", type=int, default=3)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--chunked-prefill-size", type=int, default=2048)
    parser.add_argument("--max-prefill-tokens", type=int, default=16384)
    parser.add_argument("--max-running-requests", type=int, default=64)
    parser.add_argument("--mem-fraction-static", type=float, default=0.88)
    parser.add_argument("--max-mamba-cache-size", type=int, default=None)
    parser.add_argument("--mamba-ssm-dtype", default=None)
    parser.add_argument("--enable-overlap-schedule", action="store_true")
    parser.add_argument("--enable-cuda-graph", action="store_true")
    parser.add_argument("--run-ablations", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    sim_model = args.sim_model_path or args.model_path
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    repeat_set = set(args.repeat_cells)

    calibrated_predictor = PredictorConfig(
        kind=PredictorKind(args.predictor_kind),
        artifact_path=args.predictor_artifact,
        knn_k=args.knn_k,
    )
    sim_dir_name = (
        f"sim_{args.predictor_kind}_k{args.knn_k}"
        if args.predictor_kind == "replay_knn"
        else f"sim_{args.predictor_kind}"
    )
    linear_predictor = PredictorConfig(kind=PredictorKind.LINEAR)

    calibrated_cells = []
    linear_cells = []
    serial_cells = []
    divergences = {}
    repeat_stats: dict[str, Any] = {}

    serial_cache: dict[int, RunSummary] = {}

    for cap in args.capacities:
        for policy in args.policies:
            spec = DEFAULT_POLICIES[policy]
            key = f"{policy}@{cap}"
            cell_dir = out_root / f"{policy}_{cap}"
            want_repeats = args.repeat_count if key in repeat_set else 1

            server_dir = cell_dir / "server"
            if args.skip_existing and (server_dir / "summary.json").is_file():
                srv_records, srv_summary = _load_saved_run(server_dir)
                rep_summaries = [srv_summary]
                for idx in range(1, want_repeats):
                    rdir = cell_dir / f"server_repeat_{idx}"
                    if (rdir / "summary.json").is_file():
                        _, rs = _load_saved_run(rdir)
                        rep_summaries.append(rs)
            else:
                srv_records, srv_summary, rep_summaries = _run_server_cell(
                    model_path=args.model_path,
                    dataset=dataset,
                    policy=policy,
                    policy_config=spec["policy_config"],
                    send_priority=spec["send_priority"],
                    max_total_tokens=cap,
                    page_size=args.page_size,
                    chunked_prefill_size=args.chunked_prefill_size,
                    max_prefill_tokens=args.max_prefill_tokens,
                    max_running_requests=args.max_running_requests,
                    mem_fraction_static=args.mem_fraction_static,
                    enable_overlap_schedule=args.enable_overlap_schedule,
                    enable_cuda_graph=args.enable_cuda_graph,
                    cell_dir=cell_dir,
                    repeats=want_repeats,
                    max_mamba_cache_size=args.max_mamba_cache_size,
                    mamba_ssm_dtype=args.mamba_ssm_dtype,
                )

            repeat_std_pp: float | None = None
            if len(rep_summaries) > 1:
                rates_pp = [s.token_weighted_hit_rate * 100.0 for s in rep_summaries]
                repeat_std_pp = stdev(rates_pp)
                repeat_stats[key] = {
                    "runs": len(rates_pp),
                    "hit_rates_pct": [round(v, 4) for v in rates_pp],
                    "mean_pct": round(fmean(rates_pp), 4),
                    "std_pp": round(repeat_std_pp, 4),
                    "range_pp": round(max(rates_pp) - min(rates_pp), 4),
                }

            cal_dir = cell_dir / sim_dir_name
            if args.skip_existing and (cal_dir / "summary.json").is_file():
                cal_records, cal_summary = _load_saved_run(cal_dir)
            else:
                cal_cfg = _sim_config_from_server(
                    sim_model_path=sim_model,
                    server_summary=srv_summary,
                    send_priority=spec["send_priority"],
                    max_prefill_tokens=args.max_prefill_tokens,
                    predictor=calibrated_predictor,
                )
                cal_records, cal_summary = run_closed_loop_simulation(
                    dataset, cal_cfg, output_dir=cal_dir
                )

            expected_turn_ids = [t.turn_id for s in dataset.sessions for t in s.turns]
            cell = compare_runs(
                srv_summary,
                cal_summary,
                server_repeat_std_pp=repeat_std_pp,
                server_records=srv_records,
                sim_records=cal_records,
                expected_turn_ids=expected_turn_ids,
            )
            calibrated_cells.append(cell)
            div = locate_first_divergence(srv_records, cal_records)
            divergences[key] = div

            extra_msg = ""
            if args.run_ablations:
                lin_dir = cell_dir / "sim_linear"
                if args.skip_existing and (lin_dir / "summary.json").is_file():
                    _, lin_summary = _load_saved_run(lin_dir)
                else:
                    lin_cfg = _sim_config_from_server(
                        sim_model_path=sim_model,
                        server_summary=srv_summary,
                        send_priority=spec["send_priority"],
                        max_prefill_tokens=args.max_prefill_tokens,
                        predictor=linear_predictor,
                    )
                    _, lin_summary = run_closed_loop_simulation(
                        dataset, lin_cfg, output_dir=lin_dir
                    )
                lin_cell = compare_runs(srv_summary, lin_summary, server_repeat_std_pp=repeat_std_pp)
                linear_cells.append(lin_cell)
                eff_cap = srv_summary.max_total_tokens
                serial_summary_for_cap = serial_cache.get(eff_cap)
                if serial_summary_for_cap is None:
                    serial_dir = out_root / f"serial_baseline_cap_{eff_cap}"
                    if args.skip_existing and (serial_dir / "summary.json").is_file():
                        _, serial_summary_for_cap = _load_saved_run(serial_dir)
                    else:
                        s_recs, serial_summary_for_cap = run_naive_serial_lru_baseline(
                            dataset, max_total_tokens=eff_cap, page_size=args.page_size
                        )
                        serial_dir.mkdir(parents=True, exist_ok=True)
                        with (serial_dir / "records.jsonl").open("w", encoding="utf-8") as stream:
                            for r in s_recs:
                                stream.write(r.model_dump_json() + "\n")
                        (serial_dir / "summary.json").write_text(
                            serial_summary_for_cap.model_dump_json(indent=2), encoding="utf-8"
                        )
                    serial_cache[eff_cap] = serial_summary_for_cap
                serial_for_policy = serial_summary_for_cap.model_copy(
                    update={"policy": srv_summary.policy}
                )
                ser_cell = compare_runs(
                    srv_summary, serial_for_policy, server_repeat_std_pp=repeat_std_pp
                )
                serial_cells.append(ser_cell)
                extra_msg = (
                    f" | linear_err={lin_cell.abs_error_pp:.3f}pp"
                    f" | serial_err={ser_cell.abs_error_pp:.3f}pp"
                )

            print(
                f"[{key:15s}] server={cell.server_hit_rate * 100:6.2f}% "
                f"(prom={srv_summary.prometheus_delta_hit_rate * 100 if srv_summary.prometheus_delta_hit_rate is not None else -1:6.2f}%) "
                f"| sim={cell.sim_hit_rate * 100:6.2f}% "
                f"| err={cell.signed_error_pp:+6.3f}pp (abs={cell.abs_error_pp:.3f}pp)"
                f"{extra_msg} "
                f"| first_div={div.first_divergence.turn_id if div.first_divergence else 'NONE'}",
                flush=True,
            )

    expected_grid = [(policy, cap) for cap in args.capacities for policy in args.policies]
    matrix = evaluate_matrix(calibrated_cells, expected_cells=expected_grid)
    plan = build_capacity_plan(calibrated_cells)
    ablations = []
    if args.run_ablations and serial_cells and linear_cells:
        ser_mat = evaluate_matrix(serial_cells)
        lin_mat = evaluate_matrix(linear_cells)
        ablations = [
            {
                "tier": "1_naive_serial_page_lru",
                "mae_pp": round(ser_mat.mae_pp, 4),
                "max_abs_error_pp": round(ser_mat.max_abs_error_pp, 4),
                "passes_gate": ser_mat.passes_gate,
                "passes_excellence": ser_mat.passes_excellence,
            },
            {
                "tier": "2_uncalibrated_linear_closed_loop_hisim",
                "mae_pp": round(lin_mat.mae_pp, 4),
                "max_abs_error_pp": round(lin_mat.max_abs_error_pp, 4),
                "passes_gate": lin_mat.passes_gate,
                "passes_excellence": lin_mat.passes_excellence,
            },
            {
                "tier": f"3_calibrated_{args.predictor_kind}_closed_loop_hisim",
                "mae_pp": round(matrix.mae_pp, 4),
                "max_abs_error_pp": round(matrix.max_abs_error_pp, 4),
                "passes_gate": matrix.passes_gate,
                "passes_excellence": matrix.passes_excellence,
                "passes_stretch_0_3pp": matrix.passes_stretch_0_3pp,
            },
        ]

    report_dir = out_root / "report"
    write_report_bundle(
        report_dir,
        matrix,
        plan=plan,
        repeat_stats=repeat_stats or None,
        ablations=ablations or None,
        divergences=divergences,
    )
    print(
        f"\nFINAL MATRIX: MAE={matrix.mae_pp:.4f} pp, MaxAE={matrix.max_abs_error_pp:.4f} pp, "
        f"gate={matrix.passes_gate}, excellence={matrix.passes_excellence}, "
        f"stretch_0_3pp={matrix.passes_stretch_0_3pp}",
        flush=True,
    )
    if ablations:
        print("ABLATIONS:", json.dumps(ablations, indent=2), flush=True)
    if repeat_stats:
        print("REPEATABILITY:", json.dumps(repeat_stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
