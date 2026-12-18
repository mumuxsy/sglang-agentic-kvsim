from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import fmean
from typing import Any

from sglang_agentic_kvsim.evaluation import compare_runs, evaluate_matrix, locate_first_divergence
from sglang_agentic_kvsim.replay import ClosedLoopReplayer, ReplayConfig
from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.simulator.calibration import (
    ADMIN_KEY,
    _detect_gpu_name,
    _detect_sglang_version,
    _free_port,
    _post_admin,
    _stop_server,
    _wait_ready,
    _warmup_server,
)
from sglang_agentic_kvsim.trace import load_dataset

DEFAULT_POLICY_CONFIGS: dict[str, dict[str, Any] | None] = {
    "lru": None,
    "slru": {"protected_threshold": 2},
    "tlru": {"threshold": 8192, "next_prompt_estimate": 2048},
    "priority": None,
}


def measure_pcie_bandwidth_gb_s(size_mb: int = 64, iters: int = 20) -> dict[str, float]:
    import torch

    n_bytes = size_mb * 1024 * 1024
    host_buf = torch.empty(n_bytes // 4, dtype=torch.float32, pin_memory=True)
    dev_buf = torch.empty(n_bytes // 4, dtype=torch.float32, device="cuda")
    for _ in range(5):
        dev_buf.copy_(host_buf, non_blocking=False)
        host_buf.copy_(dev_buf, non_blocking=False)
    torch.cuda.synchronize()

    h2d_ms: list[float] = []
    d2h_ms: list[float] = []
    for _ in range(iters):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        dev_buf.copy_(host_buf, non_blocking=True)
        e_ev.record()
        e_ev.synchronize()
        h2d_ms.append(float(s_ev.elapsed_time(e_ev)))

        s_ev2 = torch.cuda.Event(enable_timing=True)
        e_ev2 = torch.cuda.Event(enable_timing=True)
        s_ev2.record()
        host_buf.copy_(dev_buf, non_blocking=True)
        e_ev2.record()
        e_ev2.synchronize()
        d2h_ms.append(float(s_ev2.elapsed_time(e_ev2)))

    gb = n_bytes / 1e9
    h2d_eff = gb / (fmean(h2d_ms) / 1000.0)
    d2h_eff = gb / (fmean(d2h_ms) / 1000.0)
    return {
        "buffer_mb": float(size_mb),
        "iters": float(iters),
        "measured_h2d_effective_gb_s": h2d_eff,
        "measured_d2h_effective_gb_s": d2h_eff,
        "hisim_efficiency_factor": 0.85,
        "nominal_read_bw_gb_s": h2d_eff / 0.85,
        "nominal_write_bw_gb_s": d2h_eff / 0.85,
    }


def _run_live_and_sim_cell(
    *,
    dataset_path: Path,
    model_path: str,
    policy: str,
    max_total_tokens: int,
    page_size: int,
    chunked_prefill_size: int,
    enable_hicache: bool,
    hicache_ratio: float | None,
    hicache_write_policy: str,
    predictor_artifact: Path | None,
    nominal_read_bw: float,
    nominal_write_bw: float,
    mem_fraction_static: float,
    work_dir: Path,
    tag: str,
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = work_dir / f"{tag}.log"
    p_cfg = DEFAULT_POLICY_CONFIGS.get(policy)
    send_prio = policy == "priority"

    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        f"--model-path={model_path}",
        "--host=127.0.0.1",
        f"--port={port}",
        "--attention-backend=triton",
        "--disable-overlap-schedule",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        f"--radix-eviction-policy={policy}",
        *(
            [f"--radix-eviction-policy-config={json.dumps(p_cfg)}"]
            if p_cfg is not None
            else []
        ),
        f"--page-size={page_size}",
        f"--chunked-prefill-size={chunked_prefill_size}",
        f"--max-total-tokens={max_total_tokens}",
        f"--mem-fraction-static={mem_fraction_static}",
        "--enable-metrics",
        f"--admin-api-key={ADMIN_KEY}",
        "--log-level=warning",
    ]
    if enable_hicache:
        cmd.extend(
            [
                "--enable-hierarchical-cache",
                f"--hicache-write-policy={hicache_write_policy}",
                *(
                    [f"--hicache-ratio={hicache_ratio}"]
                    if hicache_ratio is not None
                    else []
                ),
            ]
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
            _warmup_server(url, max_total_tokens)
            _post_admin(url, "/flush_cache")
            replayer = ClosedLoopReplayer(
                ReplayConfig(
                    base_url=url,
                    backend="sglang_generate",
                    flush_before_run=False,
                    send_priority=send_prio,
                    scrape_metrics=True,
                )
            )
            srv_recs, srv_summary = asyncio.run(
                replayer.run(dataset, output_dir=work_dir / tag / "server")
            )
        finally:
            _stop_server(proc)
            time.sleep(3.0)

    if srv_summary.num_failed > 0:
        raise RuntimeError(f"HiCache cell {tag} had {srv_summary.num_failed} failed requests")

    scfg = srv_summary.server_config
    assert scfg is not None
    if scfg.max_total_tokens != max_total_tokens:
        raise RuntimeError(
            f"HiCache cell {tag} clamped max_total_tokens: requested {max_total_tokens}, got {scfg.max_total_tokens}"
        )
    pred_cfg = (
        PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=str(predictor_artifact))
        if predictor_artifact is not None
        else PredictorConfig(kind=PredictorKind.LINEAR)
    )
    sim_cfg = SimulationConfig(
        model_path=model_path,
        eviction_policy=EvictionPolicy(policy),
        eviction_policy_config=p_cfg,
        max_total_tokens=scfg.max_total_tokens,
        page_size=scfg.page_size,
        chunked_prefill_size=scfg.chunked_prefill_size or chunked_prefill_size,
        max_prefill_tokens=scfg.max_prefill_tokens,
        max_running_requests=scfg.max_running_requests,
        schedule_policy=scfg.schedule_policy,
        schedule_conservativeness=scfg.schedule_conservativeness,
        enable_priority_scheduling=scfg.enable_priority_scheduling,
        send_priority=send_prio,
        disable_overlap_schedule=scfg.disable_overlap_schedule,
        enable_hierarchical_cache=enable_hicache,
        hicache_ratio=hicache_ratio if enable_hicache else None,
        hicache_write_policy=hicache_write_policy,
        hicache_io_backend=scfg.hicache_io_backend or "kernel",
        hicache_mem_layout=scfg.hicache_mem_layout or "page_first",
        memory_read_bandwidth_gb=nominal_read_bw if enable_hicache else None,
        memory_write_bandwidth_gb=nominal_write_bw if enable_hicache else None,
        record_cache_diagnostics=True,
        predictor=pred_cfg,
    )
    sim_recs, sim_summary = run_closed_loop_simulation(
        dataset, sim_cfg, output_dir=work_dir / tag / "sim"
    )

    for recs, label in ((srv_recs, "server"), (sim_recs, "sim")):
        for r in recs:
            dev = r.cached_tokens_device or 0
            host = r.cached_tokens_host or 0
            stor = r.cached_tokens_storage or 0
            if dev + host + stor != r.cached_tokens:
                raise RuntimeError(
                    f"{tag} {label} {r.turn_id}: split mismatch {dev}+{host}+{stor} != {r.cached_tokens}"
                )

    cell_res = compare_runs(
        srv_summary,
        sim_summary,
        server_records=srv_recs,
        sim_records=sim_recs,
        expected_turn_ids={t.turn_id for s in dataset.sessions for t in s.turns},
    )
    div = locate_first_divergence(srv_recs, sim_recs)
    srv_dev_pct = (srv_summary.device_token_weighted_hit_rate or 0.0) * 100.0
    sim_dev_pct = (sim_summary.device_token_weighted_hit_rate or 0.0) * 100.0
    srv_host_pct = (srv_summary.host_token_weighted_hit_rate or 0.0) * 100.0
    sim_host_pct = (sim_summary.host_token_weighted_hit_rate or 0.0) * 100.0
    return {
        "tag": tag,
        "policy": policy,
        "max_total_tokens": scfg.max_total_tokens,
        "enable_hicache": enable_hicache,
        "hicache_ratio": hicache_ratio,
        "server_total_hit_pct": srv_summary.token_weighted_hit_rate * 100.0,
        "sim_total_hit_pct": sim_summary.token_weighted_hit_rate * 100.0,
        "total_abs_err_pp": cell_res.abs_error_pp,
        "total_signed_err_pp": cell_res.signed_error_pp,
        "server_device_hit_pct": srv_dev_pct,
        "sim_device_hit_pct": sim_dev_pct,
        "device_abs_err_pp": abs(sim_dev_pct - srv_dev_pct),
        "server_host_hit_pct": srv_host_pct,
        "sim_host_hit_pct": sim_host_pct,
        "host_abs_err_pp": abs(sim_host_pct - srv_host_pct),
        "server_host_tokens": srv_summary.total_cached_tokens_host or 0,
        "sim_host_tokens": sim_summary.total_cached_tokens_host or 0,
        "d_req_pp": div.request_level_abs_diff_pp,
        "integrity_ok": cell_res.integrity_ok,
        "server_dur_s": srv_summary.duration_s,
        "sim_dur_s": sim_summary.duration_s,
        "cell_result": cell_res,
    }


def _render_md(payload: dict[str, Any]) -> str:
    bw = payload["pcie_bandwidth"]
    env = payload["environment"]
    lines = [
        "# V4 L1 GPU + L2 Host DRAM HiCache Closed-Loop Validation",
        "",
        f"- Model: `{env['model_name']}` on `{env['gpu_name']}` (SGLang `{env['sglang_version']}`)",
        f"- Measured RTX 4090 pinned PCIe bandwidth: H2D `{bw['measured_h2d_effective_gb_s']:.2f} GB/s`, D2H `{bw['measured_d2h_effective_gb_s']:.2f} GB/s` (passed nominal `{bw['nominal_read_bw_gb_s']:.2f}` / `{bw['nominal_write_bw_gb_s']:.2f} GB/s` to account for HiSim's 0.85 factor)",
        "",
        "## Gate 0: Deterministic Micro-Trace (`synthetic_reconciliation.json`, L2 Off vs L2 On)",
        "",
        "| Case | L2 HiCache | Server Total / L1 / L2 (%) | Sim Total / L1 / L2 (%) | Total Err (pp) | L1 Err (pp) | L2 Err (pp) | Server L2 Tokens | Sim L2 Tokens |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["micro_gate"]:
        lines.append(
            f"| `{r['tag']}` | {'ON' if r['enable_hicache'] else 'OFF'} "
            f"| {r['server_total_hit_pct']:.2f} / {r['server_device_hit_pct']:.2f} / {r['server_host_hit_pct']:.2f} "
            f"| {r['sim_total_hit_pct']:.2f} / {r['sim_device_hit_pct']:.2f} / {r['sim_host_hit_pct']:.2f} "
            f"| {r['total_abs_err_pp']:.4f} | {r['device_abs_err_pp']:.4f} | {r['host_abs_err_pp']:.4f} "
            f"| {r['server_host_tokens']} | {r['sim_host_tokens']} |"
        )
    if payload["weka_matrix"]["cells"]:
        wm = payload["weka_matrix"]
        lines.extend(
            [
                "",
                f"## Real Weka L1+L2 HiCache Matrix (`{env['weka_dataset']}`, `hicache_ratio={env['hicache_ratio']}`, `{env['hicache_write_policy']}`)",
                "",
                f"- Total Hit Rate MAE: **`{wm['total_mae_pp']:.4f} pp`** (MaxAE `{wm['total_max_ae_pp']:.4f} pp`, Gate: `{'PASS' if wm['passes_gate'] else 'FAIL'}`, Excellence: `{'PASS' if wm['passes_excellence'] else 'FAIL'}`)",
                f"- L1 Device Hit Rate MAE: **`{wm['device_mae_pp']:.4f} pp`** | L2 Host Hit Rate MAE: **`{wm['host_mae_pp']:.4f} pp`** | Mean `D_req`: `{wm['mean_d_req_pp']:.4f} pp`",
                "",
                "| Policy | L1 KV Slots | Server Total / L1 / L2 (%) | Sim Total / L1 / L2 (%) | Total Err (pp) | L1 Err (pp) | L2 Err (pp) | Server L2 Tokens | Sim L2 Tokens |",
                "|---|---:|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in wm["cells"]:
            lines.append(
                f"| `{r['policy']}` | {r['max_total_tokens']} "
                f"| {r['server_total_hit_pct']:.2f} / {r['server_device_hit_pct']:.2f} / {r['server_host_hit_pct']:.2f} "
                f"| {r['sim_total_hit_pct']:.2f} / {r['sim_device_hit_pct']:.2f} / {r['sim_host_hit_pct']:.2f} "
                f"| {r['total_abs_err_pp']:.4f} | {r['device_abs_err_pp']:.4f} | {r['host_abs_err_pp']:.4f} "
                f"| {r['server_host_tokens']:,} | {r['sim_host_tokens']:,} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate L1 GPU + L2 Host DRAM HiCache against live RTX 4090 SGLang.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--micro-dataset", required=True)
    parser.add_argument("--weka-dataset", required=True)
    parser.add_argument("--predictor-artifact", required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[28672, 45056])
    parser.add_argument("--policies", nargs="+", default=["lru", "slru", "tlru", "priority"])
    parser.add_argument("--hicache-ratio", type=float, default=2.0)
    parser.add_argument("--hicache-write-policy", default="write_through")
    parser.add_argument("--mem-fraction-static", type=float, default=0.88)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    bw = measure_pcie_bandwidth_gb_s()
    print(f"PCIe BW measured: {json.dumps(bw, indent=2)}", flush=True)

    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="kvsim_hicache_")
        if args.work_dir is None
        else None
    )
    work_dir = Path(args.work_dir) if args.work_dir else Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        micro_rows: list[dict[str, Any]] = []
        for enable_hc, tag in ((False, "micro_l2_off"), (True, "micro_l2_on")):
            res = _run_live_and_sim_cell(
                dataset_path=Path(args.micro_dataset),
                model_path=args.model_path,
                policy="lru",
                max_total_tokens=1024,
                page_size=16,
                chunked_prefill_size=512,
                enable_hicache=enable_hc,
                hicache_ratio=3.0 if enable_hc else None,
                hicache_write_policy=args.hicache_write_policy,
                predictor_artifact=None,
                nominal_read_bw=bw["nominal_read_bw_gb_s"],
                nominal_write_bw=bw["nominal_write_bw_gb_s"],
                mem_fraction_static=args.mem_fraction_static,
                work_dir=work_dir,
                tag=tag,
            )
            res.pop("cell_result")
            micro_rows.append(res)
            print(
                f"[{tag}] srv={res['server_total_hit_pct']:.2f}% (L1={res['server_device_hit_pct']:.2f}%, L2={res['server_host_hit_pct']:.2f}%) "
                f"sim={res['sim_total_hit_pct']:.2f}% (L1={res['sim_device_hit_pct']:.2f}%, L2={res['sim_host_hit_pct']:.2f}%) "
                f"err={res['total_abs_err_pp']:.4f}pp",
                flush=True,
            )

        if micro_rows[0]["server_host_tokens"] != 0 or micro_rows[0]["sim_host_tokens"] != 0:
            raise RuntimeError("Micro gate failed: L2 OFF reported non-zero host hits")
        if micro_rows[1]["server_host_tokens"] <= 0 or micro_rows[1]["sim_host_tokens"] <= 0:
            raise RuntimeError("Micro gate failed: L2 ON did not trigger real host cache hits")

        weka_rows: list[dict[str, Any]] = []
        cell_objs = []
        for cap in args.capacities:
            for pol in args.policies:
                tag = f"weka_hc_{pol}_{cap}"
                res = _run_live_and_sim_cell(
                    dataset_path=Path(args.weka_dataset),
                    model_path=args.model_path,
                    policy=pol,
                    max_total_tokens=cap,
                    page_size=16,
                    chunked_prefill_size=2048,
                    enable_hicache=True,
                    hicache_ratio=args.hicache_ratio,
                    hicache_write_policy=args.hicache_write_policy,
                    predictor_artifact=Path(args.predictor_artifact),
                    nominal_read_bw=bw["nominal_read_bw_gb_s"],
                    nominal_write_bw=bw["nominal_write_bw_gb_s"],
                    mem_fraction_static=args.mem_fraction_static,
                    work_dir=work_dir,
                    tag=tag,
                )
                cell_objs.append(res.pop("cell_result"))
                weka_rows.append(res)
                print(
                    f"[{tag}] srv={res['server_total_hit_pct']:.2f}% (L1={res['server_device_hit_pct']:.2f}%, L2={res['server_host_hit_pct']:.2f}%) "
                    f"sim={res['sim_total_hit_pct']:.2f}% (L1={res['sim_device_hit_pct']:.2f}%, L2={res['sim_host_hit_pct']:.2f}%) "
                    f"total_err={res['total_abs_err_pp']:.4f}pp L2_err={res['host_abs_err_pp']:.4f}pp",
                    flush=True,
                )

        mat = evaluate_matrix(cell_objs)
        payload = {
            "environment": {
                "model_name": Path(args.model_path).name,
                "gpu_name": _detect_gpu_name(),
                "sglang_version": _detect_sglang_version(),
                "weka_dataset": Path(args.weka_dataset).name,
                "hicache_ratio": args.hicache_ratio,
                "hicache_write_policy": args.hicache_write_policy,
                "predictor_artifact": Path(args.predictor_artifact).name,
            },
            "pcie_bandwidth": bw,
            "micro_gate": micro_rows,
            "weka_matrix": {
                "total_mae_pp": mat.mae_pp,
                "total_max_ae_pp": mat.max_abs_error_pp,
                "device_mae_pp": fmean(r["device_abs_err_pp"] for r in weka_rows),
                "host_mae_pp": fmean(r["host_abs_err_pp"] for r in weka_rows),
                "mean_d_req_pp": fmean(r["d_req_pp"] for r in weka_rows),
                "passes_gate": mat.passes_gate,
                "passes_excellence": mat.passes_excellence,
                "cells": weka_rows,
            },
        }
        out_json = Path(args.output_json)
        out_md = Path(args.output_md)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        out_md.write_text(_render_md(payload), encoding="utf-8")
        print(out_md.read_text(encoding="utf-8"))
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
