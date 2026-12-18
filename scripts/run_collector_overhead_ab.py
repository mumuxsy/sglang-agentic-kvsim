from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median, pstdev
from typing import Any

from sglang_agentic_kvsim.replay import ClosedLoopReplayer, ReplayConfig
from sglang_agentic_kvsim.simulator.calibration import (
    ADMIN_KEY,
    _detect_gpu_name,
    _detect_sglang_version,
    _free_port,
    _post_admin,
    _stop_server,
    _wait_ready,
    _warmup_server,
    estimate_client_dispatch_gap_ms,
)
from sglang_agentic_kvsim.simulator.predictor import _extract_scheduler_overhead_ms
from sglang_agentic_kvsim.trace import load_dataset


@dataclass(frozen=True)
class ArmSpec:
    name: str
    group: str
    collector_mode: str | None
    enable_overlap: bool
    enable_cuda_graph: bool


DEFAULT_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("normal_eager", "eager", None, False, False),
    ArmSpec("sync_collector_eager", "eager", "sync", False, False),
    ArmSpec("metadata_only_eager", "eager", "metadata_only", False, False),
    ArmSpec("cuda_event_eager", "eager", "cuda_event", False, False),
    ArmSpec("normal_overlap_cg", "overlap_cg", None, True, True),
    ArmSpec("cuda_event_overlap_cg", "overlap_cg", "cuda_event", True, True),
)


def _run_arm_once(
    arm: ArmSpec,
    *,
    model_path: str,
    dataset_path: Path,
    max_total_tokens: int,
    page_size: int,
    chunked_prefill_size: int,
    mem_fraction_static: float,
    work_dir: Path,
    round_idx: int,
) -> dict[str, Any]:
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    run_dir = work_dir / f"r{round_idx}_{arm.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / f"r{round_idx}_{arm.name}.log"

    if arm.collector_mode is None:
        cmd_prefix = [sys.executable, "-m", "sglang.launch_server"]
    else:
        cmd_prefix = [
            sys.executable,
            "-m",
            "sglang_agentic_kvsim.simulator.async_collector",
            f"--collector-mode={arm.collector_mode}",
            f"--collection-output-dir={run_dir}",
        ]

    cmd = [
        *cmd_prefix,
        f"--model-path={model_path}",
        "--host=127.0.0.1",
        f"--port={port}",
        "--attention-backend=triton",
        *([] if arm.enable_overlap else ["--disable-overlap-schedule"]),
        *(
            []
            if arm.enable_cuda_graph
            else ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
        ),
        f"--page-size={page_size}",
        f"--chunked-prefill-size={chunked_prefill_size}",
        f"--max-total-tokens={max_total_tokens}",
        f"--mem-fraction-static={mem_fraction_static}",
        f"--admin-api-key={ADMIN_KEY}",
        "--log-level=warning",
    ]

    dataset = load_dataset(dataset_path)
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
            if arm.collector_mode is not None:
                _post_admin(url, "/start_profile")
            replayer = ClosedLoopReplayer(
                ReplayConfig(
                    base_url=url,
                    backend="sglang_generate",
                    flush_before_run=False,
                    send_priority=False,
                    scrape_metrics=True,
                )
            )
            records, summary = asyncio.run(replayer.run(dataset))
            if arm.collector_mode is not None:
                _post_admin(url, "/stop_profile")
            if summary.num_failed > 0:
                raise RuntimeError(f"Arm {arm.name} round {round_idx} had {summary.num_failed} failures")
        finally:
            _stop_server(proc)
            time.sleep(1.0)

    ordered = sorted(records, key=lambda r: r.submit_time_s)
    first5_e2e_s = fmean(r.e2e_latency_s for r in ordered[:5]) if ordered else 0.0
    first10_e2e_s = fmean(r.e2e_latency_s for r in ordered[:10]) if ordered else 0.0
    mean_e2e_s = fmean(r.e2e_latency_s for r in ordered) if ordered else 0.0
    dispatch_gap = estimate_client_dispatch_gap_ms(records)

    collector_stats: dict[str, Any] = {}
    overhead_ms: dict[str, float] = {}
    step_summary: dict[str, Any] = {}
    if arm.collector_mode is not None:
        stats_files = sorted(run_dir.rglob("*collector_stats.json"))
        if stats_files:
            collector_stats = json.loads(stats_files[0].read_text(encoding="utf-8"))
        batch_files = sorted(run_dir.rglob("*schedule_batch.jsonl"))
        rows: list[dict[str, Any]] = []
        for path in batch_files:
            with path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    s = line.strip()
                    if s:
                        rows.append(json.loads(s))
        if rows and "iter_latency" in rows[0]:
            overhead_ms = _extract_scheduler_overhead_ms(rows)
            ext_ms = [
                float(r["iter_latency"]) * 1000.0
                for r in rows
                if r.get("prefill_count", int(r.get("forward_mode", 0) in (1, 3)))
            ]
            dec_ms = [
                float(r["iter_latency"]) * 1000.0
                for r in rows
                if not r.get("prefill_count", int(r.get("forward_mode", 0) in (1, 3)))
            ]
            step_summary = {
                "total_steps": len(rows),
                "extend_steps": len(ext_ms),
                "decode_steps": len(dec_ms),
                "extend_median_ms": float(median(ext_ms)) if ext_ms else 0.0,
                "decode_median_ms": float(median(dec_ms)) if dec_ms else 0.0,
                "cuda_graph_steps": sum(1 for r in rows if r.get("is_cuda_graph")),
                "extracted_overhead_ms": overhead_ms,
            }
        elif rows:
            step_summary = {
                "total_steps": len(rows),
                "cpu_dispatch_median_ms": float(
                    median(float(r.get("cpu_dispatch_ms", 0.0)) for r in rows)
                ),
            }

    return {
        "round": round_idx,
        "arm": arm.name,
        "group": arm.group,
        "collector_mode": arm.collector_mode or "none",
        "enable_overlap": arm.enable_overlap,
        "enable_cuda_graph": arm.enable_cuda_graph,
        "duration_s": summary.duration_s,
        "hit_rate_pct": summary.token_weighted_hit_rate * 100.0,
        "first5_mean_e2e_s": first5_e2e_s,
        "first10_mean_e2e_s": first10_e2e_s,
        "mean_e2e_s": mean_e2e_s,
        "client_dispatch_gap_ms": dispatch_gap["median_ms"],
        "collector_stats": collector_stats,
        "step_summary": step_summary,
    }


def _aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in runs:
        by_arm.setdefault(row["arm"], []).append(row)

    summary_arms: dict[str, dict[str, Any]] = {}
    for arm_name, items in by_arm.items():
        durs = [r["duration_s"] for r in items]
        hrs = [r["hit_rate_pct"] for r in items]
        f5 = [r["first5_mean_e2e_s"] for r in items]
        f10 = [r["first10_mean_e2e_s"] for r in items]
        mean_e2e = [r["mean_e2e_s"] for r in items]
        cstats = [r["collector_stats"] for r in items if r["collector_stats"]]
        ssums = [r["step_summary"] for r in items if r["step_summary"]]
        summary_arms[arm_name] = {
            "group": items[0]["group"],
            "collector_mode": items[0]["collector_mode"],
            "enable_overlap": items[0]["enable_overlap"],
            "enable_cuda_graph": items[0]["enable_cuda_graph"],
            "rounds": len(items),
            "duration_mean_s": fmean(durs),
            "duration_std_s": pstdev(durs) if len(durs) > 1 else 0.0,
            "first5_mean_e2e_s": fmean(f5),
            "first10_mean_e2e_s": fmean(f10),
            "mean_e2e_s": fmean(mean_e2e),
            "hit_rate_mean_pct": fmean(hrs),
            "hit_rate_std_pct": pstdev(hrs) if len(hrs) > 1 else 0.0,
            "sync_calls_total": sum(int(c.get("sync_calls_during_run", 0)) for c in cstats),
            "dropped_events_total": sum(int(c.get("dropped_events", 0)) for c in cstats),
            "events_recorded_mean": fmean(int(c.get("events_recorded", 0)) for c in cstats) if cstats else 0.0,
            "events_harvested_async_mean": fmean(int(c.get("events_harvested_async", 0)) for c in cstats) if cstats else 0.0,
            "events_drained_on_stop_mean": fmean(int(c.get("events_drained_on_stop", 0)) for c in cstats) if cstats else 0.0,
            "extend_median_ms": fmean(float(s.get("extend_median_ms", 0.0)) for s in ssums if "extend_median_ms" in s) if any("extend_median_ms" in s for s in ssums) else None,
            "decode_median_ms": fmean(float(s.get("decode_median_ms", 0.0)) for s in ssums if "decode_median_ms" in s) if any("decode_median_ms" in s for s in ssums) else None,
            "cuda_graph_steps_mean": fmean(int(s.get("cuda_graph_steps", 0)) for s in ssums if "cuda_graph_steps" in s) if any("cuda_graph_steps" in s for s in ssums) else None,
            "extracted_overhead_extend_ms": fmean(float(s["extracted_overhead_ms"].get("extend", 0.0)) for s in ssums if "extracted_overhead_ms" in s) if any("extracted_overhead_ms" in s for s in ssums) else None,
            "extracted_overhead_decode_ms": fmean(float(s["extracted_overhead_ms"].get("decode", 0.0)) for s in ssums if "extracted_overhead_ms" in s) if any("extracted_overhead_ms" in s for s in ssums) else None,
        }

    for arm_name, stats in summary_arms.items():
        base_name = "normal_eager" if stats["group"] == "eager" else "normal_overlap_cg"
        if base_name in summary_arms:
            base = summary_arms[base_name]
            stats["duration_overhead_pct"] = (
                (stats["duration_mean_s"] - base["duration_mean_s"]) / base["duration_mean_s"] * 100.0
            )
            stats["first5_e2e_bias_pct"] = (
                (stats["first5_mean_e2e_s"] - base["first5_mean_e2e_s"]) / base["first5_mean_e2e_s"] * 100.0
            )
            stats["first10_e2e_bias_pct"] = (
                (stats["first10_mean_e2e_s"] - base["first10_mean_e2e_s"]) / base["first10_mean_e2e_s"] * 100.0
            )
            stats["hit_rate_delta_pp"] = stats["hit_rate_mean_pct"] - base["hit_rate_mean_pct"]
    return summary_arms


def _render_markdown(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    arms = payload["summary_by_arm"]
    lines = [
        "# Non-Blocking CUDA-Event Collector Overhead Benchmark",
        "",
        f"- Model: `{env['model_name']}` on `{env['gpu_name']}` (SGLang `{env['sglang_version']}`)",
        f"- Dataset: `{env['dataset']}`, `max_total_tokens={env['max_total_tokens']}`, `page_size={env['page_size']}`, `rounds={env['rounds']}` (interleaved)",
        "",
        "| Arm | Mode | Overlap+CG | Duration (s) | E2E Overhead (%) | First-5 E2E Bias (%) | Hit Rate (%) | Hit Delta (pp) | Sync Calls | Dropped Events |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, s in arms.items():
        lines.append(
            f"| `{arm_name}` | `{s['collector_mode']}` | {'yes' if s['enable_overlap'] else 'no'} "
            f"| {s['duration_mean_s']:.3f} ± {s['duration_std_s']:.3f} "
            f"| {s.get('duration_overhead_pct', 0.0):+.2f}% "
            f"| {s.get('first5_e2e_bias_pct', 0.0):+.2f}% "
            f"| {s['hit_rate_mean_pct']:.2f}% "
            f"| {s.get('hit_rate_delta_pp', 0.0):+.2f} "
            f"| {s['sync_calls_total']} "
            f"| {s['dropped_events_total']} |"
        )
    lines.append("")
    lines.append("## Step Latency & Non-Overlapped CPU Overhead Extraction")
    lines.append("")
    lines.append("| Arm | Extend Median (ms) | Decode Median (ms) | Extracted Extend OH (ms) | Extracted Decode OH (ms) | Async Harvest / Recorded | CUDA Graph Steps |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm_name, s in arms.items():
        if s["extend_median_ms"] is None:
            continue
        lines.append(
            f"| `{arm_name}` | {s['extend_median_ms']:.3f} | {s['decode_median_ms']:.3f} "
            f"| {s['extracted_overhead_extend_ms']:.3f} | {s['extracted_overhead_decode_ms']:.3f} "
            f"| {s['events_harvested_async_mean']:.1f} / {s['events_recorded_mean']:.1f} "
            f"| {s['cuda_graph_steps_mean']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark non-blocking CUDA-Event collector vs sync collector and uninstrumented SGLang.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--max-total-tokens", type=int, default=45056)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--chunked-prefill-size", type=int, default=2048)
    parser.add_argument("--mem-fraction-static", type=float, default=0.88)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="kvsim_collector_ab_") as tmp:
        tmp_dir = Path(tmp)
        for round_idx in range(args.rounds):
            for arm in DEFAULT_ARMS:
                row = _run_arm_once(
                    arm,
                    model_path=args.model_path,
                    dataset_path=Path(args.dataset),
                    max_total_tokens=args.max_total_tokens,
                    page_size=args.page_size,
                    chunked_prefill_size=args.chunked_prefill_size,
                    mem_fraction_static=args.mem_fraction_static,
                    work_dir=tmp_dir,
                    round_idx=round_idx,
                )
                runs.append(row)
                print(
                    f"[round {round_idx}] {arm.name}: dur={row['duration_s']:.3f}s "
                    f"first5={row['first5_mean_e2e_s']:.3f}s hr={row['hit_rate_pct']:.2f}% "
                    f"stats={row['collector_stats']}",
                    flush=True,
                )

    summary = _aggregate(runs)
    payload = {
        "environment": {
            "model_name": Path(args.model_path).name,
            "gpu_name": _detect_gpu_name(),
            "sglang_version": _detect_sglang_version(),
            "dataset": Path(args.dataset).name,
            "max_total_tokens": args.max_total_tokens,
            "page_size": args.page_size,
            "chunked_prefill_size": args.chunked_prefill_size,
            "rounds": args.rounds,
        },
        "summary_by_arm": summary,
        "runs": runs,
    }
    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(_render_markdown(payload), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
