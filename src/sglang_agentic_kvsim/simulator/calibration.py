from __future__ import annotations

import asyncio
import contextlib
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any, Literal

import numpy as np

from sglang_agentic_kvsim.replay import ClosedLoopReplayer, ReplayConfig
from sglang_agentic_kvsim.simulator.config import PredictorConfig, PredictorKind
from sglang_agentic_kvsim.simulator.predictor import (
    CalibratedBatchLatencyModel,
    _features,
    fit_calibrated_latency_model,
)
from sglang_agentic_kvsim.trace import load_dataset

ADMIN_KEY = "kvsim_collect_key"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(
    url: str, proc: subprocess.Popen[bytes], log_path: Path, timeout_s: float = 180.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"Collector server exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{url}/get_server_info", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError, TimeoutError):
            time.sleep(1.0)
    raise TimeoutError(f"Collector server at {url} did not become ready within {timeout_s}s")


def _post_admin(url: str, endpoint: str, retries: int = 10) -> None:
    for attempt in range(retries):
        req = urllib.request.Request(
            f"{url}{endpoint}",
            method="POST",
            data=b"{}",
            headers={"Authorization": f"Bearer {ADMIN_KEY}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"{endpoint} failed with status {resp.status}")
                return
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and attempt + 1 < retries:
                time.sleep(0.25)
                continue
            raise


def _warmup_server(url: str, max_total_tokens: int) -> None:
    cap_limit = max(32, max_total_tokens // 2)
    lengths = sorted({min(n, cap_limit) for n in (64, 512, 2048, min(8192, max(2048, max_total_tokens // 4)))})
    for length in lengths:
        payload = json.dumps(
            {
                "input_ids": [1001 + (i % 97) for i in range(length)],
                "sampling_params": {"max_new_tokens": 8, "ignore_eos": True, "temperature": 0.0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{url}/generate",
            method="POST",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Warmup failed for len={length}: HTTP {resp.status}")
    time.sleep(0.3)


def _stop_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, subprocess.TimeoutExpired, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20.0)
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        proc.wait(timeout=5.0)


def _detect_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return out.splitlines()[0].strip() if out else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _detect_sglang_version() -> str:
    try:
        return importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def estimate_client_dispatch_gap_ms(
    records: list[Any] | list[list[Any]],
) -> dict[str, float | int]:
    if records and isinstance(records[0], list):
        pass_groups: list[list[Any]] = records
    else:
        pass_groups = [records]

    gaps_ms: list[float] = []
    for group in pass_groups:
        ready_recs = [
            r
            for r in group
            if getattr(r, "success", False) and r.logical_ready_time_s is not None
        ]
        ready_recs.sort(key=lambda r: (float(r.logical_ready_time_s), float(r.submit_time_s)))
        for prev, curr in pairwise(ready_recs):
            if abs(float(curr.logical_ready_time_s) - float(prev.logical_ready_time_s)) <= 0.002:
                gap = (float(curr.submit_time_s) - float(prev.submit_time_s)) * 1000.0
                if 0.0 <= gap < 50.0:
                    gaps_ms.append(gap)
    if not gaps_ms:
        return {"median_ms": 0.0, "p90_ms": 0.0, "sample_pairs": 0}
    gaps_sorted = sorted(gaps_ms)
    p90_idx = min(len(gaps_sorted) - 1, int(0.9 * (len(gaps_sorted) - 1)))
    return {
        "median_ms": float(median(gaps_sorted)),
        "p90_ms": float(gaps_sorted[p90_idx]),
        "sample_pairs": len(gaps_sorted),
    }


def _collect_pass(
    *,
    model_path: str,
    dataset_path: str | Path,
    max_total_tokens: int,
    page_size: int,
    chunked_prefill_size: int,
    mem_fraction_static: float,
    enable_cuda_graph: bool,
    enable_overlap_schedule: bool,
    collector_mode: Literal["cuda_event", "sync"],
    work_dir: Path,
    max_mamba_cache_size: int | None = None,
    mamba_ssm_dtype: str | None = None,
) -> tuple[list[dict], list[Any], dict[str, Any]]:
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    out_dir = work_dir / f"cap_{max_total_tokens}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / f"server_cap_{max_total_tokens}.log"

    if collector_mode == "sync":
        if enable_overlap_schedule:
            raise ValueError("collector_mode='sync' requires enable_overlap_schedule=False")
        collector_bin = Path(sys.executable).with_name("sglang-simulator-collect")
        if not collector_bin.is_file():
            raise FileNotFoundError(f"Missing sglang-simulator-collect at {collector_bin}")
        cmd_prefix = [str(collector_bin)]
    else:
        cmd_prefix = [
            sys.executable,
            "-m",
            "sglang_agentic_kvsim.simulator.async_collector",
            f"--collector-mode={collector_mode}",
        ]

    cmd = [
        *cmd_prefix,
        f"--collection-output-dir={out_dir}",
        f"--model-path={model_path}",
        "--host=127.0.0.1",
        f"--port={port}",
        "--attention-backend=triton",
        *([] if enable_overlap_schedule else ["--disable-overlap-schedule"]),
        *(
            []
            if enable_cuda_graph
            else ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
        ),
        f"--page-size={page_size}",
        f"--chunked-prefill-size={chunked_prefill_size}",
        f"--max-total-tokens={max_total_tokens}",
        f"--mem-fraction-static={mem_fraction_static}",
        *(
            [f"--max-mamba-cache-size={max_mamba_cache_size}"]
            if max_mamba_cache_size is not None
            else []
        ),
        *(
            [f"--mamba-ssm-dtype={mamba_ssm_dtype}"]
            if mamba_ssm_dtype is not None
            else []
        ),
        f"--admin-api-key={ADMIN_KEY}",
        "--log-level=warning",
    ]

    dataset = load_dataset(dataset_path)
    records: list[Any] = []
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
            _post_admin(url, "/stop_profile")
            if summary.num_failed > 0:
                raise RuntimeError(
                    f"Calibration pass cap={max_total_tokens} had {summary.num_failed} failed requests"
                )
            print(
                f"Collected cap={max_total_tokens} ({collector_mode}, overlap={enable_overlap_schedule}): "
                f"reqs={summary.num_succeeded}/{summary.num_requests}, "
                f"hit_rate={summary.token_weighted_hit_rate * 100:.2f}%, duration={summary.duration_s:.2f}s",
                flush=True,
            )
        finally:
            _stop_server(proc)

    batch_files = sorted(out_dir.rglob("*schedule_batch.jsonl"))
    if not batch_files:
        raise FileNotFoundError(f"No schedule_batch.jsonl produced under {out_dir}")
    rows: list[dict] = []
    for path in batch_files:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
    stats_files = sorted(out_dir.rglob("*collector_stats.json"))
    collector_stats: dict[str, Any] = {}
    if stats_files:
        collector_stats = json.loads(stats_files[0].read_text(encoding="utf-8"))
    return rows, records, collector_stats


def _filter_cold_start_outliers(
    steps: list[dict], max_residual_ratio: float
) -> tuple[list[dict], int]:
    from sklearn.linear_model import Ridge

    if max_residual_ratio <= 0 or len(steps) < 20:
        return list(steps), 0
    mode_rows: dict[str, list[tuple[int, tuple, float]]] = {"extend": [], "decode": []}
    for idx, row in enumerate(steps):
        infos = row.get("request_infos", ())
        if not infos:
            continue
        lengths = [(r["extend_input_len"], r["prefix_indices_len"]) for r in infos]
        is_extend = bool(row.get("prefill_count", int(row.get("forward_mode", 0) in (1, 3))))
        mode = "extend" if is_extend else "decode"
        mode_rows[mode].append((idx, _features(lengths), float(row["iter_latency"]) * 1000.0))

    drop_indices: set[int] = set()
    for items in mode_rows.values():
        if len(items) < 10:
            continue
        x = np.asarray([feat for _, feat, _ in items], dtype=float)
        y = np.asarray([lat for _, _, lat in items], dtype=float)
        scale = x.std(axis=0)
        scale[scale == 0] = 1.0
        reg = Ridge(alpha=1.0, positive=True).fit(x / scale, y)
        preds = reg.predict(x / scale)
        for (idx, _, actual_ms), pred_ms in zip(items, preds, strict=True):
            if actual_ms > max_residual_ratio * max(float(pred_ms), 1.0):
                drop_indices.add(idx)

    cleaned = [row for idx, row in enumerate(steps) if idx not in drop_indices]
    return cleaned, len(drop_indices)


def _evaluate_fit(
    train_steps: list[dict], val_steps: list[dict]
) -> dict[str, dict[str, float | int]]:
    with tempfile.TemporaryDirectory(prefix="kvsim_val_") as tmp:
        art_path = Path(tmp) / "cal.json"
        fit_calibrated_latency_model(train_steps, art_path)
        model = CalibratedBatchLatencyModel(
            PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=str(art_path))
        )
        by_mode: dict[str, list[tuple[float, float]]] = {"extend": [], "decode": []}
        for row in val_steps:
            lengths = [(r["extend_input_len"], r["prefix_indices_len"]) for r in row["request_infos"]]
            if not lengths:
                continue
            is_extend = bool(row.get("prefill_count", int(row.get("forward_mode", 0) in (1, 3))))
            actual_ms = float(row["iter_latency"]) * 1000.0
            pred_ms = model.predict_ms(is_extend, lengths, include_overhead=False)
            by_mode["extend" if is_extend else "decode"].append((actual_ms, pred_ms))

        metrics: dict[str, dict[str, float | int]] = {}
        for mode, pairs in by_mode.items():
            if not pairs:
                continue
            actual = np.asarray([a for a, _ in pairs], dtype=float)
            pred = np.asarray([p for _, p in pairs], dtype=float)
            abs_err = np.abs(pred - actual)
            metrics[mode] = {
                "val_steps": len(pairs),
                "mean_actual_ms": float(actual.mean()),
                "mae_ms": float(abs_err.mean()),
                "rmse_ms": float(np.sqrt(np.mean((pred - actual) ** 2))),
                "mape_pct": float(np.mean(abs_err / np.maximum(actual, 1e-6)) * 100.0),
            }
        return metrics


def _evaluate_random_split(
    raw_steps: list[dict], max_residual_ratio: float
) -> dict[str, dict[str, float | int]]:
    rng = np.random.default_rng(42)
    order = rng.permutation(len(raw_steps))
    split = max(1, int(len(raw_steps) * 0.8))
    train_idx = sorted(order[:split].tolist())
    val_idx = sorted(order[split:].tolist())
    train_clean, _ = _filter_cold_start_outliers([raw_steps[i] for i in train_idx], max_residual_ratio)
    val_clean, _ = _filter_cold_start_outliers([raw_steps[i] for i in val_idx], max_residual_ratio)
    return _evaluate_fit(train_clean, val_clean)


def _split_contiguous_runs(steps: list[dict]) -> list[list[dict]]:
    if not steps:
        return []
    runs: list[list[dict]] = [[steps[0]]]
    for row in steps[1:]:
        prev = runs[-1][-1]
        if (
            "start_timestamp" in row
            and "end_timestamp" in prev
            and (
                float(row["start_timestamp"]) < float(prev["start_timestamp"])
                or float(row["start_timestamp"]) - float(prev["end_timestamp"]) > 30.0
            )
        ):
            runs.append([row])
        else:
            runs[-1].append(row)
    return runs


def _evaluate_run_holdout(
    raw_steps: list[dict], max_residual_ratio: float
) -> dict[str, dict[str, float | int]]:
    runs = _split_contiguous_runs(raw_steps)
    if len(runs) < 2:
        return {}
    train_raw = [row for run in runs[:-1] for row in run]
    val_raw = list(runs[-1])
    train_clean, _ = _filter_cold_start_outliers(train_raw, max_residual_ratio)
    val_clean, _ = _filter_cold_start_outliers(val_raw, max_residual_ratio)
    return _evaluate_fit(train_clean, val_clean)


def calibrate_server_latency(
    *,
    model_path: str,
    dataset_path: str | Path,
    capacities: list[int],
    model_output: Path,
    metrics_output: Path | None = None,
    steps_output: Path | None = None,
    page_size: int = 16,
    chunked_prefill_size: int = 2048,
    mem_fraction_static: float = 0.88,
    enable_cuda_graph: bool = False,
    enable_overlap_schedule: bool = False,
    collector_mode: Literal["cuda_event", "sync"] = "cuda_event",
    max_outlier_ratio: float = 4.0,
    max_mamba_cache_size: int | None = None,
    mamba_ssm_dtype: str | None = None,
) -> dict[str, Any]:
    all_steps: list[dict] = []
    pass_records: list[list[Any]] = []
    pass_stats: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="kvsim_collect_") as tmp:
        tmp_dir = Path(tmp)
        for cap in capacities:
            steps, recs, cstats = _collect_pass(
                model_path=model_path,
                dataset_path=dataset_path,
                max_total_tokens=cap,
                page_size=page_size,
                chunked_prefill_size=chunked_prefill_size,
                mem_fraction_static=mem_fraction_static,
                enable_cuda_graph=enable_cuda_graph,
                enable_overlap_schedule=enable_overlap_schedule,
                collector_mode=collector_mode,
                work_dir=tmp_dir,
                max_mamba_cache_size=max_mamba_cache_size,
                mamba_ssm_dtype=mamba_ssm_dtype,
            )
            all_steps.extend(steps)
            pass_records.append(list(recs))
            if cstats:
                pass_stats[str(cap)] = cstats

    if steps_output is not None:
        steps_output.parent.mkdir(parents=True, exist_ok=True)
        with steps_output.open("w", encoding="utf-8") as stream:
            for row in all_steps:
                stream.write(json.dumps(row) + "\n")

    clean_steps, outliers_excluded = _filter_cold_start_outliers(all_steps, max_outlier_ratio)
    val_metrics = _evaluate_random_split(all_steps, max_outlier_ratio)
    holdout_metrics = _evaluate_run_holdout(all_steps, max_outlier_ratio)
    dispatch_gap = estimate_client_dispatch_gap_ms(pass_records)
    env_metadata = {
        "model_name": Path(model_path).name,
        "gpu_name": _detect_gpu_name(),
        "sglang_version": _detect_sglang_version(),
        "attention_backend": "triton",
        "collector_mode": collector_mode,
        "disable_overlap_schedule": not enable_overlap_schedule,
        "disable_decode_cuda_graph": not enable_cuda_graph,
        "disable_prefill_cuda_graph": not enable_cuda_graph,
        "page_size": page_size,
        "chunked_prefill_size": chunked_prefill_size,
        "capacities": list(capacities),
        "dataset": Path(dataset_path).name,
        "client_dispatch_gap_ms": dispatch_gap["median_ms"],
        "max_mamba_cache_size": max_mamba_cache_size,
        "mamba_ssm_dtype": mamba_ssm_dtype,
    }
    artifact = fit_calibrated_latency_model(clean_steps, model_output, metadata=env_metadata)
    summary: dict[str, Any] = {
        "environment": env_metadata,
        "collector_stats_by_capacity": pass_stats,
        "client_dispatch_gap": dispatch_gap,
        "total_raw_steps": len(all_steps),
        "cold_start_jit_steps_excluded": outliers_excluded,
        "outlier_rule": f"actual_ms > {max_outlier_ratio} * initial_ridge_pred_ms",
        "total_steady_state_steps": len(clean_steps),
        "capacities": list(capacities),
        "dataset": Path(dataset_path).name,
        "modes": {
            mode: {
                "unique_compositions": len(payload["table_ms"]),
                "intercept_ms": payload["intercept"],
                "overhead_ms": payload.get("overhead_ms", 0.0),
                "residual_trees_count": len(payload.get("residual_trees", ())),
                "weights": payload["weights"],
            }
            for mode, payload in artifact.items()
            if mode in ("extend", "decode")
        },
        "validation_80_20_in_calib": val_metrics,
        "validation_run_holdout": holdout_metrics,
    }
    if metrics_output is not None:
        metrics_output.parent.mkdir(parents=True, exist_ok=True)
        metrics_output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
