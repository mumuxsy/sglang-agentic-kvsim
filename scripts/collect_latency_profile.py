from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from statistics import fmean

import numpy as np

from sglang_agentic_kvsim.replay import ClosedLoopReplayer, ReplayConfig
from sglang_agentic_kvsim.simulator.config import PredictorConfig, PredictorKind
from sglang_agentic_kvsim.simulator.predictor import (
    CalibratedBatchLatencyModel,
    _features,
    _scale,
    fit_calibrated_latency_model,
)
from sglang_agentic_kvsim.trace import load_dataset

ADMIN_KEY = "kvsim-profile-admin"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _post_admin(url: str, path: str) -> None:
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=b"{}",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {ADMIN_KEY}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"Admin call {path} failed with HTTP {resp.status}")


def _wait_ready(url: str, proc: subprocess.Popen[bytes], log_path: Path, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"Collection server exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/get_server_info", timeout=2) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
    raise TimeoutError(f"Timed out waiting for collection server:\n{tail}")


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


def _collect_pass(
    *,
    model_path: str,
    dataset_path: str | Path,
    max_total_tokens: int,
    page_size: int,
    chunked_prefill_size: int,
    mem_fraction_static: float,
    work_dir: Path,
) -> list[dict]:
    collector_bin = Path(sys.executable).with_name("sglang-simulator-collect")
    if not collector_bin.is_file():
        raise FileNotFoundError(f"Missing sglang-simulator-collect at {collector_bin}")

    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    out_dir = work_dir / f"cap_{max_total_tokens}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / f"server_cap_{max_total_tokens}.log"

    cmd = [
        str(collector_bin),
        f"--collection-output-dir={out_dir}",
        f"--model-path={model_path}",
        "--host=127.0.0.1",
        f"--port={port}",
        "--attention-backend=triton",
        "--disable-overlap-schedule",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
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
            _, summary = asyncio.run(replayer.run(dataset))
            _post_admin(url, "/stop_profile")
            print(
                f"Collected cap={max_total_tokens}: reqs={summary.num_succeeded}/{summary.num_requests}, "
                f"hit_rate={summary.token_weighted_hit_rate * 100:.2f}%, duration={summary.duration_s:.2f}s",
                flush=True,
            )
        finally:
            _stop_server(proc)

    batch_files = sorted(out_dir.glob("*.schedule_batch.jsonl"))
    if not batch_files:
        raise RuntimeError(f"No schedule_batch.jsonl written in {out_dir}")
    rows: list[dict] = []
    for path in batch_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("request_infos"):
                    rows.append(row)
    return rows


def _filter_cold_start_outliers(
    steps: list[dict], max_residual_ratio: float
) -> tuple[list[dict], int]:
    from sklearn.linear_model import Ridge

    if max_residual_ratio <= 0 or len(steps) < 10:
        return steps, 0
    by_mode: dict[str, list[tuple[tuple[int, int, int, int, float], float]]] = {
        "extend": [],
        "decode": [],
    }
    for row in steps:
        lengths = [(r["extend_input_len"], r["prefix_indices_len"]) for r in row["request_infos"]]
        if not lengths:
            continue
        mode = "extend" if row.get("prefill_count", int(row["forward_mode"] in (1, 3))) else "decode"
        by_mode[mode].append((_features(lengths), float(row["iter_latency"]) * 1000.0))
    ridge_models: dict[str, tuple[np.ndarray, float]] = {}
    for mode, items in by_mode.items():
        if not items:
            continue
        x = np.asarray([feat for feat, _ in items], dtype=float)
        y = np.asarray([lat for _, lat in items], dtype=float)
        scale = _scale(x)
        reg = Ridge(alpha=1, positive=True).fit(x / scale, y)
        ridge_models[mode] = (reg.coef_ / scale, float(reg.intercept_))
    kept: list[dict] = []
    dropped = 0
    for row in steps:
        lengths = [(r["extend_input_len"], r["prefix_indices_len"]) for r in row["request_infos"]]
        if not lengths:
            continue
        mode = "extend" if row.get("prefill_count", int(row["forward_mode"] in (1, 3))) else "decode"
        actual_ms = float(row["iter_latency"]) * 1000.0
        weights, intercept = ridge_models[mode]
        pred_ms = max(float(intercept + weights @ np.asarray(_features(lengths), dtype=float)), 1e-6)
        if actual_ms > max_residual_ratio * pred_ms:
            dropped += 1
        else:
            kept.append(row)
    return kept, dropped


def _evaluate_fit(
    train_steps: list[dict], val_steps: list[dict]
) -> dict[str, dict[str, float | int]]:
    with tempfile.TemporaryDirectory(prefix="kvsim_cal_eval_") as tmp:
        artifact = Path(tmp) / "cal.json"
        fit_calibrated_latency_model(train_steps, artifact)
        model = CalibratedBatchLatencyModel(
            PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=str(artifact))
        )
        by_mode: dict[str, tuple[list[float], list[float]]] = {
            "extend": ([], []),
            "decode": ([], []),
        }
        for row in val_steps:
            lengths = [(r["extend_input_len"], r["prefix_indices_len"]) for r in row["request_infos"]]
            is_extend = bool(row.get("prefill_count", int(row["forward_mode"] in (1, 3))))
            mode = "extend" if is_extend else "decode"
            actual_ms = float(row["iter_latency"]) * 1000.0
            pred_ms = model.predict_ms(is_extend, lengths, include_overhead=False)
            by_mode[mode][0].append(actual_ms)
            by_mode[mode][1].append(pred_ms)

    report: dict[str, dict[str, float | int]] = {}
    for mode, (actuals, preds) in by_mode.items():
        if not actuals:
            continue
        arr_a = np.asarray(actuals, dtype=float)
        arr_p = np.asarray(preds, dtype=float)
        abs_err = np.abs(arr_p - arr_a)
        rel_err = abs_err / np.maximum(arr_a, 1e-6)
        report[mode] = {
            "val_steps": len(actuals),
            "mean_actual_ms": float(fmean(actuals)),
            "mae_ms": float(np.mean(abs_err)),
            "rmse_ms": float(np.sqrt(np.mean((arr_p - arr_a) ** 2))),
            "mape_pct": float(np.mean(rel_err) * 100.0),
        }
    return report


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect GPU step latency profile and fit predictor.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[32768, 65536])
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--chunked-prefill-size", type=int, default=2048)
    parser.add_argument("--mem-fraction-static", type=float, default=0.88)
    parser.add_argument("--max-outlier-ratio", type=float, default=4.0)
    parser.add_argument("--steps-output", required=True)
    parser.add_argument("--model-output", required=True)
    parser.add_argument("--metrics-output", required=True)
    args = parser.parse_args()

    all_steps: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="kvsim_collect_") as tmp:
        tmp_dir = Path(tmp)
        for cap in args.capacities:
            steps = _collect_pass(
                model_path=args.model_path,
                dataset_path=args.dataset,
                max_total_tokens=cap,
                page_size=args.page_size,
                chunked_prefill_size=args.chunked_prefill_size,
                mem_fraction_static=args.mem_fraction_static,
                work_dir=tmp_dir,
            )
            all_steps.extend(steps)

    steps_out = Path(args.steps_output)
    steps_out.parent.mkdir(parents=True, exist_ok=True)
    with steps_out.open("w", encoding="utf-8") as stream:
        for row in all_steps:
            stream.write(json.dumps(row) + "\n")

    clean_steps, outliers_excluded = _filter_cold_start_outliers(
        all_steps, args.max_outlier_ratio
    )
    val_metrics = _evaluate_random_split(all_steps, args.max_outlier_ratio)
    holdout_metrics = _evaluate_run_holdout(all_steps, args.max_outlier_ratio)
    artifact = fit_calibrated_latency_model(clean_steps, Path(args.model_output))
    summary = {
        "total_raw_steps": len(all_steps),
        "cold_start_jit_steps_excluded": outliers_excluded,
        "outlier_rule": f"actual_ms > {args.max_outlier_ratio} * initial_ridge_pred_ms",
        "total_steady_state_steps": len(clean_steps),
        "capacities": args.capacities,
        "dataset": Path(args.dataset).name,
        "modes": {
            mode: {
                "unique_compositions": len(payload["table_ms"]),
                "intercept_ms": payload["intercept"],
                "overhead_ms": payload.get("overhead_ms", 0.0),
                "residual_trees_count": len(payload.get("residual_trees", ())),
                "weights": payload["weights"],
            }
            for mode, payload in artifact.items()
        },
        "validation_80_20_in_calib": val_metrics,
        "validation_run_holdout_cap32k_to_64k": holdout_metrics,
    }
    metrics_out = Path(args.metrics_output)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
