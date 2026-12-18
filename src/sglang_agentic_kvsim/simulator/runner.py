from __future__ import annotations

import importlib.util
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from sglang_agentic_kvsim.replay.records import RequestExecutionRecord, RunSummary
from sglang_agentic_kvsim.trace.schema import AgenticTraceDataset

from .config import SimulationConfig


def _ensure_hisim_runtime() -> None:
    missing = [
        pkg for pkg in ("sglang", "sglang_simulator") if importlib.util.find_spec(pkg) is None
    ]
    if missing:
        names = ", ".join(missing)
        raise RuntimeError(
            f"HiSim CPU simulation requires optional runtime packages ({names}). "
            "Run `kvsim doctor` for installation instructions, or run `kvsim demo --no-hisim` "
            "for zero-dependency miss-ratio analysis."
        )


def run_closed_loop_simulation(
    dataset: AgenticTraceDataset, config: SimulationConfig, *, output_dir: Path | None = None
) -> tuple[list[RequestExecutionRecord], RunSummary]:
    _ensure_hisim_runtime()
    start = time.perf_counter()
    env = os.environ.copy()
    env.update(
        SGLANG_USE_CPU_ENGINE="1",
        CUDA_VISIBLE_DEVICES="",
        SGLANG_SIMULATOR_OUTPUT_MODE="OFFLINE",
        OMP_NUM_THREADS="1",
    )
    with tempfile.TemporaryDirectory(prefix="kvsim_hisim_") as directory:
        root = Path(directory)
        input_path = root / "input.pkl"
        output_path = root / "output.pkl"
        env["TMPDIR"] = str(root)
        with input_path.open("wb") as stream:
            pickle.dump((dataset, config), stream, protocol=pickle.HIGHEST_PROTOCOL)
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "sglang_agentic_kvsim.simulator._worker",
                str(input_path),
                str(output_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not output_path.is_file():
            detail = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(
                f"HiSim worker failed with code {completed.returncode}: {detail[-4000:]}"
            )
        with output_path.open("rb") as stream:
            records, effective, metrics, evicted = pickle.load(stream)

    prompts = sum(r.prompt_tokens for r in records)
    cached = sum(r.cached_tokens for r in records)
    cached_dev = sum(
        r.cached_tokens_device if r.cached_tokens_device is not None else r.cached_tokens
        for r in records
    )
    cached_host = sum(r.cached_tokens_host or 0 for r in records)
    extra = {"predictor": metrics, "evicted_tokens": evicted}
    if config.custom_eviction_strategy is not None:
        extra["custom_eviction_strategy"] = config.custom_eviction_strategy
        extra["custom_eviction_config"] = config.custom_eviction_config or {}
    summary = RunSummary(
        runner_kind="hisim",
        dataset_name=dataset.metadata.dataset_name,
        policy=config.custom_eviction_strategy or effective.radix_eviction_policy,
        policy_config=(
            config.custom_eviction_config
            if config.custom_eviction_strategy is not None
            else effective.radix_eviction_policy_config
        ),
        max_total_tokens=effective.max_total_tokens,
        page_size=effective.page_size,
        num_requests=len(records),
        num_succeeded=len(records),
        num_failed=0,
        total_prompt_tokens=prompts,
        total_cached_tokens=cached,
        total_cached_tokens_device=cached_dev,
        total_cached_tokens_host=cached_host,
        total_completion_tokens=sum(r.completion_tokens for r in records),
        token_weighted_hit_rate=cached / prompts if prompts > 0 else 0.0,
        device_token_weighted_hit_rate=cached_dev / prompts if prompts > 0 else 0.0,
        host_token_weighted_hit_rate=cached_host / prompts if prompts > 0 else 0.0,
        duration_s=max(r.finish_time_s for r in records) - records[0].submit_time_s,
        wall_time_s=time.perf_counter() - start,
        predictor_fallback_rate=metrics["fallback_rate"],
        server_config=effective,
        extra=extra,
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "records.jsonl").open("w", encoding="utf-8") as file:
            for record in records:
                file.write(record.model_dump_json() + "\n")
        (output_dir / "summary.json").write_text(
            summary.model_dump_json(indent=2), encoding="utf-8"
        )
    return records, summary
