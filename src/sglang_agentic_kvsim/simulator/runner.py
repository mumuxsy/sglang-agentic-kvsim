from __future__ import annotations

import multiprocessing
import os
import tempfile
import time
import traceback
from pathlib import Path

from sglang_agentic_kvsim.replay.records import RequestExecutionRecord, RunSummary
from sglang_agentic_kvsim.trace.schema import AgenticTraceDataset

from .config import SimulationConfig


def _worker(sender, dataset, config):
    try:
        os.environ.update(
            SGLANG_USE_CPU_ENGINE="1",
            CUDA_VISIBLE_DEVICES="",
            SGLANG_SIMULATOR_OUTPUT_MODE="OFFLINE",
            OMP_NUM_THREADS="1",
        )
        with tempfile.TemporaryDirectory() as directory:
            tempfile.tempdir = directory
            from .hisim_hooks import run_hisim

            sender.send((run_hisim(dataset, config), None))
    except Exception:
        sender.send((None, traceback.format_exc()))
        raise
    finally:
        sender.close()


def run_closed_loop_simulation(
    dataset: AgenticTraceDataset, config: SimulationConfig, *, output_dir: Path | None = None
) -> tuple[list[RequestExecutionRecord], RunSummary]:
    start = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=_worker, args=(sender, dataset, config))
    child.start()
    sender.close()
    with receiver:
        try:
            result, error = receiver.recv()
        except EOFError as exc:
            child.join()
            raise RuntimeError(f"HiSim exited unexpectedly with code {child.exitcode}") from exc
    child.join()
    if error or child.exitcode:
        raise RuntimeError(error or f"HiSim exited with code {child.exitcode}")
    records, effective, metrics, evicted = result
    prompts = sum(r.prompt_tokens for r in records)
    cached = sum(r.cached_tokens for r in records)
    summary = RunSummary(
        runner_kind="hisim",
        dataset_name=dataset.metadata.dataset_name,
        policy=effective.radix_eviction_policy,
        policy_config=effective.radix_eviction_policy_config,
        max_total_tokens=effective.max_total_tokens,
        page_size=effective.page_size,
        num_requests=len(records),
        num_succeeded=len(records),
        num_failed=0,
        total_prompt_tokens=prompts,
        total_cached_tokens=cached,
        total_completion_tokens=sum(r.completion_tokens for r in records),
        token_weighted_hit_rate=cached / prompts,
        duration_s=max(r.finish_time_s for r in records) - records[0].submit_time_s,
        wall_time_s=time.perf_counter() - start,
        predictor_fallback_rate=metrics["fallback_rate"],
        server_config=effective,
        extra={"predictor": metrics, "evicted_tokens": evicted},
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
