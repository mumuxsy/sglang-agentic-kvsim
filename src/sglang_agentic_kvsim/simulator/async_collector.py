from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any, Literal

try:
    from sglang_simulator.hook import BaseHook, install_class_hooks
    from sglang_simulator.hook.class_hook_entry import is_class_hook_matched
    from sglang_simulator.tools.collect_baseline.hooks import (
        COLLECTION_OUTPUT_DIR_ENV,
        RequestRecord,
        TokenizerManagerCollectionHook,
        _batch_prefill_count,
        _custom_params,
        _iter_received_requests,
        _normalized_request,
        _profile_output,
        _rank_prefix,
        install_frontend_collection_hooks,
        validate_collection_hook,
    )
except ModuleNotFoundError:
    COLLECTION_OUTPUT_DIR_ENV = "SGLANG_SIMULATOR_COLLECTION_DIR"
    BaseHook = object
    install_class_hooks = None
    is_class_hook_matched = None
    TokenizerManagerCollectionHook = None
    _batch_prefill_count = None
    _custom_params = None
    _iter_received_requests = None
    _normalized_request = None
    _profile_output = None

    def _rank_prefix() -> str:
        return "TP0"

    install_frontend_collection_hooks = None
    validate_collection_hook = None

    @dataclass
    class RequestRecord:
        rid: str = ""
        created_time: float | None = None
        client_created_time: float | None = None
        server_created_time: float | None = None
        queue_start: float = 0.0
        queue_end: float = 0.0
        completed: bool = False
        output_length: int = 0
        input_length: int = 0
        before_adder_device_hit_len: int = 0
        final_device_hit_len: int = 0
        final_host_hit_len: int = 0
        final_disk_hit_len: int = 0
        last_event_time: float = 0.0
        gen_token_latencies: list[float] = field(default_factory=list)
        input_ids: list[int] = field(default_factory=list)
        output_ids: list[int] = field(default_factory=list)

logger = logging.getLogger(__name__)

COLLECTION_MODE_ENV = "KVSIM_COLLECTOR_MODE"
CollectorMode = Literal["cuda_event", "sync", "metadata_only"]


class AsyncEventPool:
    def __init__(
        self,
        initial_size: int = 64,
        event_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._initial_size = max(1, int(initial_size))
        self._event_factory = event_factory or self._default_cuda_event
        self._pool: deque[tuple[Any, Any]] = deque()
        self.warmed_pairs = 0
        self.extra_allocations = 0

    @staticmethod
    def _default_cuda_event() -> Any:
        import torch

        return torch.cuda.Event(enable_timing=True)

    def warmup(self, stream: Any | None = None) -> None:
        while len(self._pool) < self._initial_size:
            start_ev = self._event_factory()
            end_ev = self._event_factory()
            if stream is not None:
                start_ev.record(stream)
                end_ev.record(stream)
            self._pool.append((start_ev, end_ev))
            self.warmed_pairs += 1

    def acquire(self) -> tuple[Any, Any]:
        if self._pool:
            return self._pool.popleft()
        self.extra_allocations += 1
        return self._event_factory(), self._event_factory()

    def release(self, start_ev: Any, end_ev: Any) -> None:
        self._pool.append((start_ev, end_ev))


@dataclass
class AsyncCollectionState:
    mode: CollectorMode = "cuda_event"
    active: bool = False
    enable_overlap: bool = False
    requests: dict[str, RequestRecord] = field(default_factory=dict)
    schedule_batches: list[dict[str, Any]] = field(default_factory=list)
    pending_events: deque[tuple[dict[str, Any], Any, Any]] = field(default_factory=deque)
    event_pool: AsyncEventPool = field(default_factory=AsyncEventPool)
    active_step_ctx: dict[str, Any] | None = None
    sync_calls_during_run: int = 0
    dropped_events: int = 0
    events_recorded: int = 0
    events_harvested_async: int = 0
    events_drained_on_stop: int = 0

    def start(self, stream: Any | None = None) -> None:
        if self.active:
            raise RuntimeError("baseline collection is already active")
        self.requests.clear()
        self.schedule_batches.clear()
        self.pending_events.clear()
        self.active_step_ctx = None
        self.sync_calls_during_run = 0
        self.dropped_events = 0
        self.events_recorded = 0
        self.events_harvested_async = 0
        self.events_drained_on_stop = 0
        if self.mode == "cuda_event":
            self.event_pool.warmup(stream=stream)
        self.active = True

    def get_request(self, rid: str) -> RequestRecord:
        record = self.requests.get(rid)
        if record is None:
            record = RequestRecord(rid=rid)
            self.requests[rid] = record
        return record

    def enqueue_event_batch(self, row: dict[str, Any], start_ev: Any, end_ev: Any) -> None:
        self.pending_events.append((row, start_ev, end_ev))
        self.events_recorded += 1

    def harvest_ready(self) -> int:
        harvested = 0
        while self.pending_events:
            row, start_ev, end_ev = self.pending_events[0]
            if not end_ev.query():
                break
            self.pending_events.popleft()
            gpu_ms = float(start_ev.elapsed_time(end_ev))
            row["gpu_forward_ms"] = gpu_ms
            row["iter_latency"] = gpu_ms / 1000.0
            self.schedule_batches.append(row)
            self.event_pool.release(start_ev, end_ev)
            self.events_harvested_async += 1
            harvested += 1
        return harvested

    def drain_all_on_stop(self) -> int:
        drained = 0
        while self.pending_events:
            row, start_ev, end_ev = self.pending_events.popleft()
            end_ev.synchronize()
            gpu_ms = float(start_ev.elapsed_time(end_ev))
            row["gpu_forward_ms"] = gpu_ms
            row["iter_latency"] = gpu_ms / 1000.0
            self.schedule_batches.append(row)
            self.event_pool.release(start_ev, end_ev)
            self.events_drained_on_stop += 1
            drained += 1
        return drained

    def stats_payload(self) -> dict[str, Any]:
        return {
            "collector_mode": self.mode,
            "enable_overlap": self.enable_overlap,
            "sync_calls_during_run": self.sync_calls_during_run,
            "dropped_events": self.dropped_events,
            "events_recorded": self.events_recorded,
            "events_harvested_async": self.events_harvested_async,
            "events_drained_on_stop": self.events_drained_on_stop,
            "event_pool_warmed_pairs": self.event_pool.warmed_pairs,
            "event_pool_extra_allocations": self.event_pool.extra_allocations,
            "total_batches": len(self.schedule_batches),
            "total_requests": len(self.requests),
        }

    def stop_and_export(self) -> list[Path]:
        if not self.active:
            raise RuntimeError("baseline collection is not active")
        if self.mode == "cuda_event":
            self.harvest_ready()
            self.drain_all_on_stop()
        output_dir = os.getenv(COLLECTION_OUTPUT_DIR_ENV)
        if not output_dir:
            raise RuntimeError(
                f"{COLLECTION_OUTPUT_DIR_ENV} is required for baseline collection"
            )
        root = Path(output_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        prefix = _rank_prefix()
        stats = self.stats_payload()
        exports = {
            "request": (_normalized_request(r) for r in self.requests.values()),
            "raw_request": (asdict(r) for r in self.requests.values()),
            "schedule_batch": iter(self.schedule_batches),
        }
        paths: list[Path] = []
        try:
            for kind, rows in exports.items():
                path = root / f"{prefix}.{kind}.jsonl"
                with path.open("x", encoding="utf-8") as output:
                    paths.append(path)
                    for row in rows:
                        output.write(json.dumps(row) + "\n")
            stats_path = root / f"{prefix}.collector_stats.json"
            with stats_path.open("x", encoding="utf-8") as output:
                paths.append(stats_path)
                output.write(json.dumps(stats, indent=2) + "\n")
        except (OSError, TypeError, ValueError):
            for path in paths:
                try:
                    path.unlink()
                except OSError:
                    logger.warning(
                        "Failed to remove partial baseline file %s", path, exc_info=True
                    )
            raise

        self.active = False
        self.requests.clear()
        self.schedule_batches.clear()
        self.pending_events.clear()
        return paths


def _resolve_collector_mode() -> CollectorMode:
    raw = os.getenv(COLLECTION_MODE_ENV, "cuda_event").strip().lower()
    if raw not in ("cuda_event", "sync", "metadata_only"):
        raise ValueError(f"Unsupported collector mode: {raw}")
    return raw


ASYNC_STATE = AsyncCollectionState()


def _record_received_requests(recv_reqs: Iterable[Any]) -> None:
    if not ASYNC_STATE.active:
        return
    from sglang.srt.managers.utils import is_health_check_generate_req

    recv_time = time.time()
    for req in _iter_received_requests(recv_reqs):
        if not hasattr(req, "sampling_params") or not getattr(req, "rid", None):
            continue
        if is_health_check_generate_req(req):
            continue
        record = ASYNC_STATE.get_request(str(req.rid))
        record.queue_start = recv_time
        params = _custom_params(req.sampling_params)
        record.server_created_time = params.get("server_created_time")
        record.client_created_time = params.get("client_created_time")
        record.created_time = next(
            value
            for value in (
                record.client_created_time,
                record.server_created_time,
                recv_time,
            )
            if value is not None
        )
        record.last_event_time = record.server_created_time or recv_time
        record.input_ids = list(getattr(req, "input_ids", None) or [])
        record.input_length = len(record.input_ids)


def _safe_batch_request_lengths(batch: Any) -> list[tuple[int, int]]:
    if not batch.reqs:
        return []
    if batch.forward_mode.is_decode():
        seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
        if seq_lens_cpu is not None:
            lengths = [(1, max(int(length) - 1, 0)) for length in seq_lens_cpu.tolist()]
        else:
            lengths = [
                (1, max(len(req.origin_input_ids) + len(req.output_ids) - 1, 0))
                for req in batch.reqs
            ]
    else:
        lengths = list(zip(batch.extend_lens, batch.prefix_lens, strict=True))
    if len(lengths) != len(batch.reqs):
        raise ValueError("ScheduleBatch length vectors and reqs must have equal size")
    return lengths


def _synchronize_device() -> None:
    from sglang.srt.platforms import current_platform

    current_platform.synchronize()


def _current_cuda_stream() -> Any | None:
    import torch

    if torch.cuda.is_available():
        return torch.cuda.current_stream()
    return None


def _handle_profile_request(recv_req: Any) -> Any:
    try:
        if recv_req.req_type.name == "START_PROFILE":
            ASYNC_STATE.mode = _resolve_collector_mode()
            stream = _current_cuda_stream() if ASYNC_STATE.mode == "cuda_event" else None
            ASYNC_STATE.start(stream=stream)
            return _profile_output(f"Baseline collection started ({ASYNC_STATE.mode})")
        paths = ASYNC_STATE.stop_and_export()
        return _profile_output(
            "Baseline collection exported: " + ", ".join(path.name for path in paths)
        )
    except (RuntimeError, OSError, TypeError, ValueError) as exc:
        return _profile_output(str(exc), success=False)


def _wrap_model_worker_once(scheduler: Any) -> None:
    worker = getattr(scheduler, "model_worker", None)
    if worker is None or getattr(worker, "_kvsim_async_wrapped", False):
        return
    original_forward = worker.forward_batch_generation

    @wraps(original_forward)
    def wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        ctx = ASYNC_STATE.active_step_ctx
        if ctx is None or ASYNC_STATE.mode != "cuda_event":
            return original_forward(*args, **kwargs)
        import torch

        stream = torch.cuda.current_stream()
        start_ev, end_ev = ASYNC_STATE.event_pool.acquire()
        start_ev.record(stream)
        try:
            out = original_forward(*args, **kwargs)
        except BaseException:
            ASYNC_STATE.event_pool.release(start_ev, end_ev)
            raise
        end_ev.record(stream)
        ctx["events"].append((start_ev, end_ev))
        ctx["is_cuda_graph"] = bool(getattr(out, "can_run_cuda_graph", False))
        return out

    worker.forward_batch_generation = wrapped_forward
    worker._kvsim_async_wrapped = True


class AsyncSchedulerCollectionHook(BaseHook):
    HOOK_CLASS_NAME = "Scheduler"
    HOOK_MODULE_NAME = "sglang.srt.managers.scheduler"

    @classmethod
    def hook(cls, target: Any) -> None:
        from sglang.srt.managers.utils import is_health_check_generate_req
        from sglang.srt.runtime_context import get_parallel

        original_input = target.process_input_requests
        original_run = target.run_batch
        original_result = target.process_batch_result
        original_profiler = target.init_profiler

        @wraps(original_input)
        def process_input(
            self: Any, recv_reqs: list[Any], *args: Any, **kwargs: Any
        ) -> Any:
            _record_received_requests(recv_reqs)
            return original_input(self, recv_reqs, *args, **kwargs)

        @wraps(original_run)
        def run_batch(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
            if not ASYNC_STATE.active:
                return original_run(self, batch, *args, **kwargs)

            ASYNC_STATE.enable_overlap = bool(getattr(self, "enable_overlap", False))
            if ASYNC_STATE.mode == "cuda_event":
                _wrap_model_worker_once(self)
                ASYNC_STATE.harvest_ready()

            requests = tuple(batch.reqs or ())
            scheduled_time = time.time()
            for req in requests:
                record = ASYNC_STATE.requests.get(str(req.rid))
                if record is not None and record.queue_end == 0:
                    record.queue_end = scheduled_time
                    record.input_ids = list(req.origin_input_ids)
                    record.input_length = len(record.input_ids)
                    device = int(req.cached_tokens_device)
                    host = int(req.cached_tokens_host)
                    storage = int(req.cached_tokens_storage)
                    record.before_adder_device_hit_len = device
                    record.final_device_hit_len = device + host + storage
                    record.final_host_hit_len = host + storage
                    record.final_disk_hit_len = storage

            if any(is_health_check_generate_req(req) for req in requests):
                return original_run(self, batch, *args, **kwargs)

            lengths = _safe_batch_request_lengths(batch)
            row: dict[str, Any] = {
                "collector_mode": ASYNC_STATE.mode,
                "enable_overlap": ASYNC_STATE.enable_overlap,
                "forward_mode": int(batch.forward_mode),
                "prefill_count": _batch_prefill_count(batch, len(requests)),
                "request_infos": [
                    {
                        "rid": str(req.rid),
                        "extend_input_len": extend,
                        "prefix_indices_len": past,
                        "output_ids_len": len(req.output_ids),
                    }
                    for req, (extend, past) in zip(requests, lengths, strict=True)
                ],
            }

            parallel = get_parallel()
            if parallel.attn_dp_enabled:
                row.update(
                    step_id=batch.forward_iter,
                    attn_dp_rank=parallel.attn_dp_rank,
                    attn_dp_size=parallel.attn_dp_size,
                )
            if parallel.pp_size > 1:
                row.update(pp_rank=parallel.pp_rank, pp_size=parallel.pp_size)

            mode = ASYNC_STATE.mode
            if mode == "sync":
                _synchronize_device()
                ASYNC_STATE.sync_calls_during_run += 1
                start = time.perf_counter()
                result = original_run(self, batch, *args, **kwargs)
                _synchronize_device()
                ASYNC_STATE.sync_calls_during_run += 1
                end = time.perf_counter()
                row.update(
                    is_cuda_graph=bool(getattr(result, "can_run_cuda_graph", False)),
                    start_timestamp=start,
                    end_timestamp=end,
                    iter_latency=end - start,
                )
                ASYNC_STATE.schedule_batches.append(row)
                return result

            if mode == "metadata_only":
                start = time.perf_counter()
                result = original_run(self, batch, *args, **kwargs)
                end = time.perf_counter()
                row.update(
                    is_cuda_graph=bool(getattr(result, "can_run_cuda_graph", False)),
                    start_timestamp=start,
                    end_timestamp=end,
                    cpu_dispatch_ms=(end - start) * 1000.0,
                )
                ASYNC_STATE.schedule_batches.append(row)
                return result

            step_ctx: dict[str, Any] = {"events": [], "is_cuda_graph": False}
            ASYNC_STATE.active_step_ctx = step_ctx
            start = time.perf_counter()
            try:
                result = original_run(self, batch, *args, **kwargs)
            finally:
                end = time.perf_counter()
                ASYNC_STATE.active_step_ctx = None

            events = step_ctx["events"]
            row.update(
                is_cuda_graph=bool(
                    step_ctx["is_cuda_graph"] or getattr(result, "can_run_cuda_graph", False)
                ),
                start_timestamp=start,
                end_timestamp=end,
                cpu_dispatch_ms=(end - start) * 1000.0,
            )
            if not events:
                ASYNC_STATE.dropped_events += 1
                return result
            start_ev = events[0][0]
            end_ev = events[-1][1]
            for idx in range(1, len(events)):
                ASYNC_STATE.event_pool.release(events[idx][0], events[idx - 1][1])
            ASYNC_STATE.enqueue_event_batch(row, start_ev, end_ev)
            return result

        @wraps(original_result)
        def process_result(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
            if not ASYNC_STATE.active:
                return original_result(self, batch, *args, **kwargs)
            requests = [(req, len(req.output_ids)) for req in (batch.reqs or ())]
            result = original_result(self, batch, *args, **kwargs)
            event_time = time.time()
            for req, previous_length in requests:
                record = ASYNC_STATE.requests.get(str(req.rid))
                if record is None:
                    continue
                record.output_length = len(req.output_ids)
                if record.output_length > previous_length:
                    record.gen_token_latencies.append(
                        max(event_time - record.last_event_time, 0.0)
                    )
                    record.last_event_time = event_time
                if req.finished():
                    record.output_ids = list(req.output_ids)
                    record.completed = True
            return result

        @wraps(original_profiler)
        def init_profiler(self: Any, *args: Any, **kwargs: Any) -> Any:
            result = original_profiler(self, *args, **kwargs)
            self.profiler_manager._profile = _handle_profile_request
            return result

        target.process_input_requests = process_input
        target.run_batch = run_batch
        target.process_batch_result = process_result
        target.init_profiler = init_profiler


_ASYNC_SCHEDULER_HOOKS_INSTALLED = False


def install_async_scheduler_collection_hooks() -> None:
    global _ASYNC_SCHEDULER_HOOKS_INSTALLED
    if not _ASYNC_SCHEDULER_HOOKS_INSTALLED:
        install_class_hooks(AsyncSchedulerCollectionHook)
        _ASYNC_SCHEDULER_HOOKS_INSTALLED = True


def run_async_collection_scheduler_process(*args: Any, **kwargs: Any) -> Any:
    install_async_scheduler_collection_hooks()
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process

    if not is_class_hook_matched(AsyncSchedulerCollectionHook):
        AsyncSchedulerCollectionHook.hook(Scheduler)
    return run_scheduler_process(*args, **kwargs)


def _prepare_output_dir(parser: argparse.ArgumentParser, value: str) -> Path:
    output_dir = Path(value).expanduser().resolve()
    if output_dir.exists() and not output_dir.is_dir():
        parser.error(f"baseline collection output path is not a directory: {output_dir}")
    if output_dir.is_dir() and any(output_dir.iterdir()):
        parser.error(f"baseline collection output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ[COLLECTION_OUTPUT_DIR_ENV] = str(output_dir)
    return output_dir


def main(argv: list[str] | None = None) -> None:
    install_frontend_collection_hooks()
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils import kill_process_tree

    validate_collection_hook(TokenizerManagerCollectionHook)

    parser = argparse.ArgumentParser()
    collection = parser.add_argument_group("baseline collection")
    collection.add_argument(
        "--collection-output-dir",
        default=os.getenv(COLLECTION_OUTPUT_DIR_ENV),
        required=os.getenv(COLLECTION_OUTPUT_DIR_ENV) is None,
    )
    collection.add_argument(
        "--collector-mode",
        choices=["cuda_event", "sync", "metadata_only"],
        default=os.getenv(COLLECTION_MODE_ENV, "cuda_event"),
    )
    ServerArgs.add_cli_args(parser.add_argument_group("sglang"))

    raw_args = parser.parse_args(argv)
    output_dir = _prepare_output_dir(parser, raw_args.collection_output_dir)
    os.environ[COLLECTION_MODE_ENV] = raw_args.collector_mode
    server_args = ServerArgs.from_cli_args(raw_args)
    if raw_args.collector_mode == "sync" and not server_args.disable_overlap_schedule:
        parser.error(
            "--disable-overlap-schedule is required for --collector-mode=sync"
        )

    print(
        f"kvsim async collector ({raw_args.collector_mode}, "
        f"overlap={not server_args.disable_overlap_schedule}): {output_dir}",
        flush=True,
    )
    try:
        launch_server(
            server_args,
            run_scheduler_process_func=run_async_collection_scheduler_process,
        )
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
