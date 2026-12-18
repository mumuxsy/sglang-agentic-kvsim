from __future__ import annotations

import asyncio
import hashlib
import heapq
import json
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

import aiohttp

from sglang_agentic_kvsim.trace import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    DeterministicBlockTokenCodec,
    longest_common_prefix_len,
    token_ids_sha256,
)

from .records import PrometheusSnapshot, RequestExecutionRecord, RunSummary
from .server_inspector import (
    compute_prometheus_delta_hit_rate,
    flush_server_cache,
    inspect_server_config,
    scrape_prometheus_snapshot,
)


@dataclass(frozen=True)
class ReplayConfig:
    base_url: str
    backend: Literal["sglang_generate", "openai_chat"] = "sglang_generate"
    flush_before_run: bool = True
    send_priority: bool = False
    use_recorded_assistant: bool = True
    request_timeout_s: float = 300.0
    max_concurrent_requests: int | None = None
    scrape_metrics: bool = True
    gauge_poll_interval_s: float | None = None
    temperature: float = 0.0
    record_output_token_ids: bool = False
    deterministic_dispatch: bool = True

    def __post_init__(self) -> None:
        if self.backend not in ("sglang_generate", "openai_chat"):
            raise ValueError(f"Unknown backend {self.backend}")
        for name in ("request_timeout_s", "max_concurrent_requests", "gauge_poll_interval_s"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")


def summarize_requests(records: Sequence[RequestExecutionRecord]) -> dict[str, int | float | None]:
    succeeded = [record for record in records if record.success]
    prompt = sum(record.prompt_tokens for record in succeeded)
    cached = sum(record.cached_tokens for record in succeeded)
    has_split = any(
        record.cached_tokens_device is not None or record.cached_tokens_host is not None
        for record in succeeded
    )
    cached_dev = (
        sum(
            record.cached_tokens_device
            if record.cached_tokens_device is not None
            else record.cached_tokens
            for record in succeeded
        )
        if has_split
        else None
    )
    cached_host = (
        sum(record.cached_tokens_host or 0 for record in succeeded) if has_split else None
    )
    return {
        "num_requests": len(records),
        "num_succeeded": len(succeeded),
        "num_failed": len(records) - len(succeeded),
        "total_prompt_tokens": prompt,
        "total_cached_tokens": cached,
        "total_cached_tokens_device": cached_dev,
        "total_cached_tokens_host": cached_host,
        "total_completion_tokens": sum(record.completion_tokens for record in succeeded),
        "token_weighted_hit_rate": cached / prompt if prompt else 0.0,
        "device_token_weighted_hit_rate": (
            cached_dev / prompt if cached_dev is not None and prompt else (0.0 if cached_dev is not None else None)
        ),
        "host_token_weighted_hit_rate": (
            cached_host / prompt if cached_host is not None and prompt else (0.0 if cached_host is not None else None)
        ),
    }


def _dependencies(dataset: AgenticTraceDataset) -> dict[str, list[str]]:
    last = {s.session_id: s.turns[-1].turn_id for s in dataset.sessions}
    dependencies = {}
    for session in dataset.sessions:
        previous = session.spawn_after_turn_id
        for turn in session.turns:
            parents = [last[sid] for sid in turn.wait_for_session_ids]
            if previous is not None:
                parents.append(previous)
            dependencies[turn.turn_id] = parents
            previous = turn.turn_id
    TopologicalSorter(dependencies).prepare()
    return dependencies


def _text_hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class ClosedLoopReplayer:
    def __init__(self, config: ReplayConfig):
        self.config = config

    async def run(
        self, dataset: AgenticTraceDataset, output_dir: Path | None = None
    ) -> tuple[list[RequestExecutionRecord], RunSummary]:
        cfg = self.config
        wall_start = time.perf_counter()
        dependencies = _dependencies(dataset)
        done = {key: asyncio.Event() for key in dependencies}
        codec = (
            DeterministicBlockTokenCodec.from_metadata(dataset.metadata)
            if cfg.backend == "sglang_generate"
            else None
        )
        limit = asyncio.Semaphore(cfg.max_concurrent_requests or len(dataset.sessions))
        records = []
        gauges = []
        metric_errors = []
        timeout = aiohttp.ClientTimeout(total=cfg.request_timeout_s)
        async with aiohttp.ClientSession(
            timeout=timeout, connector=aiohttp.TCPConnector(limit=0)
        ) as http:
            server = await inspect_server_config(http, cfg.base_url)
            if cfg.flush_before_run:
                await flush_server_cache(http, cfg.base_url)

            async def sample() -> PrometheusSnapshot | None:
                try:
                    snapshot = await scrape_prometheus_snapshot(http, cfg.base_url)
                except (aiohttp.ClientError, TimeoutError, UnicodeError) as exc:
                    metric_errors.append(f"{type(exc).__name__}: {exc}")
                    return None
                if snapshot.cache_hit_rate_gauge is not None:
                    gauges.append(snapshot.cache_hit_rate_gauge)
                return snapshot

            async def poll(interval: float) -> None:
                while True:
                    await asyncio.sleep(interval)
                    await sample()

            release_heap: list[tuple[float, int, int, asyncio.Event]] = []
            release_wake = asyncio.Event()
            finish_times: dict[str, float] = {}
            precomputed: dict[str, tuple[list[int], str, int | None]] = {}
            if codec is not None:
                for session in dataset.sessions:
                    prev_ids: list[int] | None = None
                    for turn in session.turns:
                        try:
                            ids = codec.materialize_turn_input_ids(session, turn)
                            sha = token_ids_sha256(ids)
                            lcp_val = (
                                longest_common_prefix_len(prev_ids, ids)
                                if prev_ids is not None
                                else None
                            )
                        except (ValueError, struct.error):
                            prev_ids = None
                            continue
                        precomputed[turn.turn_id] = (ids, sha, lcp_val)
                        prev_ids = ids

            async def release_coordinator() -> None:
                while True:
                    while release_heap:
                        ready_at, _, _, gate = release_heap[0]
                        now_rel = time.perf_counter() - start
                        if ready_at <= now_rel + 1e-4:
                            heapq.heappop(release_heap)
                            gate.set()
                            await asyncio.sleep(0)
                        else:
                            release_wake.clear()
                            try:
                                await asyncio.wait_for(
                                    release_wake.wait(), timeout=ready_at - now_rel
                                )
                            except TimeoutError:
                                pass
                    release_wake.clear()
                    await release_wake.wait()

            async def wait_ready(ready_at_s: float, session_idx: int, turn_idx: int) -> None:
                if not cfg.deterministic_dispatch:
                    delay = start + ready_at_s - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    return
                gate = asyncio.Event()
                heapq.heappush(release_heap, (ready_at_s, session_idx, turn_idx, gate))
                release_wake.set()
                await gate.wait()

            async def replay_session(session_idx: int, session: AgenticSession) -> None:
                history = []
                previous = None
                if session.spawn_after_turn_id is None:
                    base_ready = session.arrival_time_s
                else:
                    await done[session.spawn_after_turn_id].wait()
                    base_ready = (
                        finish_times.get(session.spawn_after_turn_id, time.perf_counter() - start)
                        + session.spawn_delay_s
                    )
                for turn in session.turns:
                    for parent in dependencies[turn.turn_id]:
                        await done[parent].wait()
                        parent_fin = finish_times.get(parent)
                        if parent_fin is not None and parent_fin > base_ready:
                            base_ready = parent_fin
                    if (turn.turn_index or turn.wait_for_session_ids) and turn.think_time_s > 0:
                        base_ready += turn.think_time_s
                    logical_ready = base_ready
                    await wait_ready(logical_ready, session_idx, turn.turn_index)
                    async with limit:
                        record = await self._request(
                            http,
                            session,
                            turn,
                            previous,
                            codec,
                            history,
                            server.model_path,
                            start,
                            logical_ready_time_s=logical_ready,
                            precomputed=precomputed.get(turn.turn_id),
                        )
                    previous = turn if record.input_sha256 else None
                    records.append(record)
                    finish_times[turn.turn_id] = record.finish_time_s
                    base_ready = record.finish_time_s
                    done[turn.turn_id].set()

            before = await sample() if cfg.scrape_metrics else None
            start = time.perf_counter()
            async with asyncio.TaskGroup() as group:
                polling = (
                    group.create_task(poll(cfg.gauge_poll_interval_s))
                    if cfg.scrape_metrics and cfg.gauge_poll_interval_s
                    else None
                )
                coordinator = (
                    group.create_task(release_coordinator())
                    if cfg.deterministic_dispatch
                    else None
                )
                async with asyncio.TaskGroup() as sessions:
                    for idx, session in enumerate(dataset.sessions):
                        sessions.create_task(replay_session(idx, session))
                if coordinator:
                    coordinator.cancel()
                if polling:
                    polling.cancel()
            duration = time.perf_counter() - start
            after = await sample() if cfg.scrape_metrics else None
        records.sort(key=lambda r: r.submit_time_s)
        summary = RunSummary(
            runner_kind="server",
            dataset_name=dataset.metadata.dataset_name,
            policy=server.radix_eviction_policy,
            policy_config=server.radix_eviction_policy_config,
            max_total_tokens=server.max_total_tokens,
            page_size=server.page_size,
            duration_s=duration,
            wall_time_s=time.perf_counter() - wall_start,
            server_config=server,
            prometheus_delta_hit_rate=compute_prometheus_delta_hit_rate(before, after)
            if before and after
            else None,
            gauge_mean_hit_rate=fmean(gauges) if gauges else None,
            extra={"backend": cfg.backend, "metric_errors": metric_errors},
            **summarize_requests(records),
        )
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / "records.jsonl").open("w", encoding="utf-8") as stream:
                for record in records:
                    stream.write(record.model_dump_json() + "\n")
            (output_dir / "summary.json").write_text(
                summary.model_dump_json(indent=2), encoding="utf-8"
            )
        return records, summary

    async def _request(
        self,
        http: aiohttp.ClientSession,
        session: AgenticSession,
        turn: AgenticTurn,
        previous: AgenticTurn | None,
        codec: DeterministicBlockTokenCodec | None,
        history: list[dict[str, str]],
        model_path: str,
        start: float,
        *,
        logical_ready_time_s: float | None = None,
        precomputed: tuple[list[int], str, int | None] | None = None,
    ) -> RequestExecutionRecord:
        cfg = self.config
        priority = turn.priority if turn.priority is not None else session.priority
        input_hash = ""
        lcp = None
        assistant = None
        submitted = time.perf_counter()
        try:
            payload: dict[str, Any]
            if codec is not None:
                if precomputed is not None:
                    ids, input_hash, lcp = precomputed
                else:
                    ids = codec.materialize_turn_input_ids(session, turn)
                    input_hash = token_ids_sha256(ids)
                    if previous is not None:
                        lcp = longest_common_prefix_len(
                            codec.materialize_turn_input_ids(session, previous), ids
                        )
                path = "/generate"
                payload = {
                    "input_ids": ids,
                    "sampling_params": {
                        "max_new_tokens": turn.output_len,
                        "ignore_eos": True,
                        "temperature": cfg.temperature,
                    },
                }
            else:
                if not turn.messages:
                    raise ValueError("Chat requests require messages")
                history.extend(turn.messages)
                input_hash = _text_hash(json.dumps(history, ensure_ascii=False, sort_keys=True))
                path = "/v1/chat/completions"
                payload = {
                    "model": turn.model or model_path,
                    "messages": history,
                    "max_tokens": turn.output_len,
                    "ignore_eos": True,
                    "temperature": cfg.temperature,
                }
            if cfg.send_priority:
                payload["priority"] = priority
            submitted = time.perf_counter()
            async with http.post(cfg.base_url.rstrip("/") + path, json=payload) as response:
                del payload
                response.raise_for_status()
                data = await response.json()
            if codec is not None:
                usage = data["meta_info"]
                cached = int(usage.get("cached_tokens", 0))
                details = usage.get("cached_tokens_details") or {}
                if details:
                    cached_dev = int(details.get("device", 0))
                    cached_host = int(details.get("host", 0))
                    cached_storage = int(details.get("storage", 0))
                else:
                    cached_dev = cached
                    cached_host = 0
                    cached_storage = 0
                output_ids = data.get("output_ids", usage.get("output_ids"))
                output_hash = token_ids_sha256(output_ids) if output_ids is not None else None
                recorded_ids = (
                    [int(t) for t in output_ids]
                    if cfg.record_output_token_ids and output_ids is not None
                    else None
                )
            else:
                usage = data["usage"]
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                cached_dev = None
                cached_host = None
                cached_storage = None
                assistant = data["choices"][0]["message"]["content"]
                output_hash = _text_hash(assistant)
                recorded_ids = None
            result = {
                "prompt_tokens": int(usage["prompt_tokens"]),
                "completion_tokens": int(usage["completion_tokens"]),
                "cached_tokens": cached,
                "cached_tokens_device": cached_dev,
                "cached_tokens_host": cached_host,
                "cached_tokens_storage": cached_storage,
                "output_sha256": output_hash,
                "output_token_ids": recorded_ids,
            }
        except (
            aiohttp.ClientError,
            OSError,
            ValueError,
            LookupError,
            TypeError,
            AttributeError,
            OverflowError,
            struct.error,
        ) as exc:
            result = {
                "success": False,
                "error": f"{type(exc).__name__}: {exc}",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
            }
        finished = time.perf_counter()
        if codec is None:
            next_turn = (
                session.turns[turn.turn_index + 1]
                if turn.turn_index + 1 < len(session.turns)
                else None
            )
            next_starts_with_assistant = bool(
                next_turn
                and next_turn.messages
                and next_turn.messages[0].get("role") == "assistant"
            )
            if not (cfg.use_recorded_assistant and next_starts_with_assistant):
                if cfg.use_recorded_assistant and turn.recorded_assistant_text is not None:
                    assistant = turn.recorded_assistant_text
                if assistant is not None:
                    history.append({"role": "assistant", "content": assistant})
        return RequestExecutionRecord(
            request_id=turn.turn_id,
            session_id=session.session_id,
            trace_id=session.trace_id,
            turn_id=turn.turn_id,
            turn_index=turn.turn_index,
            role=session.role,
            priority=priority,
            logical_ready_time_s=logical_ready_time_s,
            submit_time_s=submitted - start,
            finish_time_s=finished - start,
            e2e_latency_s=finished - submitted,
            expected_input_len=turn.input_len,
            expected_output_len=turn.output_len,
            input_sha256=input_hash,
            prefix_lcp_with_prev_turn=lcp,
            **result,
        )
