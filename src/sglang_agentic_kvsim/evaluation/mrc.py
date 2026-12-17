from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

from sglang_agentic_kvsim.replay import RequestExecutionRecord, RunSummary, summarize_requests
from sglang_agentic_kvsim.trace import (
    AgenticSession,
    AgenticTraceDataset,
    DeterministicBlockTokenCodec,
    longest_common_prefix_len,
    token_ids_sha256,
)


@dataclass(frozen=True)
class MrcCapacityPoint:
    max_total_tokens: int
    page_capacity: int
    hit_rate: float
    total_prompt_tokens: int
    cached_tokens: int


@dataclass(frozen=True)
class ShardsMrcResult:
    sampling_rate: float
    sample_threshold: int
    sampled_requests: int
    total_requests: int
    points: list[MrcCapacityPoint]


class _FenwickTree:
    def __init__(self, size: int) -> None:
        self._n = size
        self._tree = [0] * (size + 1)

    def add(self, idx: int, delta: int) -> None:
        i = idx + 1
        while i <= self._n:
            self._tree[i] += delta
            i += i & -i

    def prefix_sum(self, idx: int) -> int:
        if idx < 0:
            return 0
        s = 0
        i = idx + 1
        while i > 0:
            s += self._tree[i]
            i -= i & -i
        return s

    def range_sum(self, left: int, right: int) -> int:
        if right < left:
            return 0
        return self.prefix_sum(right) - self.prefix_sum(left - 1)


def _page_keys_for_tokens(tokens: Sequence[int], page_size: int) -> list[bytes]:
    prefix = hashlib.sha256()
    keys: list[bytes] = []
    for end in range(page_size, len(tokens) + 1, page_size):
        prefix.update(struct.pack(f"<{page_size}I", *tokens[end - page_size : end]))
        keys.append(prefix.digest())
    return keys


def _ordered_session_turns(
    dataset: AgenticTraceDataset,
    turn_order: Sequence[str] | None = None,
) -> list[tuple[AgenticSession, int]]:
    if turn_order is None:
        out: list[tuple[AgenticSession, int]] = []
        for session in sorted(dataset.sessions, key=lambda s: s.arrival_time_s):
            for idx in range(len(session.turns)):
                out.append((session, idx))
        return out
    lookup = {
        turn.turn_id: (session, idx)
        for session in dataset.sessions
        for idx, turn in enumerate(session.turns)
    }
    return [lookup[tid] for tid in turn_order if tid in lookup]


def _shards_hash_u32(key: bytes) -> int:
    return int.from_bytes(key[:4], "little")


def compute_exact_lru_mrc(
    dataset: AgenticTraceDataset,
    capacities: Sequence[int],
    *,
    page_size: int = 16,
    turn_order: Sequence[str] | None = None,
) -> list[MrcCapacityPoint]:
    if page_size <= 0 or not capacities or any(c <= 0 for c in capacities):
        raise ValueError("page_size and all capacities must be positive")
    codec = DeterministicBlockTokenCodec.from_metadata(dataset.metadata)
    ordered = _ordered_session_turns(dataset, turn_order)
    sorted_caps = sorted(capacities)
    page_caps = [c // page_size for c in sorted_caps]
    num_caps = len(page_caps)

    access_stream: list[tuple[int, bool, bytes]] = []
    total_prompt = 0
    for req_idx, (session, turn_idx) in enumerate(ordered):
        turn = session.turns[turn_idx]
        prompt = codec.materialize_turn_input_ids(session, turn)
        output = turn.recorded_output_token_ids
        if output is None:
            output = codec.synthesize_non_colliding_output_ids(turn.turn_id, turn.output_len)
        total_prompt += len(prompt)
        prompt_pages = len(prompt) // page_size
        keys = _page_keys_for_tokens(prompt + output, page_size)
        for page_idx, key in enumerate(keys):
            access_stream.append((req_idx, page_idx < prompt_pages, key))

    ft = _FenwickTree(max(len(access_stream), 1))
    last_pos: dict[bytes, int] = {}
    cached_by_cap = [0] * num_caps
    req_prefix_alive = [True] * num_caps
    prev_req = -1

    for pos, (req_idx, is_prompt, key) in enumerate(access_stream):
        if req_idx != prev_req:
            req_prefix_alive = [True] * num_caps
            prev_req = req_idx
        prev = last_pos.get(key)
        if prev is None:
            reuse_dist = None
        else:
            reuse_dist = ft.range_sum(prev + 1, pos - 1) + 1
            ft.add(prev, -1)
        last_pos[key] = pos
        ft.add(pos, 1)
        if is_prompt:
            for ci in range(num_caps):
                if req_prefix_alive[ci] and reuse_dist is not None and reuse_dist <= page_caps[ci]:
                    cached_by_cap[ci] += page_size
                else:
                    req_prefix_alive[ci] = False

    return [
        MrcCapacityPoint(
            max_total_tokens=cap,
            page_capacity=pcap,
            hit_rate=cached_by_cap[i] / total_prompt if total_prompt else 0.0,
            total_prompt_tokens=total_prompt,
            cached_tokens=cached_by_cap[i],
        )
        for i, (cap, pcap) in enumerate(zip(sorted_caps, page_caps, strict=True))
    ]


def compute_shards_mrc(
    dataset: AgenticTraceDataset,
    capacities: Sequence[int],
    *,
    page_size: int = 16,
    sampling_rate: float = 0.1,
    turn_order: Sequence[str] | None = None,
) -> ShardsMrcResult:
    if not 0.0 < sampling_rate <= 1.0:
        raise ValueError("sampling_rate must be in (0, 1]")
    if page_size <= 0 or not capacities or any(c <= 0 for c in capacities):
        raise ValueError("page_size and all capacities must be positive")
    threshold = int(sampling_rate * (1 << 32))
    codec = DeterministicBlockTokenCodec.from_metadata(dataset.metadata)
    ordered = _ordered_session_turns(dataset, turn_order)
    sorted_caps = sorted(capacities)
    page_caps = [c // page_size for c in sorted_caps]
    num_caps = len(page_caps)

    sampled_events: list[tuple[bool, bytes]] = []
    total_prompt = 0
    total_prompt_aligned = 0
    sampled_prompt_pages = 0
    sampled_reqs = 0
    for session, turn_idx in ordered:
        turn = session.turns[turn_idx]
        prompt = codec.materialize_turn_input_ids(session, turn)
        output = turn.recorded_output_token_ids
        if output is None:
            output = codec.synthesize_non_colliding_output_ids(turn.turn_id, turn.output_len)
        total_prompt += len(prompt)
        prompt_pages = len(prompt) // page_size
        total_prompt_aligned += prompt_pages * page_size
        keys = _page_keys_for_tokens(prompt + output, page_size)
        req_hit_any = False
        for page_idx, key in enumerate(keys):
            if _shards_hash_u32(key) < threshold:
                is_p = page_idx < prompt_pages
                sampled_events.append((is_p, key))
                if is_p:
                    sampled_prompt_pages += 1
                    req_hit_any = True
        if req_hit_any:
            sampled_reqs += 1

    ft = _FenwickTree(max(len(sampled_events), 1))
    last_pos: dict[bytes, int] = {}
    hits_by_cap = [0] * num_caps
    for pos, (is_prompt, key) in enumerate(sampled_events):
        prev = last_pos.get(key)
        if prev is None:
            est_dist = None
        else:
            sampled_dist = ft.range_sum(prev + 1, pos - 1) + 1
            est_dist = sampled_dist / sampling_rate
            ft.add(prev, -1)
        last_pos[key] = pos
        ft.add(pos, 1)
        if is_prompt and est_dist is not None:
            for ci in range(num_caps):
                if est_dist <= page_caps[ci]:
                    hits_by_cap[ci] += 1

    points = []
    for i, (cap, pcap) in enumerate(zip(sorted_caps, page_caps, strict=True)):
        page_hit_ratio = hits_by_cap[i] / sampled_prompt_pages if sampled_prompt_pages else 0.0
        est_cached = page_hit_ratio * total_prompt_aligned
        points.append(
            MrcCapacityPoint(
                max_total_tokens=cap,
                page_capacity=pcap,
                hit_rate=est_cached / total_prompt if total_prompt else 0.0,
                total_prompt_tokens=total_prompt,
                cached_tokens=round(est_cached),
            )
        )
    return ShardsMrcResult(
        sampling_rate=sampling_rate,
        sample_threshold=threshold,
        sampled_requests=sampled_reqs,
        total_requests=len(ordered),
        points=points,
    )


def run_ordered_serial_lru_baseline(
    dataset: AgenticTraceDataset,
    *,
    max_total_tokens: int,
    page_size: int = 16,
    turn_order: Sequence[str],
) -> tuple[list[RequestExecutionRecord], RunSummary]:
    if page_size <= 0 or max_total_tokens <= 0:
        raise ValueError("Page size and capacity must be positive")
    capacity = max_total_tokens // page_size
    pages: OrderedDict[bytes, None] = OrderedDict()
    codec = DeterministicBlockTokenCodec.from_metadata(dataset.metadata)
    ordered = _ordered_session_turns(dataset, turn_order)
    prev_by_session: dict[str, list[int]] = {}
    records: list[RequestExecutionRecord] = []
    for step_idx, (session, turn_idx) in enumerate(ordered):
        turn = session.turns[turn_idx]
        prompt = codec.materialize_turn_input_ids(session, turn)
        output = turn.recorded_output_token_ids
        if output is None:
            output = codec.synthesize_non_colliding_output_ids(turn.turn_id, turn.output_len)
        tokens = prompt + output
        keys = _page_keys_for_tokens(tokens, page_size)
        prompt_pages = len(prompt) // page_size
        cached = 0
        prefix_alive = True
        for page_idx, key in enumerate(keys):
            if key in pages:
                if page_idx < prompt_pages and prefix_alive:
                    cached += page_size
                pages.move_to_end(key)
            else:
                if page_idx < prompt_pages:
                    prefix_alive = False
                pages[key] = None
                if len(pages) > capacity:
                    pages.popitem(last=False)
        previous = prev_by_session.get(session.session_id)
        prev_by_session[session.session_id] = prompt
        records.append(
            RequestExecutionRecord(
                request_id=turn.turn_id,
                session_id=session.session_id,
                trace_id=session.trace_id,
                turn_id=turn.turn_id,
                turn_index=turn.turn_index,
                role=session.role,
                priority=turn.priority if turn.priority is not None else session.priority,
                submit_time_s=float(step_idx),
                finish_time_s=float(step_idx + 1),
                e2e_latency_s=1.0,
                expected_input_len=turn.input_len,
                expected_output_len=turn.output_len,
                prompt_tokens=len(prompt),
                completion_tokens=len(output),
                cached_tokens=cached,
                input_sha256=token_ids_sha256(prompt),
                output_sha256=token_ids_sha256(output),
                prefix_lcp_with_prev_turn=longest_common_prefix_len(previous, prompt)
                if previous is not None
                else None,
            )
        )
    return records, RunSummary(
        runner_kind="ordered_serial_lru",
        dataset_name=dataset.metadata.dataset_name,
        policy="lru",
        max_total_tokens=max_total_tokens,
        page_size=page_size,
        duration_s=float(len(records)),
        wall_time_s=0.0,
        **summarize_requests(records),
    )
