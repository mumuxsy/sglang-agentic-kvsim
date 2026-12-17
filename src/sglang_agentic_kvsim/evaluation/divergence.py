from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from sglang_agentic_kvsim.replay import RequestExecutionRecord


@dataclass(frozen=True)
class DivergencePoint:
    turn_id: str
    server_cached_tokens: int
    sim_cached_tokens: int
    delta_tokens: int
    server_submit_time_s: float
    sim_submit_time_s: float
    evictable_size: int | None
    protected_size: int | None
    free_tokens: int | None
    evicted_tokens_before_admit: int


@dataclass(frozen=True)
class DivergenceReport:
    first_divergence: DivergencePoint | None
    top_errors: list[DivergencePoint]
    input_mismatch_turn_ids: list[str]
    missing_on_server: list[str]
    missing_on_sim: list[str]
    failed_turn_ids: list[str]
    server_completion_order: list[str]
    sim_completion_order: list[str]
    completion_order_flipped: bool
    server_active_requests: int
    sim_active_requests: int
    active_requests_delta: int
    request_level_abs_diff_pp: float = 0.0
    net_signed_diff_pp: float = 0.0
    cancellation_gap_pp: float = 0.0
    divergent_turn_count: int = 0
    total_matched_turns: int = 0


def _index(records: Sequence[RequestExecutionRecord]) -> dict[str, RequestExecutionRecord]:
    index = {r.turn_id: r for r in records}
    if len(index) != len(records):
        raise ValueError("Duplicate turn_id in execution records")
    return index


def _state_before(
    records: Sequence[RequestExecutionRecord], target: RequestExecutionRecord
) -> tuple[list[str], int]:
    completed = []
    active = 0
    for record in records:
        if record.turn_id == target.turn_id or record.submit_time_s > target.submit_time_s:
            continue
        if record.finish_time_s <= target.submit_time_s:
            completed.append(record)
        elif record.submit_time_s < target.submit_time_s:
            active += 1
    return [r.turn_id for r in sorted(completed, key=lambda r: r.finish_time_s)], active


def locate_first_divergence(
    server_records: Sequence[RequestExecutionRecord],
    sim_records: Sequence[RequestExecutionRecord],
    *,
    token_tolerance: int = 0,
    top_k: int = 10,
) -> DivergenceReport:
    if token_tolerance < 0 or top_k < 0:
        raise ValueError("token_tolerance and top_k must be nonnegative")
    server = _index(server_records)
    sim = _index(sim_records)
    mismatches = []
    errors = []
    matched_prompt_tokens = 0
    sum_abs_delta_tokens = 0
    sum_signed_delta_tokens = 0
    total_matched = 0
    failed = {
        r.turn_id for records in (server_records, sim_records) for r in records if not r.success
    }
    for actual in sorted(server_records, key=lambda r: r.submit_time_s):
        key = actual.turn_id
        if key not in sim or key in failed:
            continue
        predicted = sim[key]
        if (
            actual.input_sha256 != predicted.input_sha256
            or actual.prompt_tokens != predicted.prompt_tokens
            or actual.completion_tokens != predicted.completion_tokens
        ):
            mismatches.append(key)
            continue
        total_matched += 1
        matched_prompt_tokens += actual.prompt_tokens
        delta = predicted.cached_tokens - actual.cached_tokens
        sum_abs_delta_tokens += abs(delta)
        sum_signed_delta_tokens += delta
        if abs(delta) > token_tolerance:
            errors.append(
                DivergencePoint(
                    key,
                    actual.cached_tokens,
                    predicted.cached_tokens,
                    delta,
                    actual.submit_time_s,
                    predicted.submit_time_s,
                    predicted.evictable_size_at_admit,
                    predicted.protected_size_at_admit,
                    predicted.free_tokens_at_admit,
                    predicted.evicted_tokens_before_admit,
                )
            )
    first = errors[0] if errors else None
    server_order, sim_order = [], []
    server_active = sim_active = 0
    if first:
        server_order, server_active = _state_before(server_records, server[first.turn_id])
        sim_order, sim_active = _state_before(sim_records, sim[first.turn_id])
    common = set(server_order).intersection(sim_order)
    completion_times = sorted((server[k].finish_time_s, sim[k].finish_time_s) for k in common)
    flipped = any(left[1] > right[1] for left, right in pairwise(completion_times))
    req_abs_pp = (
        100.0 * sum_abs_delta_tokens / matched_prompt_tokens if matched_prompt_tokens > 0 else 0.0
    )
    net_signed_pp = (
        100.0 * sum_signed_delta_tokens / matched_prompt_tokens
        if matched_prompt_tokens > 0
        else 0.0
    )
    return DivergenceReport(
        first_divergence=first,
        top_errors=sorted(errors, key=lambda p: abs(p.delta_tokens), reverse=True)[:top_k],
        input_mismatch_turn_ids=mismatches,
        missing_on_server=sorted(sim.keys() - server.keys()),
        missing_on_sim=sorted(server.keys() - sim.keys()),
        failed_turn_ids=sorted(failed),
        server_completion_order=server_order,
        sim_completion_order=sim_order,
        completion_order_flipped=flipped,
        server_active_requests=server_active,
        sim_active_requests=sim_active,
        active_requests_delta=sim_active - server_active,
        request_level_abs_diff_pp=round(req_abs_pp, 6),
        net_signed_diff_pp=round(net_signed_pp, 6),
        cancellation_gap_pp=round(max(0.0, req_abs_pp - abs(net_signed_pp)), 6),
        divergent_turn_count=len(errors),
        total_matched_turns=total_matched,
    )
