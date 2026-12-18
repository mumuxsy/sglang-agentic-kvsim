from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Any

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
class DivergenceRootCause:
    category: str
    severity: str
    summary: str
    recommended_action: str
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MissAttributionSummary:
    page_size: int
    total_prompt_tokens: int
    device_hit_tokens: int
    host_recovered_tokens: int
    storage_recovered_tokens: int
    compulsory_miss_tokens: int
    capacity_miss_tokens: int
    cross_session_bonus_tokens: int
    device_hit_rate: float
    host_recovered_rate: float
    compulsory_miss_rate: float
    capacity_miss_rate: float
    effective_hit_rate: float
    theoretical_same_session_ceiling: float
    recoverable_gap_captured_ratio: float
    lcp_coverage_ratio: float = 1.0
    attribution_note: str = "Estimated from adjacent same-session prefix LCP; hybrid checkpoint misses may also appear in capacity_miss_tokens."

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    root_cause: DivergenceRootCause | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    report = DivergenceReport(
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
    return DivergenceReport(
        **{
            **{k: getattr(report, k) for k in report.__dataclass_fields__ if k != "root_cause"},
            "root_cause": classify_divergence_root_cause(report),
        }
    )


def classify_divergence_root_cause(
    report: DivergenceReport,
    *,
    cliff_swing_pp: float | None = None,
) -> DivergenceRootCause:
    if (
        report.input_mismatch_turn_ids
        or report.missing_on_server
        or report.missing_on_sim
        or report.failed_turn_ids
    ):
        return DivergenceRootCause(
            category="INPUT_OR_CONTRACT_MISMATCH",
            severity="high",
            summary=(
                "Server and simulator runs differ in turn membership, input SHA-256, "
                "prompt/output length, or failed requests."
            ),
            recommended_action=(
                "Verify identical dataset, tokenizer, output reconciliation mode, and server health "
                "before comparing hit rates."
            ),
            evidence={
                "input_mismatch_count": len(report.input_mismatch_turn_ids),
                "missing_on_server_count": len(report.missing_on_server),
                "missing_on_sim_count": len(report.missing_on_sim),
                "failed_turn_count": len(report.failed_turn_ids),
            },
        )

    if report.total_matched_turns == 0:
        return DivergenceRootCause(
            category="NO_VALID_TURNS",
            severity="high",
            summary="No matched valid turns were available for divergence analysis.",
            recommended_action="Check that both server and simulator record files contain matching succeeded turns.",
            evidence={"total_matched_turns": 0},
        )

    first = report.first_divergence
    if first is None:
        if report.request_level_abs_diff_pp > 0.0:
            return DivergenceRootCause(
                category="WITHIN_TOLERANCE",
                severity="low",
                summary=(
                    f"All {report.total_matched_turns} matched turns fell within the configured token tolerance, "
                    f"with residual request-level abs diff {report.request_level_abs_diff_pp:.4f} pp."
                ),
                recommended_action="Re-run with --tolerance 0 to inspect sub-tolerance per-turn deltas.",
                evidence={
                    "total_matched_turns": report.total_matched_turns,
                    "request_level_abs_diff_pp": report.request_level_abs_diff_pp,
                    "net_signed_diff_pp": report.net_signed_diff_pp,
                },
            )
        return DivergenceRootCause(
            category="EXACT_MATCH",
            severity="none",
            summary="Zero per-request cached_tokens divergence across all matched turns.",
            recommended_action="No calibration adjustment needed.",
            evidence={
                "total_matched_turns": report.total_matched_turns,
                "request_level_abs_diff_pp": report.request_level_abs_diff_pp,
            },
        )

    submit_skew_ms = abs(first.sim_submit_time_s - first.server_submit_time_s) * 1000.0
    abs_net_pp = abs(report.net_signed_diff_pp)
    severity = "low" if abs_net_pp < 0.3 else ("medium" if abs_net_pp < 1.0 else "high")
    evidence = {
        "first_turn_id": first.turn_id,
        "first_delta_tokens": first.delta_tokens,
        "submit_skew_ms": round(submit_skew_ms, 3),
        "completion_order_flipped": report.completion_order_flipped,
        "active_requests_delta": report.active_requests_delta,
        "free_tokens_at_admit": first.free_tokens,
        "evicted_tokens_before_admit": first.evicted_tokens_before_admit,
        "request_level_abs_diff_pp": report.request_level_abs_diff_pp,
        "net_signed_diff_pp": report.net_signed_diff_pp,
        "cancellation_gap_pp": report.cancellation_gap_pp,
        "divergent_turn_count": report.divergent_turn_count,
        "cliff_swing_pp": cliff_swing_pp,
    }

    is_cliff = (cliff_swing_pp is not None and cliff_swing_pp >= 1.0) or (
        first.evicted_tokens_before_admit > 0
        and first.free_tokens is not None
        and first.free_tokens <= 2048
        and abs(first.delta_tokens) >= 1024
        and abs_net_pp >= 0.5
    )
    if is_cliff:
        return DivergenceRootCause(
            category="CAPACITY_CLIFF_BOUNDARY",
            severity=severity,
            summary=(
                f"Small timing jitter near KV capacity saturation (free={first.free_tokens} tokens, "
                f"evicted={first.evicted_tokens_before_admit}) crossed a discrete whole-branch "
                f"eviction cliff at turn {first.turn_id} (delta={first.delta_tokens:+d} tokens)."
            ),
            recommended_action=(
                "Run `kvsim recommend --perturbation-scales 0.95 1.0 1.05` to quantify cliff swing "
                "and verify this capacity point on live GPU or provision extra headroom."
            ),
            evidence=evidence,
        )

    if (
        report.completion_order_flipped
        or report.active_requests_delta != 0
        or submit_skew_ms >= 50.0
    ):
        return DivergenceRootCause(
            category="TIMING_RACE_CONCURRENCY",
            severity=severity,
            summary=(
                f"Closed-loop step-time skew ({submit_skew_ms:.1f} ms) shifted concurrency or "
                f"completion order before turn {first.turn_id} "
                f"(active_delta={report.active_requests_delta:+d}, "
                f"order_flipped={report.completion_order_flipped})."
            ),
            recommended_action=(
                "Recalibrate step latency on the target GPU with `--collector-mode cuda_event` "
                "and verify matching chunked_prefill_size / overlap-schedule flags."
            ),
            evidence=evidence,
        )

    return DivergenceRootCause(
        category="EVICTION_TIE_OR_POLICY_ORDER",
        severity=severity,
        summary=(
            f"Turn {first.turn_id} diverged by {first.delta_tokens:+d} tokens without arrival skew "
            "or completion-order flip, pointing to tie-breaking, page alignment, or policy config."
        ),
        recommended_action=(
            "Check page_size, priority transmission (`--send-priority`), and policy config "
            "(SLRU protected_threshold / TLRU threshold & next_prompt_estimate)."
        ),
        evidence=evidence,
    )


def compute_miss_attribution(
    records: Sequence[RequestExecutionRecord],
    *,
    page_size: int = 16,
) -> MissAttributionSummary:
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    total_prompt = 0
    device_hits = 0
    host_hits = 0
    storage_hits = 0
    compulsory_miss = 0
    capacity_miss = 0
    cross_session_bonus = 0
    same_session_reusable = 0
    succeeded_count = 0
    lcp_present_count = 0
    for rec in records:
        if not rec.success:
            continue
        succeeded_count += 1
        if rec.prefix_lcp_with_prev_turn is not None:
            lcp_present_count += 1
        prompt = max(0, int(rec.prompt_tokens))
        total_prompt += prompt
        total_cached = min(prompt, max(0, int(rec.cached_tokens)))
        host_tok = min(total_cached, max(0, int(rec.cached_tokens_host or 0)))
        storage_tok = min(total_cached - host_tok, max(0, int(rec.cached_tokens_storage or 0)))
        dev_raw = rec.cached_tokens_device
        if dev_raw is None:
            dev_tok = max(0, total_cached - host_tok - storage_tok)
        else:
            dev_tok = min(total_cached - host_tok - storage_tok, max(0, int(dev_raw)))
        residual_cached = total_cached - dev_tok - host_tok - storage_tok
        if residual_cached > 0:
            dev_tok += residual_cached
        device_hits += dev_tok
        host_hits += host_tok
        storage_hits += storage_tok
        missed = prompt - total_cached
        raw_lcp = max(0, min(prompt, int(rec.prefix_lcp_with_prev_turn or 0)))
        aligned_lcp = (raw_lcp // page_size) * page_size if page_size > 1 else raw_lcp
        same_session_reusable += aligned_lcp
        cap_miss = min(missed, max(0, aligned_lcp - total_cached))
        comp_miss = missed - cap_miss
        capacity_miss += cap_miss
        compulsory_miss += comp_miss
        cross_session_bonus += max(0, total_cached - aligned_lcp)
    denom = float(total_prompt) if total_prompt > 0 else 1.0
    effective_hits = device_hits + host_hits + storage_hits
    recoverable_captured = (
        effective_hits / float(same_session_reusable) if same_session_reusable > 0 else 0.0
    )
    lcp_cov = lcp_present_count / float(succeeded_count) if succeeded_count > 0 else 0.0
    note = (
        "Estimated from adjacent same-session prefix LCP; hybrid checkpoint misses may also appear in capacity_miss_tokens."
        if lcp_cov > 0.0 or succeeded_count <= 1
        else "prefix_lcp_with_prev_turn missing on all turns; all misses fall into compulsory_miss_tokens."
    )
    return MissAttributionSummary(
        page_size=page_size,
        total_prompt_tokens=total_prompt,
        device_hit_tokens=device_hits,
        host_recovered_tokens=host_hits,
        storage_recovered_tokens=storage_hits,
        compulsory_miss_tokens=compulsory_miss,
        capacity_miss_tokens=capacity_miss,
        cross_session_bonus_tokens=cross_session_bonus,
        device_hit_rate=round(device_hits / denom, 6),
        host_recovered_rate=round((host_hits + storage_hits) / denom, 6),
        compulsory_miss_rate=round(compulsory_miss / denom, 6),
        capacity_miss_rate=round(capacity_miss / denom, 6),
        effective_hit_rate=round(effective_hits / denom, 6),
        theoretical_same_session_ceiling=round(same_session_reusable / denom, 6),
        recoverable_gap_captured_ratio=round(min(1.0, recoverable_captured), 6),
        lcp_coverage_ratio=round(lcp_cov, 6),
        attribution_note=note,
    )
