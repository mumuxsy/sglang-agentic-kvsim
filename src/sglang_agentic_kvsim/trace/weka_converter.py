from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal
from itertools import islice, pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sglang_agentic_kvsim.trace.loader import validate_local_scopes, validate_turn_dependencies
from sglang_agentic_kvsim.trace.schema import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    HashScope,
    SessionRole,
    TraceMetadata,
)
from sglang_agentic_kvsim.trace.token_codec import longest_common_prefix_len


@dataclass(frozen=True)
class WekaConversionOptions:
    dataset_name: str = "cc-traces-weka-062126-256k"
    source_dataset: str = "semianalysisai/cc-traces-weka-062126-256k"
    max_traces: int | None = None
    trace_offset: int = 0
    max_turns_per_session: int | None = None
    include_subagents: bool = True
    max_context_tokens: int | None = None
    context_overflow_policy: Literal["truncate_tail", "drop_turn", "drop_trace"] = "drop_turn"
    time_scale: float = 1.0
    max_think_time_s: float | None = 5.0
    min_output_tokens: int = 1
    max_output_tokens: int | None = None
    session_arrival_stagger_s: float = 0.5
    priority_mode: Literal["uniform", "role_based", "session_tiered"] = "uniform"
    priority_levels: tuple[int, ...] = (0, 1, 2)

    def __post_init__(self) -> None:
        if self.trace_offset < 0 or self.session_arrival_stagger_s < 0:
            raise ValueError("Trace offset and arrival stagger must be non-negative")
        for limit in (self.max_traces, self.max_turns_per_session):
            if limit is not None and limit < 1:
                raise ValueError("Trace and turn limits must be positive")
        if self.time_scale <= 0 or (
            self.max_think_time_s is not None and self.max_think_time_s < 0
        ):
            raise ValueError("Invalid time scale or think time limit")
        if self.min_output_tokens < 0 or (
            self.max_output_tokens is not None and self.max_output_tokens < self.min_output_tokens
        ):
            raise ValueError("Invalid output token limits")
        if (
            self.max_context_tokens is not None
            and self.max_context_tokens <= self.min_output_tokens
        ):
            raise ValueError("Context must leave room for at least one input token")
        if self.context_overflow_policy not in ("truncate_tail", "drop_turn", "drop_trace"):
            raise ValueError("Invalid context_overflow_policy")
        if not self.priority_levels or self.priority_mode not in (
            "uniform",
            "role_based",
            "session_tiered",
        ):
            raise ValueError("Invalid priority settings")

    def delay(self, seconds: float) -> float:
        scaled = max(0.0, seconds) * self.time_scale
        return scaled if self.max_think_time_s is None else min(scaled, self.max_think_time_s)

    def priority(self, trace_index: int, session_index: int) -> int:
        if self.priority_mode == "session_tiered":
            return self.priority_levels[(trace_index + session_index) % len(self.priority_levels)]
        if self.priority_mode == "role_based" and session_index == 0:
            return self.priority_levels[-1]
        return self.priority_levels[0]


class _DropTrace(Exception):
    pass


def _end_time(turn: AgenticTurn) -> float:
    return turn.original_timestamp_s + (turn.api_time_s or 0.0)


def _convert_turns(
    requests: list[dict[str, Any]],
    session_id: str,
    priority: int,
    block_size: int,
    options: WekaConversionOptions,
) -> list[AgenticTurn]:
    turns: list[AgenticTurn] = []
    for request in requests:
        if len(turns) == options.max_turns_per_session:
            break
        input_len = request["in"]
        output_len = max(options.min_output_tokens, request["out"])
        if options.max_output_tokens is not None:
            output_len = min(output_len, options.max_output_tokens)
        limit = options.max_context_tokens
        if limit is not None and input_len + output_len > limit:
            if options.context_overflow_policy == "drop_trace":
                raise _DropTrace
            if options.context_overflow_policy == "drop_turn":
                continue
            output_len = min(output_len, limit - 1)
            input_len = limit - output_len

        index = len(turns)
        turn_id = f"{session_id}:{index}"
        count = (input_len + block_size - 1) // block_size
        blocks = request["hash_ids"][:count]
        if input_len <= 0 or len(blocks) != count or min(blocks) < 0:
            raise ValueError(f"Invalid input length or hash_ids for {turn_id}")
        timestamp = request["t"]
        think_time = 0.0
        if turns:
            gap = request.get("think_time")
            if gap is None:
                gap = timestamp - _end_time(turns[-1])
            think_time = options.delay(gap)
        turns.append(
            AgenticTurn(
                turn_id=turn_id,
                turn_index=index,
                input_len=input_len,
                output_len=output_len,
                hash_ids=blocks,
                original_timestamp_s=timestamp,
                think_time_s=think_time,
                api_time_s=request.get("api_time"),
                ttft_s=request.get("ttft"),
                model=request.get("model"),
                priority=priority,
            )
        )
    return turns


def convert_weka_record_to_sessions(
    raw_trace: dict[str, Any], trace_index: int, options: WekaConversionOptions
) -> list[AgenticSession]:
    trace_id = raw_trace["id"]
    block_size = raw_trace["block_size"]
    if block_size < 4 or raw_trace["hash_id_scope"] != HashScope.LOCAL:
        raise ValueError(f"Expected local Weka blocks of at least 4 tokens for {trace_id}")
    main_requests = []
    groups = []
    for request in raw_trace["requests"]:
        if request["type"] in ("s", "n"):
            main_requests.append(request)
        elif request["type"] == "subagent":
            if options.include_subagents:
                groups.append(request)
        else:
            raise ValueError(f"Unknown Weka request type: {request['type']}")

    arrival = trace_index * options.session_arrival_stagger_s
    main_id = f"{trace_id}:main"
    priority = options.priority(trace_index, 0)
    try:
        main_turns = _convert_turns(main_requests, main_id, priority, block_size, options)
        if not main_turns:
            return []
        times = [turn.original_timestamp_s for turn in main_turns]
        if any(a > b for a, b in pairwise(times)):
            raise ValueError(f"Unordered main requests in {trace_id}")
        main = AgenticSession(
            session_id=main_id,
            trace_id=trace_id,
            scope_id=trace_id,
            arrival_time_s=arrival,
            priority=priority,
            turns=main_turns,
        )
        sessions = [main]
        for index, group in enumerate(groups, start=1):
            child_id = f"{trace_id}:subagent:{index}:{group['agent_id']}"
            priority = options.priority(trace_index, index)
            turns = _convert_turns(group["requests"], child_id, priority, block_size, options)
            if not turns:
                continue
            start = group["t"]
            parent_index = bisect_right(times, start) - 1
            parent = main_turns[parent_index] if parent_index >= 0 else None
            child = AgenticSession(
                session_id=child_id,
                trace_id=trace_id,
                scope_id=trace_id,
                role=SessionRole.SUBAGENT,
                priority=priority,
                arrival_time_s=arrival,
                parent_session_id=main_id,
                spawn_after_turn_id=parent.turn_id if parent else None,
                spawn_delay_s=options.delay(start - _end_time(parent)) if parent else 0,
                turns=turns,
            )
            sessions.append(child)
            end = float(Decimal(str(start)) + Decimal(str(group["duration_ms"])) / 1000)
            join_index = bisect_right(times, end, lo=parent_index + 1)
            if join_index < len(main_turns):
                main_turns[join_index].wait_for_session_ids.append(child_id)
    except _DropTrace:
        return []
    validate_turn_dependencies(sessions)
    return sessions


def convert_weka_jsonl(jsonl_path: Path, options: WekaConversionOptions) -> AgenticTraceDataset:
    sessions: list[AgenticSession] = []
    block_size = None
    with jsonl_path.open(encoding="utf-8") as stream:
        lines = (line for line in stream if line.strip())
        records = islice(lines, options.trace_offset, None)
        for index, line in enumerate(islice(records, options.max_traces)):
            raw = json.loads(line)
            converted = convert_weka_record_to_sessions(raw, index, options)
            if not converted:
                continue
            if block_size is not None and raw["block_size"] != block_size:
                raise ValueError("A dataset cannot mix Weka block sizes")
            block_size = raw["block_size"]
            sessions.extend(converted)
    if not sessions:
        raise ValueError("No Weka sessions remain after selection and filtering")
    metadata = TraceMetadata(
        dataset_name=options.dataset_name,
        source_dataset=options.source_dataset,
        block_size=block_size,
        time_scale=options.time_scale,
        max_think_time_s=options.max_think_time_s,
        max_context_tokens=options.max_context_tokens,
        min_output_tokens=options.min_output_tokens,
    )
    dataset = AgenticTraceDataset(metadata=metadata, sessions=sessions)
    validate_local_scopes(dataset)
    return dataset


def _percentiles(values: list[int] | list[float]) -> dict[str, float]:
    levels = [50, 90, 95, 99]
    return {f"p{p}": float(value) for p, value in zip(levels, np.percentile(values, levels))}


def compute_dataset_statistics(dataset: AgenticTraceDataset) -> dict[str, Any]:
    turns = [turn for session in dataset.sessions for turn in session.turns]
    main_count = sum(s.role == SessionRole.MAIN for s in dataset.sessions)
    pairs = strict = partial = zero = rollback = 0
    for session in dataset.sessions:
        for previous, current in pairwise(session.turns):
            pairs += 1
            rollback += current.input_len < previous.input_len
            if previous.input_token_ids is not None and current.input_token_ids is not None:
                shared = longest_common_prefix_len(
                    previous.input_token_ids, current.input_token_ids
                )
            else:
                blocks = longest_common_prefix_len(previous.hash_ids, current.hash_ids)
                shared = blocks * dataset.metadata.block_size
            if shared == 0:
                zero += 1
            elif shared >= previous.input_len and current.input_len > previous.input_len:
                strict += 1
            elif shared < min(previous.input_len, current.input_len):
                partial += 1
    denominator = pairs or 1
    return {
        "num_sessions": len(dataset.sessions),
        "num_main_sessions": main_count,
        "num_subagent_sessions": len(dataset.sessions) - main_count,
        "total_turns": len(turns),
        "total_input_tokens": dataset.total_input_tokens(),
        "total_output_tokens": dataset.total_output_tokens(),
        "adjacent_pairs": pairs,
        "strict_append_ratio": strict / denominator,
        "partial_branch_ratio": partial / denominator,
        "zero_overlap_ratio": zero / denominator,
        "length_rollback_ratio": rollback / denominator,
        "isl": _percentiles([t.input_len for t in turns]),
        "osl": _percentiles([t.output_len for t in turns]),
        "think_time_s": _percentiles([t.think_time_s for t in turns]),
    }
