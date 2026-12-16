from __future__ import annotations

import hashlib
import struct
import time
from collections import OrderedDict

from sglang_agentic_kvsim.replay import RequestExecutionRecord, RunSummary, summarize_requests
from sglang_agentic_kvsim.trace import (
    AgenticTraceDataset,
    DeterministicBlockTokenCodec,
    longest_common_prefix_len,
    token_ids_sha256,
)


def run_naive_serial_lru_baseline(
    dataset: AgenticTraceDataset, *, max_total_tokens: int, page_size: int = 16
) -> tuple[list[RequestExecutionRecord], RunSummary]:
    if page_size <= 0 or max_total_tokens <= 0:
        raise ValueError("Page size and capacity must be positive")
    capacity = max_total_tokens // page_size
    pages: OrderedDict[bytes, None] = OrderedDict()
    codec = DeterministicBlockTokenCodec.from_metadata(dataset.metadata)
    records = []
    start = time.perf_counter()
    for session in sorted(dataset.sessions, key=lambda s: s.arrival_time_s):
        previous = None
        for turn in session.turns:
            submitted = time.perf_counter()
            prompt = codec.materialize_turn_input_ids(session, turn)
            output = turn.recorded_output_token_ids
            if output is None:
                output = codec.synthesize_non_colliding_output_ids(turn.turn_id, turn.output_len)
            tokens = prompt + output
            prefix = hashlib.sha256()
            cached = 0
            for end in range(page_size, len(tokens) + 1, page_size):
                prefix.update(struct.pack(f"<{page_size}I", *tokens[end - page_size : end]))
                key = prefix.digest()
                if key in pages:
                    if end <= len(prompt) and end == cached + page_size:
                        cached = end
                    pages.move_to_end(key)
                else:
                    pages[key] = None
                    if len(pages) > capacity:
                        pages.popitem(last=False)
            finished = time.perf_counter()
            records.append(
                RequestExecutionRecord(
                    request_id=turn.turn_id,
                    session_id=session.session_id,
                    trace_id=session.trace_id,
                    turn_id=turn.turn_id,
                    turn_index=turn.turn_index,
                    role=session.role,
                    priority=turn.priority if turn.priority is not None else session.priority,
                    submit_time_s=submitted - start,
                    finish_time_s=finished - start,
                    e2e_latency_s=finished - submitted,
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
            previous = prompt
    duration = time.perf_counter() - start
    return records, RunSummary(
        runner_kind="naive_serial_lru",
        dataset_name=dataset.metadata.dataset_name,
        policy="lru",
        max_total_tokens=max_total_tokens,
        page_size=page_size,
        duration_s=duration,
        wall_time_s=duration,
        **summarize_requests(records),
    )
