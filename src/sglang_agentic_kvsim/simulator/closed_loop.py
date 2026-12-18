from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass
from itertools import count

from sglang_agentic_kvsim.trace.schema import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    OutputReconciliationMode,
)
from sglang_agentic_kvsim.trace.token_codec import (
    DeterministicBlockTokenCodec,
    longest_common_prefix_len,
    token_ids_sha256,
)


@dataclass(frozen=True)
class ScheduledTurnSpec:
    request_id: str
    session_id: str
    trace_id: str
    turn_id: str
    turn_index: int
    role: str
    priority: int
    submit_time_s: float
    input_ids: list[int]
    output_len: int
    expected_output_ids: list[int]
    input_sha256: str
    prefix_lcp_with_prev_turn: int | None


class ClosedLoopAgenticEngine:
    def __init__(
        self,
        dataset: AgenticTraceDataset,
        codec: DeterministicBlockTokenCodec,
        output_mode: OutputReconciliationMode = OutputReconciliationMode.FIXED_HISTORY,
        *,
        strict_exact_output: bool = False,
        client_dispatch_gap_s: float = 0.0,
    ) -> None:
        self.codec = codec
        self.output_mode = output_mode
        self.strict_exact_output = strict_exact_output
        self.client_dispatch_gap_s = max(0.0, float(client_dispatch_gap_s))
        self._last_dispatch_time_s: float | None = None
        self.sessions = {s.session_id: s for s in dataset.sessions}
        self.turn_finish_times: dict[str, float] = {}
        self.session_finish_times: dict[str, float] = {}
        self._total = dataset.total_turns()
        self._events: list[tuple[float, int, str, int]] = []
        self._seq = count()
        self._children: dict[str, list[AgenticSession]] = defaultdict(list)
        self._waiting: dict[str, list[tuple[AgenticSession, int, float]]] = defaultdict(list)
        self._active: dict[str, ScheduledTurnSpec] = {}
        self._previous: dict[str, list[int]] = {}
        for session in dataset.sessions:
            if session.spawn_after_turn_id is not None:
                self._children[session.spawn_after_turn_id].append(session)
            else:
                self._schedule(session, 0, session.arrival_time_s, [])

    def _schedule(
        self, session: AgenticSession, index: int, base: float, events: list[tuple[float, str]]
    ) -> None:
        turn = session.turns[index]
        for dep in turn.wait_for_session_ids:
            if dep not in self.session_finish_times:
                self._waiting[dep].append((session, index, base))
                return
            base = max(base, self.session_finish_times[dep])
        ready = base + (turn.think_time_s if index or turn.wait_for_session_ids else 0)
        heapq.heappush(self._events, (ready, next(self._seq), session.session_id, index))
        events.append((ready, turn.turn_id))

    def _outputs(self, turn: AgenticTurn, length: int) -> list[int]:
        if self.output_mode == OutputReconciliationMode.EXACT_OUTPUT:
            recorded = turn.recorded_output_token_ids
            if self.strict_exact_output:
                if recorded is None or len(recorded) < length:
                    raise ValueError(
                        f"Turn {turn.turn_id} requires {length} recorded_output_token_ids in strict EXACT_OUTPUT mode"
                    )
                return list(recorded[:length])
            ids = self.codec.synthesize_non_colliding_output_ids(turn.turn_id, length)
            if recorded:
                head = list(recorded[:length])
                ids[: len(head)] = head
            return ids
        return self.codec.synthesize_non_colliding_output_ids(turn.turn_id, length)

    def pop_ready(self, current_time_s: float) -> list[ScheduledTurnSpec]:
        ready = []
        while self._events:
            raw_time_s = self._events[0][0]
            if self.client_dispatch_gap_s > 0.0 and self._last_dispatch_time_s is not None:
                time_s = max(raw_time_s, self._last_dispatch_time_s + self.client_dispatch_gap_s)
            else:
                time_s = raw_time_s
            if time_s > current_time_s:
                break
            _, _, sid, index = heapq.heappop(self._events)
            self._last_dispatch_time_s = time_s
            session = self.sessions[sid]
            turn = session.turns[index]
            ids = self.codec.materialize_turn_input_ids(session, turn)
            previous = self._previous.pop(sid, None)
            if index + 1 < len(session.turns):
                self._previous[sid] = ids
            spec = ScheduledTurnSpec(
                request_id=turn.turn_id,
                session_id=sid,
                trace_id=session.trace_id,
                turn_id=turn.turn_id,
                turn_index=index,
                role=session.role.value,
                priority=session.priority if turn.priority is None else turn.priority,
                submit_time_s=time_s,
                input_ids=ids,
                output_len=turn.output_len,
                expected_output_ids=self._outputs(turn, turn.output_len),
                input_sha256=token_ids_sha256(ids),
                prefix_lcp_with_prev_turn=(
                    longest_common_prefix_len(previous, ids) if previous is not None else None
                ),
            )
            self._active[spec.request_id] = spec
            ready.append(spec)
        return ready

    def expected_output_token(self, request_id: str, step_index: int) -> int:
        if step_index < 0:
            raise IndexError(step_index)
        spec = self._active[request_id]
        if step_index < spec.output_len:
            return spec.expected_output_ids[step_index]
        turn = self.sessions[spec.session_id].turns[spec.turn_index]
        return self._outputs(turn, step_index + 1)[step_index]

    def on_turn_finished(self, turn_id: str, finish_time_s: float) -> list[tuple[float, str]]:
        spec = self._active[turn_id]
        if finish_time_s < spec.submit_time_s:
            raise ValueError(f"{turn_id} finished before submission")
        del self._active[turn_id]
        self.turn_finish_times[turn_id] = finish_time_s
        session = self.sessions[spec.session_id]
        events = []
        next_index = spec.turn_index + 1
        if next_index < len(session.turns):
            self._schedule(session, next_index, finish_time_s, events)
        for child in self._children.pop(turn_id, []):
            self._schedule(child, 0, finish_time_s + child.spawn_delay_s, events)
        if next_index == len(session.turns):
            self.session_finish_times[spec.session_id] = finish_time_s
            for waiting, index, base in self._waiting.pop(spec.session_id, []):
                self._schedule(waiting, index, base, events)
        return events

    def next_event_time(self) -> float | None:
        if not self._events:
            return None
        raw = self._events[0][0]
        if self.client_dispatch_gap_s > 0.0 and self._last_dispatch_time_s is not None:
            return max(raw, self._last_dispatch_time_s + self.client_dispatch_gap_s)
        return raw

    def has_pending_work(self) -> bool:
        return len(self.turn_finish_times) < self._total

    @property
    def in_flight_count(self) -> int:
        return len(self._active)

    def check_deadlock(self) -> None:
        if self._events or self._active or not self.has_pending_work():
            return
        blocked = {}
        for session in self.sessions.values():
            previous = session.spawn_after_turn_id
            for turn in session.turns:
                if turn.turn_id not in self.turn_finish_times:
                    deps = [
                        s for s in turn.wait_for_session_ids if s not in self.session_finish_times
                    ]
                    if previous is not None and previous not in self.turn_finish_times:
                        deps.append(previous)
                    blocked[turn.turn_id] = deps
                previous = turn.turn_id
        raise RuntimeError(f"Closed-loop deadlock, blocked turns and dependencies: {blocked}")
