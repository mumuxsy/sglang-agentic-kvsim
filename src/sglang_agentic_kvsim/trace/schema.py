from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class HashScope(StrEnum):
    LOCAL = "local"
    GLOBAL = "global"


class SessionRole(StrEnum):
    MAIN = "main"
    SUBAGENT = "subagent"


class OutputReconciliationMode(StrEnum):
    FIXED_HISTORY = "fixed_history"
    EXACT_OUTPUT = "exact_output"


class AgenticTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str
    turn_index: int = Field(ge=0)
    input_len: int = Field(gt=0)
    output_len: int = Field(ge=0)
    think_time_s: float = Field(default=0.0, ge=0.0)
    original_timestamp_s: float = Field(default=0.0, ge=0.0)
    api_time_s: float | None = Field(default=None, ge=0.0)
    ttft_s: float | None = Field(default=None, ge=0.0)
    hash_ids: list[int] = Field(default_factory=list)
    input_token_ids: list[int] | None = None
    messages: list[dict[str, str]] | None = None
    recorded_assistant_text: str | None = None
    recorded_output_token_ids: list[int] | None = None
    priority: int | None = None
    model: str | None = None
    wait_for_session_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_token_source(self) -> AgenticTurn:
        if not self.hash_ids and self.input_token_ids is None and not self.messages:
            raise ValueError(
                f"Turn {self.turn_id} must define hash_ids, input_token_ids, or messages"
            )
        if self.input_token_ids is not None and len(self.input_token_ids) != self.input_len:
            raise ValueError(
                f"Turn {self.turn_id} input_len={self.input_len} != len(input_token_ids)={len(self.input_token_ids)}"
            )
        return self


class AgenticSession(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    trace_id: str
    scope_id: str
    role: SessionRole = SessionRole.MAIN
    arrival_time_s: float = Field(default=0.0, ge=0.0)
    priority: int = 0
    parent_session_id: str | None = None
    spawn_after_turn_id: str | None = None
    spawn_delay_s: float = Field(default=0.0, ge=0.0)
    turns: list[AgenticTurn] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_turns_ordered(self) -> AgenticSession:
        expected_indices = list(range(len(self.turns)))
        actual_indices = [turn.turn_index for turn in self.turns]
        if actual_indices != expected_indices:
            raise ValueError(
                f"Session {self.session_id} turn_index sequence must be 0..N-1, got {actual_indices}"
            )
        return self


class TraceMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    dataset_name: str
    source_dataset: str = "semianalysisai/cc-traces-weka-062126-256k"
    license: str = "Apache-2.0"
    hash_id_scope: HashScope = HashScope.LOCAL
    block_size: int = Field(default=64, gt=0)
    time_scale: float = Field(default=1.0, gt=0.0)
    max_think_time_s: float | None = Field(default=None, ge=0.0)
    max_context_tokens: int | None = Field(default=None, gt=0)
    min_output_tokens: int = Field(default=1, ge=0)
    vocab_token_min: int = Field(default=1000, ge=0)
    vocab_token_max: int = Field(default=31000, gt=1000)
    output_token_min: int = Field(default=31000, ge=0)
    output_token_max: int = Field(default=32000, gt=31000)
    extra: dict[str, Any] = Field(default_factory=dict)


class AgenticTraceDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: TraceMetadata
    sessions: list[AgenticSession] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_session_graph(self) -> AgenticTraceDataset:
        session_ids = {session.session_id for session in self.sessions}
        if len(session_ids) != len(self.sessions):
            raise ValueError("Duplicate session_id found in AgenticTraceDataset")
        turn_ids: set[str] = set()
        for session in self.sessions:
            for turn in session.turns:
                if turn.turn_id in turn_ids:
                    raise ValueError(f"Duplicate turn_id {turn.turn_id}")
                turn_ids.add(turn.turn_id)
        for session in self.sessions:
            if session.parent_session_id is not None and session.parent_session_id not in session_ids:
                raise ValueError(
                    f"Session {session.session_id} references unknown parent_session_id {session.parent_session_id}"
                )
            if session.spawn_after_turn_id is not None and session.spawn_after_turn_id not in turn_ids:
                raise ValueError(
                    f"Session {session.session_id} references unknown spawn_after_turn_id {session.spawn_after_turn_id}"
                )
            for turn in session.turns:
                for dep_sid in turn.wait_for_session_ids:
                    if dep_sid not in session_ids:
                        raise ValueError(
                            f"Turn {turn.turn_id} waits for unknown session_id {dep_sid}"
                        )
        return self

    def total_turns(self) -> int:
        return sum(len(session.turns) for session in self.sessions)

    def total_input_tokens(self) -> int:
        return sum(turn.input_len for session in self.sessions for turn in session.turns)

    def total_output_tokens(self) -> int:
        return sum(turn.output_len for session in self.sessions for turn in session.turns)
