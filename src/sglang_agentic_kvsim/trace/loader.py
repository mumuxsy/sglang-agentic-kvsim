from __future__ import annotations

import gzip
import json
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Any

from sglang_agentic_kvsim.trace.schema import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    HashScope,
    SessionRole,
    TraceMetadata,
)
from sglang_agentic_kvsim.trace.token_codec import DeterministicBlockTokenCodec


def validate_local_scopes(dataset: AgenticTraceDataset) -> None:
    if dataset.metadata.hash_id_scope != HashScope.LOCAL:
        return
    codec = DeterministicBlockTokenCodec.from_metadata(dataset.metadata)
    owners: dict[int, str] = {}
    for session in dataset.sessions:
        number = codec.scope_number(session.scope_id)
        owner = owners.setdefault(number, session.trace_id)
        if owner != session.trace_id:
            raise ValueError(f"Local scope collision between traces {owner} and {session.trace_id}")


def validate_turn_dependencies(sessions: list[AgenticSession]) -> None:
    graph = TopologicalSorter()
    by_id = {session.session_id: session for session in sessions}
    for session in sessions:
        predecessor = session.spawn_after_turn_id
        if predecessor is not None and session.parent_session_id is not None:
            parent = by_id[session.parent_session_id]
            if not any(turn.turn_id == predecessor for turn in parent.turns):
                raise ValueError(f"{predecessor} is not a turn of {parent.session_id}")
        for turn in session.turns:
            if predecessor is not None:
                graph.add(turn.turn_id, predecessor)
            for dependency in turn.wait_for_session_ids:
                graph.add(turn.turn_id, by_id[dependency].turns[-1].turn_id)
            predecessor = turn.turn_id
    graph.prepare()


def _is_jsonl(path: Path) -> bool:
    suffix = path.with_suffix("").suffix if path.suffix == ".gz" else path.suffix
    if suffix not in {".json", ".jsonl"}:
        raise ValueError(f"Unsupported trace format: {path}")
    return suffix == ".jsonl"


def save_dataset(dataset: AgenticTraceDataset, path: Path) -> None:
    jsonl = _is_jsonl(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        if jsonl:
            stream.write(dataset.model_dump_json(include={"metadata"}) + "\n")
            for session in dataset.sessions:
                stream.write(session.model_dump_json() + "\n")
        else:
            stream.write(dataset.model_dump_json())


def resolve_dataset_path(source: str | Path) -> Path:
    if isinstance(source, Path):
        return source
    if source.startswith("sample:"):
        from sglang_agentic_kvsim.presets import resolve_sample_path

        return Path(resolve_sample_path(source))
    if not source.startswith("ms://"):
        return Path(source)
    remainder = source[5:]
    if (
        not remainder
        or remainder.startswith("/")
        or remainder.endswith("/")
        or "\\" in remainder
        or "?" in remainder
        or "#" in remainder
    ):
        raise ValueError(
            f"Invalid ModelScope dataset URI '{source}'; expected ms://<owner>/<repo>/<file_path>"
        )
    segments = remainder.split("/")
    if len(segments) < 3 or any(seg in ("", ".", "..") for seg in segments):
        raise ValueError(
            f"Invalid ModelScope dataset URI '{source}'; empty or relative path segments are not allowed"
        )
    repo_id = f"{segments[0]}/{segments[1]}"
    file_path = "/".join(segments[2:])
    try:
        from modelscope.hub.file_download import dataset_file_download
    except ImportError as exc:
        raise ImportError(
            f"Loading '{source}' requires modelscope; install with "
            '`pip install "sglang-agentic-kvsim[modelscope]"` or pass a local dataset path.'
        ) from exc
    try:
        return Path(dataset_file_download(dataset_id=repo_id, file_path=file_path))
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download ModelScope dataset URI '{source}'; check network connectivity "
            "or pass a local .json/.jsonl.gz path."
        ) from exc


def load_dataset(path: str | Path) -> AgenticTraceDataset:
    resolved = resolve_dataset_path(path)
    jsonl = _is_jsonl(resolved)
    opener = gzip.open if resolved.suffix == ".gz" else open
    try:
        with opener(resolved, "rt", encoding="utf-8") as stream:
            if jsonl:
                first_line = stream.readline()
                if not first_line.strip():
                    raise ValueError(f"Trace file is empty: {resolved}")
                try:
                    header = json.loads(first_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Malformed JSON header at {resolved}:1 ({exc.msg})"
                    ) from exc
                if not isinstance(header, dict):
                    raise ValueError(f"Expected JSON object metadata header at {resolved}:1")
                if "sessions" in header:
                    raise ValueError(
                        f"Unexpected 'sessions' key in JSONL header at {resolved}:1 "
                        "(sessions must be provided on subsequent lines)"
                    )
                sessions: list[AgenticSession] = []
                for line_no, line in enumerate(stream, start=2):
                    if not line.strip():
                        continue
                    try:
                        sessions.append(AgenticSession.model_validate_json(line))
                    except Exception as exc:
                        raise ValueError(
                            f"Invalid session record at {resolved}:{line_no}: {exc}"
                        ) from exc
                dataset = AgenticTraceDataset(**header, sessions=sessions)
            else:
                raw_text = stream.read()
                if not raw_text.strip():
                    raise ValueError(f"Trace file is empty: {resolved}")
                try:
                    dataset = AgenticTraceDataset.model_validate_json(raw_text)
                except Exception as exc:
                    raise ValueError(f"Invalid JSON trace dataset {resolved}: {exc}") from exc
    except (gzip.BadGzipFile, EOFError) as exc:
        raise OSError(f"Unable to decompress gzip trace file {resolved}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Unable to decode UTF-8 trace file {resolved}: {exc}") from exc
    validate_local_scopes(dataset)
    validate_turn_dependencies(dataset.sessions)
    return dataset


def _export_turn(
    session: AgenticSession, turn: AgenticTurn, synthesize_text_messages: bool
) -> dict[str, Any]:
    messages = turn.messages
    if not messages and synthesize_text_messages:
        messages = [{"role": "user", "content": f"Continue task {turn.turn_id}."}]
    if not messages or any(
        not msg.get("role") or ("content" not in msg and "tool_calls" not in msg)
        for msg in messages
    ):
        raise ValueError(f"Turn {turn.turn_id} requires messages with role and content or tool_calls")
    return {
        "messages": messages,
        "prompt_tokens": turn.input_len,
        "session_id": session.session_id,
        "arrival_time_s": session.arrival_time_s,
        "think_time_s": turn.think_time_s,
        "output_tokens": turn.output_len,
        "priority": session.priority if turn.priority is None else turn.priority,
        "hash_ids": turn.hash_ids,
        "recorded_assistant": turn.recorded_assistant_text,
    }


def export_sglang_agentic_trace_json(
    dataset: AgenticTraceDataset,
    path: Path,
    *,
    max_conversations: int | None = None,
    synthesize_text_messages: bool = True,
) -> dict[str, Any]:
    if max_conversations is not None and max_conversations < 1:
        raise ValueError("max_conversations must be positive")
    data = {
        "metadata": dataset.metadata.model_dump(mode="json"),
        "conversations": [
            [_export_turn(session, turn, synthesize_text_messages) for turn in session.turns]
            for session in dataset.sessions[:max_conversations]
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False)
    return data


def build_synthetic_reconciliation_dataset(*, block_size: int = 64) -> AgenticTraceDataset:
    if block_size < 4:
        raise ValueError("block_size must be at least 4")

    def session(
        name: str, prompts: list[list[int]], priority: int, parent: AgenticSession | None = None
    ) -> AgenticSession:
        trace_id = parent.trace_id if parent else name
        return AgenticSession(
            session_id=name,
            trace_id=trace_id,
            scope_id=trace_id,
            priority=priority,
            role=SessionRole.SUBAGENT if parent else SessionRole.MAIN,
            parent_session_id=parent.session_id if parent else None,
            spawn_after_turn_id=parent.turns[1].turn_id if parent else None,
            turns=[
                AgenticTurn(
                    turn_id=f"{name}:{index}",
                    turn_index=index,
                    hash_ids=blocks,
                    input_len=block_size * len(blocks),
                    output_len=8,
                    think_time_s=0.01 if index else 0,
                    priority=priority,
                )
                for index, blocks in enumerate(prompts)
            ],
        )

    main = session("main", [[1, 2], [1, 2, 3], [1, 4], [1, 2, 3, 5]], 2)
    left = session("left", [[1, 2, 3, 6], [1, 2, 3, 6, 7]], 0, main)
    right = session("right", [[1, 2, 3, 8], [1, 2, 3, 9]], 1, main)
    main.turns[2].wait_for_session_ids = [left.session_id, right.session_id]
    pressure = session("pressure", [list(range(i, i + 8)) for i in range(0, 64, 8)], 0)
    return AgenticTraceDataset(
        metadata=TraceMetadata(
            dataset_name="synthetic-reconciliation",
            source_dataset="synthetic",
            block_size=block_size,
            extra={"suggested_max_total_tokens": 32 * block_size},
        ),
        sessions=[main, left, right, pressure],
    )


def build_exact_output_dataset(
    dataset: AgenticTraceDataset,
    recorded_outputs_by_turn: dict[str, list[int]],
    *,
    dataset_name: str | None = None,
    chain_history: bool = True,
) -> AgenticTraceDataset:
    codec = DeterministicBlockTokenCodec.from_metadata(dataset.metadata)
    sessions: list[AgenticSession] = []
    for session in dataset.sessions:
        new_turns: list[AgenticTurn] = []
        prior_prefix: list[int] | None = None
        for turn in session.turns:
            if turn.turn_id not in recorded_outputs_by_turn:
                raise ValueError(f"Missing recorded output_token_ids for turn {turn.turn_id}")
            recorded = [int(t) for t in recorded_outputs_by_turn[turn.turn_id]]
            if len(recorded) != turn.output_len:
                raise ValueError(
                    f"Recorded output length mismatch for {turn.turn_id}: "
                    f"expected {turn.output_len}, got {len(recorded)}"
                )
            base_ids = codec.materialize_turn_input_ids(session, turn)
            if chain_history and prior_prefix is not None:
                delta_len = max(dataset.metadata.block_size, len(base_ids) - len(prior_prefix))
                delta_ids = base_ids[-delta_len:] if delta_len <= len(base_ids) else base_ids
                input_ids = prior_prefix + delta_ids
            else:
                input_ids = base_ids
            new_turns.append(
                turn.model_copy(
                    update={
                        "input_len": len(input_ids),
                        "input_token_ids": input_ids,
                        "hash_ids": [],
                        "recorded_output_token_ids": recorded,
                    }
                )
            )
            prior_prefix = input_ids + recorded
        sessions.append(session.model_copy(update={"turns": new_turns}))
    meta = dataset.metadata.model_copy(
        update={
            "dataset_name": dataset_name or f"{dataset.metadata.dataset_name}-exact-output",
            "extra": {**dataset.metadata.extra, "exact_output_chained": chain_history},
        }
    )
    return AgenticTraceDataset(metadata=meta, sessions=sessions)
