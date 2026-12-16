from __future__ import annotations

import gzip
import json
from graphlib import CycleError
from pathlib import Path
from typing import Any

import pytest

from sglang_agentic_kvsim.trace import (
    AgenticTraceDataset,
    DeterministicBlockTokenCodec,
    HashScope,
    SessionRole,
    TraceMetadata,
    WekaConversionOptions,
    build_synthetic_reconciliation_dataset,
    compute_dataset_statistics,
    convert_weka_jsonl,
    convert_weka_record_to_sessions,
    export_sglang_agentic_trace_json,
    load_dataset,
    save_dataset,
)


def request(t: float, blocks: list[int], **fields: Any) -> dict[str, Any]:
    return {
        "t": t,
        "type": "n",
        "in": 64 * len(blocks),
        "out": 8,
        "hash_ids": blocks,
        "api_time": 1.0,
        "ttft": 0.2,
        "model": "test",
        **fields,
    }


@pytest.fixture
def weka() -> dict[str, Any]:
    return {
        "id": "alpha",
        "models": ["test"],
        "block_size": 64,
        "hash_id_scope": "local",
        "requests": [
            request(0, [1, 2], type="s", out=0),
            {
                "type": "subagent",
                "t": 3,
                "agent_id": "helper",
                "duration_ms": 2000,
                "requests": [
                    request(3, [1, 2, 6]),
                    request(4, [1, 2, 6, 7], think_time=0.4),
                ],
            },
            request(5, [1, 2, 3], think_time=116739),
            request(8, [1, 4]),
            request(15, [9], think_time=0),
        ],
    }


def test_block_headers_are_injective_and_cache_independent() -> None:
    codec = DeterministicBlockTokenCodec(max_cached_blocks=2)
    ids = [*range(256), 29999, 30000, 30001, 899999999]
    blocks = [codec.encode_block(scope, i) for scope in ("alpha", "beta") for i in ids]
    assert len({block[:4] for block in blocks}) == len(blocks)
    assert codec.encode_block("alpha", 0) == blocks[0]
    assert DeterministicBlockTokenCodec().encode_block("alpha", 0) == blocks[0]
    shared = DeterministicBlockTokenCodec(hash_id_scope=HashScope.GLOBAL)
    assert shared.encode_block("alpha", 42) == shared.encode_block("beta", 42)


def test_materialized_prefix_tail_and_disjoint_output(weka: dict[str, Any]) -> None:
    weka["requests"][1]["requests"][0]["in"] = 131
    main, child = convert_weka_record_to_sessions(weka, 0, WekaConversionOptions())
    codec = DeterministicBlockTokenCodec()
    prompt = codec.materialize_turn_input_ids(main, main.turns[0])
    child_prompt = codec.materialize_turn_input_ids(child, child.turns[0])
    assert child_prompt == prompt + list(codec.encode_block("alpha", 6)[:3])
    assert all(1000 <= token < 31000 for token in child_prompt)
    output = codec.synthesize_non_colliding_output_ids("key", 4096)
    assert len(output) == 4096 and all(31000 <= token < 32000 for token in output)
    assert output == codec.synthesize_non_colliding_output_ids("key", 4096)
    assert codec.synthesize_non_colliding_output_ids("key", 0) == []
    with pytest.raises(ValueError, match="disjoint"):
        DeterministicBlockTokenCodec(output_token_min=30999)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("uniform", (2, 2)), ("role_based", (8, 2)), ("session_tiered", (5, 8))],
)
def test_dependencies_timing_priority_and_statistics(
    weka: dict[str, Any], mode: str, expected: tuple[int, int]
) -> None:
    options = WekaConversionOptions(
        time_scale=0.5,
        priority_mode=mode,
        priority_levels=(2, 5, 8),
        min_output_tokens=2,
        max_output_tokens=6,
    )
    dataset = AgenticTraceDataset(
        metadata=TraceMetadata(dataset_name="test"),
        sessions=convert_weka_record_to_sessions(weka, 4, options),
    )
    main, child = dataset.sessions
    assert main.scope_id == child.scope_id == main.trace_id == child.trace_id == "alpha"
    assert main.arrival_time_s == 2
    assert child.role == SessionRole.SUBAGENT
    assert child.parent_session_id == main.session_id
    assert child.spawn_after_turn_id == main.turns[0].turn_id
    assert child.spawn_delay_s == 1
    assert [t.wait_for_session_ids for t in main.turns] == [[], [], [child.session_id], []]
    assert [t.think_time_s for t in main.turns] == [0, 5, 1, 0]
    assert child.turns[1].think_time_s == 0.2
    assert [t.output_len for t in main.turns] == [2, 6, 6, 6]
    assert [t.hash_ids for t in main.turns] == [[1, 2], [1, 2, 3], [1, 4], [9]]
    assert main.turns[0].model == "test" and main.turns[0].ttft_s == 0.2
    assert (main.priority, child.priority) == expected
    stats = compute_dataset_statistics(dataset)
    assert stats["num_sessions"] == 2
    assert stats["num_main_sessions"] == stats["num_subagent_sessions"] == 1
    assert stats["total_turns"] == 6
    assert stats["total_input_tokens"] == 15 * 64
    assert stats["total_output_tokens"] == 32
    assert stats["strict_append_ratio"] == stats["length_rollback_ratio"] == 0.5
    assert stats["partial_branch_ratio"] == stats["zero_overlap_ratio"] == 0.25
    assert stats["isl"]["p50"] == 160
    assert stats["osl"]["p90"] == 6
    assert stats["think_time_s"]["p50"] == 0.1


def test_child_joins_after_latest_eligible_parent(weka: dict[str, Any]) -> None:
    weka["requests"][1].update(t=8, duration_ms=0)
    main, child = convert_weka_record_to_sessions(weka, 0, WekaConversionOptions())
    assert child.spawn_after_turn_id == main.turns[2].turn_id
    assert child.spawn_delay_s == 0
    assert main.turns[3].wait_for_session_ids == [child.session_id]


def test_truncation_reserves_generation_space(weka: dict[str, Any]) -> None:
    weka["requests"][-1]["out"] = 300
    options = WekaConversionOptions(max_context_tokens=137, context_overflow_policy="truncate_tail")
    main, child = convert_weka_record_to_sessions(weka, 0, options)
    assert main.turns[1].input_len == 129
    assert main.turns[1].hash_ids == [1, 2, 3]
    assert child.turns[1].hash_ids == [1, 2, 6]
    assert (main.turns[-1].input_len, main.turns[-1].output_len) == (1, 136)
    for turn in main.turns + child.turns:
        assert 0 < turn.input_len <= 137 - turn.output_len
        assert len(turn.hash_ids) == (turn.input_len + 63) // 64


def test_drop_turn_removes_empty_groups_and_renumbers(weka: dict[str, Any]) -> None:
    options = WekaConversionOptions(max_context_tokens=136)
    (main,) = convert_weka_record_to_sessions(weka, 0, options)
    assert [t.turn_index for t in main.turns] == [0, 1, 2]
    assert [t.original_timestamp_s for t in main.turns] == [0, 8, 15]
    assert not any(t.wait_for_session_ids for t in main.turns)


def test_child_overflow_drops_entire_trace(weka: dict[str, Any]) -> None:
    options = WekaConversionOptions(max_context_tokens=200, context_overflow_policy="drop_trace")
    assert convert_weka_record_to_sessions(weka, 0, options) == []


def test_stream_selection_scope_and_limits(weka: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text(
        "skipped\n\n" + json.dumps(weka) + "\n" + json.dumps(weka | {"id": "beta"}) + "\ninvalid",
        encoding="utf-8",
    )
    options = WekaConversionOptions(
        dataset_name="sample",
        source_dataset="source",
        trace_offset=1,
        max_traces=2,
        max_turns_per_session=1,
        include_subagents=False,
    )
    dataset = convert_weka_jsonl(path, options)
    assert dataset.metadata.dataset_name == "sample" and dataset.metadata.source_dataset == "source"
    assert dataset.total_turns() == 2
    assert [s.scope_id for s in dataset.sessions] == ["alpha", "beta"]
    assert [s.arrival_time_s for s in dataset.sessions] == [0, 0.5]
    assert compute_dataset_statistics(dataset)["strict_append_ratio"] == 0


@pytest.mark.parametrize("suffix", [".json", ".json.gz", ".jsonl", ".jsonl.gz"])
def test_round_trip(tmp_path: Path, suffix: str) -> None:
    dataset = build_synthetic_reconciliation_dataset()
    path = tmp_path / ("trace" + suffix)
    save_dataset(dataset, path)
    if suffix == ".jsonl.gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            assert json.loads(next(stream)) == dataset.model_dump(mode="json", include={"metadata"})
            assert [json.loads(line) for line in stream] == dataset.model_dump(mode="json")[
                "sessions"
            ]
    assert load_dataset(path) == dataset


def test_rejects_spawn_wait_cycle(tmp_path: Path) -> None:
    dataset = build_synthetic_reconciliation_dataset()
    main, child, *_ = dataset.sessions
    main.turns[0].wait_for_session_ids.append(child.session_id)
    path = tmp_path / "cycle.json"
    path.write_text(dataset.model_dump_json(), encoding="utf-8")
    with pytest.raises(CycleError):
        load_dataset(path)


def test_synthetic_fanout_and_capacity() -> None:
    dataset = build_synthetic_reconciliation_dataset()
    assert dataset == build_synthetic_reconciliation_dataset()
    main, left, right, pressure = dataset.sessions
    assert left.spawn_after_turn_id == right.spawn_after_turn_id == main.turns[1].turn_id
    assert main.turns[2].wait_for_session_ids == [left.session_id, right.session_id]
    assert left.turns[0].hash_ids[:3] == right.turns[0].hash_ids[:3] == main.turns[1].hash_ids
    assert len({s.priority for s in dataset.sessions}) == 3
    distinct = {block for turn in pressure.turns for block in turn.hash_ids}
    assert (
        len(distinct) * dataset.metadata.block_size
        > dataset.metadata.extra["suggested_max_total_tokens"]
    )


def test_sglang_export(tmp_path: Path) -> None:
    dataset = build_synthetic_reconciliation_dataset()
    path = tmp_path / "bench.json"
    first = dataset.sessions[0].turns[0]
    first.messages = [{"role": "user", "content": "开始"}]
    first.recorded_assistant_text = "收到"
    first.priority = 0
    payload = export_sglang_agentic_trace_json(dataset, path, max_conversations=2)
    assert payload == json.loads(path.read_text(encoding="utf-8"))
    assert payload["metadata"] == dataset.metadata.model_dump(mode="json")
    conversations = payload["conversations"]
    assert len(conversations) == 2
    assert conversations[0][0]["messages"] == first.messages
    assert conversations[0][0]["recorded_assistant"] == "收到"
    assert conversations[0][0]["priority"] == 0
    for conversation, session in zip(conversations, dataset.sessions[:2], strict=True):
        for turn, original in zip(conversation, session.turns, strict=True):
            assert turn["messages"] and all(
                msg["role"] and msg["content"] for msg in turn["messages"]
            )
            assert turn["prompt_tokens"] == original.input_len
            assert turn["session_id"] == session.session_id
            assert turn["arrival_time_s"] == session.arrival_time_s
            assert turn["think_time_s"] == original.think_time_s
            assert turn["output_tokens"] == original.output_len
            assert turn["hash_ids"] == original.hash_ids
    with pytest.raises(ValueError, match="messages"):
        export_sglang_agentic_trace_json(dataset, path, synthesize_text_messages=False)


def test_local_scope_collision_cannot_silently_share_cache(
    weka: dict[str, Any], tmp_path: Path
) -> None:
    path = tmp_path / "collision.jsonl"
    path.write_text(
        "\n".join(json.dumps(weka | {"id": key}) for key in ("32066", "47701")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Local scope collision"):
        convert_weka_jsonl(path, WekaConversionOptions())


def test_global_scope_allows_sharing_on_load(tmp_path: Path) -> None:
    dataset = build_synthetic_reconciliation_dataset()
    dataset.metadata.hash_id_scope = HashScope.GLOBAL
    path = tmp_path / "global.json"
    save_dataset(dataset, path)
    loaded = load_dataset(path)
    codec = DeterministicBlockTokenCodec.from_metadata(loaded.metadata)
    assert codec.encode_block("main", 1) == codec.encode_block("pressure", 1)


def test_join_reassigned_when_intermediate_turn_is_filtered(weka: dict[str, Any]) -> None:
    weka["requests"][3].update({"in": 320, "hash_ids": [1, 4, 5, 6, 7]})
    main, child = convert_weka_record_to_sessions(
        weka, 0, WekaConversionOptions(max_context_tokens=264, max_think_time_s=0.3)
    )
    assert child.spawn_delay_s == 0.3
    assert main.turns[2].original_timestamp_s == 15
    assert main.turns[2].wait_for_session_ids == [child.session_id]


def test_missing_blocks_fail_before_replay(weka: dict[str, Any]) -> None:
    weka["requests"][0]["hash_ids"] = [1]
    with pytest.raises(ValueError, match="hash_ids"):
        convert_weka_record_to_sessions(weka, 0, WekaConversionOptions())


def test_decimal_join_boundary_is_strict(weka: dict[str, Any]) -> None:
    group = weka["requests"][1]
    group.update(t=1.4, duration_ms=200, requests=[request(1.4, [1], api_time=0.2)])
    weka["requests"][2]["t"] = 1.6
    main, child = convert_weka_record_to_sessions(weka, 0, WekaConversionOptions())
    assert main.turns[1].wait_for_session_ids == []
    assert main.turns[2].wait_for_session_ids == [child.session_id]


def test_upstream_sglang_agentic_trace_loader_compat(tmp_path: Path) -> None:
    mod = pytest.importorskip("sglang.benchmark.datasets.agentic_trace")
    dataset = build_synthetic_reconciliation_dataset()
    exported_path = tmp_path / "exported_agentic.json"
    export_sglang_agentic_trace_json(dataset, exported_path)
    loader = mod.AgenticTraceDataset(
        dataset_path=str(exported_path),
        num_requests=0,
        fixed_output_len=32,
        offset=0,
        max_turns=None,
    )
    rows = loader.load(tokenizer=None)
    assert len(rows) == len(dataset.sessions)
    assert sum(len(row.prompt) for row in rows) == dataset.total_turns()


def test_modelscope_uri_resolution(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types

    from sglang_agentic_kvsim.trace import load_dataset, resolve_dataset_path

    for bad_uri in (
        "ms://only-owner/no-file",
        "ms://aa/bb/../f",
        "ms://aa/bb//f",
        "ms:///aa/bb/f/",
        "ms://aa/bb/f?q#h",
        "ms://aa/bb/sub\\file",
    ):
        with pytest.raises(ValueError, match="Invalid ModelScope dataset URI"):
            resolve_dataset_path(bad_uri)

    sample = build_synthetic_reconciliation_dataset()
    local_file = tmp_path / "remote_sample.json"
    save_dataset(sample, local_file)

    called: list[tuple[str, str]] = []

    def fake_download(*, dataset_id: str, file_path: str) -> str:
        called.append((dataset_id, file_path))
        return str(local_file)

    fake_hub = types.ModuleType("modelscope.hub.file_download")
    fake_hub.dataset_file_download = fake_download
    monkeypatch.setitem(sys.modules, "modelscope", types.ModuleType("modelscope"))
    monkeypatch.setitem(sys.modules, "modelscope.hub", types.ModuleType("modelscope.hub"))
    monkeypatch.setitem(sys.modules, "modelscope.hub.file_download", fake_hub)

    loaded = load_dataset("ms://mumu0718/sglang-agentic-kvsim-traces/sample/remote_sample.json")
    assert called == [("mumu0718/sglang-agentic-kvsim-traces", "sample/remote_sample.json")]
    assert loaded.total_turns() == sample.total_turns()
