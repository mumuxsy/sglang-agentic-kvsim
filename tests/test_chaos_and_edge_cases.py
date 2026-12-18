from __future__ import annotations

import json
from pathlib import Path

import pytest

from sglang_agentic_kvsim.cli import (
    _parse_float_list,
    _parse_int_list,
    _parse_policy_list,
)
from sglang_agentic_kvsim.cli import main as cli_main
from sglang_agentic_kvsim.evaluation import (
    compute_exact_lru_mrc,
    compute_miss_attribution,
    compute_shards_mrc,
)
from sglang_agentic_kvsim.replay.records import RequestExecutionRecord
from sglang_agentic_kvsim.simulator.closed_loop import ClosedLoopAgenticEngine
from sglang_agentic_kvsim.trace import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    OutputReconciliationMode,
    SessionRole,
    TraceMetadata,
    compute_dataset_statistics,
    load_dataset,
)
from sglang_agentic_kvsim.trace.token_codec import DeterministicBlockTokenCodec


def _single_turn_dataset() -> AgenticTraceDataset:
    turn = AgenticTurn(
        turn_id="s0_t0",
        turn_index=0,
        input_len=512,
        output_len=16,
        hash_ids=[1, 2, 3, 4, 5, 6, 7, 8],
    )
    session = AgenticSession(
        session_id="s0",
        trace_id="t0",
        scope_id="t0",
        role=SessionRole.MAIN,
        turns=[turn],
    )
    meta = TraceMetadata(
        dataset_name="single_turn_edge",
        source_dataset="synthetic",
        block_size=64,
    )
    return AgenticTraceDataset(metadata=meta, sessions=[session])


def test_corrupted_gzip_returns_clean_cli_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_file = tmp_path / "broken.jsonl.gz"
    bad_file.write_bytes(b"not-a-valid-gzip-payload")
    with pytest.raises(OSError):
        load_dataset(bad_file)

    rc_bad = cli_main(["stats", "--dataset", str(bad_file)])
    assert rc_bad == 2
    err_bad = capsys.readouterr().err
    assert "Error:" in err_bad
    assert "Traceback" not in err_bad

    missing = tmp_path / "does_not_exist.jsonl.gz"
    rc = cli_main(["stats", "--dataset", str(missing)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Error:" in err
    assert "Traceback" not in err


def test_missing_model_and_unknown_preset_cli_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli_main(
        [
            "simulate",
            "--dataset",
            "sample:weka-mini",
            "--max-total-tokens",
            "16384",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "Either --preset or --model-path is required" in err
    assert "Traceback" not in err


def test_single_turn_zero_hit_edge_case() -> None:
    ds = _single_turn_dataset()
    stats = compute_dataset_statistics(ds)
    assert stats["total_turns"] == 1
    assert stats["total_input_tokens"] == 512

    exact = compute_exact_lru_mrc(ds, [1024, 4096], page_size=16)
    assert all(pt.hit_rate == 0.0 for pt in exact)

    shards = compute_shards_mrc(ds, [1024, 4096], page_size=16, sampling_rate=0.2)
    assert all(pt.hit_rate == 0.0 for pt in shards.points)

    rec = RequestExecutionRecord(
        request_id="s0_t0",
        session_id="s0",
        trace_id="t0",
        turn_id="s0_t0",
        turn_index=0,
        role="main",
        priority=0,
        submit_time_s=0.0,
        finish_time_s=0.1,
        e2e_latency_s=0.1,
        expected_input_len=512,
        prompt_tokens=512,
        expected_output_len=16,
        completion_tokens=16,
        cached_tokens=0,
        cached_tokens_device=0,
        cached_tokens_host=0,
        cached_tokens_storage=0,
        input_sha256="deadbeef",
        prefix_lcp_with_prev_turn=0,
    )
    attr = compute_miss_attribution([rec], page_size=16)
    assert attr.compulsory_miss_rate == 1.0
    assert attr.capacity_miss_rate == 0.0
    assert attr.effective_hit_rate == 0.0


def test_cyclic_dependency_dag_detected_cleanly() -> None:
    turn_a = AgenticTurn(
        turn_id="a_t0",
        turn_index=0,
        input_len=128,
        output_len=8,
        hash_ids=[1, 2],
        wait_for_session_ids=["sb"],
    )
    turn_b = AgenticTurn(
        turn_id="b_t0",
        turn_index=0,
        input_len=128,
        output_len=8,
        hash_ids=[3, 4],
        wait_for_session_ids=["sa"],
    )
    ds = AgenticTraceDataset(
        metadata=TraceMetadata(
            dataset_name="cyclic_dag",
            source_dataset="synthetic",
            block_size=64,
        ),
        sessions=[
            AgenticSession(
                session_id="sa", trace_id="ta", scope_id="ta", role=SessionRole.MAIN, turns=[turn_a]
            ),
            AgenticSession(
                session_id="sb",
                trace_id="tb",
                scope_id="tb",
                role=SessionRole.SUBAGENT,
                turns=[turn_b],
            ),
        ],
    )
    engine = ClosedLoopAgenticEngine(
        ds,
        DeterministicBlockTokenCodec.from_metadata(ds.metadata),
        OutputReconciliationMode.FIXED_HISTORY,
    )
    with pytest.raises(RuntimeError, match="deadlock"):
        engine.check_deadlock()


def test_cli_list_parsers_handle_commas_spaces_and_dedup() -> None:
    assert _parse_int_list(["28672,45056", "65536"]) == [28672, 45056, 65536]
    assert _parse_float_list(["0.95, 1.0", "1.05"]) == [0.95, 1.0, 1.05]
    assert _parse_policy_list(["lru,priority", "LRU", "slru"]) == ["lru", "priority", "slru"]
    with pytest.raises(ValueError, match="Unsupported eviction policy"):
        _parse_policy_list(["lru,invalid_policy"])


def test_demo_no_hisim_runs_from_arbitrary_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    rc = cli_main(
        [
            "demo",
            "--dataset",
            "sample:swebench-mini",
            "--capacities",
            "16384,32768",
            "--no-hisim",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Zero-GPU Exact vs SHARDS" in out

    rc_pre = cli_main(["presets", "--json"])
    assert rc_pre == 0
    presets_json = json.loads(capsys.readouterr().out)
    assert len(presets_json) >= 5
