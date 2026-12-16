from pathlib import Path

import pytest

from sglang_agentic_kvsim.simulator import ClosedLoopAgenticEngine, PredictorConfig, PredictorKind
from sglang_agentic_kvsim.simulator.predictor import (
    CalibratedBatchLatencyModel,
    fit_calibrated_latency_model,
)
from sglang_agentic_kvsim.trace.schema import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    OutputReconciliationMode,
)
from sglang_agentic_kvsim.trace.token_codec import DeterministicBlockTokenCodec, token_ids_sha256


def session(sid, *options, **kwargs):
    return AgenticSession(
        session_id=sid,
        trace_id="trace",
        scope_id=sid,
        turns=[
            AgenticTurn(
                turn_id=f"{sid}{i}", turn_index=i, input_len=16, hash_ids=[1], output_len=3, **opts
            )
            for i, opts in enumerate(options or [{}])
        ],
        **kwargs,
    )


def engine(*sessions, mode=OutputReconciliationMode.FIXED_HISTORY):
    dataset = AgenticTraceDataset(metadata={"dataset_name": "test"}, sessions=sessions)
    return ClosedLoopAgenticEngine(
        dataset, DeterministicBlockTokenCodec.from_metadata(dataset.metadata), mode
    )


def test_serial_and_sampling():
    parent = session(
        "a",
        {"recorded_output_token_ids": [1, 2]},
        {"think_time_s": 2, "priority": 0},
        arrival_time_s=3,
        priority=8,
    )
    for mode in OutputReconciliationMode:
        sim = engine(parent, mode=mode)
        assert sim.pop_ready(2) == []
        (first,) = sim.pop_ready(3)
        assert sim.next_event_time() is None and sim.in_flight_count == 1
        sim.check_deadlock()
        assert first.input_sha256 == token_ids_sha256(first.input_ids)
        assert first.priority == 8
        tokens = sim.codec.synthesize_non_colliding_output_ids(first.request_id, 4)
        if mode == OutputReconciliationMode.EXACT_OUTPUT:
            tokens[:2] = [1, 2]
        assert [sim.expected_output_token(first.request_id, i) for i in range(4)] == tokens
        assert first.expected_output_ids == tokens[:3]
        assert sim.on_turn_finished("a0", 4) == [(6, "a1")]
        assert sim.pop_ready(5) == []
        (second,) = sim.pop_ready(7)
        assert second.submit_time_s == 6 and second.priority == 0
        assert second.prefix_lcp_with_prev_turn == 16
        sim.on_turn_finished("a1", 8)
        sim.check_deadlock()
        assert not sim.has_pending_work()


def test_fan_out_then_join():
    sim = engine(
        session("main", {}, {"think_time_s": 1, "wait_for_session_ids": ["z", "a"]}),
        session("z", spawn_after_turn_id="main0", spawn_delay_s=2),
        session("a", spawn_after_turn_id="main0", spawn_delay_s=2),
        session("late", {"wait_for_session_ids": ["a"]}, arrival_time_s=12),
    )
    assert [s.turn_id for s in sim.pop_ready(0)] == ["main0"]
    assert sim.on_turn_finished("main0", 3) == [(5, "z0"), (5, "a0")]
    assert [s.turn_id for s in sim.pop_ready(5)] == ["z0", "a0"]
    assert sim.on_turn_finished("a0", 6) == [(12, "late0")]
    assert sim.on_turn_finished("z0", 8) == [(9, "main1")]
    assert [s.turn_id for s in sim.pop_ready(12)] == ["main1", "late0"]


def test_deadlock():
    sim = engine(
        session("main", {"wait_for_session_ids": ["sub"]}),
        session("sub", spawn_after_turn_id="main0"),
    )
    with pytest.raises(RuntimeError, match="deadlock.*main0.*sub.*sub0.*main0"):
        sim.check_deadlock()


def step(e, p, ms, prefill=1):
    return {
        "prefill_count": prefill,
        "request_infos": [{"extend_input_len": e, "prefix_indices_len": p}],
        "iter_latency": ms / 1000,
    }


def test_latency_models(tmp_path: Path):
    linear = CalibratedBatchLatencyModel(PredictorConfig())
    assert linear.predict_ms(True, [(5, 0), (15, 0)]) == pytest.approx(2.6)
    assert linear.predict_ms(False, [(1, 8000)]) == 9
    path = tmp_path / "calibration.json"
    fit_calibrated_latency_model(
        [step(1, 16, 3), step(32, 16, 8), step(1, 16, 10, 0), step(1, 16, 12, 0)], path
    )
    ml = CalibratedBatchLatencyModel(
        PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=str(path))
    )
    assert 3 < ml.predict_ms(True, [(16, 16)]) < 8
    assert ml.predict_ms(False, [(1, 16)]) == 11
    assert ml.predict_ms(True, [(64, 16)]) > 0
    assert ml.extrapolations == 1 and ml.fallback_rate == 1 / 3
    replay = CalibratedBatchLatencyModel(
        PredictorConfig(kind=PredictorKind.REPLAY_KNN, artifact_path=str(path))
    )
    assert replay.predict_ms(True, [(1, 16)]) == 3
    assert replay.predict_ms(False, [(1, 16)]) == 11
    assert 3 < replay.predict_ms(True, [(12, 16)]) < 8
    assert replay.exact_hits == 2 and replay.knn_fallbacks == 1 and replay.fallback_rate == 1 / 3
    with pytest.raises(ValueError, match="iter_latency"):
        fit_calibrated_latency_model([step(1, 16, 0)], path)


def test_native_replay_table_distinguishes_compositions(tmp_path):
    path = tmp_path / "replay_table.json"
    path.write_text('{"[[1, 3]]": 0.001, "[[1, 2], [1, 4], [1, 6]]": 0.005}')
    replay = CalibratedBatchLatencyModel(
        PredictorConfig(kind=PredictorKind.REPLAY_KNN, artifact_path=str(path))
    )
    assert replay.predict_ms(False, [(1, 6), (1, 2), (1, 4)]) == 5
    assert replay.predict_ms(False, [(1, 3), (1, 3), (1, 6)]) == pytest.approx(5)
    assert replay.exact_hits == replay.knn_fallbacks == 1
    assert replay.predict_ms(True, [(1, 3)]) > 0
    assert replay.knn_fallbacks == 2 and replay.exact_hits == 1


def test_missing_calibration_phase_and_invalid_latencies(tmp_path):
    path = tmp_path / "single-phase.json"
    fit_calibrated_latency_model([step(16, 0, 4)], path)
    ml = CalibratedBatchLatencyModel(
        PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=str(path))
    )
    assert ml.predict_ms(False, [(1, 16)]) == pytest.approx(5.008)
    assert ml.linear_fallbacks == 1 and ml.fallback_rate == 1
    with pytest.raises(ValueError, match="artifact_path"):
        CalibratedBatchLatencyModel(PredictorConfig(kind=PredictorKind.REPLAY_KNN))
    zero = CalibratedBatchLatencyModel(PredictorConfig(base_ms=0, per_extend_token_ms=0))
    with pytest.raises(ValueError, match="latency"):
        zero.predict_ms(True, [(16, 0)])
