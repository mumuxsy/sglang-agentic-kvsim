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


def test_residual_trees_overhead_and_monotonic_extrapolation(tmp_path: Path):
    rows = []
    t = 100.0
    for i in range(30):
        e = 64 * (i % 5 + 1)
        p = 128 * (i // 5)
        lat_ms = 5.0 + 0.02 * e + 0.00001 * e * (p + e / 2) + (4.0 if e >= 192 else 0.0)
        rows.append(
            {
                "prefill_count": 1,
                "request_infos": [{"extend_input_len": e, "prefix_indices_len": p}],
                "iter_latency": lat_ms / 1000.0,
                "start_timestamp": t,
                "end_timestamp": t + lat_ms / 1000.0,
            }
        )
        t += lat_ms / 1000.0 + 0.002
    path = tmp_path / "residual_cal.json"
    artifact = fit_calibrated_latency_model(rows, path)
    assert artifact["extend"]["overhead_ms"] == pytest.approx(2.0, abs=0.05)
    assert len(artifact["extend"]["residual_trees"]) == 50
    model = CalibratedBatchLatencyModel(
        PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=str(path))
    )
    in_box = model.predict_ms(True, [(256, 256)])
    assert 12.0 < in_box < 20.0
    extrap_small = model.predict_ms(True, [(1024, 1024)])
    extrap_large = model.predict_ms(True, [(2048, 2048)])
    assert extrap_large > extrap_small > in_box
    assert model.extrapolations == 2
    assert model.knn_fallbacks == 0


def test_real_latency_artifact_boundary_continuity():
    artifact = Path(__file__).resolve().parents[1] / "configs/qwen3_0_6b_rtx4090_latency.json"
    model = CalibratedBatchLatencyModel(
        PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=str(artifact))
    )
    boundary_pairs = [
        (True, [(1024, 23424)], [(1024, 23440)]),
        (True, [(2048, 22400)], [(2048, 22416)]),
        (False, [(1, 24464)] * 4, [(1, 24480)] * 4),
        (False, [(1, 24464)] * 8, [(1, 24480)] * 8),
    ]
    for is_extend, before, after in boundary_pairs:
        t_before = model.predict_ms(is_extend, before)
        t_after = model.predict_ms(is_extend, after)
        assert t_after >= t_before
        assert t_after - t_before < 5.0


def test_one_tick_waiting_queue_causality_prevents_priority_teleportation():
    import importlib.util

    from sglang_agentic_kvsim.simulator import (
        EvictionPolicy,
        PredictorConfig,
        PredictorKind,
        SimulationConfig,
        run_closed_loop_simulation,
    )
    from sglang_agentic_kvsim.trace import TraceMetadata

    cfg_dir = Path(__file__).resolve().parents[1] / "configs/models/qwen3_0_6b"
    if not cfg_dir.is_dir():
        pytest.skip("Missing offline model config fixture")
    if importlib.util.find_spec("sglang_simulator") is None:
        pytest.skip("sglang_simulator not installed")

    s_high = AgenticSession(
        session_id="high",
        trace_id="t1",
        scope_id="t1",
        arrival_time_s=0.0,
        priority=2,
        turns=[
            AgenticTurn(turn_id="high:0", turn_index=0, input_len=256, output_len=4, hash_ids=[1, 2, 3, 4]),
            AgenticTurn(turn_id="high:1", turn_index=1, input_len=256, output_len=4, think_time_s=0.0, hash_ids=[1, 2, 3, 5]),
        ],
    )
    s_low = AgenticSession(
        session_id="low",
        trace_id="t2",
        scope_id="t2",
        arrival_time_s=0.001,
        priority=0,
        turns=[
            AgenticTurn(turn_id="low:0", turn_index=0, input_len=256, output_len=4, hash_ids=[10, 11, 12, 13]),
        ],
    )
    ds = AgenticTraceDataset(metadata=TraceMetadata(dataset_name="causality_test"), sessions=[s_high, s_low])
    sim_cfg = SimulationConfig(
        model_path=str(cfg_dir),
        eviction_policy=EvictionPolicy.PRIORITY,
        max_total_tokens=400,
        page_size=16,
        chunked_prefill_size=256,
        max_running_requests=1,
        schedule_policy="fcfs",
        enable_priority_scheduling=True,
        send_priority=True,
        predictor=PredictorConfig(kind=PredictorKind.LINEAR),
    )
    recs, summary = run_closed_loop_simulation(ds, sim_cfg)
    assert summary.num_failed == 0
    by_id = {r.turn_id: r for r in recs}
    assert by_id["low:0"].queue_end_time_s < by_id["high:1"].queue_end_time_s

    fcfs_cfg = sim_cfg.model_copy(
        update={
            "eviction_policy": EvictionPolicy.LRU,
            "enable_priority_scheduling": False,
            "send_priority": False,
        }
    )
    fcfs_recs, fcfs_summary = run_closed_loop_simulation(ds, fcfs_cfg)
    assert fcfs_summary.num_failed == 0
    fcfs_by_id = {r.turn_id: r for r in fcfs_recs}
    assert fcfs_by_id["low:0"].queue_end_time_s < fcfs_by_id["high:1"].queue_end_time_s

    solo_ds = AgenticTraceDataset(
        metadata=TraceMetadata(dataset_name="causality_solo_empty_queue"),
        sessions=[s_high],
    )
    solo_recs, solo_summary = run_closed_loop_simulation(solo_ds, fcfs_cfg)
    assert solo_summary.num_failed == 0
    solo_by_id = {r.turn_id: r for r in solo_recs}
    assert solo_by_id["high:1"].submit_time_s == pytest.approx(
        solo_by_id["high:0"].finish_time_s, abs=1e-9
    )
