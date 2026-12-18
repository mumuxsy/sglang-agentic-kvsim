from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from sglang_agentic_kvsim.simulator.async_collector import (
    AsyncCollectionState,
    AsyncEventPool,
)
from sglang_agentic_kvsim.simulator.calibration import estimate_client_dispatch_gap_ms
from sglang_agentic_kvsim.simulator.config import PredictorConfig, PredictorKind
from sglang_agentic_kvsim.simulator.predictor import (
    CalibratedBatchLatencyModel,
    _extract_scheduler_overhead_ms,
    fit_calibrated_latency_model,
)


@dataclass
class _FakeCudaEvent:
    ready: bool = False
    elapsed_ms: float = 0.0
    sync_calls: int = 0
    recorded_streams: list[object] = None

    def __post_init__(self) -> None:
        if self.recorded_streams is None:
            self.recorded_streams = []

    def record(self, stream: object = None) -> None:
        self.recorded_streams.append(stream)

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.sync_calls += 1
        self.ready = True

    def elapsed_time(self, end_event: _FakeCudaEvent) -> float:
        return float(end_event.elapsed_ms)


def test_async_event_pool_and_non_blocking_harvest() -> None:
    created: list[_FakeCudaEvent] = []

    def factory() -> _FakeCudaEvent:
        ev = _FakeCudaEvent()
        created.append(ev)
        return ev

    pool = AsyncEventPool(initial_size=4, event_factory=factory)
    state = AsyncCollectionState(mode="cuda_event", event_pool=pool)
    state.start(stream="s0")
    assert pool.warmed_pairs == 4
    assert all(ev.recorded_streams == ["s0"] for ev in created)

    s1, e1 = pool.acquire()
    e1.elapsed_ms = 12.5
    e1.ready = True
    s2, e2 = pool.acquire()
    e2.elapsed_ms = 4.2
    e2.ready = False

    state.enqueue_event_batch({"step": 1}, s1, e1)
    state.enqueue_event_batch({"step": 2}, s2, e2)

    harvested = state.harvest_ready()
    assert harvested == 1
    assert state.events_harvested_async == 1
    assert state.sync_calls_during_run == 0
    assert e1.sync_calls == 0
    assert e2.sync_calls == 0
    assert len(state.schedule_batches) == 1
    assert state.schedule_batches[0]["gpu_forward_ms"] == pytest.approx(12.5)
    assert state.schedule_batches[0]["iter_latency"] == pytest.approx(0.0125)

    drained = state.drain_all_on_stop()
    assert drained == 1
    assert state.events_drained_on_stop == 1
    assert e2.sync_calls == 1
    assert len(state.schedule_batches) == 2
    assert state.schedule_batches[1]["gpu_forward_ms"] == pytest.approx(4.2)
    assert state.dropped_events == 0


def test_overhead_extraction_cuda_event_no_double_count(tmp_path) -> None:
    eager_steps = [
        {
            "collector_mode": "cuda_event",
            "enable_overlap": False,
            "forward_mode": 1,
            "prefill_count": 1,
            "request_infos": [{"rid": "r1", "extend_input_len": 1024, "prefix_indices_len": 0}],
            "start_timestamp": 10.0000,
            "end_timestamp": 10.0012,
            "gpu_forward_ms": 15.0,
            "iter_latency": 0.015,
        },
        {
            "collector_mode": "cuda_event",
            "enable_overlap": False,
            "forward_mode": 2,
            "prefill_count": 0,
            "request_infos": [{"rid": "r1", "extend_input_len": 1, "prefix_indices_len": 1024}],
            "start_timestamp": 10.0162,
            "end_timestamp": 10.0168,
            "gpu_forward_ms": 4.0,
            "iter_latency": 0.004,
        },
        {
            "collector_mode": "cuda_event",
            "enable_overlap": False,
            "forward_mode": 2,
            "prefill_count": 0,
            "request_infos": [{"rid": "r1", "extend_input_len": 1, "prefix_indices_len": 1025}],
            "start_timestamp": 10.0209,
            "end_timestamp": 10.0215,
            "gpu_forward_ms": 4.0,
            "iter_latency": 0.004,
        },
    ]
    oh = _extract_scheduler_overhead_ms(eager_steps)
    assert oh["extend"] == pytest.approx(1.2, abs=1e-4)
    assert oh["decode"] == pytest.approx(0.7, abs=1e-4)

    overlap_steps = [
        {
            "collector_mode": "cuda_event",
            "enable_overlap": True,
            "forward_mode": 1,
            "prefill_count": 1,
            "request_infos": [{"rid": "r1", "extend_input_len": 1024, "prefix_indices_len": 0}],
            "start_timestamp": 20.0000,
            "end_timestamp": 20.0010,
            "gpu_forward_ms": 20.0,
            "iter_latency": 0.020,
        },
        {
            "collector_mode": "cuda_event",
            "enable_overlap": True,
            "forward_mode": 2,
            "prefill_count": 0,
            "request_infos": [{"rid": "r1", "extend_input_len": 1, "prefix_indices_len": 1024}],
            "start_timestamp": 20.0012,
            "end_timestamp": 20.0018,
            "gpu_forward_ms": 3.0,
            "iter_latency": 0.003,
        },
        {
            "collector_mode": "cuda_event",
            "enable_overlap": True,
            "forward_mode": 2,
            "prefill_count": 0,
            "request_infos": [{"rid": "r1", "extend_input_len": 1, "prefix_indices_len": 1025}],
            "start_timestamp": 20.0215,
            "end_timestamp": 20.0220,
            "gpu_forward_ms": 3.0,
            "iter_latency": 0.003,
        },
        {
            "collector_mode": "cuda_event",
            "enable_overlap": True,
            "forward_mode": 2,
            "prefill_count": 0,
            "request_infos": [{"rid": "r1", "extend_input_len": 1, "prefix_indices_len": 1026}],
            "start_timestamp": 20.0247,
            "end_timestamp": 20.0252,
            "gpu_forward_ms": 3.0,
            "iter_latency": 0.003,
        },
    ]
    oh_ov = _extract_scheduler_overhead_ms(overlap_steps)
    assert oh_ov["extend"] == pytest.approx(0.3, abs=1e-4)
    assert oh_ov["decode"] == pytest.approx(0.2, abs=1e-4)

    art = tmp_path / "cal.json"
    fit_calibrated_latency_model(eager_steps, art)
    m_base = CalibratedBatchLatencyModel(
        PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=str(art), timing_scale=1.0)
    )
    m_scaled = CalibratedBatchLatencyModel(
        PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=str(art), timing_scale=1.05)
    )
    p1 = m_base.predict_ms(True, [(1024, 0)])
    p2 = m_scaled.predict_ms(True, [(1024, 0)])
    assert p2 == pytest.approx(p1 * 1.05, rel=1e-6)


def test_estimate_client_dispatch_gap_ms_separates_independent_passes() -> None:
    pass_a = [
        SimpleNamespace(success=True, logical_ready_time_s=0.0, submit_time_s=0.001),
        SimpleNamespace(success=True, logical_ready_time_s=0.0, submit_time_s=0.003),
    ]
    pass_b = [
        SimpleNamespace(success=True, logical_ready_time_s=0.0, submit_time_s=0.0011),
        SimpleNamespace(success=True, logical_ready_time_s=0.0, submit_time_s=0.0031),
    ]
    res = estimate_client_dispatch_gap_ms([pass_a, pass_b])
    assert res["sample_pairs"] == 2
    assert res["median_ms"] == pytest.approx(2.0, abs=1e-6)


def test_estimate_client_dispatch_gap_ms() -> None:
    recs = [
        SimpleNamespace(success=True, logical_ready_time_s=0.0, submit_time_s=0.001),
        SimpleNamespace(success=True, logical_ready_time_s=0.0, submit_time_s=0.005),
        SimpleNamespace(success=True, logical_ready_time_s=0.0, submit_time_s=0.011),
        SimpleNamespace(success=True, logical_ready_time_s=1.0, submit_time_s=1.002),
    ]
    est = estimate_client_dispatch_gap_ms(recs)
    assert est["sample_pairs"] == 2
    assert est["median_ms"] == pytest.approx(5.0, abs=1e-6)
