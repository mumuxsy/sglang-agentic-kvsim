from __future__ import annotations

import pytest

from sglang_agentic_kvsim.evaluation.metrics import MatrixCellResult
from sglang_agentic_kvsim.evaluation.recommender import (
    assess_capacity_sensitivity,
    evaluate_policy_regret,
)
from sglang_agentic_kvsim.simulator.closed_loop import ClosedLoopAgenticEngine
from sglang_agentic_kvsim.trace import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    DeterministicBlockTokenCodec,
    SessionRole,
    TraceMetadata,
)


def _cell(policy: str, cap: int, srv: float, sim: float) -> MatrixCellResult:
    return MatrixCellResult(
        policy=policy,
        max_total_tokens=cap,
        server_hit_rate=srv,
        sim_hit_rate=sim,
        signed_error_pp=(sim - srv) * 100.0,
        abs_error_pp=abs(sim - srv) * 100.0,
        server_num_requests=10,
        server_failed=0,
        sim_num_requests=10,
        sim_failed=0,
    )


def test_assess_sensitivity_confident_vs_uncertain() -> None:
    confident = assess_capacity_sensitivity(
        32768,
        {
            "lru": {0.95: 0.40, 1.0: 0.40, 1.05: 0.40},
            "slru": {0.95: 0.48, 1.0: 0.48, 1.05: 0.48},
            "tlru": {0.95: 0.44, 1.0: 0.44, 1.05: 0.44},
            "priority": {0.95: 0.42, 1.0: 0.42, 1.05: 0.42},
        },
    )
    assert confident.status == "CONFIDENT"
    assert confident.recommended_policy == "slru"
    assert confident.gpu_verify_candidates == ["slru"]
    assert confident.gain_over_lru_pp == pytest.approx(8.0)

    cliff = assess_capacity_sensitivity(
        45056,
        {
            "lru": {0.95: 0.56, 1.0: 0.50, 1.05: 0.49},
            "slru": {0.95: 0.49, 1.0: 0.49, 1.05: 0.49},
            "tlru": {0.95: 0.51, 1.0: 0.51, 1.05: 0.51},
            "priority": {0.95: 0.51, 1.0: 0.52, 1.05: 0.52},
        },
    )
    assert cliff.status == "UNCERTAIN"
    assert cliff.max_policy_swing_pp == pytest.approx(7.0)
    assert "lru" in cliff.gpu_verify_candidates
    assert "priority" in cliff.gpu_verify_candidates


def test_evaluate_policy_regret_and_risk_adjustment() -> None:
    groups = {
        "g_clean": (
            "suite_a",
            [
                _cell("lru", 32768, 0.40, 0.40),
                _cell("slru", 32768, 0.48, 0.48),
                _cell("tlru", 32768, 0.44, 0.44),
                _cell("priority", 32768, 0.42, 0.42),
            ],
        ),
        "g_cliff": (
            "suite_b",
            [
                _cell("lru", 45056, 0.57, 0.50),
                _cell("slru", 45056, 0.49, 0.49),
                _cell("tlru", 45056, 0.50, 0.50),
                _cell("priority", 45056, 0.50, 0.52),
            ],
        ),
    }
    sens_cliff = assess_capacity_sensitivity(
        45056,
        {
            "lru": {0.95: 0.56, 1.0: 0.50, 1.05: 0.49},
            "slru": {0.95: 0.49, 1.0: 0.49, 1.05: 0.49},
            "tlru": {0.95: 0.50, 1.0: 0.50, 1.05: 0.50},
            "priority": {0.95: 0.51, 1.0: 0.52, 1.05: 0.52},
        },
    )
    audit = evaluate_policy_regret(groups, sensitivity_by_group={"g_cliff": sens_cliff})
    assert audit.num_groups == 2
    assert audit.top1_match_count == 1
    assert audit.mean_sim_regret_pp == pytest.approx(3.5)
    assert audit.uncertain_groups_count == 1
    assert audit.uncertain_candidate_recall == pytest.approx(1.0)
    assert audit.risk_adjusted_mean_regret_pp == pytest.approx(0.0)


def test_closed_loop_client_dispatch_gap_spacing() -> None:
    ds = AgenticTraceDataset(
        metadata=TraceMetadata(
            dataset_name="gap_test",
            source_dataset="unit",
            block_size=16,
        ),
        sessions=[
            AgenticSession(
                session_id="s0",
                trace_id="t0",
                scope_id="t0",
                role=SessionRole.MAIN,
                arrival_time_s=0.0,
                turns=[
                    AgenticTurn(
                        turn_id="t0_0",
                        turn_index=0,
                        input_len=32,
                        output_len=4,
                        hash_ids=[1, 2],
                    )
                ],
            ),
            AgenticSession(
                session_id="s1",
                trace_id="t1",
                scope_id="t1",
                role=SessionRole.MAIN,
                arrival_time_s=0.0,
                turns=[
                    AgenticTurn(
                        turn_id="t1_0",
                        turn_index=0,
                        input_len=32,
                        output_len=4,
                        hash_ids=[1, 3],
                    )
                ],
            ),
        ],
    )
    codec = DeterministicBlockTokenCodec.from_metadata(ds.metadata)
    eng = ClosedLoopAgenticEngine(ds, codec, client_dispatch_gap_s=0.005)
    first = eng.pop_ready(0.0)
    assert [s.turn_id for s in first] == ["t0_0"]
    assert first[0].submit_time_s == pytest.approx(0.0)
    assert eng.next_event_time() == pytest.approx(0.005)
    assert eng.pop_ready(0.004) == []
    second = eng.pop_ready(0.005)
    assert [s.turn_id for s in second] == ["t1_0"]
    assert second[0].submit_time_s == pytest.approx(0.005)
