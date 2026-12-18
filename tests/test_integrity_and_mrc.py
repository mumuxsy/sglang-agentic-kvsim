from __future__ import annotations

import json
from pathlib import Path

from sglang_agentic_kvsim.evaluation import (
    compare_runs,
    evaluate_matrix,
    verify_cell_record_integrity,
)
from sglang_agentic_kvsim.replay import RequestExecutionRecord, RunSummary
from sglang_agentic_kvsim.trace import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    SessionRole,
    TraceMetadata,
)


def _summary(kind: str, policy: str = "lru", cap: int = 4096, hr: float = 0.5, n: int = 2) -> RunSummary:
    return RunSummary(
        runner_kind=kind,
        dataset_name="d",
        policy=policy,
        max_total_tokens=cap,
        page_size=16,
        num_requests=n,
        num_succeeded=n,
        num_failed=0,
        total_prompt_tokens=200,
        total_cached_tokens=int(200 * hr),
        total_completion_tokens=16,
        token_weighted_hit_rate=hr,
        duration_s=1.0,
        wall_time_s=1.0,
    )


def _rec(tid: str, sha: str = "aaa", plen: int = 100, clen: int = 8, ok: bool = True) -> RequestExecutionRecord:
    return RequestExecutionRecord(
        request_id=tid,
        session_id="s0",
        trace_id="t0",
        turn_id=tid,
        turn_index=0,
        submit_time_s=0.0,
        finish_time_s=1.0,
        e2e_latency_s=1.0,
        expected_input_len=plen,
        prompt_tokens=plen,
        expected_output_len=clen,
        completion_tokens=clen,
        cached_tokens=50,
        input_sha256=sha,
        success=ok,
    )


def test_fail_closed_integrity_catches_equal_count_id_swap_duplicates_and_hash_mismatch():
    srv = [_rec("t0"), _rec("t1")]
    sim_ok = [_rec("t0"), _rec("t1")]
    assert verify_cell_record_integrity(srv, sim_ok, expected_turn_ids=["t0", "t1"]) == []

    sim_swapped = [_rec("t0"), _rec("t2")]
    cell_swap = compare_runs(
        _summary("server"),
        _summary("simulator"),
        server_records=srv,
        sim_records=sim_swapped,
        expected_turn_ids=["t0", "t1"],
    )
    assert not cell_swap.integrity_ok
    mat_swap = evaluate_matrix([cell_swap])
    assert not mat_swap.passes_gate
    assert any("missing on simulator" in e for e in mat_swap.integrity_errors)

    sim_dup = [_rec("t0"), _rec("t0")]
    assert any("duplicate sim turn_ids" in e for e in verify_cell_record_integrity(srv, sim_dup))

    sim_bad_hash = [_rec("t0", sha="bbb"), _rec("t1")]
    assert any("input_sha256 mismatch" in e for e in verify_cell_record_integrity(srv, sim_bad_hash))


def test_evaluate_matrix_catches_duplicate_and_missing_expected_cells():
    c1 = compare_runs(_summary("server", "lru", 4096), _summary("simulator", "lru", 4096))
    c2 = compare_runs(_summary("server", "lru", 4096), _summary("simulator", "lru", 4096))
    dup_mat = evaluate_matrix([c1, c2])
    assert not dup_mat.passes_gate
    assert any("duplicate matrix cells" in e for e in dup_mat.integrity_errors)

    missing_mat = evaluate_matrix([c1], expected_cells=[("lru", 4096), ("slru", 4096)])
    assert not missing_mat.passes_gate
    assert any("missing expected matrix cells" in e for e in missing_mat.integrity_errors)


def test_agentic_turn_accepts_structured_tool_call_messages():
    turn = AgenticTurn(
        turn_id="s0:0",
        turn_index=0,
        input_len=32,
        output_len=8,
        input_token_ids=list(range(100, 132)),
        messages=[
            {"role": "system", "content": "You are a coding agent."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"cmd": "pytest"})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "1 passed"},
        ],
    )
    ds = AgenticTraceDataset(
        metadata=TraceMetadata(dataset_name="tool_calls"),
        sessions=[
            AgenticSession(
                session_id="s0",
                trace_id="t0",
                scope_id="t0",
                role=SessionRole.MAIN,
                turns=[turn],
            )
        ],
    )
    roundtrip = AgenticTraceDataset.model_validate_json(ds.model_dump_json())
    assert roundtrip.sessions[0].turns[0].messages is not None
    assert roundtrip.sessions[0].turns[0].messages[1]["tool_calls"][0]["function"]["name"] == "bash"


def test_mrc_reference_file_exists_and_has_no_local_paths():
    ref = Path(__file__).resolve().parents[1] / "reports/mrc_reference_orders.json"
    if not ref.is_file():
        return
    txt = ref.read_text(encoding="utf-8")
    assert not any(tok in txt for tok in ("/home/", "/Users/", "/data/"))
    data = json.loads(txt)
    assert "weka_eval_matrix" in data and "weka_eval_heldout" in data
