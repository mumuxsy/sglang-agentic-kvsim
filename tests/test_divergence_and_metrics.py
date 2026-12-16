import json

import pytest

from sglang_agentic_kvsim.evaluation import (
    build_capacity_plan,
    compare_runs,
    compute_token_weighted_hit_rate,
    evaluate_matrix,
    locate_first_divergence,
    render_markdown_report,
    run_naive_serial_lru_baseline,
    summarize_repeat_runs,
    write_report_bundle,
)
from sglang_agentic_kvsim.replay import RequestExecutionRecord, RunSummary
from sglang_agentic_kvsim.trace import AgenticTraceDataset, token_ids_sha256


def record(key, start=0, finish=1, cached=0, **kwargs):
    return RequestExecutionRecord(
        request_id=key,
        session_id="s",
        trace_id="trace",
        turn_id=key,
        turn_index=0,
        submit_time_s=start,
        finish_time_s=finish,
        e2e_latency_s=finish - start,
        expected_input_len=100,
        prompt_tokens=100,
        expected_output_len=1,
        completion_tokens=1,
        cached_tokens=cached,
        input_sha256=key,
        **kwargs,
    )


def summary(rate, policy="lru", capacity=128, failed=0):
    return RunSummary(
        runner_kind="server",
        dataset_name="test",
        policy=policy,
        max_total_tokens=capacity,
        page_size=4,
        num_requests=1 + failed,
        num_succeeded=1,
        num_failed=failed,
        total_prompt_tokens=1000,
        total_cached_tokens=round(rate * 1000),
        total_completion_tokens=1,
        token_weighted_hit_rate=rate,
        duration_s=1,
        wall_time_s=1,
    )


def cell(policy, capacity, server_rate, sim_rate):
    return compare_runs(summary(server_rate, policy, capacity), summary(sim_rate, policy, capacity))


def test_weighted_rate_and_failures():
    failed = record("failed", cached=100, success=False, error="timeout")
    short = record("short", cached=10).model_copy(update={"prompt_tokens": 10})
    assert compute_token_weighted_hit_rate([failed, short, record("long", cached=45)]) == 0.5
    assert compute_token_weighted_hit_rate([failed]) == 0
    result = compare_runs(summary(0.7, failed=1), summary(0.68, failed=2), server_repeat_std_pp=0.4)
    assert result.signed_error_pp == -2 and result.abs_error_pp == 2
    assert result.server_failed == 1 and result.sim_failed == 2
    assert result.server_num_requests == 2 and result.sim_num_requests == 3
    assert result.server_repeat_std_pp == 0.4
    with pytest.raises(ValueError, match="policy"):
        compare_runs(summary(0.3), summary(0.3, "slru"))


def test_matrix_breakdowns_and_boundaries():
    matrix = evaluate_matrix(
        [
            cell("lru", 128, 0.5, 0.55),
            cell("slru", 128, 0.5, 0.5),
            cell("lru", 256, 0.5, 0.49),
        ]
    )
    assert matrix.mae_pp == 2 and matrix.max_abs_error_pp == 5
    assert matrix.passes_gate and not matrix.passes_excellence
    assert matrix.per_policy_mae_pp == {"lru": 3, "slru": 0}
    assert matrix.per_capacity_mae_pp == {128: 2.5, 256: 1}
    assert not evaluate_matrix([cell("lru", 128, 0.5, 0.521)]).passes_gate
    assert not evaluate_matrix(
        [cell("lru", 128, 0.5, 0.551), cell("slru", 128, 0.5, 0.5), cell("lru", 256, 0.5, 0.5)]
    ).passes_gate
    outlier_matrix = evaluate_matrix(
        [cell("lru", 128, 0.5, 0.56)] + [cell("slru", 128 + i, 0.5, 0.5) for i in range(7)]
    )
    assert outlier_matrix.mae_pp == pytest.approx(0.75)
    assert not outlier_matrix.passes_gate
    assert not outlier_matrix.passes_excellence
    failed_cell = compare_runs(summary(0.0, failed=1), summary(0.0, failed=0))
    failed_matrix = evaluate_matrix([failed_cell])
    assert not failed_matrix.passes_gate
    assert not failed_matrix.passes_excellence
    assert evaluate_matrix([cell("lru", 128, 0.5, 0.51)]).passes_excellence
    assert evaluate_matrix([cell("lru", 128, 0.5, 0.503)]).passes_stretch_0_3pp
    with pytest.raises(ValueError):
        evaluate_matrix([])


def test_repeat_dispersion_in_percentage_points():
    assert summarize_repeat_runs([summary(0.49), summary(0.51)]) == pytest.approx(
        {"mean_pp": 50, "std_pp": 2**0.5, "range_pp": 2}
    )
    assert summarize_repeat_runs([summary(0.6)])["std_pp"] == 0


def test_first_divergence_uses_submit_order_and_independent_timelines():
    actual = [
        record("last", 7, 8, 90),
        record("first", 4, 6, 20),
        record("a", 0, 1),
        record("b", 0, 2),
        record("c", 1, 5),
    ]
    predicted = [
        record("a", 0, 3),
        record("b", 0, 1),
        record("c", 2, 5),
        record(
            "first",
            6,
            7,
            24,
            evictable_size_at_admit=32,
            protected_size_at_admit=8,
            free_tokens_at_admit=4,
            evicted_tokens_before_admit=3,
        ),
        record("last", 8, 9, 60),
    ]
    report = locate_first_divergence(actual, predicted, top_k=1)
    point = report.first_divergence
    assert point.turn_id == "first" and point.delta_tokens == 4
    assert (point.evictable_size, point.protected_size, point.free_tokens) == (32, 8, 4)
    assert point.evicted_tokens_before_admit == 3
    assert report.server_completion_order == ["a", "b"]
    assert report.sim_completion_order == ["b", "a", "c"]
    assert report.completion_order_flipped
    assert report.server_active_requests == 1 and report.sim_active_requests == 0
    assert report.active_requests_delta == -1
    assert [p.delta_tokens for p in report.top_errors] == [-30]
    tolerant = locate_first_divergence(actual, predicted, token_tolerance=4)
    assert tolerant.first_divergence.turn_id == "last"
    assert locate_first_divergence(actual, predicted, token_tolerance=30).first_divergence is None


@pytest.mark.parametrize(
    "field,value", [("input_sha256", "changed"), ("prompt_tokens", 80), ("completion_tokens", 3)]
)
def test_unmatched_and_invalid_requests_are_distinguished(field, value):
    actual = [record("a"), record("b"), record("c")]
    sim = [
        record("a", cached=90).model_copy(update={field: value}),
        record("b", success=False, error="failure"),
        record("d"),
    ]
    report = locate_first_divergence(actual, sim)
    assert report.input_mismatch_turn_ids == ["a"]
    assert report.failed_turn_ids == ["b"]
    assert report.missing_on_sim == ["c"] and report.missing_on_server == ["d"]
    assert report.first_divergence is None and not report.top_errors
    with pytest.raises(ValueError, match="Duplicate"):
        locate_first_divergence(actual + actual, sim)


def test_serial_lru_full_pages_and_prefix_identity():
    prompts = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 6], [7, 8, 3, 4], [1, 2, 3, 4]]
    trace = AgenticTraceDataset.model_validate(
        {
            "metadata": {"dataset_name": "test"},
            "sessions": [
                {
                    "session_id": "s",
                    "scope_id": "scope",
                    "trace_id": "trace",
                    "turns": [
                        {
                            "turn_id": str(i),
                            "turn_index": i,
                            "input_token_ids": p,
                            "input_len": len(p),
                            "output_len": 0,
                        }
                        for i, p in enumerate(prompts)
                    ],
                }
            ],
        }
    )
    records, run = run_naive_serial_lru_baseline(trace, max_total_tokens=6, page_size=2)
    assert [r.cached_tokens for r in records] == [0, 4, 0, 0]
    assert records[1].prefix_lcp_with_prev_turn == 4
    assert records[0].input_sha256 == token_ids_sha256(prompts[0])
    assert run.token_weighted_hit_rate == 4 / 18
    records, run = run_naive_serial_lru_baseline(trace, max_total_tokens=8, page_size=2)
    assert records[-1].cached_tokens == 4 and run.total_cached_tokens == 8
    with pytest.raises(ValueError):
        run_naive_serial_lru_baseline(trace, max_total_tokens=8, page_size=0)


def test_planner_minimum_capacity_and_correlations():
    plan = build_capacity_plan(
        [
            cell("lru", 256, 0.8, 0.8),
            cell("slru", 256, 0.9, 0.82),
            cell("lru", 128, 0.5, 0.72),
            cell("slru", 128, 0.6, 0.4),
        ]
    )
    low, high = plan.rankings
    assert low.server_best_policy == "slru" and low.sim_best_policy == "lru"
    assert low.spearman == pytest.approx(-1) and low.kendall == -1
    assert high.spearman == pytest.approx(1) and high.kendall == 1
    first, second, third = plan.recommendations
    assert first.server_min_tokens == first.sim_min_tokens == 128
    assert second.server_min_tokens == 256 and second.sim_min_tokens == 128
    assert third.server_min_tokens == 256 and third.sim_min_tokens is None
    assert third.sim_policy is None and third.server_policy == "slru"


def test_tie_adjusted_rankings():
    plan = build_capacity_plan(
        [
            cell("a", 10, 0.1, 0.1),
            cell("b", 10, 0.1, 0.2),
            cell("c", 10, 0.3, 0.3),
            cell("a", 20, 0.4, 0.5),
        ]
    )
    assert plan.rankings[0].spearman == pytest.approx(3**0.5 / 2)
    assert plan.rankings[0].kendall == pytest.approx(2 / 6**0.5)
    assert plan.rankings[1].spearman is plan.rankings[1].kendall is None


def test_report_bundle(tmp_path):
    matrix = evaluate_matrix([cell("lru", 128, 0.5, 0.51)])
    options = {
        "plan": build_capacity_plan(matrix.cells),
        "repeat_stats": summarize_repeat_runs([summary(0.5)]),
        "ablations": [{"run": "serial"}],
        "divergences": {
            "lru": locate_first_divergence([record("first")], [record("first", cached=1)])
        },
    }
    markdown = render_markdown_report(matrix, **options)
    for label in (
        "MAE",
        "MaxAE",
        "Capacity plan",
        "Spearman",
        "std_pp",
        "serial",
        "First divergence first",
    ):
        assert label in markdown
    write_report_bundle(tmp_path, matrix, **options)
    assert (tmp_path / "report.md").read_text() == markdown
    data = json.loads((tmp_path / "report.json").read_text())
    assert data["matrix"]["passes_gate"]
    assert data["divergences"]["lru"]["first_divergence"]["delta_tokens"] == 1


def test_tied_completions_do_not_imply_reversed_order():
    actual = [record("a"), record("b"), record("target", 2, 3)]
    sim = [record("b"), record("a", 0, 1.5), record("target", 2, 3, 1)]
    assert not locate_first_divergence(actual, sim).completion_order_flipped


def test_serial_lru_hits_refresh_recency():
    turns = [
        {
            "turn_id": str(i),
            "turn_index": i,
            "input_token_ids": [token],
            "input_len": 1,
            "output_len": 0,
        }
        for i, token in enumerate([1, 2, 1, 3, 1, 2])
    ]
    trace = AgenticTraceDataset.model_validate(
        {
            "metadata": {"dataset_name": "test"},
            "sessions": [
                {"session_id": "s", "scope_id": "scope", "trace_id": "trace", "turns": turns}
            ],
        }
    )
    records, _ = run_naive_serial_lru_baseline(trace, max_total_tokens=2, page_size=1)
    assert [r.cached_tokens for r in records] == [0, 0, 1, 0, 1, 0]
