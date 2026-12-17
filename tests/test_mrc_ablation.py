from __future__ import annotations

from pathlib import Path

import pytest

from sglang_agentic_kvsim.evaluation import (
    compute_exact_lru_mrc,
    compute_shards_mrc,
    run_naive_serial_lru_baseline,
    run_ordered_serial_lru_baseline,
)
from sglang_agentic_kvsim.trace import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    SessionRole,
    TraceMetadata,
    build_synthetic_reconciliation_dataset,
    load_dataset,
)


def test_exact_mattson_mrc_matches_serial_lru_bit_for_bit():
    ds = build_synthetic_reconciliation_dataset(block_size=64)
    caps = [1024, 2048, 4096, 8192]
    mrc_points = compute_exact_lru_mrc(ds, caps, page_size=16)
    assert len(mrc_points) == len(caps)
    for pt in mrc_points:
        _, serial = run_naive_serial_lru_baseline(
            ds, max_total_tokens=pt.max_total_tokens, page_size=16
        )
        assert pt.hit_rate == pytest.approx(serial.token_weighted_hit_rate, abs=1e-12)
        assert pt.cached_tokens == serial.total_cached_tokens
    rates = [pt.hit_rate for pt in mrc_points]
    assert rates == sorted(rates)


def test_shards_mrc_rate_one_upper_bounds_and_samples_cleanly():
    sample = Path(__file__).resolve().parents[1] / "data/sample/weka_mini.jsonl.gz"
    ds = load_dataset(sample)
    caps = [28672, 45056, 61440]
    exact = compute_exact_lru_mrc(ds, caps, page_size=16)
    shards_full = compute_shards_mrc(ds, caps, page_size=16, sampling_rate=1.0)
    shards_10 = compute_shards_mrc(ds, caps, page_size=16, sampling_rate=0.1)
    assert len(shards_full.points) == len(caps)
    assert len(shards_10.points) == len(caps)
    assert shards_full.sampled_requests == ds.total_turns()
    assert 0 < shards_10.sampled_requests <= ds.total_turns()
    for ex, sf in zip(exact, shards_full.points, strict=True):
        assert sf.hit_rate >= ex.hit_rate - 1e-9
    rates_10 = [pt.hit_rate for pt in shards_10.points]
    assert rates_10 == sorted(rates_10)


def test_ordered_serial_lru_matches_exact_mrc_under_custom_order():
    ds = build_synthetic_reconciliation_dataset(block_size=64)
    turn_order = [t.turn_id for s in reversed(ds.sessions) for t in s.turns]
    _, ordered_sum = run_ordered_serial_lru_baseline(
        ds, max_total_tokens=2048, page_size=16, turn_order=turn_order
    )
    mrc = compute_exact_lru_mrc(ds, [2048], page_size=16, turn_order=turn_order)
    assert mrc[0].hit_rate == pytest.approx(ordered_sum.token_weighted_hit_rate, abs=1e-12)


def test_shards_rate_one_matches_exact_on_non_page_aligned_prompt():
    toks = list(range(100, 117))
    s = AgenticSession(
        session_id="s0",
        trace_id="t0",
        scope_id="t0",
        role=SessionRole.MAIN,
        arrival_time_s=0.0,
        turns=[
            AgenticTurn(turn_id="t0", turn_index=0, input_len=17, output_len=1, input_token_ids=toks),
            AgenticTurn(turn_id="t1", turn_index=1, input_len=17, output_len=1, input_token_ids=toks),
        ],
    )
    ds = AgenticTraceDataset(metadata=TraceMetadata(dataset_name="unaligned"), sessions=[s])
    exact = compute_exact_lru_mrc(ds, [64], page_size=16)[0]
    shards = compute_shards_mrc(ds, [64], page_size=16, sampling_rate=1.0).points[0]
    assert exact.cached_tokens == 16
    assert shards.cached_tokens == 16
    assert shards.hit_rate == pytest.approx(exact.hit_rate, abs=1e-12)
