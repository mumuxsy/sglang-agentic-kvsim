import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("sglang") is None
    or importlib.util.find_spec("sglang_simulator") is None,
    reason="requires optional sglang and sglang-simulator runtime",
)

from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    run_closed_loop_simulation,
    run_simulations,
)
from sglang_agentic_kvsim.simulator.predictor import fit_calibrated_latency_model
from sglang_agentic_kvsim.trace.schema import AgenticTraceDataset, OutputReconciliationMode
from sglang_agentic_kvsim.trace.token_codec import token_ids_sha256

MODEL = str(Path(__file__).resolve().parents[1] / "configs" / "models" / "qwen3_0_6b")


def workload() -> AgenticTraceDataset:
    base = [1000] * 192
    prompts = [base, base, base + [1] * 16 + [1100]] + [[v] * 192 for v in range(1200, 1205)]
    turns = [
        {
            "turn_id": f"t{i}",
            "turn_index": i,
            "priority": 2 if i < 3 else 1,
            "input_token_ids": ids,
            "input_len": len(ids),
            "output_len": 17 if i == 1 else 3,
            "think_time_s": 0.25,
            "recorded_output_token_ids": [1] * 17 if i == 1 else None,
        }
        for i, ids in enumerate(prompts)
    ]
    return AgenticTraceDataset(
        metadata={"dataset_name": "cpu"},
        sessions=[
            {
                "session_id": "a",
                "trace_id": "a",
                "scope_id": "a",
                "arrival_time_s": 1,
                "turns": turns,
            }
        ],
    )


@pytest.mark.parametrize("policy", list(EvictionPolicy))
def test_paged_cache(policy, tmp_path: Path):
    dataset = workload()
    config = SimulationConfig(
        model_path=MODEL,
        max_total_tokens=512,
        chunked_prefill_size=128,
        max_running_requests=4,
        eviction_policy=policy,
        enable_priority_scheduling=policy == EvictionPolicy.PRIORITY,
        send_priority=policy == EvictionPolicy.PRIORITY,
        eviction_policy_config={"threshold": 256, "next_prompt_estimate": 64}
        if policy == EvictionPolicy.TLRU
        else None,
    )
    records, summary = run_closed_loop_simulation(dataset, config, output_dir=tmp_path)
    assert summary.policy == policy
    assert summary.policy_config == config.eviction_policy_config
    assert summary.server_config.enable_priority_scheduling == config.enable_priority_scheduling
    assert summary.server_config.chunked_prefill_size == 128
    assert summary.server_config.enable_session_radix_cache is False
    assert summary.server_config.page_size == 16
    assert summary.num_succeeded == dataset.total_turns()
    assert records[0].submit_time_s == 1
    assert records[0].first_token_time_s == pytest.approx(1.00976)
    assert records[0].free_tokens_at_admit == 512
    assert records[0].protected_size_at_admit == records[0].evictable_size_at_admit == 0
    assert records[1].submit_time_s == records[0].finish_time_s + 0.25
    aligned = (records[1].prompt_tokens - 1) // config.page_size * config.page_size
    assert records[1].cached_tokens == records[1].first_chunk_cached_tokens == aligned == 176
    assert records[2].cached_tokens == 192
    assert records[1].output_sha256 != token_ids_sha256([1] * 17)
    assert records[-1].evicted_tokens_before_admit > 0
    assert summary.token_weighted_hit_rate == (176 + 192) / dataset.total_input_tokens()
    assert summary.predictor_fallback_rate == 0
    assert json.loads((tmp_path / "summary.json").read_text()) == summary.model_dump(mode="json")
    assert [json.loads(row) for row in (tmp_path / "records.jsonl").read_text().splitlines()] == [
        r.model_dump(mode="json") for r in records
    ]
    if policy == EvictionPolicy.LRU:
        repeated, _ = run_closed_loop_simulation(dataset, config)
        assert repeated == records
        exact, _ = run_closed_loop_simulation(
            dataset,
            config.model_copy(update={"output_mode": OutputReconciliationMode.EXACT_OUTPUT}),
        )
        assert exact[1].output_sha256 == token_ids_sha256([1] * 17)
        assert exact[2].cached_tokens == 208


@pytest.mark.parametrize("kind", [PredictorKind.CALIBRATED_ML, PredictorKind.REPLAY_KNN])
def test_agents_share_a_batch(kind, tmp_path):
    def make_turn(name, length=2):
        return {
            "turn_id": name,
            "turn_index": 0,
            "input_len": 32,
            "hash_ids": [7],
            "output_len": length,
        }

    parent = {
        "session_id": "parent",
        "scope_id": "p",
        "trace_id": "fanout",
        "turns": [
            make_turn("start"),
            {
                **make_turn("join", 0),
                "turn_index": 1,
                "think_time_s": 2,
                "wait_for_session_ids": ["z", "a"],
            },
        ],
    }
    children = [
        {
            "session_id": sid,
            "scope_id": sid,
            "trace_id": "fanout",
            "role": "subagent",
            "parent_session_id": "parent",
            "spawn_after_turn_id": "start",
            "spawn_delay_s": 1,
            "turns": [make_turn(sid, count)],
        }
        for sid, count in [("z", 3), ("a", 2)]
    ]
    dataset = AgenticTraceDataset(metadata={"dataset_name": "agents"}, sessions=[parent, *children])
    artifact = tmp_path / "model.json"
    fit_calibrated_latency_model(
        [
            {
                "forward_mode": 1,
                "request_infos": [{"extend_input_len": 32, "prefix_indices_len": 0}],
                "iter_latency": 0.004,
            },
            {
                "forward_mode": 2,
                "request_infos": [{"extend_input_len": 1, "prefix_indices_len": 32}],
                "iter_latency": 0.002,
            },
        ],
        artifact,
    )
    config = SimulationConfig(
        model_path=MODEL,
        max_total_tokens=2048,
        predictor=PredictorConfig(kind=kind, artifact_path=str(artifact)),
    )
    records, summary = run_closed_loop_simulation(dataset, config)
    start, z, a, join = records
    assert start.finish_time_s == pytest.approx(0.006)
    assert (z.turn_id, a.turn_id) == ("z", "a")
    assert z.submit_time_s == a.submit_time_s == start.finish_time_s + 1
    assert z.first_token_time_s == a.first_token_time_s
    assert z.finish_time_s > a.finish_time_s
    assert join.submit_time_s == z.finish_time_s + 2
    assert join.completion_tokens == 0 and join.first_token_time_s is None
    assert summary.extra["predictor"]["predictions"] == 6
    assert summary.predictor_fallback_rate == 4 / 6


def test_batch_matches_single_runs_and_reports_worker_failure():
    dataset = workload()
    configs = [
        SimulationConfig(
            model_path=MODEL,
            max_total_tokens=capacity,
            chunked_prefill_size=128,
            max_running_requests=4,
            eviction_policy=policy,
        )
        for capacity in (512, 1024)
        for policy in (EvictionPolicy.LRU, EvictionPolicy.SLRU)
    ]
    batch = run_simulations(dataset, configs, workers=3)
    assert [(s.max_total_tokens, s.policy) for _, s in batch] == [
        (c.max_total_tokens, c.eviction_policy.value) for c in configs
    ]
    for config, (records, _) in zip(configs, batch, strict=True):
        assert run_closed_loop_simulation(dataset, config)[0] == records

    broken = configs[0].model_copy(update={"model_path": "/missing/model"})
    with pytest.raises(RuntimeError, match="Local model path not found"):
        run_simulations(dataset, [configs[0], broken], workers=2)
