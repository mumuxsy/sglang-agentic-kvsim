from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from sglang_agentic_kvsim.cli import main as cli_main
from sglang_agentic_kvsim.evaluation import (
    classify_divergence_root_cause,
    compute_miss_attribution,
    locate_first_divergence,
)
from sglang_agentic_kvsim.presets import resolve_preset
from sglang_agentic_kvsim.replay.records import RequestExecutionRecord
from sglang_agentic_kvsim.simulator import (
    CUSTOM_POLICY_SPECS,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    list_custom_policies,
    prepare_sglang_custom_policy_env,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import load_dataset

HAS_HISIM = (
    importlib.util.find_spec("sglang") is not None
    and importlib.util.find_spec("sglang_simulator") is not None
)


def _rec(
    turn_id: str,
    *,
    submit: float,
    finish: float,
    prompt: int = 1024,
    cached: int = 512,
    host: int = 0,
    lcp: int | None = 512,
    sha: str = "abc",
    free: int | None = 4096,
    evicted: int = 0,
) -> RequestExecutionRecord:
    dev = max(0, cached - host)
    return RequestExecutionRecord(
        request_id=turn_id,
        session_id="s0",
        trace_id="t0",
        turn_id=turn_id,
        turn_index=0,
        role="main",
        priority=0,
        submit_time_s=submit,
        finish_time_s=finish,
        e2e_latency_s=finish - submit,
        expected_input_len=prompt,
        prompt_tokens=prompt,
        expected_output_len=16,
        completion_tokens=16,
        cached_tokens=cached,
        cached_tokens_device=dev,
        cached_tokens_host=host,
        cached_tokens_storage=0,
        input_sha256=sha,
        prefix_lcp_with_prev_turn=lcp,
        free_tokens_at_admit=free,
        evicted_tokens_before_admit=evicted,
    )


def test_divergence_root_cause_classification_categories() -> None:
    srv_ok = [_rec("t0", submit=0.0, finish=0.5, cached=512)]
    sim_ok = [_rec("t0", submit=0.0, finish=0.5, cached=512)]
    rep_ok = locate_first_divergence(srv_ok, sim_ok)
    assert rep_ok.root_cause is not None
    assert rep_ok.root_cause.category == "EXACT_MATCH"
    assert rep_ok.root_cause.severity == "none"

    sim_bad_sha = [_rec("t0", submit=0.0, finish=0.5, cached=512, sha="zzz")]
    rep_mismatch = locate_first_divergence(srv_ok, sim_bad_sha)
    assert rep_mismatch.root_cause is not None
    assert rep_mismatch.root_cause.category == "INPUT_OR_CONTRACT_MISMATCH"

    srv_cliff = [_rec("t0", submit=0.0, finish=1.0, prompt=4096, cached=3072, lcp=3072)]
    sim_cliff = [
        _rec("t0", submit=0.01, finish=1.01, prompt=4096, cached=1024, lcp=3072, free=512, evicted=2048)
    ]
    rep_cliff = locate_first_divergence(srv_cliff, sim_cliff)
    assert rep_cliff.root_cause is not None
    assert rep_cliff.root_cause.category == "CAPACITY_CLIFF_BOUNDARY"

    srv_race = [
        _rec("t0", submit=0.0, finish=0.4, cached=512),
        _rec("t1", submit=0.05, finish=0.8, cached=512),
        _rec("t2", submit=0.9, finish=1.2, cached=512),
    ]
    sim_race = [
        _rec("t0", submit=0.0, finish=0.7, cached=512),
        _rec("t1", submit=0.05, finish=0.3, cached=512),
        _rec("t2", submit=1.1, finish=1.4, cached=256),
    ]
    rep_race = locate_first_divergence(srv_race, sim_race)
    assert rep_race.root_cause is not None
    assert rep_race.root_cause.category == "TIMING_RACE_CONCURRENCY"
    override_cliff = classify_divergence_root_cause(rep_race, cliff_swing_pp=2.5)
    assert override_cliff.category == "CAPACITY_CLIFF_BOUNDARY"

    srv_tie = [_rec("t0", submit=0.0, finish=0.5, prompt=2048, cached=1024)]
    sim_tie = [_rec("t0", submit=0.005, finish=0.505, prompt=2048, cached=1008, free=8192, evicted=0)]
    rep_tie = locate_first_divergence(srv_tie, sim_tie)
    assert rep_tie.root_cause is not None
    assert rep_tie.root_cause.category == "EVICTION_TIE_OR_POLICY_ORDER"


def test_miss_attribution_exact_token_conservation() -> None:
    records = [
        _rec("t0", submit=0.0, finish=0.5, prompt=1000, cached=0, lcp=None),
        _rec("t1", submit=0.6, finish=1.0, prompt=1500, cached=800, host=200, lcp=960),
        _rec("t2", submit=1.1, finish=1.5, prompt=1000, cached=640, host=0, lcp=320),
    ]
    attr = compute_miss_attribution(records, page_size=16)
    assert attr.total_prompt_tokens == 3500
    assert (
        attr.device_hit_tokens
        + attr.host_recovered_tokens
        + attr.storage_recovered_tokens
        + attr.compulsory_miss_tokens
        + attr.capacity_miss_tokens
        == attr.total_prompt_tokens
    )
    assert attr.host_recovered_tokens == 200
    assert attr.capacity_miss_tokens == 160
    assert attr.cross_session_bonus_tokens == 320


def test_cli_diagnose_with_miss_attribution(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    srv_path = tmp_path / "srv.jsonl"
    sim_path = tmp_path / "sim.jsonl"
    srv_path.write_text(_rec("t0", submit=0.0, finish=0.5, prompt=1024, cached=512, lcp=640).model_dump_json() + "\n", encoding="utf-8")
    sim_path.write_text(_rec("t0", submit=0.0, finish=0.5, prompt=1024, cached=512, lcp=640).model_dump_json() + "\n", encoding="utf-8")
    rc = cli_main(
        [
            "diagnose",
            "--server-records",
            str(srv_path),
            "--sim-records",
            str(sim_path),
            "--miss-attribution",
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["root_cause"]["category"] == "EXACT_MATCH"
    assert data["server_miss_attribution"]["capacity_miss_tokens"] == 128

    rep_empty = locate_first_divergence([], [])
    assert rep_empty.root_cause is not None
    assert rep_empty.root_cause.category == "NO_VALID_TURNS"

    rep_tol = locate_first_divergence(
        [_rec("t0", submit=0.0, finish=0.5, prompt=1024, cached=512)],
        [_rec("t0", submit=0.0, finish=0.5, prompt=1024, cached=500)],
        token_tolerance=32,
    )
    assert rep_tol.root_cause is not None
    assert rep_tol.root_cause.category == "WITHIN_TOLERANCE"

    attr_no_lcp = compute_miss_attribution(
        [
            _rec("t0", submit=0.0, finish=0.5, prompt=1024, cached=256, lcp=None),
            _rec("t1", submit=0.6, finish=1.1, prompt=1024, cached=256, lcp=None),
        ],
        page_size=16,
    )
    assert attr_no_lcp.lcp_coverage_ratio == 0.0
    assert "prefix_lcp_with_prev_turn" in attr_no_lcp.attribution_note

    srv_dir = tmp_path / "pg1_srv"
    sim_dir = tmp_path / "pg1_sim"
    srv_dir.mkdir()
    sim_dir.mkdir()
    (srv_dir / "summary.json").write_text(json.dumps({"page_size": 1}), encoding="utf-8")
    (srv_dir / "records.jsonl").write_text(
        _rec("t0", submit=0.0, finish=0.5, prompt=1024, cached=500, lcp=605).model_dump_json() + "\n",
        encoding="utf-8",
    )
    (sim_dir / "records.jsonl").write_text(
        _rec("t0", submit=0.0, finish=0.5, prompt=1024, cached=500, lcp=605).model_dump_json() + "\n",
        encoding="utf-8",
    )
    rc_pg1 = cli_main(
        [
            "diagnose",
            "--server-records",
            str(srv_dir / "records.jsonl"),
            "--sim-records",
            str(sim_dir / "records.jsonl"),
            "--miss-attribution",
        ]
    )
    assert rc_pg1 == 0
    pg1_out = json.loads(capsys.readouterr().out)
    assert pg1_out["server_miss_attribution"]["page_size"] == 1
    assert pg1_out["server_miss_attribution"]["capacity_miss_tokens"] == 105


def test_custom_policy_metadata_config_and_env_bridge(tmp_path: Path) -> None:
    specs = list_custom_policies()
    names = {s["name"] for s in specs}
    assert {"priority_slru", "trunk_slru", "ws_srpt", "invested_ws"}.issubset(names)

    cfg = SimulationConfig(
        model_path="/tmp/dummy",
        max_total_tokens=4096,
        custom_eviction_strategy="WS_SRPT",
        custom_eviction_config={"stale_window": 128.0},
    )
    assert cfg.custom_eviction_strategy == "ws_srpt"

    with pytest.raises(ValueError, match="Unknown custom_eviction_strategy"):
        SimulationConfig(
            model_path="/tmp/dummy",
            max_total_tokens=4096,
            custom_eviction_strategy="nonexistent_policy",
        )

    env, boot_dir = prepare_sglang_custom_policy_env(
        "ws_srpt",
        {"stale_window": 128.0},
        base_env={"PYTHONPATH": "/existing/path"},
        bootstrap_dir=tmp_path / "boot",
    )
    assert (boot_dir / "sitecustomize.py").is_file()
    assert env["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"] == "kvsim_custom"
    assert env["KVSIM_CUSTOM_EVICTION_POLICY"] == "ws_srpt"
    assert env["PYTHONPATH"].startswith(str(boot_dir))


@pytest.mark.skipif(not HAS_HISIM, reason="requires sglang and sglang_simulator")
@pytest.mark.parametrize("policy_name", sorted(CUSTOM_POLICY_SPECS))
def test_custom_policies_run_end_to_end_in_hisim(policy_name: str) -> None:
    ds = load_dataset("sample:weka-mini")
    preset = resolve_preset("qwen3-0.6b-rtx4090")
    cfg = SimulationConfig(
        model_path=preset["model_path"],
        max_total_tokens=28672,
        custom_eviction_strategy=policy_name,
        custom_eviction_config={"stale_window": 256.0, "protected_threshold": 2},
        send_priority=True,
        predictor=PredictorConfig(
            kind=PredictorKind.CALIBRATED_ML,
            artifact_path=preset["predictor_artifact"],
        ),
    )
    records, summary = run_closed_loop_simulation(ds, cfg)
    assert summary.num_failed == 0
    assert summary.policy == policy_name
    assert summary.num_requests == len(records)
    assert 0.0 <= summary.token_weighted_hit_rate <= 1.0
