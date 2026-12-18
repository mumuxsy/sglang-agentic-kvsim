from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest
from aiohttp import web

from sglang_agentic_kvsim.evaluation import locate_first_divergence
from sglang_agentic_kvsim.replay import (
    ClosedLoopReplayer,
    EffectiveServerConfig,
    ReplayConfig,
    RequestExecutionRecord,
)
from sglang_agentic_kvsim.simulator import (
    ClosedLoopAgenticEngine,
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    check_artifact_compatibility,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.simulator.predictor import (
    CalibratedBatchLatencyModel,
    fit_calibrated_latency_model,
)
from sglang_agentic_kvsim.trace import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    DeterministicBlockTokenCodec,
    OutputReconciliationMode,
    SessionRole,
    TraceMetadata,
    build_exact_output_dataset,
    build_synthetic_reconciliation_dataset,
)


def test_overlap_schedule_enabled_produces_exact_outputs():
    cfg_dir = Path(__file__).resolve().parents[1] / "configs/models/qwen3_0_6b"
    if not cfg_dir.is_dir():
        pytest.skip("Missing offline model config fixture")
    if importlib.util.find_spec("sglang_simulator") is None:
        pytest.skip("sglang_simulator not installed")

    ds = build_synthetic_reconciliation_dataset(block_size=64)
    sim_cfg = SimulationConfig(
        model_path=str(cfg_dir),
        eviction_policy=EvictionPolicy.LRU,
        max_total_tokens=2048,
        page_size=16,
        chunked_prefill_size=256,
        max_running_requests=4,
        disable_overlap_schedule=False,
        predictor=PredictorConfig(kind=PredictorKind.LINEAR),
    )
    recs, summary = run_closed_loop_simulation(ds, sim_cfg)
    assert summary.num_failed == 0
    assert summary.num_succeeded == ds.total_turns()
    assert summary.server_config is not None
    assert summary.server_config.disable_overlap_schedule is False
    assert all(r.completion_tokens == r.expected_output_len for r in recs)


def test_strict_exact_output_validation_and_dataset_builder():
    ds = build_synthetic_reconciliation_dataset(block_size=64)
    codec = DeterministicBlockTokenCodec.from_metadata(ds.metadata)
    engine = ClosedLoopAgenticEngine(
        ds,
        codec,
        OutputReconciliationMode.EXACT_OUTPUT,
        strict_exact_output=True,
    )
    with pytest.raises(ValueError, match="recorded_output_token_ids"):
        engine.pop_ready(10.0)

    recorded = {
        turn.turn_id: [1200 + i + idx for idx in range(turn.output_len)]
        for i, session in enumerate(ds.sessions)
        for turn in session.turns
    }
    chained = build_exact_output_dataset(ds, recorded, chain_history=True)
    strict_engine = ClosedLoopAgenticEngine(
        chained,
        DeterministicBlockTokenCodec.from_metadata(chained.metadata),
        OutputReconciliationMode.EXACT_OUTPUT,
        strict_exact_output=True,
    )
    ready = strict_engine.pop_ready(0.0)
    assert len(ready) == 2
    assert ready[0].expected_output_ids == recorded[ready[0].turn_id]
    main_session = chained.sessions[0]
    t0 = main_session.turns[0]
    t1 = main_session.turns[1]
    assert t0.input_token_ids is not None
    assert t1.input_token_ids is not None
    expected_prefix = t0.input_token_ids + recorded[t0.turn_id]
    assert t1.input_token_ids[: len(expected_prefix)] == expected_prefix


def test_artifact_metadata_roundtrip_and_compatibility_warnings(tmp_path: Path):
    rows = []
    t = 10.0
    for i in range(25):
        e = 64 * (i % 4 + 1)
        p = 128 * (i // 4)
        lat_ms = 6.0 + 0.02 * e + 0.00001 * e * (p + e / 2)
        rows.append(
            {
                "prefill_count": 1,
                "request_infos": [{"extend_input_len": e, "prefix_indices_len": p}],
                "iter_latency": lat_ms / 1000.0,
                "start_timestamp": t,
                "end_timestamp": t + lat_ms / 1000.0,
            }
        )
        t += lat_ms / 1000.0 + 0.001
    out_path = tmp_path / "cal_with_meta.json"
    meta = {
        "model_name": "Qwen3-1.7B",
        "attention_backend": "triton",
        "disable_decode_cuda_graph": False,
        "page_size": 16,
    }
    fit_calibrated_latency_model(rows, out_path, metadata=meta)
    model = CalibratedBatchLatencyModel(
        PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=str(out_path))
    )
    assert model.artifact_metadata == meta
    same_srv = EffectiveServerConfig(
        model_path="/models/Qwen3-1.7B",
        max_total_tokens=45056,
        page_size=16,
        attention_backend="triton",
        disable_decode_cuda_graph=False,
    )
    assert check_artifact_compatibility(model.artifact_metadata, same_srv) == []
    diff_srv = EffectiveServerConfig(
        model_path="/models/Qwen3-0.6B",
        max_total_tokens=45056,
        page_size=1,
        attention_backend="flashinfer",
        disable_decode_cuda_graph=True,
    )
    warns = check_artifact_compatibility(model.artifact_metadata, diff_srv)
    assert len(warns) == 4


def test_divergence_request_level_abs_diff_and_cancellation_gap():
    def rec(turn_id: str, sub: float, fin: float, cached: int) -> RequestExecutionRecord:
        return RequestExecutionRecord(
            request_id=turn_id,
            session_id="s",
            trace_id="t",
            turn_id=turn_id,
            turn_index=0,
            submit_time_s=sub,
            finish_time_s=fin,
            e2e_latency_s=fin - sub,
            expected_input_len=1000,
            prompt_tokens=1000,
            expected_output_len=8,
            completion_tokens=8,
            cached_tokens=cached,
            input_sha256="abc",
        )

    srv = [rec("t0", 0.0, 1.0, 500), rec("t1", 1.0, 2.0, 100)]
    sim = [rec("t0", 0.0, 1.0, 100), rec("t1", 1.0, 2.0, 500)]
    report = locate_first_divergence(srv, sim)
    assert report.net_signed_diff_pp == pytest.approx(0.0, abs=1e-6)
    assert report.request_level_abs_diff_pp == pytest.approx(40.0, abs=1e-6)
    assert report.cancellation_gap_pp == pytest.approx(40.0, abs=1e-6)
    assert report.divergent_turn_count == 2
    assert report.total_matched_turns == 2


def test_deterministic_replayer_dispatch_and_output_recording():
    async def run_test():
        seen_order: list[int] = []

        async def get_info(_request):
            return web.json_response(
                {
                    "model_path": "mock-model",
                    "max_total_num_tokens": 4096,
                    "page_size": 16,
                    "radix_eviction_policy": "lru",
                    "attention_backend": "triton",
                    "disable_decode_cuda_graph": False,
                }
            )

        async def flush(_request):
            return web.Response(status=200)

        async def generate(request):
            body = await request.json()
            ids = body["input_ids"]
            max_new = body["sampling_params"]["max_new_tokens"]
            seen_order.append(len(ids))
            await asyncio.sleep(0.01)
            out = [700 + i for i in range(max_new)]
            return web.json_response(
                {
                    "output_ids": out,
                    "meta_info": {
                        "prompt_tokens": len(ids),
                        "completion_tokens": len(out),
                        "cached_tokens": 0,
                    },
                }
            )

        app = web.Application()
        app.router.add_get("/get_server_info", get_info)
        app.router.add_post("/flush_cache", flush)
        app.router.add_post("/generate", generate)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            s1 = AgenticSession(
                session_id="s1",
                trace_id="t1",
                scope_id="t1",
                role=SessionRole.SUBAGENT,
                arrival_time_s=0.05,
                turns=[AgenticTurn(turn_id="s1:0", turn_index=0, input_len=128, output_len=4, hash_ids=[1, 2])],
            )
            s2 = AgenticSession(
                session_id="s2",
                trace_id="t1",
                scope_id="t1",
                role=SessionRole.SUBAGENT,
                arrival_time_s=0.05,
                turns=[AgenticTurn(turn_id="s2:0", turn_index=0, input_len=64, output_len=4, hash_ids=[3])],
            )
            ds = AgenticTraceDataset(metadata=TraceMetadata(dataset_name="disp"), sessions=[s1, s2])
            replayer = ClosedLoopReplayer(
                ReplayConfig(
                    base_url=f"http://127.0.0.1:{port}",
                    scrape_metrics=False,
                    record_output_token_ids=True,
                    deterministic_dispatch=True,
                )
            )
            records, summary = await replayer.run(ds)
            assert summary.num_failed == 0
            assert summary.server_config is not None
            assert summary.server_config.attention_backend == "triton"
            assert summary.server_config.disable_decode_cuda_graph is False
            assert seen_order == [128, 64]
            by_id = {r.turn_id: r for r in records}
            assert by_id["s1:0"].output_token_ids == [700, 701, 702, 703]
            assert by_id["s1:0"].logical_ready_time_s == pytest.approx(0.05)
        finally:
            await runner.cleanup()

    asyncio.run(run_test())
