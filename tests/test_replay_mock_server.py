import asyncio
import json
from graphlib import CycleError

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from sglang_agentic_kvsim.replay import (
    ClosedLoopReplayer,
    ReplayConfig,
    compute_prometheus_delta_hit_rate,
    inspect_server_config,
    parse_prometheus_metrics,
)
from sglang_agentic_kvsim.trace import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    DeterministicBlockTokenCodec,
    TraceMetadata,
    token_ids_sha256,
)


class MockServer:
    def __init__(self):
        self.info = {
            "server_args": {
                "model_path": "mock",
                "max_total_tokens": 999,
                "radix_eviction_policy": "slru",
                "radix_eviction_policy_config": '{"protected_threshold": 3}',
                "page_size": 4,
                "chunked_prefill_size": 32,
                "schedule_policy": "lpm",
                "enable_priority_scheduling": True,
                "disable_overlap_schedule": True,
                "enable_session_radix_cache": True,
                "max_running_requests": 9,
            },
            "internal_states": [{"max_total_num_tokens": 128}],
        }
        self.app = web.Application()
        self.app.router.add_get("/get_server_info", self.get_info)
        self.app.router.add_post("/flush_cache", self.flush)
        self.app.router.add_get("/metrics", self.metrics)
        self.app.router.add_post("/generate", self.generate)
        self.app.router.add_post("/v1/chat/completions", self.chat)
        self.calls = []
        self.flushes = self.samples = 0
        self.prompt = 100
        self.cached = 10
        self.failures = {}
        self.metrics_available = True

    async def get_info(self, request):
        return web.json_response(self.info)

    async def flush(self, request):
        self.flushes += 1
        return web.Response()

    async def metrics(self, request):
        self.samples += 1
        if not self.metrics_available:
            raise web.HTTPServiceUnavailable()
        return web.Response(
            text=(
                f"sglang:prompt_tokens_total {self.prompt}\n"
                f'sglang:cached_tokens_total{{cache_source="device"}} {self.cached}\n'
                "sglang:cache_hit_rate 0.25\n"
            )
        )

    async def generate(self, request):
        body = await request.json()
        self.calls.append(body)
        failure = self.failures.get(len(self.calls))
        if failure == "500":
            raise web.HTTPInternalServerError()
        if failure == "timeout":
            await asyncio.sleep(0.3)
        if failure == "missing":
            return web.json_response({})
        await asyncio.sleep(0.015)
        size = len(body["input_ids"])
        self.prompt += size
        self.cached += 2
        return web.json_response(
            {
                "meta_info": {"prompt_tokens": size, "cached_tokens": 2, "completion_tokens": 1},
                "output_ids": [42],
            }
        )

    async def chat(self, request):
        body = await request.json()
        self.calls.append(body)
        return web.json_response(
            {
                "choices": [{"message": {"role": "assistant", "content": "live"}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 6},
                },
            }
        )

    async def replay(self, dataset, output_dir=None, **options):
        async with TestServer(self.app) as server:
            config = ReplayConfig(str(server.make_url("/")), **options)
            return await asyncio.wait_for(ClosedLoopReplayer(config).run(dataset, output_dir), 3)


def turn(name, index=0, **kwargs):
    return AgenticTurn(
        turn_id=name, turn_index=index, input_len=4, output_len=1, hash_ids=[1], **kwargs
    )


def session(name, turns, **kwargs):
    return AgenticSession(session_id=name, trace_id="trace", scope_id=name, turns=turns, **kwargs)


def dataset(*sessions):
    return AgenticTraceDataset(metadata=TraceMetadata(dataset_name="test"), sessions=list(sessions))


@pytest.mark.parametrize(
    "layout",
    [
        {"max_total_tokens": 128},
        {"max_total_num_tokens": 128},
        {"server_args": {"max_total_num_tokens": 128}},
        {"server_args": {"max_total_tokens": 128}},
    ],
)
def test_config_layouts(layout):
    async def inspect():
        mock = MockServer()
        mock.info = {"model_path": "mock", **layout}
        async with TestServer(mock.app) as server, aiohttp.ClientSession() as http:
            return await inspect_server_config(http, str(server.make_url("/")))

    assert asyncio.run(inspect()).max_total_tokens == 128


def test_prometheus_sources_and_unlabelled_totals():
    before = parse_prometheus_metrics("sglang:prompt_tokens_total 10", 1)
    after = parse_prometheus_metrics(
        'sglang:prompt_tokens_total{model="a,b}"} 1e1 1234\n'
        'sglang:prompt_tokens_total{model="b"} 20\n'
        "sglang:prompt_tokens_total NaN\n"
        "sglang:generation_tokens_total 2\n"
        'sglang:cached_tokens_total{cache_source="device"} 4\n'
        'sglang:cached_tokens_total{model="b", cache_source="host"} 2\n'
        'sglang:cached_tokens_total{cache_source="storage"} 1\n'
        'sglang:cache_hit_rate{worker="1"} 0.6\n'
        'sglang:cache_hit_rate{worker="2"} 0.4\n'
        "sglang:cache_hit_rate invalid\n",
        2,
    )
    assert after.generation_tokens_total == 2
    assert after.cache_hit_rate_gauge == 0.5
    assert after.cached_tokens_all_total == 0
    assert after.cached_tokens_host_total == 2
    assert compute_prometheus_delta_hit_rate(before, after) == 0.35
    assert compute_prometheus_delta_hit_rate(after, after) is None
    total = parse_prometheus_metrics(
        "sglang:prompt_tokens_total 30\nsglang:cached_tokens_total 7\nsglang:cached_tokens_total 3",
        3,
    )
    assert compute_prometheus_delta_hit_rate(before, total) == 0.5


@pytest.mark.parametrize("limit", [None, 1])
def test_fanout_join_and_metrics(tmp_path, limit):
    mock = MockServer()
    parent = session(
        "p",
        [
            turn("start"),
            turn("join", 1, wait_for_session_ids=["a", "b"], priority=0),
            turn("end", 2, think_time_s=0.03),
        ],
        arrival_time_s=0.02,
        priority=9,
    )
    children = [
        session(
            name,
            [turn(name)],
            role="subagent",
            parent_session_id="p",
            spawn_after_turn_id="start",
            spawn_delay_s=0.02,
        )
        for name in ("a", "b")
    ]
    trace = dataset(*children, parent)
    records, summary = asyncio.run(
        mock.replay(
            trace,
            tmp_path,
            send_priority=True,
            temperature=0.2,
            gauge_poll_interval_s=0.01,
            max_concurrent_requests=limit,
        )
    )
    assert mock.flushes == 1 and mock.samples > 2
    assert summary.num_succeeded == 5
    assert summary.prometheus_delta_hit_rate == summary.token_weighted_hit_rate == 0.5
    assert summary.gauge_mean_hit_rate == 0.25
    config = summary.server_config
    assert config.max_total_tokens == 128 and config.page_size == 4
    assert config.enable_session_radix_cache and config.disable_overlap_schedule
    assert config.enable_priority_scheduling and config.max_running_requests == 9
    assert config.schedule_policy == "lpm" and config.chunked_prefill_size == 32
    assert summary.policy_config == {"protected_threshold": 3} and summary.policy == "slru"
    first, a, b, join, end = records
    assert first.submit_time_s >= 0.019
    assert a.submit_time_s - first.finish_time_s >= 0.019
    assert b.submit_time_s - first.finish_time_s >= 0.019
    assert (b.submit_time_s >= a.finish_time_s) == (limit == 1)
    assert join.submit_time_s >= max(a.finish_time_s, b.finish_time_s)
    assert end.submit_time_s - join.finish_time_s >= 0.029
    assert join.prefix_lcp_with_prev_turn == 4
    assert mock.calls[0]["priority"] == 9 and mock.calls[-2]["priority"] == 0
    assert mock.calls[0]["sampling_params"] == {
        "max_new_tokens": 1,
        "ignore_eos": True,
        "temperature": 0.2,
    }
    codec = DeterministicBlockTokenCodec.from_metadata(trace.metadata)
    assert mock.calls[0]["input_ids"] == codec.materialize_turn_input_ids(parent, parent.turns[0])
    assert first.input_sha256 == token_ids_sha256(mock.calls[0]["input_ids"])
    assert first.output_sha256 == token_ids_sha256([42])
    assert json.loads((tmp_path / "summary.json").read_text()) == summary.model_dump(mode="json")


@pytest.mark.parametrize("fixed,expected", [(True, "fixed"), (False, "live")])
def test_chat_history(fixed, expected):
    mock = MockServer()
    turns = [
        AgenticTurn(
            turn_id=str(i),
            turn_index=i,
            input_len=10,
            output_len=1,
            messages=[{"role": "user", "content": str(i)}],
            recorded_assistant_text="fixed",
        )
        for i in range(2)
    ]
    records, summary = asyncio.run(
        mock.replay(
            dataset(session("chat", turns)),
            backend="openai_chat",
            use_recorded_assistant=fixed,
            scrape_metrics=False,
            flush_before_run=False,
        )
    )
    assert mock.flushes == mock.samples == 0
    assert mock.calls[1] == {
        "messages": [
            *turns[0].messages,
            {"role": "assistant", "content": expected},
            *turns[1].messages,
        ],
        "model": "mock",
        "temperature": 0,
        "ignore_eos": True,
        "max_tokens": 1,
    }
    assert summary.token_weighted_hit_rate == 0.6
    assert records[1].cached_tokens == 6


def test_failed_requests_remain_in_output(tmp_path):
    mock = MockServer()
    mock.failures = {1: "500", 2: "timeout", 3: "missing"}
    trace = dataset(session("p", [turn(str(i), i) for i in range(4)]))
    records, summary = asyncio.run(mock.replay(trace, tmp_path, request_timeout_s=0.1))
    assert summary.num_requests == 4 and summary.num_failed == 3
    assert summary.total_prompt_tokens == 4 and summary.num_succeeded == 1
    assert "500" in records[0].error and "Timeout" in records[1].error
    assert "meta_info" in records[2].error
    assert all("priority" not in body for body in mock.calls)
    saved = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert saved == [r.model_dump(mode="json") for r in records]


def test_cycle_rejected_before_network_io():
    trace = dataset(session("p", [turn("loop", wait_for_session_ids=["p"])]))
    with pytest.raises(CycleError):
        asyncio.run(ClosedLoopReplayer(ReplayConfig("invalid")).run(trace))


def test_invalid_input_does_not_prevent_the_next_request():
    mock = MockServer()
    bad = AgenticTurn(turn_id="bad", turn_index=0, input_len=65, output_len=1, hash_ids=[1])
    trace = dataset(session("p", [bad, turn("valid", 1)]))
    records, summary = asyncio.run(mock.replay(trace))
    assert summary.num_failed == 1 and "needs 2 blocks" in records[0].error
    assert records[1].success and records[1].prefix_lcp_with_prev_turn is None
    assert len(mock.calls) == 1


def test_unavailable_metrics_are_reported_without_losing_requests():
    mock = MockServer()
    mock.metrics_available = False
    records, summary = asyncio.run(mock.replay(dataset(session("s", [turn("start")]))))
    assert records[0].success and summary.token_weighted_hit_rate == 0.5
    assert summary.prometheus_delta_hit_rate is summary.gauge_mean_hit_rate is None
    assert len(summary.extra["metric_errors"]) == 2


def test_join_waits_for_subagents_before_think_time():
    mock = MockServer()
    parent = session(
        "p",
        [
            turn("p0", 0),
            turn("p1", 1, think_time_s=0.05, wait_for_session_ids=["c"]),
        ],
    )
    child = session(
        "c",
        [turn("c0", 0)],
        role="subagent",
        parent_session_id="p",
        spawn_after_turn_id="p0",
        spawn_delay_s=0.04,
    )
    records, summary = asyncio.run(
        mock.replay(dataset(parent, child), flush_before_run=False, scrape_metrics=False)
    )
    assert summary.num_failed == 0
    by_id = {r.turn_id: r for r in records}
    assert by_id["p1"].submit_time_s - by_id["c0"].finish_time_s >= 0.045
    assert all("503" in error for error in summary.extra["metric_errors"])
