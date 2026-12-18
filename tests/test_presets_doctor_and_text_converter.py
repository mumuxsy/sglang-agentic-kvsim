from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from sglang_agentic_kvsim.cli import _apply_preset_defaults, build_parser
from sglang_agentic_kvsim.cli import main as cli_main
from sglang_agentic_kvsim.doctor import render_doctor_report, run_environment_doctor
from sglang_agentic_kvsim.presets import BUILTIN_PRESETS, list_presets, resolve_preset
from sglang_agentic_kvsim.trace import load_dataset
from sglang_agentic_kvsim.trace.text_converter import (
    TextTraceConversionOptions,
    _extract_delta_messages,
    _parse_messages,
    _unpack_conversation_row,
    convert_text_traces_to_dataset,
)


def test_presets_and_doctor_work_out_of_box() -> None:
    rows = list_presets()
    assert len(rows) == len(BUILTIN_PRESETS)
    assert all(r["model_available"] and r["profile_available"] for r in rows)

    resolved = resolve_preset("qwen3-0.6b-rtx4090")
    assert Path(resolved["model_path"], "config.json").is_file()
    assert Path(resolved["predictor_artifact"]).is_file()

    with pytest.raises(ValueError, match="Unknown preset"):
        resolve_preset("nonexistent-preset")

    doc = run_environment_doctor()
    assert doc["core_ready"] is True
    text = render_doctor_report(doc)
    assert "qwen3-0.6b-rtx4090" in text
    assert "sample:weka-mini" in text


def test_builtin_sample_uri_and_cli_ergonomics(capsys: pytest.CaptureFixture[str]) -> None:
    ds = load_dataset("sample:weka-mini")
    assert ds.total_turns() == 39

    swe = load_dataset("sample:swebench-mini")
    assert swe.total_turns() == 12
    assert (swe.metadata.extra or {}).get("license") == "CC-BY-4.0"

    assert cli_main(["presets"]) == 0
    assert cli_main(["doctor"]) == 0
    assert cli_main(["demo", "--capacities", "28672,45056", "--no-hisim"]) == 0
    captured = capsys.readouterr()
    assert "Zero-GPU Exact vs SHARDS" in captured.out

    assert cli_main(["stats", "--dataset", "/nonexistent/file.jsonl"]) == 2
    err = capsys.readouterr().err
    assert "Error:" in err


def test_preset_cli_override_precedence_and_ms_import_error(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    parser = build_parser()

    args1 = parser.parse_args(
        [
            "simulate",
            "--preset",
            "qwen3-0.6b-rtx4090",
            "--dataset",
            "sample:weka-mini",
            "--max-total-tokens",
            "45056",
            "--predictor-kind",
            "linear",
        ]
    )
    _apply_preset_defaults(args1, default_predictor_kind="linear")
    assert args1.predictor_kind == "linear"
    assert args1.client_dispatch_gap_ms == 0.0

    args2 = parser.parse_args(
        [
            "simulate",
            "--preset",
            "qwen3-0.6b-rtx4090",
            "--dataset",
            "sample:weka-mini",
            "--max-total-tokens",
            "45056",
            "--predictor-kind",
            "replay_knn",
        ]
    )
    _apply_preset_defaults(args2, default_predictor_kind="linear")
    assert args2.predictor_kind == "replay_knn"

    args3 = parser.parse_args(
        [
            "simulate",
            "--preset",
            "qwen3-0.6b-rtx4090",
            "--dataset",
            "sample:weka-mini",
            "--max-total-tokens",
            "45056",
            "--predictor-artifact",
            "/tmp/custom.json",
        ]
    )
    _apply_preset_defaults(args3, default_predictor_kind="linear")
    assert args3.predictor_kind == "calibrated_ml"
    assert args3.predictor_artifact == "/tmp/custom.json"

    import sglang_agentic_kvsim.cli as cli_mod

    def _raise_ms_import(_src):
        raise ImportError("modelscope package is required")

    monkeypatch.setattr(cli_mod, "load_dataset", _raise_ms_import)
    assert cli_main(["stats", "--dataset", "ms://a/b/c.jsonl"]) == 2
    err = capsys.readouterr().err
    assert "Error: missing optional dependency" in err
    assert "modelscope" in err


def test_text_converter_parsing_and_delta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = "[{'role': 'system', 'content': 'sys', 'tool_calls': None}, {'role': 'user', 'content': 'hi', 'name': None}]"
    parsed = _parse_messages(raw)
    assert parsed == [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]

    next_msgs = [
        *parsed,
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "next"},
    ]
    delta, prev_asst, non_append, has_tool = _extract_delta_messages(parsed, next_msgs)
    assert prev_asst == "ok"
    assert not non_append
    assert not has_tool
    assert delta == [{"role": "user", "content": "next"}]

    branched_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "rewritten"}]
    _, _, non_append_b, _ = _extract_delta_messages(parsed, branched_msgs)
    assert non_append_b

    tool_msgs = [
        *parsed,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    delta_t, prev_t, _, has_tool_t = _extract_delta_messages(parsed, tool_msgs)
    assert has_tool_t
    assert prev_t is None
    assert delta_t[0]["role"] == "assistant" and delta_t[0]["tool_calls"][0]["id"] == "c1"

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, _path: str) -> _FakeTokenizer:
            return cls()

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
            return list(range(10, 10 + 4 * len(messages)))

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _FakeTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    in_file = tmp_path / "chat.jsonl"
    in_file.write_text(
        json.dumps({"session_id": "s1", "input": parsed, "output_length": 16, "pre_gap": 0.0})
        + "\n"
        + json.dumps({"session_id": "s1", "input": next_msgs, "output_length": 20, "pre_gap": 0.5})
        + "\n",
        encoding="utf-8",
    )
    ds, stats = convert_text_traces_to_dataset(
        in_file,
        TextTraceConversionOptions(
            dataset_name="unit_text",
            tokenizer_path="fake-tok",
            source_license="CC-BY-4.0",
            max_context_tokens=100,
        ),
    )
    assert stats["turns_kept"] == 2
    assert ds.metadata.license == "CC-BY-4.0"
    assert ds.sessions[0].turns[0].recorded_assistant_text == "ok"
    assert ds.sessions[0].turns[1].think_time_s == pytest.approx(0.5)
    assert ds.sessions[0].turns[1].input_token_ids == list(range(10, 26))


def test_text_converter_gzip_full_conversation_and_string_tool_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gzip

    seen_arg_types: list[type] = []

    class _StrictToolTokenizer:
        @classmethod
        def from_pretrained(cls, _path: str) -> _StrictToolTokenizer:
            return cls()

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
            for msg in messages:
                for tc in msg.get("tool_calls") or []:
                    fn_args = tc["function"]["arguments"]
                    seen_arg_types.append(type(fn_args))
                    assert isinstance(fn_args, dict)
            return list(range(100, 100 + 8 * len(messages)))

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _StrictToolTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    conv = {
        "session_id": "live_s0",
        "model": "DeepSeek-Flash",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "audit"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "code"},
            {"role": "assistant", "content": "done"},
        ],
        "turn_metrics": [
            {"timestamp": 10.0, "api_time_s": 0.5, "completion_tokens": 24},
            {"timestamp": 10.8, "api_time_s": 0.4, "completion_tokens": 32},
        ],
    }
    gz_file = tmp_path / "live.jsonl.gz"
    with gzip.open(gz_file, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(conv) + "\n")

    ds, stats = convert_text_traces_to_dataset(
        gz_file,
        TextTraceConversionOptions(
            dataset_name="live_gz_unit",
            tokenizer_path="fake-qwen35",
            source_license="Apache-2.0",
            max_context_tokens=512,
        ),
    )
    assert stats["turns_kept"] == 2
    assert ds.metadata.license == "Apache-2.0"
    assert seen_arg_types and all(t is dict for t in seen_arg_types)
    assert ds.sessions[0].turns[1].think_time_s == pytest.approx(0.3)

    q35 = resolve_preset("qwen3.5-4b-rtx4090")
    assert q35["max_mamba_cache_size"] == 96
    assert q35["mamba_ssm_dtype"] == "bfloat16"
    assert q35["mamba_track_interval"] == 256
    assert q35["max_running_requests"] == 24
    ds_mini = load_dataset("sample:deepseek-flash-mini")
    assert ds_mini.metadata.license == "Apache-2.0"
    assert ds_mini.total_turns() == 15


def test_text_converter_unpack_boundaries_and_metadata_inheritance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one_turn_full = {
        "session_id": "s_one",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
    }
    unpacked_one = _unpack_conversation_row(one_turn_full)
    assert len(unpacked_one) == 1
    assert unpacked_one[0]["messages"] == [{"role": "user", "content": "hi"}]

    snapshot_row = {
        "session_id": "s_snap",
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "q3"},
        ],
    }
    unpacked_snap = _unpack_conversation_row(snapshot_row)
    assert len(unpacked_snap) == 1
    assert unpacked_snap[0]["messages"][-1] == {"role": "user", "content": "q3"}

    class _SimpleTokenizer:
        @classmethod
        def from_pretrained(cls, _path: str) -> _SimpleTokenizer:
            return cls()

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
            return list(range(1, 1 + 4 * len(messages)))

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _SimpleTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    labeled = tmp_path / "labeled.jsonl"
    labeled.write_text(
        json.dumps(
            {
                "session_id": "s1",
                "source": "live_api:DeepSeek-Flash",
                "license": "Apache-2.0",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ok"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds_inherited, _ = convert_text_traces_to_dataset(
        labeled,
        TextTraceConversionOptions(dataset_name="inh", tokenizer_path="fake"),
    )
    assert ds_inherited.metadata.source_dataset == "live_api:DeepSeek-Flash"
    assert ds_inherited.metadata.license == "Apache-2.0"

    unlabeled = tmp_path / "unlabeled.jsonl"
    unlabeled.write_text(
        json.dumps({"session_id": "s2", "messages": [{"role": "user", "content": "hi"}]}) + "\n",
        encoding="utf-8",
    )
    ds_neutral, _ = convert_text_traces_to_dataset(
        unlabeled,
        TextTraceConversionOptions(dataset_name="neu", tokenizer_path="fake"),
    )
    assert ds_neutral.metadata.source_dataset == "custom-text-trace"
    assert ds_neutral.metadata.license == "UNKNOWN"


def test_chat_replay_does_not_duplicate_structured_tool_call_assistant() -> None:
    import asyncio

    from sglang_agentic_kvsim.replay.client import ClosedLoopReplayer, ReplayConfig
    from sglang_agentic_kvsim.trace.schema import (
        AgenticSession,
        AgenticTraceDataset,
        AgenticTurn,
        TraceMetadata,
    )

    sent_payloads: list[dict] = []

    class _FakeResponse:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        async def json(self) -> dict:
            return {
                "choices": [{"message": {"role": "assistant", "content": "live_reply"}}],
                "usage": {
                    "prompt_tokens": 16,
                    "completion_tokens": 8,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            }

    class _FakeClient:
        def post(self, url: str, json: dict):
            sent_payloads.append({"messages": list(json["messages"])})
            return _FakeResponse()

    ds = AgenticTraceDataset(
        metadata=TraceMetadata(dataset_name="chat_tool_unit"),
        sessions=[
            AgenticSession(
                session_id="s0",
                trace_id="s0",
                scope_id="s0",
                turns=[
                    AgenticTurn(
                        turn_id="s0:0",
                        turn_index=0,
                        input_len=16,
                        output_len=8,
                        input_token_ids=list(range(16)),
                        messages=[
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "inspect"},
                        ],
                    ),
                    AgenticTurn(
                        turn_id="s0:1",
                        turn_index=1,
                        input_len=32,
                        output_len=8,
                        input_token_ids=list(range(32)),
                        messages=[
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "read", "arguments": "{}"},
                                    }
                                ],
                            },
                            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
                        ],
                    ),
                ],
            )
        ],
    )
    replayer = ClosedLoopReplayer(
        ReplayConfig(
            base_url="http://127.0.0.1:9999",
            backend="openai_chat",
            use_recorded_assistant=True,
            flush_before_run=False,
            scrape_metrics=False,
        )
    )

    async def _run() -> None:
        client = _FakeClient()
        history: list[dict] = []
        sess = ds.sessions[0]
        await replayer._request(client, sess, sess.turns[0], None, None, history, "fake-model", 0.0)
        await replayer._request(client, sess, sess.turns[1], sess.turns[0], None, history, "fake-model", 0.0)

    asyncio.run(_run())
    assert len(sent_payloads) == 2
    roles_turn1 = [m["role"] for m in sent_payloads[1]["messages"]]
    assert roles_turn1 == ["system", "user", "assistant", "tool"]


def test_ux_typo_suggestions_malformed_jsonl_and_html_report(tmp_path: Path) -> None:
    from sglang_agentic_kvsim.evaluation import (
        CapacityPolicyRecommendation,
        PolicySensitivityCell,
        RecommendationReport,
        TargetCapacityPlan,
        render_recommendation_html,
    )
    from sglang_agentic_kvsim.presets import resolve_sample_path
    from sglang_agentic_kvsim.simulator import SimulationConfig

    with pytest.raises(ValueError, match="Did you mean 'qwen3.5-4b-rtx4090'"):
        resolve_preset("qwen3.5-4b")

    with pytest.raises(ValueError, match="Did you mean 'sample:weka-mini'"):
        resolve_sample_path("sample:weka")

    with pytest.raises(ValueError, match="Did you mean 'ws_srpt'"):
        SimulationConfig(
            model_path="/tmp/dummy",
            max_total_tokens=4096,
            custom_eviction_strategy="ws_srp",
        )

    bad_jsonl = tmp_path / "broken.jsonl"
    bad_jsonl.write_text('{"metadata": {"dataset_name": "ok"}}\n{not valid json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="broken.jsonl:2"):
        load_dataset(bad_jsonl)

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_dataset(empty_jsonl)

    rep = RecommendationReport(
        dataset_name="unit_ds",
        model_name="Qwen3.5-4B",
        perturbation_scales=[0.95, 1.0, 1.05],
        uncertainty_margin_pp=0.5,
        cliff_swing_threshold_pp=1.0,
        total_sim_runs=6,
        cpu_wall_time_s=4.2,
        by_capacity=[
            CapacityPolicyRecommendation(
                max_total_tokens=45056,
                recommended_policy="slru",
                recommended_hit_rate_pct=48.8,
                lru_hit_rate_pct=47.49,
                gain_over_lru_pp=1.31,
                runner_up_policy="lru",
                margin_over_runner_up_pp=1.31,
                policy_spread_pp=1.31,
                max_policy_swing_pp=0.1,
                winners_across_scales=["slru", "slru", "slru"],
                status="CONFIDENT",
                reasons=[],
                gpu_verify_candidates=[],
                policies=[
                    PolicySensitivityCell("lru", 47.49, {"0.95": 47.4, "1.0": 47.49, "1.05": 47.5}, 0.1),
                    PolicySensitivityCell("slru", 48.8, {"0.95": 48.75, "1.0": 48.8, "1.05": 48.85}, 0.1),
                ],
            )
        ],
        target_plans=[TargetCapacityPlan(45.0, 45056, "slru", 48.8, "CONFIDENT")],
    )
    html = render_recommendation_html(
        rep,
        launch_context={
            "model_path": "/opt/private-weights/Qwen3.5-4B",
            "public_model_id": "Qwen/Qwen3.5-4B",
            "chunked_prefill_size": 2048,
            "max_running_requests": 24,
            "max_mamba_cache_size": 96,
            "hybrid_cache_checkpoints_level": 3,
        },
    )
    assert "<!DOCTYPE html>" in html
    assert "<svg " in html
    assert "--model-path Qwen/Qwen3.5-4B" in html
    assert "/opt/private-weights/" not in html
    assert "--chunked-prefill-size 2048" in html
    assert "--max-running-requests 24" in html
    assert "--hybrid-cache-checkpoints-level 3" in html
    assert "--radix-eviction-policy slru" in html

    from html import unescape

    html_fallback = render_recommendation_html(
        rep,
        launch_context={"model_path": "/data/secret/my model dir"},
    )
    assert "/data/secret/" not in html_fallback
    assert "--model-path '/path/to/my model dir'" in unescape(html_fallback)


def test_cli_typo_suggestions_and_loader_edge_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import gzip

    rc_preset = cli_main(
        [
            "simulate",
            "--preset",
            "qwen3.5-4b",
            "--dataset",
            "sample:weka-mini",
            "--max-total-tokens",
            "45056",
        ]
    )
    assert rc_preset == 2
    err_preset = capsys.readouterr().err
    assert "Did you mean 'qwen3.5-4b-rtx4090'?" in err_preset

    rc_policy = cli_main(
        [
            "simulate",
            "--preset",
            "qwen3-0.6b-rtx4090",
            "--dataset",
            "sample:weka-mini",
            "--custom-policy",
            "ws_srp",
            "--max-total-tokens",
            "45056",
        ]
    )
    assert rc_policy == 2
    err_policy = capsys.readouterr().err
    assert "Did you mean 'ws_srpt'?" in err_policy

    valid_gz = tmp_path / "trunc.jsonl.gz"
    raw_bytes = gzip.compress(b'{"metadata": {"dataset_name": "ok"}}\n')
    valid_gz.write_bytes(raw_bytes[:-6])
    with pytest.raises(OSError):
        load_dataset(valid_gz)

    dup_sessions = tmp_path / "dup_sessions.jsonl"
    dup_sessions.write_text(
        '{"metadata": {"dataset_name": "dup"}, "sessions": []}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sessions"):
        load_dataset(dup_sessions)


def test_demo_html_report_proxy_anthropic_sharegpt_and_missing_model_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from sglang_agentic_kvsim.simulator import SimulationConfig
    from sglang_agentic_kvsim.simulator.hisim_hooks import run_hisim

    demo_html = tmp_path / "demo.html"
    rc = cli_main(
        [
            "demo",
            "--dataset",
            "sample:weka-mini",
            "--preset",
            "qwen3.5-4b-rtx4090",
            "--capacities",
            "8192,16384",
            "--no-hisim",
            "--html-report",
            str(demo_html),
        ]
    )
    assert rc == 0
    html_text = demo_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "<svg " in html_text
    assert "sample:weka-mini" in html_text
    assert "--preset qwen3.5-4b-rtx4090" in html_text
    assert "--capacities 8192,16384" in html_text
    assert "Zero-GPU Offline Preview" in html_text

    seen_message_lists: list[list[dict]] = []

    class _RecordingTokenizer:
        @classmethod
        def from_pretrained(cls, _path: str) -> _RecordingTokenizer:
            return cls()

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
            seen_message_lists.append(messages)
            return list(range(1, 1 + 6 * len(messages)))

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _RecordingTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    multi_fmt = tmp_path / "multi_format.jsonl"
    rows = [
        {
            "session_id": 0,
            "request": {
                "model": "Qwen3-32B",
                "system": "sys",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "check cache"},
                    {"role": "assistant", "content": "prefix"},
                ],
            },
            "output_length": None,
            "response": {"usage": {"completion_tokens": 42}},
        },
        {
            "session_id": 0,
            "request": {
                "model": "Qwen3-32B",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "check cache"},
                    {"role": "assistant", "content": "done"},
                    {"role": "user", "content": "zero out"},
                ],
            },
            "response": {"usage": {"completion_tokens": 0}},
        },
        {
            "session_id": "anthropic_s1",
            "system": [{"type": "text", "text": "You are a coding agent."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "inspect bug"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "reading"},
                        {"type": "tool_use", "id": "tu_a", "name": "read_a", "input": {"path": "a.py"}},
                        {"type": "tool_use", "id": "tu_b", "name": "read_b", "input": {"path": "b.py"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu_b", "content": "res_b"},
                        {"type": "tool_result", "tool_use_id": "tu_a", "content": "res_a"},
                        {"type": "text", "text": "follow up"},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "fixed"}]},
            ],
        },
        {
            "id": "sharegpt_s1",
            "conversations": [
                {"from": "human", "value": "hello"},
                {"from": "gpt", "value": "hi"},
                {"from": "human", "value": "next"},
                {"from": "gpt", "value": "ok"},
            ],
        },
    ]
    multi_fmt.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ds, stats = convert_text_traces_to_dataset(
        multi_fmt,
        TextTraceConversionOptions(
            dataset_name="multi_fmt_unit",
            tokenizer_path="fake-tok",
            max_context_tokens=512,
        ),
    )
    assert stats["sessions_kept"] == 3
    assert stats["turns_kept"] == 6
    by_sid = {s.session_id: s for s in ds.sessions}
    assert "0" in by_sid and len(by_sid["0"].turns) == 2
    assert by_sid["0"].turns[0].output_len == 42
    assert by_sid["0"].turns[0].model == "Qwen3-32B"
    assert by_sid["0"].turns[1].output_len == 1
    assert [m["role"] for m in seen_message_lists[0]] == ["system", "user", "assistant"]
    assert len(by_sid["anthropic_s1"].turns) == 2
    anth_t2 = seen_message_lists[3]
    assert [m["role"] for m in anth_t2] == ["system", "user", "assistant", "tool", "tool", "user"]
    assert [m["tool_call_id"] for m in anth_t2 if m["role"] == "tool"] == ["tu_b", "tu_a"]
    assert anth_t2[-1]["content"] == "follow up"
    assert len(by_sid["sharegpt_s1"].turns) == 2

    single_sg_json = tmp_path / "single_sharegpt.json"
    single_sg_json.write_text(
        json.dumps(
            {
                "id": 0,
                "conversations": [
                    {"from": "human", "value": "q1"},
                    {"from": "gpt", "value": "a1"},
                ],
            }
        ),
        encoding="utf-8",
    )
    ds_sg, stats_sg = convert_text_traces_to_dataset(
        single_sg_json,
        TextTraceConversionOptions(dataset_name="single_sg", tokenizer_path="fake-tok"),
    )
    assert stats_sg["sessions_kept"] == 1
    assert ds_sg.sessions[0].session_id == "0"

    broken_txt = tmp_path / "broken_text.jsonl"
    broken_txt.write_text('{"session_id": "a"}\n{bad json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="broken_text.jsonl:2"):
        convert_text_traces_to_dataset(
            broken_txt,
            TextTraceConversionOptions(dataset_name="bad", tokenizer_path="fake-tok"),
        )

    non_dict_jsonl = tmp_path / "non_dict.jsonl"
    non_dict_jsonl.write_text('{"session_id": "a"}\n[]\n', encoding="utf-8")
    rc_bad_type = cli_main(
        [
            "convert-text-traces",
            "--input",
            str(non_dict_jsonl),
            "--output",
            str(tmp_path / "out.jsonl.gz"),
            "--dataset-name",
            "bad_type",
            "--tokenizer-path",
            "fake-tok",
        ]
    )
    assert rc_bad_type == 2
    assert "non_dict.jsonl:2" in capsys.readouterr().err

    bad_schema_ds = tmp_path / "bad_schema.json"
    bad_schema_ds.write_text(
        json.dumps(
            {
                "metadata": {"dataset_name": "bad"},
                "sessions": [{"session_id": "s1", "turns": [{"turn_id": "t0", "turn_index": 0}]}],
            }
        ),
        encoding="utf-8",
    )
    rc_schema = cli_main(["stats", "--dataset", str(bad_schema_ds)])
    assert rc_schema == 2
    err_schema = capsys.readouterr().err
    assert "bad_schema.json" in err_schema
    assert "sessions.0.trace_id: Field required" in err_schema
    assert "input_value" not in err_schema
    assert len(err_schema.strip().splitlines()) == 1

    empty_req_conv = tmp_path / "empty_req_conv.jsonl"
    empty_req_conv.write_text(
        json.dumps(
            {
                "session_id": "conv_empty_req",
                "request": {},
                "messages": [
                    {"role": "user", "content": "q1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "q2"},
                    {"role": "assistant", "content": "a2"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds_er, stats_er = convert_text_traces_to_dataset(
        empty_req_conv,
        TextTraceConversionOptions(dataset_name="empty_req", tokenizer_path="fake-tok"),
    )
    assert stats_er["turns_kept"] == 2 and len(ds_er.sessions[0].turns) == 2

    missing_cfg = SimulationConfig(
        model_path="./definitely/missing/local_model_dir",
        max_total_tokens=4096,
    )
    with pytest.raises(FileNotFoundError, match="--preset"):
        run_hisim(ds, missing_cfg)
