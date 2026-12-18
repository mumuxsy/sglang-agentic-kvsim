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
            max_context_tokens=100,
        ),
    )
    assert stats["turns_kept"] == 2
    assert ds.metadata.license == "CC-BY-4.0"
    assert ds.sessions[0].turns[0].recorded_assistant_text == "ok"
    assert ds.sessions[0].turns[1].think_time_s == pytest.approx(0.5)
    assert ds.sessions[0].turns[1].input_token_ids == list(range(10, 26))
