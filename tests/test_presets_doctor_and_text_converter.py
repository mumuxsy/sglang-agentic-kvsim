from __future__ import annotations

import json
from pathlib import Path

import pytest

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


def test_text_converter_parsing_and_delta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = "[{'role': 'system', 'content': 'sys', 'tool_calls': None}, {'role': 'user', 'content': 'hi', 'name': None}]"
    parsed = _parse_messages(raw)
    assert parsed == [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]

    next_msgs = [
        *parsed,
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "next"},
    ]
    delta, prev_asst = _extract_delta_messages(parsed, next_msgs)
    assert prev_asst == "ok"
    assert delta == [{"role": "user", "content": "next"}]

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, _path: str) -> _FakeTokenizer:
            return cls()

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
            return list(range(10, 10 + 4 * len(messages)))

    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", _FakeTokenizer)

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
    assert ds.sessions[0].turns[0].recorded_assistant_text == "ok"
    assert ds.sessions[0].turns[1].think_time_s == pytest.approx(0.5)
    assert ds.sessions[0].turns[1].input_token_ids == list(range(10, 26))
