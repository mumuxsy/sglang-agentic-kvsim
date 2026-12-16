from __future__ import annotations

import json
from pathlib import Path

from sglang_agentic_kvsim.cli import main


def test_cli_sample_export_baseline_diagnose_evaluate(tmp_path: Path, capsys) -> None:
    dataset_path = tmp_path / "synthetic.json"
    assert main(["make-sample", "--output", str(dataset_path), "--block-size", "64"]) == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["total_turns"] == 16

    assert main(["stats", "--dataset", str(dataset_path)]) == 0
    stats_again = json.loads(capsys.readouterr().out)
    assert stats_again["total_turns"] == 16

    export_path = tmp_path / "sglang_export.json"
    assert main(["export-sglang", "--dataset", str(dataset_path), "--output", str(export_path)]) == 0
    export_meta = json.loads(capsys.readouterr().out)
    assert export_meta["num_conversations"] == stats_out["num_sessions"]

    base_a = tmp_path / "base_a"
    base_b = tmp_path / "base_b"
    assert (
        main(
            [
                "baseline-serial",
                "--dataset",
                str(dataset_path),
                "--max-total-tokens",
                "1024",
                "--page-size",
                "16",
                "--output-dir",
                str(base_a),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "baseline-serial",
                "--dataset",
                str(dataset_path),
                "--max-total-tokens",
                "1024",
                "--page-size",
                "16",
                "--output-dir",
                str(base_b),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        main(
            [
                "diagnose",
                "--server-records",
                str(base_a / "records.jsonl"),
                "--sim-records",
                str(base_b / "records.jsonl"),
            ]
        )
        == 0
    )
    diag = json.loads(capsys.readouterr().out)
    assert diag["first_divergence"] is None

    summary_a = json.loads((base_a / "summary.json").read_text(encoding="utf-8"))
    summary_a["runner_kind"] = "server"
    (base_a / "summary.json").write_text(json.dumps(summary_a), encoding="utf-8")
    summary_b = json.loads((base_b / "summary.json").read_text(encoding="utf-8"))
    summary_b["runner_kind"] = "hisim"
    (base_b / "summary.json").write_text(json.dumps(summary_b), encoding="utf-8")

    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(
        json.dumps(
            [
                {
                    "server_summary": str(base_a / "summary.json"),
                    "sim_summary": str(base_b / "summary.json"),
                    "server_records": str(base_a / "records.jsonl"),
                    "sim_records": str(base_b / "records.jsonl"),
                }
            ]
        ),
        encoding="utf-8",
    )
    report_dir = tmp_path / "report"
    assert (
        main(["evaluate", "--pairs-json", str(pairs_path), "--output-dir", str(report_dir)]) == 0
    )
    md = capsys.readouterr().out
    assert "0.0000" in md
    assert (report_dir / "report.md").is_file()
    assert (report_dir / "report.json").is_file()
