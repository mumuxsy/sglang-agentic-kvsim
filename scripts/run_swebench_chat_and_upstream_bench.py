from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from sglang_agentic_kvsim.replay import ClosedLoopReplayer, ReplayConfig
from sglang_agentic_kvsim.simulator.calibration import (
    ADMIN_KEY,
    _detect_gpu_name,
    _detect_sglang_version,
    _free_port,
    _post_admin,
    _stop_server,
    _wait_ready,
    _warmup_server,
)
from sglang_agentic_kvsim.trace import export_sglang_agentic_trace_json, load_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify real SWE-bench text conversations via live /v1/chat/completions and upstream sglang.benchmark.serving."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--max-total-tokens", type=int, default=49152)
    parser.add_argument("--mem-fraction-static", type=float, default=0.88)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    port = _free_port()
    url = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryDirectory(prefix="kvsim_swebench_chat_") as tmp:
        tmp_dir = Path(tmp)
        log_path = tmp_dir / "server.log"
        exported_path = tmp_dir / "swebench_sglang_agentic_trace.json"
        exported = export_sglang_agentic_trace_json(
            dataset, exported_path, max_conversations=6, synthesize_text_messages=False
        )

        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            f"--model-path={args.model_path}",
            "--host=127.0.0.1",
            f"--port={port}",
            "--attention-backend=triton",
            "--disable-overlap-schedule",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--page-size=16",
            "--chunked-prefill-size=2048",
            f"--max-total-tokens={args.max_total_tokens}",
            f"--mem-fraction-static={args.mem_fraction_static}",
            "--enable-metrics",
            "--enable-cache-report",
            f"--admin-api-key={ADMIN_KEY}",
            "--log-level=warning",
        ]
        with log_path.open("wb") as log_file:
            proc = subprocess.Popen(
                cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                _wait_ready(url, proc, log_path)
                _warmup_server(url, args.max_total_tokens)
                _post_admin(url, "/flush_cache")

                replayer = ClosedLoopReplayer(
                    ReplayConfig(
                        base_url=url,
                        backend="openai_chat",
                        flush_before_run=False,
                        use_recorded_assistant=True,
                        scrape_metrics=True,
                    )
                )
                chat_recs, chat_summary = asyncio.run(replayer.run(dataset))

                _post_admin(url, "/flush_cache")
                bench_out = tmp_dir / "bench_result.jsonl"
                bench_cmd = [
                    sys.executable,
                    "-m",
                    "sglang.benchmark.serving",
                    "--backend",
                    "sglang-oai-chat",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--model",
                    args.model_path,
                    "--dataset-name",
                    "agentic-trace",
                    "--dataset-path",
                    str(exported_path),
                    "--num-prompts",
                    "4",
                    "--agentic-max-turns",
                    "3",
                    "--sharegpt-output-len",
                    "16",
                    "--max-concurrency",
                    "2",
                    "--output-file",
                    str(bench_out),
                ]
                bench_proc = subprocess.run(
                    bench_cmd, capture_output=True, text=True, check=False, timeout=300
                )
                bench_json: dict[str, Any] = {}
                if bench_out.is_file():
                    lines = [line.strip() for line in bench_out.read_text(encoding="utf-8").splitlines() if line.strip()]
                    if lines:
                        bench_json = json.loads(lines[-1])
            finally:
                _stop_server(proc)
                time.sleep(1.0)

    payload = {
        "environment": {
            "model_name": Path(args.model_path).name,
            "gpu_name": _detect_gpu_name(),
            "sglang_version": _detect_sglang_version(),
            "dataset": Path(args.dataset).name,
            "max_total_tokens": args.max_total_tokens,
        },
        "exported_agentic_trace": {
            "num_conversations": len(exported["conversations"]),
            "total_turns": sum(len(c) for c in exported["conversations"]),
        },
        "openai_chat_replay": {
            "num_requests": chat_summary.num_requests,
            "num_succeeded": chat_summary.num_succeeded,
            "num_failed": chat_summary.num_failed,
            "total_prompt_tokens": chat_summary.total_prompt_tokens,
            "total_cached_tokens": chat_summary.total_cached_tokens,
            "total_completion_tokens": chat_summary.total_completion_tokens,
            "token_weighted_hit_rate_pct": chat_summary.token_weighted_hit_rate * 100.0,
            "prometheus_delta_hit_rate_pct": (
                chat_summary.prometheus_delta_hit_rate * 100.0
                if chat_summary.prometheus_delta_hit_rate is not None
                else None
            ),
            "duration_s": chat_summary.duration_s,
            "sample_turns": [
                {
                    "turn_id": r.turn_id,
                    "prompt_tokens": r.prompt_tokens,
                    "cached_tokens": r.cached_tokens,
                    "completion_tokens": r.completion_tokens,
                }
                for r in chat_recs[:6]
            ],
        },
        "upstream_sglang_bench_serving": {
            "returncode": bench_proc.returncode,
            "completed": bench_json.get("completed"),
            "total_input_tokens": bench_json.get("total_input_tokens"),
            "total_output_tokens": bench_json.get("total_output_tokens"),
            "request_throughput": bench_json.get("request_throughput"),
            "input_throughput": bench_json.get("input_throughput"),
            "stdout_tail": bench_proc.stdout[-1500:],
            "stderr_tail": bench_proc.stderr[-800:],
        },
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if chat_summary.num_failed > 0 or chat_summary.total_prompt_tokens <= 0:
        raise RuntimeError("OpenAI chat replay failed or had zero prompt tokens")
    if bench_proc.returncode != 0:
        raise RuntimeError(f"sglang.bench_serving failed with code {bench_proc.returncode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
