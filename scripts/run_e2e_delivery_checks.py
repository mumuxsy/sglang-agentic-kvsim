from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from sglang_agentic_kvsim.evaluation import compare_runs, locate_first_divergence
from sglang_agentic_kvsim.replay import ClosedLoopReplayer, ReplayConfig
from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    DeterministicBlockTokenCodec,
    OutputReconciliationMode,
    load_dataset,
    save_dataset,
    token_ids_sha256,
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, proc: subprocess.Popen[bytes], log_path: Path, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"SGLang server exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{url}/get_server_info", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError, TimeoutError):
            time.sleep(1.0)
    raise TimeoutError(f"SGLang server at {url} did not become ready within {timeout_s}s")


def _stop_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, subprocess.TimeoutExpired, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20.0)
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        proc.wait(timeout=5.0)


def _warmup(url: str) -> None:
    payload = json.dumps(
        {
            "input_ids": [1001 + (i % 64) for i in range(64)],
            "sampling_params": {"max_new_tokens": 4, "ignore_eos": True, "temperature": 0.0},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/generate",
        method="POST",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Warmup failed: HTTP {resp.status}")
    time.sleep(0.3)


def _capture_chained_exact_dataset(
    raw_ds: AgenticTraceDataset, url: str, name: str
) -> AgenticTraceDataset:
    codec = DeterministicBlockTokenCodec.from_metadata(raw_ds.metadata)
    sessions: list[AgenticSession] = []
    for session in raw_ds.sessions:
        new_turns: list[AgenticTurn] = []
        prior_prefix: list[int] | None = None
        for turn in session.turns:
            base_ids = codec.materialize_turn_input_ids(session, turn)
            if prior_prefix is not None:
                delta_len = max(raw_ds.metadata.block_size, len(base_ids) - len(prior_prefix))
                delta_ids = base_ids[-delta_len:] if delta_len <= len(base_ids) else base_ids
                input_ids = prior_prefix + delta_ids
            else:
                input_ids = base_ids
            payload = json.dumps(
                {
                    "input_ids": input_ids,
                    "sampling_params": {
                        "max_new_tokens": turn.output_len,
                        "ignore_eos": True,
                        "temperature": 0.0,
                    },
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{url}/generate",
                method="POST",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Capture failed on {turn.turn_id}: HTTP {resp.status}")
                body = json.loads(resp.read().decode("utf-8"))
            recorded = [int(tok) for tok in body["output_ids"]]
            new_turns.append(
                turn.model_copy(
                    update={
                        "input_len": len(input_ids),
                        "input_token_ids": input_ids,
                        "hash_ids": [],
                        "recorded_output_token_ids": recorded,
                    }
                )
            )
            prior_prefix = input_ids + recorded
        sessions.append(session.model_copy(update={"turns": new_turns}))
    meta = raw_ds.metadata.model_copy(
        update={
            "dataset_name": f"{name}-exact-output",
            "extra": {**raw_ds.metadata.extra, "exact_output_chained": True},
        }
    )
    return AgenticTraceDataset(metadata=meta, sessions=sessions)


def _run_exact_output_case(
    *,
    name: str,
    dataset_path: Path,
    url: str,
    sim_model_path: str,
    predictor: PredictorConfig,
    max_total_tokens: int,
    work_dir: Path,
) -> dict[str, Any]:
    raw_ds = load_dataset(dataset_path)
    case_dir = work_dir / name
    case_dir.mkdir(parents=True, exist_ok=True)

    exact_ds = _capture_chained_exact_dataset(raw_ds, url, name)
    save_dataset(exact_ds, case_dir / f"{name}_exact_output.json")

    rec_replayer = ClosedLoopReplayer(
        ReplayConfig(
            base_url=url,
            backend="sglang_generate",
            flush_before_run=True,
            send_priority=False,
            scrape_metrics=True,
            temperature=0.0,
            record_output_token_ids=True,
            deterministic_dispatch=True,
        )
    )

    srv_records, srv_summary = asyncio.run(
        rec_replayer.run(exact_ds, output_dir=case_dir / "server_exact")
    )
    if srv_summary.num_failed > 0:
        raise RuntimeError(f"Exact replay pass failed for {name}: {srv_summary.num_failed}")

    sc = srv_summary.server_config
    assert sc is not None
    sim_cfg = SimulationConfig(
        model_path=sim_model_path,
        eviction_policy=EvictionPolicy(sc.radix_eviction_policy),
        eviction_policy_config=sc.radix_eviction_policy_config,
        max_total_tokens=sc.max_total_tokens,
        page_size=sc.page_size,
        chunked_prefill_size=sc.chunked_prefill_size,
        max_prefill_tokens=sc.max_prefill_tokens,
        max_running_requests=sc.max_running_requests,
        schedule_policy=sc.schedule_policy,
        schedule_conservativeness=sc.schedule_conservativeness,
        enable_priority_scheduling=sc.enable_priority_scheduling,
        send_priority=False,
        disable_overlap_schedule=sc.disable_overlap_schedule,
        output_mode=OutputReconciliationMode.EXACT_OUTPUT,
        strict_exact_output=True,
        predictor=predictor,
    )
    sim_records, sim_summary = run_closed_loop_simulation(
        exact_ds, sim_cfg, output_dir=case_dir / "sim_exact"
    )
    cell = compare_runs(srv_summary, sim_summary)
    div = locate_first_divergence(srv_records, sim_records)
    srv_out_hashes = {r.turn_id: r.output_sha256 for r in srv_records}
    sim_out_hashes = {r.turn_id: r.output_sha256 for r in sim_records}
    recorded_out_hashes = {
        t.turn_id: token_ids_sha256(t.recorded_output_token_ids or [])
        for s in exact_ds.sessions
        for t in s.turns
    }
    sim_recorded_matches = sum(
        1 for tid, h in recorded_out_hashes.items() if sim_out_hashes.get(tid) == h
    )
    live_server_greedy_matches = sum(
        1 for tid, h in srv_out_hashes.items() if h is not None and sim_out_hashes.get(tid) == h
    )
    return {
        "case": name,
        "num_turns": exact_ds.total_turns(),
        "max_total_tokens": sc.max_total_tokens,
        "server_hit_rate_pct": round(cell.server_hit_rate * 100.0, 4),
        "sim_hit_rate_pct": round(cell.sim_hit_rate * 100.0, 4),
        "abs_error_pp": round(cell.abs_error_pp, 4),
        "signed_error_pp": round(cell.signed_error_pp, 4),
        "request_level_abs_diff_pp": round(div.request_level_abs_diff_pp, 4),
        "divergent_turns": div.divergent_turn_count,
        "input_mismatches": len(div.input_mismatch_turn_ids),
        "sim_recorded_hash_matches": sim_recorded_matches,
        "live_server_greedy_hash_matches": live_server_greedy_matches,
        "output_hash_total": len(srv_out_hashes),
        "zero_failures": srv_summary.num_failed == 0 and sim_summary.num_failed == 0,
    }


def _run_bench_serving_check(
    *,
    model_path: str,
    exported_json: Path,
    port: int,
    num_prompts: int,
    max_turns: int,
    output_len: int,
) -> dict[str, Any]:
    cmd = [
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
        model_path,
        "--tokenizer",
        model_path,
        "--dataset-name",
        "agentic-trace",
        "--dataset-path",
        str(exported_json),
        "--num-prompts",
        str(num_prompts),
        "--agentic-max-turns",
        str(max_turns),
        "--sharegpt-output-len",
        str(output_len),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=240)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    completed_match = re.search(r"Successful requests:\s*(\d+)", combined)
    total_in_match = re.search(r"Total input tokens:\s*(\d+)", combined)
    total_out_match = re.search(r"Total generated tokens:\s*(\d+)", combined)
    return {
        "command": (
            f"python -m sglang.benchmark.serving --backend sglang-oai-chat "
            f"--model {Path(model_path).name} --dataset-name agentic-trace "
            f"--dataset-path {exported_json.name} --num-prompts {num_prompts} "
            f"--agentic-max-turns {max_turns} --sharegpt-output-len {output_len}"
        ),
        "returncode": proc.returncode,
        "passed": proc.returncode == 0 and completed_match is not None and int(completed_match.group(1)) > 0,
        "successful_requests": int(completed_match.group(1)) if completed_match else None,
        "total_input_tokens": int(total_in_match.group(1)) if total_in_match else None,
        "total_generated_tokens": int(total_out_match.group(1)) if total_out_match else None,
        "stdout_tail": (proc.stdout or "").strip()[-2000:],
    }


def _render_md(payload: dict[str, Any]) -> str:
    lines = [
        "# End-to-End Official Delivery Verification (`EXACT_OUTPUT` + Upstream `sglang.benchmark.serving`)",
        "",
        "## 1. Live RTX 4090 Strict `EXACT_OUTPUT` Recorded-Assistant Reconciliation",
        "",
        "| Case | Turns | KV Slots | Server Hit % | Sim Hit % | Abs Error (pp) | Req-Level `D_req` (pp) | Input Mismatch | Sim vs Recorded Hash | Live BF16 Greedy Hash |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for row in payload["exact_output_cases"]:
        lines.append(
            f"| `{row['case']}` | {row['num_turns']} | {row['max_total_tokens']:,} | "
            f"{row['server_hit_rate_pct']:.2f}% | {row['sim_hit_rate_pct']:.2f}% | "
            f"**{row['abs_error_pp']:.4f}** | {row['request_level_abs_diff_pp']:.4f} | "
            f"{row['input_mismatches']} | "
            f"{row['sim_recorded_hash_matches']}/{row['output_hash_total']} | "
            f"{row['live_server_greedy_hash_matches']}/{row['output_hash_total']} |"
        )
    bs = payload["bench_serving_check"]
    lines.extend(
        [
            "",
            "## 2. Live Upstream `sglang.benchmark.serving --dataset-name agentic-trace` Compatibility",
            "",
            f"- Return code: `{bs['returncode']}` (`{'PASS' if bs['passed'] else 'FAIL'}`)",
            f"- Successful multi-turn chat requests: `{bs['successful_requests']}`",
            f"- Total input tokens: `{bs['total_input_tokens']}`",
            f"- Total generated tokens: `{bs['total_generated_tokens']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify live EXACT_OUTPUT and upstream bench_serving.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sim-model-path", required=True)
    parser.add_argument("--predictor-artifact", required=True)
    parser.add_argument("--synthetic-reconciliation", required=True)
    parser.add_argument("--synthetic-stress", required=True)
    parser.add_argument("--weka-mini", required=True)
    parser.add_argument("--exported-agentic-trace", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--report-md", required=True)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    predictor = PredictorConfig(
        kind=PredictorKind.CALIBRATED_ML,
        artifact_path=args.predictor_artifact,
    )

    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = work_dir / "server.log"
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--attention-backend",
        "triton",
        "--disable-overlap-schedule",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--page-size",
        "16",
        "--chunked-prefill-size",
        "2048",
        "--max-prefill-tokens",
        "16384",
        "--max-running-requests",
        "64",
        "--max-total-tokens",
        "45056",
        "--mem-fraction-static",
        "0.88",
        "--radix-eviction-policy",
        "lru",
        "--enable-metrics",
        "--log-level",
        "warning",
    ]

    exact_cases: list[dict[str, Any]] = []
    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            _wait_ready(url, proc, log_path)
            _warmup(url)
            for name, path in [
                ("synthetic_reconciliation", Path(args.synthetic_reconciliation)),
                ("synthetic_stress_suite", Path(args.synthetic_stress)),
                ("weka_mini_exact", Path(args.weka_mini)),
            ]:
                res = _run_exact_output_case(
                    name=name,
                    dataset_path=path,
                    url=url,
                    sim_model_path=args.sim_model_path,
                    predictor=predictor,
                    max_total_tokens=45056,
                    work_dir=work_dir,
                )
                exact_cases.append(res)
                print("EXACT_OUTPUT:", res, flush=True)

            bench_res = _run_bench_serving_check(
                model_path=args.model_path,
                exported_json=Path(args.exported_agentic_trace),
                port=port,
                num_prompts=6,
                max_turns=3,
                output_len=16,
            )
            print("BENCH_SERVING:", {k: v for k, v in bench_res.items() if k != "stdout_tail"}, flush=True)
        finally:
            _stop_server(proc)

    payload = {
        "model": Path(args.model_path).name,
        "exact_output_cases": exact_cases,
        "bench_serving_check": bench_res,
        "all_passed": all(
            c["zero_failures"]
            and c["input_mismatches"] == 0
            and c["sim_recorded_hash_matches"] == c["output_hash_total"]
            and c["abs_error_pp"] <= 2.0
            for c in exact_cases
        )
        and bench_res["passed"],
    }
    Path(args.report_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = _render_md(payload)
    Path(args.report_md).write_text(md, encoding="utf-8")
    print(md)
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
