from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

from sglang_agentic_kvsim.evaluation import (
    build_capacity_plan,
    compare_runs,
    evaluate_matrix,
    locate_first_divergence,
    render_markdown_report,
    run_naive_serial_lru_baseline,
    write_report_bundle,
)
from sglang_agentic_kvsim.replay import (
    ClosedLoopReplayer,
    ReplayConfig,
    RequestExecutionRecord,
    RunSummary,
)
from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.simulator.calibration import calibrate_server_latency
from sglang_agentic_kvsim.simulator.predictor import fit_calibrated_latency_model
from sglang_agentic_kvsim.trace import (
    OutputReconciliationMode,
    WekaConversionOptions,
    build_synthetic_reconciliation_dataset,
    compute_dataset_statistics,
    convert_weka_jsonl,
    export_sglang_agentic_trace_json,
    load_dataset,
    save_dataset,
)


def _load_records_jsonl(path: Path) -> list[RequestExecutionRecord]:
    records: list[RequestExecutionRecord] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped:
                records.append(RequestExecutionRecord.model_validate_json(stripped))
    return records


def _load_summary_json(path: Path) -> RunSummary:
    return RunSummary.model_validate_json(path.read_text(encoding="utf-8"))


def _cmd_convert_weka(args: argparse.Namespace) -> int:
    options = WekaConversionOptions(
        dataset_name=args.dataset_name,
        source_dataset=args.source_dataset,
        max_traces=args.max_traces,
        trace_offset=args.trace_offset,
        max_turns_per_session=args.max_turns,
        include_subagents=not args.no_subagents,
        max_context_tokens=args.max_context_tokens,
        context_overflow_policy=args.overflow_policy,
        time_scale=args.time_scale,
        max_think_time_s=args.max_think_time_s,
        min_output_tokens=args.min_output_tokens,
        max_output_tokens=args.max_output_tokens,
        session_arrival_stagger_s=args.arrival_stagger_s,
        priority_mode=args.priority_mode,
    )
    dataset = convert_weka_jsonl(Path(args.input), options)
    save_dataset(dataset, Path(args.output))
    stats = compute_dataset_statistics(dataset)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    print(json.dumps(compute_dataset_statistics(dataset), indent=2, ensure_ascii=False))
    return 0


def _cmd_export_sglang(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    exported = export_sglang_agentic_trace_json(
        dataset,
        Path(args.output),
        max_conversations=args.max_conversations,
    )
    print(
        json.dumps(
            {
                "output": args.output,
                "num_conversations": len(exported["conversations"]),
                "total_turns": sum(len(c) for c in exported["conversations"]),
            },
            indent=2,
        )
    )
    return 0


def _cmd_make_sample(args: argparse.Namespace) -> int:
    dataset = build_synthetic_reconciliation_dataset(block_size=args.block_size)
    save_dataset(dataset, Path(args.output))
    print(json.dumps(compute_dataset_statistics(dataset), indent=2, ensure_ascii=False))
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    config = ReplayConfig(
        base_url=args.base_url,
        backend=args.backend,
        flush_before_run=not args.no_flush,
        send_priority=args.send_priority,
        use_recorded_assistant=not args.live_assistant,
        request_timeout_s=args.timeout_s,
        max_concurrent_requests=args.max_concurrency,
        scrape_metrics=not args.no_metrics,
        record_output_token_ids=args.record_output_token_ids,
        deterministic_dispatch=not args.no_deterministic_dispatch,
    )
    replayer = ClosedLoopReplayer(config)
    _, summary = asyncio.run(
        replayer.run(dataset, output_dir=Path(args.output_dir) if args.output_dir else None)
    )
    print(summary.model_dump_json(indent=2))
    return 1 if summary.num_failed > 0 else 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    policy_config = json.loads(args.policy_config) if args.policy_config else None
    predictor = PredictorConfig(
        kind=PredictorKind(args.predictor_kind),
        artifact_path=args.predictor_artifact,
        base_ms=args.base_ms,
        per_extend_token_ms=args.per_extend_ms,
        decode_base_ms=args.decode_base_ms,
        per_decode_token_ms=args.per_decode_ms,
        knn_k=args.knn_k,
    )
    config = SimulationConfig(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        eviction_policy=EvictionPolicy(args.policy),
        eviction_policy_config=policy_config,
        max_total_tokens=args.max_total_tokens,
        page_size=args.page_size,
        chunked_prefill_size=args.chunked_prefill_size,
        max_prefill_tokens=args.max_prefill_tokens,
        max_running_requests=args.max_running_requests,
        schedule_policy=args.schedule_policy,
        enable_priority_scheduling=args.enable_priority_scheduling,
        send_priority=args.send_priority,
        disable_overlap_schedule=not args.enable_overlap_schedule,
        output_mode=OutputReconciliationMode(args.output_mode),
        strict_exact_output=args.strict_exact_output,
        predictor=predictor,
    )
    _, summary = run_closed_loop_simulation(
        dataset, config, output_dir=Path(args.output_dir) if args.output_dir else None
    )
    print(summary.model_dump_json(indent=2))
    return 1 if summary.num_failed > 0 else 0


def _cmd_baseline_serial(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    records, summary = run_naive_serial_lru_baseline(
        dataset, max_total_tokens=args.max_total_tokens, page_size=args.page_size
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "records.jsonl").open("w", encoding="utf-8") as stream:
            for rec in records:
                stream.write(rec.model_dump_json() + "\n")
        (out / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    print(summary.model_dump_json(indent=2))
    return 1 if summary.num_failed > 0 else 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    steps: list[dict] = []
    for raw_path in args.steps_jsonl:
        with Path(raw_path).open("r", encoding="utf-8") as stream:
            for line in stream:
                stripped = line.strip()
                if stripped:
                    steps.append(json.loads(stripped))
    meta = fit_calibrated_latency_model(steps, Path(args.output))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


def _cmd_calibrate_server(args: argparse.Namespace) -> int:
    summary = calibrate_server_latency(
        model_path=args.model_path,
        dataset_path=args.dataset,
        capacities=args.capacities,
        model_output=Path(args.output),
        metrics_output=Path(args.metrics_output) if args.metrics_output else None,
        steps_output=Path(args.steps_output) if args.steps_output else None,
        page_size=args.page_size,
        chunked_prefill_size=args.chunked_prefill_size,
        mem_fraction_static=args.mem_fraction_static,
        enable_cuda_graph=args.enable_cuda_graph,
        max_outlier_ratio=args.max_outlier_ratio,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    server_records = _load_records_jsonl(Path(args.server_records))
    sim_records = _load_records_jsonl(Path(args.sim_records))
    report = locate_first_divergence(
        server_records,
        sim_records,
        token_tolerance=args.tolerance,
        top_k=args.top_k,
    )
    print(json.dumps(report.to_dict() if hasattr(report, "to_dict") else report.__dict__, default=str, indent=2, ensure_ascii=False))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    pairs = json.loads(Path(args.pairs_json).read_text(encoding="utf-8"))
    cells = []
    divergences = {}
    for entry in pairs:
        server_summary = _load_summary_json(Path(entry["server_summary"]))
        sim_summary = _load_summary_json(Path(entry["sim_summary"]))
        cells.append(
            compare_runs(
                server_summary,
                sim_summary,
                server_repeat_std_pp=entry.get("server_repeat_std_pp"),
            )
        )
        if entry.get("server_records") and entry.get("sim_records"):
            key = f"{server_summary.policy}@{server_summary.max_total_tokens}"
            divergences[key] = locate_first_divergence(
                _load_records_jsonl(Path(entry["server_records"])),
                _load_records_jsonl(Path(entry["sim_records"])),
            )
    matrix = evaluate_matrix(cells)
    plan = build_capacity_plan(cells)
    if args.output_dir:
        write_report_bundle(
            Path(args.output_dir),
            matrix,
            plan=plan,
            divergences=divergences or None,
        )
    print(render_markdown_report(matrix, plan=plan, divergences=divergences or None))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvsim",
        description="Closed-loop agentic KV cache trace, replay, and HiSim CPU simulator CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert-weka", help="Convert AgentX Weka JSONL into canonical trace")
    p_conv.add_argument("--input", required=True)
    p_conv.add_argument("--output", required=True)
    p_conv.add_argument("--dataset-name", required=True)
    p_conv.add_argument("--source-dataset", default="semianalysisai/cc-traces-weka-062126-256k")
    p_conv.add_argument("--max-traces", type=int, default=None)
    p_conv.add_argument("--trace-offset", type=int, default=0)
    p_conv.add_argument("--max-turns", type=int, default=None)
    p_conv.add_argument("--no-subagents", action="store_true")
    p_conv.add_argument("--max-context-tokens", type=int, default=None)
    p_conv.add_argument("--overflow-policy", choices=["truncate_tail", "drop_turn", "drop_trace"], default="drop_turn")
    p_conv.add_argument("--time-scale", type=float, default=1.0)
    p_conv.add_argument("--max-think-time-s", type=float, default=2.0)
    p_conv.add_argument("--min-output-tokens", type=int, default=1)
    p_conv.add_argument("--max-output-tokens", type=int, default=None)
    p_conv.add_argument("--arrival-stagger-s", type=float, default=0.5)
    p_conv.add_argument("--priority-mode", choices=["uniform", "role_based", "session_tiered"], default="uniform")
    p_conv.set_defaults(func=_cmd_convert_weka)

    p_stats = sub.add_parser("stats", help="Print dataset statistics")
    p_stats.add_argument("--dataset", required=True)
    p_stats.set_defaults(func=_cmd_stats)

    p_exp = sub.add_parser("export-sglang", help="Export SGLang bench_serving agentic-trace JSON")
    p_exp.add_argument("--dataset", required=True)
    p_exp.add_argument("--output", required=True)
    p_exp.add_argument("--max-conversations", type=int, default=None)
    p_exp.set_defaults(func=_cmd_export_sglang)

    p_sample = sub.add_parser("make-sample", help="Generate deterministic synthetic reconciliation dataset")
    p_sample.add_argument("--output", required=True)
    p_sample.add_argument("--block-size", type=int, default=64)
    p_sample.set_defaults(func=_cmd_make_sample)

    p_rep = sub.add_parser("replay", help="Run closed-loop replay against live SGLang server")
    p_rep.add_argument("--dataset", required=True)
    p_rep.add_argument("--base-url", required=True)
    p_rep.add_argument("--backend", choices=["sglang_generate", "openai_chat"], default="sglang_generate")
    p_rep.add_argument("--output-dir", default=None)
    p_rep.add_argument("--no-flush", action="store_true")
    p_rep.add_argument("--send-priority", action="store_true")
    p_rep.add_argument("--live-assistant", action="store_true")
    p_rep.add_argument("--timeout-s", type=float, default=300.0)
    p_rep.add_argument("--max-concurrency", type=int, default=None)
    p_rep.add_argument("--no-metrics", action="store_true")
    p_rep.add_argument("--record-output-token-ids", action="store_true")
    p_rep.add_argument("--no-deterministic-dispatch", action="store_true")
    p_rep.set_defaults(func=_cmd_replay)

    p_sim = sub.add_parser("simulate", help="Run pure-CPU HiSim closed-loop simulation")
    p_sim.add_argument("--dataset", required=True)
    p_sim.add_argument("--model-path", required=True)
    p_sim.add_argument("--tokenizer-path", default=None)
    p_sim.add_argument("--policy", choices=["lru", "slru", "tlru", "priority"], default="lru")
    p_sim.add_argument("--policy-config", default=None)
    p_sim.add_argument("--max-total-tokens", type=int, required=True)
    p_sim.add_argument("--page-size", type=int, default=16)
    p_sim.add_argument("--chunked-prefill-size", type=int, default=2048)
    p_sim.add_argument("--max-prefill-tokens", type=int, default=16384)
    p_sim.add_argument("--max-running-requests", type=int, default=64)
    p_sim.add_argument("--schedule-policy", default="fcfs")
    p_sim.add_argument("--enable-priority-scheduling", action="store_true")
    p_sim.add_argument("--send-priority", action="store_true")
    p_sim.add_argument("--enable-overlap-schedule", action="store_true")
    p_sim.add_argument("--output-mode", choices=["fixed_history", "exact_output"], default="fixed_history")
    p_sim.add_argument("--strict-exact-output", action="store_true")
    p_sim.add_argument("--predictor-kind", choices=["linear", "calibrated_ml", "replay_knn"], default="linear")
    p_sim.add_argument("--predictor-artifact", default=None)
    p_sim.add_argument("--knn-k", type=int, default=3)
    p_sim.add_argument("--base-ms", type=float, default=2.0)
    p_sim.add_argument("--per-extend-ms", type=float, default=0.03)
    p_sim.add_argument("--decode-base-ms", type=float, default=5.0)
    p_sim.add_argument("--per-decode-ms", type=float, default=0.0005)
    p_sim.add_argument("--output-dir", default=None)
    p_sim.set_defaults(func=_cmd_simulate)

    p_base = sub.add_parser("baseline-serial", help="Run naive serial LRU baseline for ablation")
    p_base.add_argument("--dataset", required=True)
    p_base.add_argument("--max-total-tokens", type=int, required=True)
    p_base.add_argument("--page-size", type=int, default=16)
    p_base.add_argument("--output-dir", default=None)
    p_base.set_defaults(func=_cmd_baseline_serial)

    p_cal = sub.add_parser("calibrate", help="Fit calibrated step latency predictor from schedule_batch logs")
    p_cal.add_argument("--steps-jsonl", nargs="+", required=True)
    p_cal.add_argument("--output", required=True)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_calsrv = sub.add_parser(
        "calibrate-server",
        help="Launch sglang-simulator-collect on a target model/GPU and fit a calibrated predictor",
    )
    p_calsrv.add_argument("--model-path", required=True)
    p_calsrv.add_argument("--dataset", required=True)
    p_calsrv.add_argument("--output", required=True)
    p_calsrv.add_argument("--metrics-output", default=None)
    p_calsrv.add_argument("--steps-output", default=None)
    p_calsrv.add_argument("--capacities", type=int, nargs="+", default=[32768, 65536])
    p_calsrv.add_argument("--page-size", type=int, default=16)
    p_calsrv.add_argument("--chunked-prefill-size", type=int, default=2048)
    p_calsrv.add_argument("--mem-fraction-static", type=float, default=0.88)
    p_calsrv.add_argument("--enable-cuda-graph", action="store_true")
    p_calsrv.add_argument("--max-outlier-ratio", type=float, default=4.0)
    p_calsrv.set_defaults(func=_cmd_calibrate_server)

    p_diag = sub.add_parser("diagnose", help="Locate first cache hit divergence between server and simulator")
    p_diag.add_argument("--server-records", required=True)
    p_diag.add_argument("--sim-records", required=True)
    p_diag.add_argument("--tolerance", type=int, default=0)
    p_diag.add_argument("--top-k", type=int, default=10)
    p_diag.set_defaults(func=_cmd_diagnose)

    p_eval = sub.add_parser("evaluate", help="Evaluate policy x capacity matrix and render report")
    p_eval.add_argument("--pairs-json", required=True)
    p_eval.add_argument("--output-dir", default=None)
    p_eval.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
