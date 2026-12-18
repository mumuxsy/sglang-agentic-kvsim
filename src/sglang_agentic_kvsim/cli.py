from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from sglang_agentic_kvsim import __version__
from sglang_agentic_kvsim.doctor import render_doctor_report, run_environment_doctor
from sglang_agentic_kvsim.evaluation import (
    build_capacity_plan,
    classify_divergence_root_cause,
    compare_runs,
    compute_exact_lru_mrc,
    compute_miss_attribution,
    compute_shards_mrc,
    evaluate_matrix,
    locate_first_divergence,
    recommend_policies_for_dataset,
    render_demo_html,
    render_markdown_report,
    render_recommendation_html,
    render_recommendation_markdown,
    run_naive_serial_lru_baseline,
    write_report_bundle,
)
from sglang_agentic_kvsim.presets import (
    BUILTIN_SAMPLES,
    list_presets,
    resolve_preset,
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
    list_custom_policies,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.simulator.calibration import calibrate_server_latency
from sglang_agentic_kvsim.simulator.predictor import fit_calibrated_latency_model
from sglang_agentic_kvsim.trace import (
    OutputReconciliationMode,
    TextTraceConversionOptions,
    WekaConversionOptions,
    build_synthetic_reconciliation_dataset,
    compute_dataset_statistics,
    convert_text_traces_to_dataset,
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


def _cmd_convert_text(args: argparse.Namespace) -> int:
    options = TextTraceConversionOptions(
        dataset_name=args.dataset_name,
        tokenizer_path=args.tokenizer_path,
        source_dataset=args.source_dataset,
        source_license=args.source_license,
        source_revision=args.source_revision,
        max_sessions=args.max_sessions,
        session_offset=args.session_offset,
        max_turns_per_session=args.max_turns,
        max_context_tokens=args.max_context_tokens,
        context_overflow_policy=args.overflow_policy,
        time_scale=args.time_scale,
        max_think_time_s=args.max_think_time_s,
        min_output_tokens=args.min_output_tokens,
        max_output_tokens=args.max_output_tokens,
        session_arrival_stagger_s=args.arrival_stagger_s,
        priority_mode=args.priority_mode,
        keep_messages=not args.drop_messages,
    )
    dataset, conv_stats = convert_text_traces_to_dataset(Path(args.input), options)
    save_dataset(dataset, Path(args.output))
    out = {
        "conversion_stats": conv_stats,
        "dataset_stats": compute_dataset_statistics(dataset),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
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


def _apply_preset_defaults(args: argparse.Namespace, *, default_predictor_kind: str = "linear") -> dict:
    preset_name = getattr(args, "preset", None)
    p: dict = {}
    if preset_name:
        p = resolve_preset(preset_name)
        if not getattr(args, "model_path", None):
            args.model_path = p["model_path"]
        if getattr(args, "page_size", None) is None:
            args.page_size = p["page_size"]
        if getattr(args, "chunked_prefill_size", None) is None:
            args.chunked_prefill_size = p["chunked_prefill_size"]
        if hasattr(args, "enable_overlap_schedule") and not args.enable_overlap_schedule:
            args.enable_overlap_schedule = p["enable_overlap_schedule"]
        if hasattr(args, "max_running_requests") and args.max_running_requests is None:
            args.max_running_requests = p.get("max_running_requests", 64)
        if hasattr(args, "max_mamba_cache_size") and args.max_mamba_cache_size is None:
            args.max_mamba_cache_size = p.get("max_mamba_cache_size")
        if hasattr(args, "mamba_ssm_dtype") and args.mamba_ssm_dtype is None:
            args.mamba_ssm_dtype = p.get("mamba_ssm_dtype")
        if hasattr(args, "mamba_track_interval") and args.mamba_track_interval is None:
            args.mamba_track_interval = p.get("mamba_track_interval")
        if hasattr(args, "capacities") and not args.capacities:
            args.capacities = p["default_capacities"]
    elif not getattr(args, "model_path", None):
        raise ValueError("Either --preset or --model-path is required")

    explicit_kind = getattr(args, "predictor_kind", None)
    explicit_artifact = getattr(args, "predictor_artifact", None)
    if explicit_kind is not None:
        args.predictor_kind = explicit_kind
        if explicit_kind != "linear" and explicit_artifact is None and p.get("predictor_artifact"):
            args.predictor_artifact = p["predictor_artifact"]
    elif explicit_artifact is not None:
        args.predictor_kind = "calibrated_ml"
    elif p:
        args.predictor_kind = p["predictor_kind"]
        if p.get("predictor_artifact") is not None:
            args.predictor_artifact = p["predictor_artifact"]
    else:
        args.predictor_kind = default_predictor_kind

    if hasattr(args, "max_running_requests") and args.max_running_requests is None:
        args.max_running_requests = 64
    if hasattr(args, "client_dispatch_gap_ms") and args.client_dispatch_gap_ms is None:
        args.client_dispatch_gap_ms = float(p.get("client_dispatch_gap_ms", 0.0)) if p else 0.0
    return p


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_environment_doctor()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_doctor_report(report))
    return 0 if report["core_ready"] else 1


def _cmd_presets(args: argparse.Namespace) -> int:
    rows = list_presets()
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        print("Built-in model & hardware presets (usable via --preset <name> from any directory):")
        for r in rows:
            status = "ready" if (r["model_available"] and r["profile_available"]) else "missing"
            print(f"  - {r['name']} [{status}]: {r['description']}")
            print(f"    default capacities: {r['default_capacities']}, predictor: {r['predictor_kind']}")
        print("\nBuilt-in sample datasets (usable via --dataset <uri>):")
        for uri in sorted(BUILTIN_SAMPLES):
            print(f"  - {uri}")
        print("\nPlug-in custom eviction strategies (usable via `kvsim simulate --custom-policy <name>`):")
        for spec in list_custom_policies():
            print(f"  - {spec['name']}: {spec['summary']}")
    return 0


VALID_POLICIES = ("lru", "slru", "tlru", "priority")


def _parse_int_list(raw: Sequence[str | int] | None) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for item in raw:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                out.append(int(part))
    return out


def _parse_float_list(raw: Sequence[str | float] | None) -> list[float]:
    if not raw:
        return []
    out: list[float] = []
    for item in raw:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                out.append(float(part))
    return out


def _parse_policy_list(raw: Sequence[str] | None) -> list[str]:
    if not raw:
        return list(VALID_POLICIES)
    out: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            name = part.strip().lower()
            if not name:
                continue
            if name not in VALID_POLICIES:
                raise ValueError(
                    f"Unsupported eviction policy '{name}'. Choose from: {', '.join(VALID_POLICIES)}"
                )
            if name not in out:
                out.append(name)
    return out or list(VALID_POLICIES)


def _cmd_demo(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    stats = compute_dataset_statistics(dataset)
    print(f"=== kvsim demo ({dataset.metadata.dataset_name}) ===")
    print(
        f"Sessions: {stats['num_sessions']} (main={stats['num_main_sessions']}, "
        f"subagent={stats['num_subagent_sessions']}), turns={stats['total_turns']}, "
        f"prompt_tokens={stats['total_input_tokens']:,}, "
        f"strict_append={stats['strict_append_ratio'] * 100:.1f}%, "
        f"partial_branch={stats['partial_branch_ratio'] * 100:.1f}%, "
        f"rollback={stats['length_rollback_ratio'] * 100:.1f}%"
    )
    caps = _parse_int_list(args.capacities)
    exact = compute_exact_lru_mrc(dataset, caps, page_size=16)
    shards = compute_shards_mrc(dataset, caps, page_size=16, sampling_rate=0.05)
    print("\n--- Zero-GPU Exact vs SHARDS Miss-Ratio Curve (LRU, page_size=16) ---")
    print("  KV Slots | Exact Hit (%) | SHARDS Hit (%) | Delta (pp)")
    for ex, sh in zip(exact, shards.points, strict=True):
        print(
            f"  {ex.max_total_tokens:>8d} | {ex.hit_rate * 100:>12.2f}% | "
            f"{sh.hit_rate * 100:>13.2f}% | {(sh.hit_rate - ex.hit_rate) * 100:>+9.2f}"
        )
    doc = run_environment_doctor()
    rec = None
    preset: dict = {}
    if args.no_hisim or not doc["hisim_ready"]:
        if not args.no_hisim:
            print("\nHiSim runtime not installed in this environment; skipped closed-loop policy sweep.")
            print("Run `kvsim doctor` for installation guidance.")
    else:
        preset = resolve_preset(args.preset)
        print(f"\n--- Pure-CPU Closed-Loop Policy Recommendation ({preset['name']}) ---")
        rec = recommend_policies_for_dataset(
            dataset,
            model_path=preset["model_path"],
            capacities=caps[:2],
            predictor=PredictorConfig(
                kind=PredictorKind(preset["predictor_kind"]),
                artifact_path=preset["predictor_artifact"],
            ),
            perturbation_scales=(0.95, 1.0, 1.05),
            page_size=preset["page_size"],
            chunked_prefill_size=preset["chunked_prefill_size"],
            max_running_requests=preset.get("max_running_requests", 64),
            disable_overlap_schedule=not preset["enable_overlap_schedule"],
            max_mamba_cache_size=preset.get("max_mamba_cache_size"),
            mamba_ssm_dtype=preset.get("mamba_ssm_dtype"),
            mamba_track_interval=preset.get("mamba_track_interval"),
            max_workers=args.workers,
        )
        print(render_recommendation_markdown(rec))
    if args.html_report:
        html_path = Path(args.html_report)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(
            render_demo_html(
                dataset.metadata.dataset_name,
                stats,
                exact,
                shards,
                dataset_ref=args.dataset,
                preset_name=args.preset,
                recommendation=rec,
                launch_context=(
                    {
                        "model_path": preset.get("model_path"),
                        "public_model_id": preset.get("public_model_id"),
                        "page_size": preset.get("page_size", 16),
                        "chunked_prefill_size": preset.get("chunked_prefill_size"),
                        "max_running_requests": preset.get("max_running_requests"),
                        "max_mamba_cache_size": preset.get("max_mamba_cache_size"),
                        "mamba_ssm_dtype": preset.get("mamba_ssm_dtype"),
                    }
                    if preset
                    else None
                ),
            ),
            encoding="utf-8",
        )
        print(f"Wrote standalone offline HTML report to {html_path}")
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    _apply_preset_defaults(args, default_predictor_kind="linear")
    dataset = load_dataset(args.dataset)
    policy_config = json.loads(args.policy_config) if args.policy_config else None
    custom_policy_config = (
        json.loads(args.custom_policy_config) if args.custom_policy_config else None
    )
    predictor = PredictorConfig(
        kind=PredictorKind(args.predictor_kind),
        artifact_path=args.predictor_artifact,
        base_ms=args.base_ms,
        per_extend_token_ms=args.per_extend_ms,
        decode_base_ms=args.decode_base_ms,
        per_decode_token_ms=args.per_decode_ms,
        knn_k=args.knn_k,
        timing_scale=args.timing_scale,
    )
    config = SimulationConfig(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        eviction_policy=EvictionPolicy(args.policy),
        eviction_policy_config=policy_config,
        custom_eviction_strategy=args.custom_policy,
        custom_eviction_config=custom_policy_config,
        max_total_tokens=args.max_total_tokens,
        page_size=args.page_size if args.page_size is not None else 16,
        chunked_prefill_size=args.chunked_prefill_size if args.chunked_prefill_size is not None else 2048,
        max_prefill_tokens=args.max_prefill_tokens,
        max_running_requests=args.max_running_requests,
        schedule_policy=args.schedule_policy,
        enable_priority_scheduling=args.enable_priority_scheduling,
        send_priority=(
            args.send_priority
            or args.policy == "priority"
            or args.custom_policy == "priority_slru"
            or args.enable_priority_scheduling
        ),
        disable_overlap_schedule=not args.enable_overlap_schedule,
        enable_hierarchical_cache=args.enable_hierarchical_cache,
        hicache_ratio=args.hicache_ratio,
        hicache_size=args.hicache_size,
        hicache_write_policy=args.hicache_write_policy,
        hicache_io_backend=args.hicache_io_backend,
        max_mamba_cache_size=args.max_mamba_cache_size,
        mamba_ssm_dtype=args.mamba_ssm_dtype,
        mamba_track_interval=args.mamba_track_interval,
        hybrid_cache_checkpoints_level=args.hybrid_cache_checkpoints_level,
        memory_read_bandwidth_gb=args.memory_read_bw_gb,
        memory_write_bandwidth_gb=args.memory_write_bw_gb,
        output_mode=OutputReconciliationMode(args.output_mode),
        strict_exact_output=args.strict_exact_output,
        client_dispatch_gap_ms=args.client_dispatch_gap_ms if args.client_dispatch_gap_ms is not None else 0.0,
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
        enable_overlap_schedule=args.enable_overlap_schedule,
        collector_mode=args.collector_mode,
        max_outlier_ratio=args.max_outlier_ratio,
        max_mamba_cache_size=args.max_mamba_cache_size,
        mamba_ssm_dtype=args.mamba_ssm_dtype,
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
    payload = report.to_dict()
    if args.cliff_swing_pp is not None:
        payload["root_cause"] = classify_divergence_root_cause(
            report, cliff_swing_pp=args.cliff_swing_pp
        ).to_dict()
    if args.miss_attribution:
        page_size = args.page_size
        if page_size is None:
            sibling = Path(args.server_records).parent / "summary.json"
            if sibling.is_file():
                try:
                    page_size = int(json.loads(sibling.read_text(encoding="utf-8")).get("page_size", 16))
                except (OSError, ValueError, TypeError):
                    page_size = 16
            else:
                page_size = 16
        payload["server_miss_attribution"] = compute_miss_attribution(
            server_records, page_size=page_size
        ).to_dict()
        payload["sim_miss_attribution"] = compute_miss_attribution(
            sim_records, page_size=page_size
        ).to_dict()
    print(json.dumps(payload, default=str, indent=2, ensure_ascii=False))
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    _apply_preset_defaults(args, default_predictor_kind="calibrated_ml")
    dataset = load_dataset(args.dataset)
    capacities = _parse_int_list(args.capacities)
    policies = _parse_policy_list(args.policies)
    perturbation_scales = _parse_float_list(args.perturbation_scales)
    target_hit_rates = _parse_float_list(args.target_hit_rates)
    predictor = PredictorConfig(
        kind=PredictorKind(args.predictor_kind),
        artifact_path=args.predictor_artifact,
    )
    report = recommend_policies_for_dataset(
        dataset,
        model_path=args.model_path,
        capacities=capacities,
        predictor=predictor,
        policies=policies,
        perturbation_scales=perturbation_scales,
        page_size=args.page_size if args.page_size is not None else 16,
        chunked_prefill_size=args.chunked_prefill_size if args.chunked_prefill_size is not None else 2048,
        max_prefill_tokens=args.max_prefill_tokens,
        max_running_requests=args.max_running_requests,
        schedule_policy=args.schedule_policy,
        enable_priority_scheduling=args.enable_priority_scheduling,
        disable_overlap_schedule=not args.enable_overlap_schedule,
        max_mamba_cache_size=args.max_mamba_cache_size,
        mamba_ssm_dtype=args.mamba_ssm_dtype,
        mamba_track_interval=args.mamba_track_interval,
        hybrid_cache_checkpoints_level=args.hybrid_cache_checkpoints_level,
        client_dispatch_gap_ms=args.client_dispatch_gap_ms if args.client_dispatch_gap_ms is not None else 0.0,
        uncertainty_margin_pp=args.uncertainty_margin_pp,
        cliff_swing_threshold_pp=args.cliff_swing_threshold_pp,
        target_hit_rates=target_hit_rates,
        max_workers=args.workers,
    )
    md = render_recommendation_markdown(report)
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if args.html_report:
        out_html = Path(args.html_report)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        public_model_id = (
            resolve_preset(args.preset)["public_model_id"] if getattr(args, "preset", None) else None
        )
        html_text = render_recommendation_html(
            report,
            launch_context={
                "model_path": args.model_path,
                "public_model_id": public_model_id,
                "page_size": args.page_size if args.page_size is not None else 16,
                "chunked_prefill_size": (
                    args.chunked_prefill_size if args.chunked_prefill_size is not None else 2048
                ),
                "max_running_requests": args.max_running_requests,
                "max_mamba_cache_size": args.max_mamba_cache_size,
                "mamba_ssm_dtype": args.mamba_ssm_dtype,
                "hybrid_cache_checkpoints_level": args.hybrid_cache_checkpoints_level,
            },
        )
        out_html.write_text(html_text, encoding="utf-8")
    print(md)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    pairs = json.loads(Path(args.pairs_json).read_text(encoding="utf-8"))
    cells = []
    divergences = {}
    for entry in pairs:
        server_summary = _load_summary_json(Path(entry["server_summary"]))
        sim_summary = _load_summary_json(Path(entry["sim_summary"]))
        srv_recs = (
            _load_records_jsonl(Path(entry["server_records"]))
            if entry.get("server_records")
            else None
        )
        sim_recs = (
            _load_records_jsonl(Path(entry["sim_records"]))
            if entry.get("sim_records")
            else None
        )
        cells.append(
            compare_runs(
                server_summary,
                sim_summary,
                server_repeat_std_pp=entry.get("server_repeat_std_pp"),
                server_records=srv_recs,
                sim_records=sim_recs,
            )
        )
        if srv_recs is not None and sim_recs is not None:
            key = f"{server_summary.policy}@{server_summary.max_total_tokens}"
            divergences[key] = locate_first_divergence(srv_recs, sim_recs)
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
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check environment, optional dependencies, GPU, and bundled presets")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    p_pre = sub.add_parser("presets", help="List built-in model/hardware presets and bundled sample traces")
    p_pre.add_argument("--json", action="store_true")
    p_pre.set_defaults(func=_cmd_presets)

    p_demo = sub.add_parser("demo", help="Run zero-arg quickstart demo on bundled sample trace")
    p_demo.add_argument("--dataset", default="sample:weka-mini")
    p_demo.add_argument("--preset", default="qwen3-0.6b-rtx4090")
    p_demo.add_argument("--capacities", nargs="+", default=["28672", "45056", "65536"])
    p_demo.add_argument("--workers", "--max-workers", dest="workers", type=int, default=4)
    p_demo.add_argument("--no-hisim", action="store_true")
    p_demo.add_argument("--html-report", default=None)
    p_demo.set_defaults(func=_cmd_demo)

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

    p_txt = sub.add_parser(
        "convert-text-traces",
        help="Convert OpenAI/LMCache/SWE-bench text chat traces into tokenized canonical trace",
    )
    p_txt.add_argument("--input", required=True)
    p_txt.add_argument("--output", required=True)
    p_txt.add_argument("--dataset-name", required=True)
    p_txt.add_argument("--tokenizer-path", required=True)
    p_txt.add_argument("--source-dataset", default=None)
    p_txt.add_argument("--source-license", default=None)
    p_txt.add_argument("--source-revision", default=None)
    p_txt.add_argument("--max-sessions", type=int, default=None)
    p_txt.add_argument("--session-offset", type=int, default=0)
    p_txt.add_argument("--max-turns", type=int, default=None)
    p_txt.add_argument("--max-context-tokens", type=int, default=28672)
    p_txt.add_argument("--overflow-policy", choices=["drop_turn", "truncate_tail"], default="drop_turn")
    p_txt.add_argument("--time-scale", type=float, default=1.0)
    p_txt.add_argument("--max-think-time-s", type=float, default=1.0)
    p_txt.add_argument("--min-output-tokens", type=int, default=1)
    p_txt.add_argument("--max-output-tokens", type=int, default=96)
    p_txt.add_argument("--arrival-stagger-s", type=float, default=0.25)
    p_txt.add_argument("--priority-mode", choices=["uniform", "session_tiered"], default="session_tiered")
    p_txt.add_argument("--drop-messages", action="store_true")
    p_txt.set_defaults(func=_cmd_convert_text)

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
    p_sim.add_argument("--preset", default=None)
    p_sim.add_argument("--model-path", default=None)
    p_sim.add_argument("--tokenizer-path", default=None)
    p_sim.add_argument("--policy", choices=["lru", "slru", "tlru", "priority"], default="lru")
    p_sim.add_argument("--policy-config", default=None)
    p_sim.add_argument(
        "--custom-policy",
        default=None,
    )
    p_sim.add_argument("--custom-policy-config", default=None)
    p_sim.add_argument("--max-total-tokens", type=int, required=True)
    p_sim.add_argument("--page-size", type=int, default=None)
    p_sim.add_argument("--chunked-prefill-size", type=int, default=None)
    p_sim.add_argument("--max-prefill-tokens", type=int, default=16384)
    p_sim.add_argument("--max-running-requests", type=int, default=None)
    p_sim.add_argument("--schedule-policy", default="fcfs")
    p_sim.add_argument("--enable-priority-scheduling", action="store_true")
    p_sim.add_argument("--send-priority", action="store_true")
    p_sim.add_argument("--enable-overlap-schedule", action="store_true")
    p_sim.add_argument("--enable-hierarchical-cache", action="store_true")
    p_sim.add_argument("--hicache-ratio", type=float, default=None)
    p_sim.add_argument("--hicache-size", type=int, default=0)
    p_sim.add_argument("--hicache-write-policy", default="write_through")
    p_sim.add_argument("--hicache-io-backend", default="kernel")
    p_sim.add_argument("--max-mamba-cache-size", type=int, default=None)
    p_sim.add_argument("--mamba-ssm-dtype", default=None)
    p_sim.add_argument("--mamba-track-interval", type=int, default=None)
    p_sim.add_argument("--hybrid-cache-checkpoints-level", type=int, choices=[2, 3], default=None)
    p_sim.add_argument("--memory-read-bw-gb", type=float, default=None)
    p_sim.add_argument("--memory-write-bw-gb", type=float, default=None)
    p_sim.add_argument("--output-mode", choices=["fixed_history", "exact_output"], default="fixed_history")
    p_sim.add_argument("--strict-exact-output", action="store_true")
    p_sim.add_argument("--predictor-kind", choices=["linear", "calibrated_ml", "replay_knn"], default=None)
    p_sim.add_argument("--predictor-artifact", default=None)
    p_sim.add_argument("--knn-k", type=int, default=3)
    p_sim.add_argument("--base-ms", type=float, default=2.0)
    p_sim.add_argument("--per-extend-ms", type=float, default=0.03)
    p_sim.add_argument("--decode-base-ms", type=float, default=5.0)
    p_sim.add_argument("--per-decode-ms", type=float, default=0.0005)
    p_sim.add_argument("--timing-scale", type=float, default=1.0)
    p_sim.add_argument("--client-dispatch-gap-ms", type=float, default=None)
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
    p_calsrv.add_argument("--enable-overlap-schedule", action="store_true")
    p_calsrv.add_argument(
        "--collector-mode",
        choices=["cuda_event", "sync"],
        default="cuda_event",
    )
    p_calsrv.add_argument("--max-outlier-ratio", type=float, default=4.0)
    p_calsrv.add_argument("--max-mamba-cache-size", type=int, default=None)
    p_calsrv.add_argument("--mamba-ssm-dtype", default=None)
    p_calsrv.set_defaults(func=_cmd_calibrate_server)

    p_diag = sub.add_parser("diagnose", help="Locate first cache hit divergence between server and simulator")
    p_diag.add_argument("--server-records", required=True)
    p_diag.add_argument("--sim-records", required=True)
    p_diag.add_argument("--tolerance", type=int, default=0)
    p_diag.add_argument("--top-k", type=int, default=10)
    p_diag.add_argument("--cliff-swing-pp", type=float, default=None)
    p_diag.add_argument("--miss-attribution", action="store_true")
    p_diag.add_argument("--page-size", type=int, default=None)
    p_diag.set_defaults(func=_cmd_diagnose)

    p_eval = sub.add_parser("evaluate", help="Evaluate policy x capacity matrix and render report")
    p_eval.add_argument("--pairs-json", required=True)
    p_eval.add_argument("--output-dir", default=None)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_rec = sub.add_parser(
        "recommend",
        help="Run pure-CPU policy sweep with timing-perturbation sensitivity risk flagging",
    )
    p_rec.add_argument("--dataset", required=True)
    p_rec.add_argument("--preset", default=None)
    p_rec.add_argument("--model-path", default=None)
    p_rec.add_argument("--capacities", nargs="+", default=None)
    p_rec.add_argument(
        "--policies",
        nargs="+",
        default=list(VALID_POLICIES),
    )
    p_rec.add_argument("--predictor-kind", choices=["linear", "calibrated_ml", "replay_knn"], default=None)
    p_rec.add_argument("--predictor-artifact", default=None)
    p_rec.add_argument("--client-dispatch-gap-ms", type=float, default=None)
    p_rec.add_argument("--perturbation-scales", nargs="+", default=["0.95", "1.0", "1.05"])
    p_rec.add_argument("--page-size", type=int, default=None)
    p_rec.add_argument("--chunked-prefill-size", type=int, default=None)
    p_rec.add_argument("--max-prefill-tokens", type=int, default=16384)
    p_rec.add_argument("--max-running-requests", type=int, default=None)
    p_rec.add_argument("--max-mamba-cache-size", type=int, default=None)
    p_rec.add_argument("--mamba-ssm-dtype", default=None)
    p_rec.add_argument("--mamba-track-interval", type=int, default=None)
    p_rec.add_argument("--hybrid-cache-checkpoints-level", type=int, choices=[2, 3], default=None)
    p_rec.add_argument("--schedule-policy", default="fcfs")
    p_rec.add_argument("--enable-priority-scheduling", action="store_true")
    p_rec.add_argument("--enable-overlap-schedule", action="store_true")
    p_rec.add_argument("--uncertainty-margin-pp", type=float, default=0.5)
    p_rec.add_argument("--cliff-swing-threshold-pp", type=float, default=1.0)
    p_rec.add_argument("--target-hit-rates", nargs="+", default=["0.5", "0.7", "0.85"])
    p_rec.add_argument("--workers", "--max-workers", dest="workers", type=int, default=4)
    p_rec.add_argument("--output-json", default=None)
    p_rec.add_argument("--output-md", default=None)
    p_rec.add_argument("--html-report", default=None)
    p_rec.set_defaults(func=_cmd_recommend)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    debug = os.getenv("KVSIM_DEBUG", "").lower() in ("1", "true", "yes")
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except ImportError as exc:
        if debug:
            raise
        mod = getattr(exc, "name", None) or str(exc)
        hint = "Run `kvsim doctor` to inspect missing optional dependencies."
        if "sglang_simulator" in mod or mod == "sglang":
            hint = "Install sglang and sglang-simulator for HiSim simulation, or run `kvsim doctor`."
        elif "transformers" in mod:
            hint = 'Run `pip install "sglang-agentic-kvsim[text]"` for text trace tokenization.'
        elif "modelscope" in mod.lower():
            hint = 'Run `pip install "sglang-agentic-kvsim[modelscope]"` for ms:// datasets.'
        print(f"Error: missing optional dependency ({mod}). {hint}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        if debug:
            raise
        val_err = exc if (hasattr(exc, "errors") and callable(exc.errors)) else None
        prefix = ""
        if val_err is None and hasattr(exc.__cause__, "errors") and callable(exc.__cause__.errors):
            val_err = exc.__cause__
            first_line = str(exc).splitlines()[0]
            prefix = first_line.split(": ", 1)[0] + ": " if ": " in first_line else ""
        if val_err is not None:
            errs = val_err.errors()
            if errs and isinstance(errs[0], dict) and errs[0].get("msg"):
                loc = ".".join(str(part) for part in (errs[0].get("loc") or ()))
                msg = str(errs[0]["msg"]).removeprefix("Value error, ")
                formatted = f"{loc}: {msg}" if loc else msg
                print(f"Error: {prefix}{formatted}", file=sys.stderr)
                return 2
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
