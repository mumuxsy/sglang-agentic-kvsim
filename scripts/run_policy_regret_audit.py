from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from sglang_agentic_kvsim.evaluation import (
    MatrixCellResult,
    assess_capacity_sensitivity,
    compare_runs,
    evaluate_policy_regret,
)
from sglang_agentic_kvsim.replay import RunSummary
from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import load_dataset


def _audit_suite(
    *,
    suite_name: str,
    run_dir: Path,
    dataset_path: Path,
    model_path: str,
    artifact_path: Path,
    scales: list[float],
    client_dispatch_gap_ms: float,
    max_workers: int,
) -> tuple[
    dict[str, tuple[str, list[MatrixCellResult]]],
    dict[str, Any],
    dict[str, float],
]:
    dataset = load_dataset(dataset_path)
    cell_dirs = sorted(
        p for p in run_dir.iterdir() if p.is_dir() and (p / "server" / "summary.json").is_file()
    )
    server_summaries: dict[tuple[int, str], RunSummary] = {}
    for cell_dir in cell_dirs:
        srv = RunSummary.model_validate_json(
            (cell_dir / "server" / "summary.json").read_text(encoding="utf-8")
        )
        server_summaries[(srv.max_total_tokens, srv.policy)] = srv

    caps = sorted({cap for cap, _ in server_summaries})
    jobs: list[tuple[int, str, float, SimulationConfig]] = []
    for cap in caps:
        pols = sorted(pol for c, pol in server_summaries if c == cap)
        if len(pols) < 2:
            continue
        for pol in pols:
            scfg = server_summaries[(cap, pol)].server_config
            assert scfg is not None
            ev_pol = EvictionPolicy(scfg.radix_eviction_policy)
            send_prio = (ev_pol == EvictionPolicy.PRIORITY) or bool(scfg.enable_priority_scheduling)
            for scale in scales:
                sim_cfg = SimulationConfig(
                    model_path=model_path,
                    eviction_policy=ev_pol,
                    eviction_policy_config=scfg.radix_eviction_policy_config,
                    max_total_tokens=scfg.max_total_tokens,
                    page_size=scfg.page_size,
                    chunked_prefill_size=scfg.chunked_prefill_size,
                    max_prefill_tokens=scfg.max_prefill_tokens,
                    max_running_requests=scfg.max_running_requests,
                    schedule_policy=scfg.schedule_policy,
                    schedule_conservativeness=scfg.schedule_conservativeness,
                    enable_priority_scheduling=scfg.enable_priority_scheduling,
                    send_priority=send_prio,
                    disable_overlap_schedule=scfg.disable_overlap_schedule,
                    enable_session_radix_cache=scfg.enable_session_radix_cache,
                    client_dispatch_gap_ms=client_dispatch_gap_ms,
                    record_cache_diagnostics=False,
                    predictor=PredictorConfig(
                        kind=PredictorKind.CALIBRATED_ML,
                        artifact_path=str(artifact_path),
                        timing_scale=scale,
                    ),
                )
                jobs.append((cap, pol, scale, sim_cfg))

    t0 = time.perf_counter()

    def _run(item: tuple[int, str, float, SimulationConfig]) -> tuple[int, str, float, RunSummary]:
        cap, pol, scale, cfg = item
        _, summary = run_closed_loop_simulation(dataset, cfg)
        return cap, pol, scale, summary

    sim_results: dict[tuple[int, str, float], RunSummary] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for cap, pol, scale, summary in pool.map(_run, jobs):
            sim_results[(cap, pol, scale)] = summary
    cpu_wall_s = time.perf_counter() - t0

    groups: dict[str, tuple[str, list[MatrixCellResult]]] = {}
    sens_map: dict[str, Any] = {}
    gpu_wall_s = 0.0
    for cap in caps:
        pols = sorted(pol for c, pol in server_summaries if c == cap)
        if len(pols) < 2:
            continue
        gid = f"{suite_name}@{cap}"
        cells: list[MatrixCellResult] = []
        hit_scale_map: dict[str, dict[float, float]] = {}
        for pol in pols:
            srv = server_summaries[(cap, pol)]
            gpu_wall_s += float(srv.wall_time_s)
            sim_nom = sim_results[(cap, pol, 1.0)]
            cells.append(compare_runs(srv, sim_nom))
            hit_scale_map[pol] = {
                s: float(sim_results[(cap, pol, s)].token_weighted_hit_rate) for s in scales
            }
        groups[gid] = (suite_name, cells)
        sens_map[gid] = assess_capacity_sensitivity(cap, hit_scale_map, nominal_scale=1.0)

    timing = {
        "gpu_wall_s": gpu_wall_s,
        "cpu_sweep_wall_s": cpu_wall_s,
        "cpu_nominal_est_s": cpu_wall_s / max(len(scales), 1),
        "num_sim_runs": float(len(jobs)),
    }
    return groups, sens_map, timing


def _render_md(payload: dict[str, Any]) -> str:
    audit = payload["regret_audit"]
    timing = payload["compute_comparison"]
    lines = [
        "# V4 Policy-Selection Regret & Timing-Perturbation Sensitivity Audit",
        "",
        f"- Complete 4-policy groups audited: `{audit['num_groups']}` (`{audit['num_groups'] * 4}` live RTX 4090 runs)",
        f"- Perturbation scales: `{', '.join(f'{s:.2f}x' for s in payload['perturbation_scales'])}`",
        f"- Top-1 exact policy match: `{audit['top1_match_count']}/{audit['num_groups']}` (`{audit['top1_match_rate'] * 100:.2f}%`); near-optimal (<= 0.25 pp): `{audit['near_optimal_count']}/{audit['num_groups']}` (`{audit['near_optimal_rate'] * 100:.2f}%`)",
        f"- Mean policy-selection regret: **`{audit['mean_sim_regret_pp']:.4f} pp`** vs Always-LRU **`{audit['mean_always_lru_regret_pp']:.4f} pp`** (**`{audit['regret_reduction_pct']:.1f}%`** regret reduction)",
        f"- Sensitivity risk flagging (`UNCERTAIN` groups): `{audit['uncertain_groups_count']}/{audit['num_groups']}`, candidate-set recall of true best = `{audit['uncertain_candidate_recall'] * 100:.1f}%` -> Risk-adjusted mean regret: **`{audit['risk_adjusted_mean_regret_pp']:.4f} pp`**, max regret: **`{audit['risk_adjusted_max_regret_pp']:.4f} pp`**",
        f"- Compute savings: total live RTX 4090 sweep wall time = `{timing['total_gpu_wall_s'] / 60:.1f} GPU-min` (`{timing['total_gpu_wall_s']:.1f}s`, excluding server boot/warmup) vs pure-CPU sensitivity sweep (`{int(timing['total_sim_runs'])}` sims) = `{timing['total_cpu_sweep_wall_s']:.1f}s` (`{timing['speedup_vs_gpu_sweep']:.1f}x` faster with zero GPU!)",
        "",
        "## Per-Group Decision & Risk-Flagging Table",
        "",
        "| Group | Server Best | Sim Best | Sim Regret (pp) | Always-LRU Regret (pp) | Spread (pp) | Status | GPU Verify Set | Risk-Adj Regret (pp) |",
        "|---|---|---|---:|---:|---:|---|---|---:|",
    ]
    for g in audit["groups"]:
        lru_r = f"{g['always_lru_regret_pp']:.4f}" if g["always_lru_regret_pp"] is not None else "N/A"
        lines.append(
            f"| `{g['group_id']}` | `{g['server_best_policy']}` ({g['server_best_hit_rate_pct']:.2f}%) "
            f"| `{g['sim_best_policy']}` ({g['sim_best_hit_rate_pct']:.2f}%) "
            f"| {g['sim_regret_pp']:.4f} | {lru_r} | {g['policy_spread_pp']:.2f} "
            f"| `{g['sensitivity_status']}` | `{', '.join(g['gpu_verify_candidates'])}` "
            f"| {g['risk_adjusted_regret_pp']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit policy-selection regret and timing-perturbation sensitivity.")
    parser.add_argument("--outer-root", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--use-event-artifacts", action="store_true")
    parser.add_argument("--use-dispatch-gap", action="store_true")
    parser.add_argument("--scales", type=float, nargs="+", default=[0.95, 1.0, 1.05])
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    outer = Path(args.outer_root)
    repo = Path(args.repo_root)
    models = outer / "models"
    datasets = outer / "datasets"
    runs = outer / "runs"
    cfgs = repo / "configs"

    art_06 = cfgs / (
        "qwen3_0_6b_rtx4090_event_latency.json"
        if args.use_event_artifacts
        else "qwen3_0_6b_rtx4090_latency.json"
    )
    art_06_ov = cfgs / (
        "qwen3_0_6b_rtx4090_overlap_cg_event_latency.json"
        if args.use_event_artifacts
        else "qwen3_0_6b_rtx4090_cg_latency.json"
    )
    art_17 = cfgs / (
        "qwen3_1_7b_rtx4090_event_latency.json"
        if args.use_event_artifacts
        else "qwen3_1_7b_rtx4090_latency.json"
    )

    def _gap(path: Path) -> float:
        if not args.use_dispatch_gap:
            return 0.0
        return float((json.loads(path.read_text(encoding="utf-8")).get("metadata") or {}).get("client_dispatch_gap_ms", 0.0))

    suite_specs = [
        ("weka_eval_matrix_0_6b", runs / "v2_uncontended_matrix_4x5", datasets / "weka_eval_matrix.jsonl.gz", models / "Qwen3-0.6B", art_06),
        ("weka_eval_heldout_0_6b", runs / "v2_uncontended_heldout_4x3", datasets / "weka_eval_heldout.jsonl.gz", models / "Qwen3-0.6B", art_06),
        ("weka_v3_long_decode_0_6b", runs / "v3_long_decode_4x3", datasets / "weka_v3_long_decode.jsonl.gz", models / "Qwen3-0.6B", art_06),
        ("weka_v3_compaction_0_6b", runs / "v3_compaction_branch_4x3", datasets / "weka_v3_compaction_branch.jsonl.gz", models / "Qwen3-0.6B", art_06),
        ("default_overlap_cg_0_6b", runs / "v3_default_overlap_cg_4x3", datasets / "weka_eval_heldout.jsonl.gz", models / "Qwen3-0.6B", art_06_ov),
        ("qwen3_1_7b_matrix", runs / "v3_qwen3_1_7b_matrix_4x3", datasets / "weka_eval_matrix.jsonl.gz", models / "Qwen3-1.7B", art_17),
        ("qwen3_1_7b_heldout", runs / "v3_qwen3_1_7b_4x3", datasets / "weka_eval_heldout.jsonl.gz", models / "Qwen3-1.7B", art_17),
    ]

    all_groups: dict[str, tuple[str, list[MatrixCellResult]]] = {}
    all_sens: dict[str, Any] = {}
    per_suite_timing: dict[str, dict[str, float]] = {}
    scales = sorted({float(s) for s in args.scales} | {1.0})

    for sname, rdir, dpath, mpath, art in suite_specs:
        print(f"Auditing regret & sensitivity for {sname} ({art.name}) ...", flush=True)
        grps, sens, timing = _audit_suite(
            suite_name=sname,
            run_dir=rdir,
            dataset_path=dpath,
            model_path=str(mpath),
            artifact_path=art,
            scales=scales,
            client_dispatch_gap_ms=_gap(art),
            max_workers=args.max_workers,
        )
        all_groups.update(grps)
        all_sens.update(sens)
        per_suite_timing[sname] = timing

    audit = evaluate_policy_regret(all_groups, sensitivity_by_group=all_sens)
    total_gpu_s = sum(t["gpu_wall_s"] for t in per_suite_timing.values())
    total_cpu_s = sum(t["cpu_sweep_wall_s"] for t in per_suite_timing.values())
    total_sims = sum(t["num_sim_runs"] for t in per_suite_timing.values())
    payload = {
        "use_event_artifacts": args.use_event_artifacts,
        "use_dispatch_gap": args.use_dispatch_gap,
        "perturbation_scales": scales,
        "regret_audit": audit.to_dict(),
        "sensitivity_details": {gid: s.__dict__ for gid, s in all_sens.items()},
        "compute_comparison": {
            "total_gpu_wall_s": total_gpu_s,
            "total_cpu_sweep_wall_s": total_cpu_s,
            "total_sim_runs": total_sims,
            "speedup_vs_gpu_sweep": total_gpu_s / max(total_cpu_s, 1e-6),
            "per_suite": per_suite_timing,
        },
    }
    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, default=lambda o: o.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
