from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from statistics import fmean
from typing import Any

from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    PredictorConfig,
    SimulationConfig,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace.schema import AgenticTraceDataset

from .metrics import MatrixCellResult

DEFAULT_POLICY_CONFIGS: dict[str, dict[str, Any] | None] = {
    "lru": None,
    "slru": {"protected_threshold": 2},
    "tlru": {"threshold": 6144, "next_prompt_estimate": 1024},
    "priority": None,
}


@dataclass(frozen=True)
class PolicySensitivityCell:
    policy: str
    nominal_hit_rate_pct: float
    hit_rates_by_scale_pct: dict[str, float]
    swing_pp: float


@dataclass(frozen=True)
class CapacityPolicyRecommendation:
    max_total_tokens: int
    recommended_policy: str
    recommended_hit_rate_pct: float
    lru_hit_rate_pct: float | None
    gain_over_lru_pp: float
    runner_up_policy: str | None
    margin_over_runner_up_pp: float
    policy_spread_pp: float
    max_policy_swing_pp: float
    winners_across_scales: list[str]
    status: str
    reasons: list[str]
    gpu_verify_candidates: list[str]
    policies: list[PolicySensitivityCell]


@dataclass(frozen=True)
class TargetCapacityPlan:
    target_hit_rate_pct: float
    min_tokens: int | None
    policy: str | None
    predicted_hit_rate_pct: float | None
    status: str | None


@dataclass(frozen=True)
class RecommendationReport:
    dataset_name: str
    model_name: str
    perturbation_scales: list[float]
    uncertainty_margin_pp: float
    cliff_swing_threshold_pp: float
    total_sim_runs: int
    cpu_wall_time_s: float
    by_capacity: list[CapacityPolicyRecommendation]
    target_plans: list[TargetCapacityPlan]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GroupRegretEntry:
    group_id: str
    suite: str
    max_total_tokens: int
    policies: list[str]
    server_best_policy: str
    server_best_hit_rate_pct: float
    sim_best_policy: str
    sim_best_hit_rate_pct: float
    sim_chosen_server_hit_rate_pct: float
    lru_server_hit_rate_pct: float | None
    sim_regret_pp: float
    always_lru_regret_pp: float | None
    policy_spread_pp: float
    top1_exact_match: bool
    near_optimal_match: bool
    sensitivity_status: str | None = None
    gpu_verify_candidates: list[str] = field(default_factory=list)
    candidate_contains_server_best: bool | None = None
    risk_adjusted_regret_pp: float = 0.0


@dataclass(frozen=True)
class RegretAuditReport:
    num_groups: int
    top1_match_count: int
    top1_match_rate: float
    near_optimal_count: int
    near_optimal_rate: float
    mean_sim_regret_pp: float
    max_sim_regret_pp: float
    mean_always_lru_regret_pp: float
    max_always_lru_regret_pp: float
    regret_reduction_pct: float
    uncertain_groups_count: int
    uncertain_candidate_recall: float | None
    risk_adjusted_mean_regret_pp: float
    risk_adjusted_max_regret_pp: float
    groups: list[GroupRegretEntry]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_capacity_sensitivity(
    max_total_tokens: int,
    hit_rates_by_policy_and_scale: Mapping[str, Mapping[float, float]],
    *,
    nominal_scale: float = 1.0,
    uncertainty_margin_pp: float = 0.5,
    cliff_swing_threshold_pp: float = 1.0,
) -> CapacityPolicyRecommendation:
    if not hit_rates_by_policy_and_scale:
        raise ValueError("hit_rates_by_policy_and_scale cannot be empty")
    policies_sorted = sorted(hit_rates_by_policy_and_scale)
    scales = sorted({float(s) for m in hit_rates_by_policy_and_scale.values() for s in m})
    if nominal_scale not in scales:
        raise ValueError(f"Nominal scale {nominal_scale} missing from scales {scales}")

    cells: list[PolicySensitivityCell] = []
    nominal_map: dict[str, float] = {}
    for pol in policies_sorted:
        scale_map = {float(k): float(v) * 100.0 for k, v in hit_rates_by_policy_and_scale[pol].items()}
        vals = list(scale_map.values())
        swing = max(vals) - min(vals) if len(vals) > 1 else 0.0
        nom = scale_map[nominal_scale]
        nominal_map[pol] = nom
        cells.append(
            PolicySensitivityCell(
                policy=pol,
                nominal_hit_rate_pct=nom,
                hit_rates_by_scale_pct={f"{s:.2f}x": scale_map[s] for s in scales if s in scale_map},
                swing_pp=swing,
            )
        )

    ranked = sorted(policies_sorted, key=lambda p: (-nominal_map[p], p))
    best_pol = ranked[0]
    best_hr = nominal_map[best_pol]
    runner_up = ranked[1] if len(ranked) > 1 else None
    margin_pp = best_hr - nominal_map[runner_up] if runner_up is not None else 0.0
    spread_pp = best_hr - min(nominal_map.values())
    max_swing_pp = max(c.swing_pp for c in cells)

    winners_set: list[str] = []
    for scale in scales:
        winner = max(
            policies_sorted,
            key=lambda p: (
                float(hit_rates_by_policy_and_scale[p].get(scale, hit_rates_by_policy_and_scale[p][nominal_scale])),
                -policies_sorted.index(p),
            ),
        )
        if winner not in winners_set:
            winners_set.append(winner)

    reasons: list[str] = []
    if len(winners_set) > 1:
        reasons.append(f"winner flips under timing perturbation: {', '.join(winners_set)}")
    if max_swing_pp >= cliff_swing_threshold_pp:
        reasons.append(f"timing cliff detected (max policy swing {max_swing_pp:.2f} pp)")
    if runner_up is not None and margin_pp < uncertainty_margin_pp and spread_pp >= uncertainty_margin_pp:
        reasons.append(
            f"close top-2 margin ({best_pol} vs {runner_up}: {margin_pp:.2f} pp < {uncertainty_margin_pp:.2f} pp)"
        )

    status = "UNCERTAIN" if reasons else "CONFIDENT"
    if status == "CONFIDENT":
        candidates = [best_pol]
    else:
        band = max(uncertainty_margin_pp, max_swing_pp)
        cand_set = set(winners_set)
        if len(ranked) >= 2:
            cand_set.add(ranked[0])
            cand_set.add(ranked[1])
        for cell in cells:
            if cell.swing_pp >= cliff_swing_threshold_pp:
                cand_set.add(cell.policy)
        for pol in ranked:
            if best_hr - nominal_map[pol] <= band + 1e-9:
                cand_set.add(pol)
        candidates = [p for p in ranked if p in cand_set]

    lru_hr = nominal_map.get("lru")
    gain_over_lru = best_hr - lru_hr if lru_hr is not None else 0.0
    return CapacityPolicyRecommendation(
        max_total_tokens=max_total_tokens,
        recommended_policy=best_pol,
        recommended_hit_rate_pct=best_hr,
        lru_hit_rate_pct=lru_hr,
        gain_over_lru_pp=gain_over_lru,
        runner_up_policy=runner_up,
        margin_over_runner_up_pp=margin_pp,
        policy_spread_pp=spread_pp,
        max_policy_swing_pp=max_swing_pp,
        winners_across_scales=winners_set,
        status=status,
        reasons=reasons,
        gpu_verify_candidates=candidates,
        policies=cells,
    )


def recommend_policies_for_dataset(
    dataset: AgenticTraceDataset,
    *,
    model_path: str,
    capacities: Sequence[int],
    predictor: PredictorConfig,
    policies: Sequence[str] = ("lru", "slru", "tlru", "priority"),
    policy_configs: Mapping[str, dict[str, Any] | None] | None = None,
    perturbation_scales: Sequence[float] = (0.95, 1.0, 1.05),
    page_size: int = 16,
    chunked_prefill_size: int = 2048,
    max_prefill_tokens: int = 16384,
    max_running_requests: int = 64,
    schedule_policy: str = "fcfs",
    enable_priority_scheduling: bool = False,
    disable_overlap_schedule: bool = True,
    max_mamba_cache_size: int | None = None,
    mamba_ssm_dtype: str | None = None,
    mamba_track_interval: int | None = None,
    hybrid_cache_checkpoints_level: int | None = None,
    client_dispatch_gap_ms: float = 0.0,
    uncertainty_margin_pp: float = 0.5,
    cliff_swing_threshold_pp: float = 1.0,
    target_hit_rates: Sequence[float] = (0.5, 0.7, 0.85),
    max_workers: int = 1,
) -> RecommendationReport:
    t0 = time.perf_counter()
    scales = sorted({float(s) for s in perturbation_scales} | {1.0})
    cfg_map = dict(DEFAULT_POLICY_CONFIGS)
    if policy_configs:
        cfg_map.update(policy_configs)
    sorted_caps = sorted(capacities)
    jobs: list[tuple[int, str, float, SimulationConfig]] = []
    for cap in sorted_caps:
        for pol in policies:
            for scale in scales:
                scaled_pred = predictor.model_copy(update={"timing_scale": scale})
                sim_cfg = SimulationConfig(
                    model_path=model_path,
                    eviction_policy=EvictionPolicy(pol),
                    eviction_policy_config=cfg_map.get(pol),
                    max_total_tokens=cap,
                    page_size=page_size,
                    chunked_prefill_size=chunked_prefill_size,
                    max_prefill_tokens=max_prefill_tokens,
                    max_running_requests=max_running_requests,
                    schedule_policy=schedule_policy,
                    enable_priority_scheduling=enable_priority_scheduling,
                    send_priority=(pol == "priority" or enable_priority_scheduling),
                    disable_overlap_schedule=disable_overlap_schedule,
                    max_mamba_cache_size=max_mamba_cache_size,
                    mamba_ssm_dtype=mamba_ssm_dtype,
                    mamba_track_interval=mamba_track_interval,
                    hybrid_cache_checkpoints_level=hybrid_cache_checkpoints_level,
                    client_dispatch_gap_ms=client_dispatch_gap_ms,
                    record_cache_diagnostics=False,
                    predictor=scaled_pred,
                )
                jobs.append((cap, pol, scale, sim_cfg))

    def _run_one(item: tuple[int, str, float, SimulationConfig]) -> tuple[int, str, float, float]:
        cap, pol, scale, sim_cfg = item
        _, summary = run_closed_loop_simulation(dataset, sim_cfg)
        return cap, pol, scale, float(summary.token_weighted_hit_rate)

    hit_maps: dict[int, dict[str, dict[float, float]]] = {
        cap: {p: {} for p in policies} for cap in sorted_caps
    }
    if max_workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for cap, pol, scale, hr in pool.map(_run_one, jobs):
                hit_maps[cap][pol][scale] = hr
    else:
        for item in jobs:
            cap, pol, scale, hr = _run_one(item)
            hit_maps[cap][pol][scale] = hr

    total_runs = len(jobs)
    recs = [
        assess_capacity_sensitivity(
            cap,
            hit_maps[cap],
            nominal_scale=1.0,
            uncertainty_margin_pp=uncertainty_margin_pp,
            cliff_swing_threshold_pp=cliff_swing_threshold_pp,
        )
        for cap in sorted_caps
    ]

    target_plans: list[TargetCapacityPlan] = []
    for target in target_hit_rates:
        target_pct = float(target) * 100.0
        match = next((r for r in recs if r.recommended_hit_rate_pct >= target_pct), None)
        target_plans.append(
            TargetCapacityPlan(
                target_hit_rate_pct=target_pct,
                min_tokens=match.max_total_tokens if match else None,
                policy=match.recommended_policy if match else None,
                predicted_hit_rate_pct=match.recommended_hit_rate_pct if match else None,
                status=match.status if match else None,
            )
        )

    return RecommendationReport(
        dataset_name=dataset.metadata.dataset_name,
        model_name=model_path.rstrip("/").split("/")[-1],
        perturbation_scales=scales,
        uncertainty_margin_pp=uncertainty_margin_pp,
        cliff_swing_threshold_pp=cliff_swing_threshold_pp,
        total_sim_runs=total_runs,
        cpu_wall_time_s=time.perf_counter() - t0,
        by_capacity=recs,
        target_plans=target_plans,
    )


def evaluate_policy_regret(
    groups: Mapping[str, tuple[str, Sequence[MatrixCellResult]]],
    *,
    sensitivity_by_group: Mapping[str, CapacityPolicyRecommendation] | None = None,
    near_optimal_pp: float = 0.25,
) -> RegretAuditReport:
    if not groups:
        raise ValueError("groups cannot be empty")
    entries: list[GroupRegretEntry] = []
    for group_id, (suite, cells) in sorted(groups.items()):
        cell_list = sorted(cells, key=lambda c: c.policy)
        if len(cell_list) < 2:
            continue
        cap = cell_list[0].max_total_tokens
        srv_best = max(cell_list, key=lambda c: (c.server_hit_rate, -cell_list.index(c)))
        sim_best = max(cell_list, key=lambda c: (c.sim_hit_rate, -cell_list.index(c)))
        by_pol = {c.policy: c for c in cell_list}
        srv_best_pct = srv_best.server_hit_rate * 100.0
        sim_chosen_srv_pct = by_pol[sim_best.policy].server_hit_rate * 100.0
        sim_regret = max(0.0, srv_best_pct - sim_chosen_srv_pct)
        lru_cell = by_pol.get("lru")
        lru_srv_pct = lru_cell.server_hit_rate * 100.0 if lru_cell else None
        lru_regret = max(0.0, srv_best_pct - lru_srv_pct) if lru_srv_pct is not None else None
        spread = (
            max(c.server_hit_rate for c in cell_list) - min(c.server_hit_rate for c in cell_list)
        ) * 100.0

        sens = sensitivity_by_group.get(group_id) if sensitivity_by_group else None
        if sens is not None:
            sens_status = sens.status
            cands = list(sens.gpu_verify_candidates)
            if sens.status == "UNCERTAIN":
                best_in_cands = max(
                    (by_pol[p].server_hit_rate * 100.0 for p in cands if p in by_pol),
                    default=sim_chosen_srv_pct,
                )
                risk_adj_regret = max(0.0, srv_best_pct - best_in_cands)
                contains_best = srv_best.policy in cands or risk_adj_regret <= 1e-6
            else:
                risk_adj_regret = sim_regret
                contains_best = None
        else:
            sens_status = None
            cands = []
            contains_best = None
            risk_adj_regret = sim_regret

        entries.append(
            GroupRegretEntry(
                group_id=group_id,
                suite=suite,
                max_total_tokens=cap,
                policies=[c.policy for c in cell_list],
                server_best_policy=srv_best.policy,
                server_best_hit_rate_pct=srv_best_pct,
                sim_best_policy=sim_best.policy,
                sim_best_hit_rate_pct=sim_best.sim_hit_rate * 100.0,
                sim_chosen_server_hit_rate_pct=sim_chosen_srv_pct,
                lru_server_hit_rate_pct=lru_srv_pct,
                sim_regret_pp=sim_regret,
                always_lru_regret_pp=lru_regret,
                policy_spread_pp=spread,
                top1_exact_match=sim_regret <= 1e-6,
                near_optimal_match=sim_regret <= near_optimal_pp,
                sensitivity_status=sens_status,
                gpu_verify_candidates=cands,
                candidate_contains_server_best=contains_best,
                risk_adjusted_regret_pp=risk_adj_regret,
            )
        )

    if not entries:
        raise ValueError("No multi-policy groups found")
    n = len(entries)
    top1_cnt = sum(1 for e in entries if e.top1_exact_match)
    near_cnt = sum(1 for e in entries if e.near_optimal_match)
    mean_sim = fmean(e.sim_regret_pp for e in entries)
    max_sim = max(e.sim_regret_pp for e in entries)
    lru_regs = [e.always_lru_regret_pp for e in entries if e.always_lru_regret_pp is not None]
    mean_lru = fmean(lru_regs) if lru_regs else 0.0
    max_lru = max(lru_regs) if lru_regs else 0.0
    reduction = ((mean_lru - mean_sim) / mean_lru * 100.0) if mean_lru > 0 else 0.0
    uncertain = [e for e in entries if e.sensitivity_status == "UNCERTAIN"]
    recall = (
        fmean(1.0 if e.candidate_contains_server_best else 0.0 for e in uncertain)
        if uncertain
        else None
    )
    risk_mean = fmean(e.risk_adjusted_regret_pp for e in entries)
    risk_max = max(e.risk_adjusted_regret_pp for e in entries)
    return RegretAuditReport(
        num_groups=n,
        top1_match_count=top1_cnt,
        top1_match_rate=top1_cnt / n,
        near_optimal_count=near_cnt,
        near_optimal_rate=near_cnt / n,
        mean_sim_regret_pp=mean_sim,
        max_sim_regret_pp=max_sim,
        mean_always_lru_regret_pp=mean_lru,
        max_always_lru_regret_pp=max_lru,
        regret_reduction_pct=reduction,
        uncertain_groups_count=len(uncertain),
        uncertain_candidate_recall=recall,
        risk_adjusted_mean_regret_pp=risk_mean,
        risk_adjusted_max_regret_pp=risk_max,
        groups=entries,
    )


def render_recommendation_markdown(report: RecommendationReport) -> str:
    lines = [
        f"# Offline Policy Recommendation & Sensitivity Report ({report.dataset_name})",
        "",
        f"- Model: `{report.model_name}` | Perturbation scales: `{', '.join(f'{s:.2f}x' for s in report.perturbation_scales)}`",
        f"- Total pure-CPU simulations: `{report.total_sim_runs}` completed in `{report.cpu_wall_time_s:.2f}s`",
        "",
        "## Per-Capacity Recommendations",
        "",
        "| KV Slots | Recommended | Predicted Hit (%) | vs LRU (pp) | Top-2 Margin (pp) | Max Timing Swing (pp) | Status | GPU Verify Set |",
        "|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for r in report.by_capacity:
        lines.append(
            f"| {r.max_total_tokens} | `{r.recommended_policy}` | {r.recommended_hit_rate_pct:.2f}% "
            f"| {r.gain_over_lru_pp:+.2f} | {r.margin_over_runner_up_pp:.2f} "
            f"| {r.max_policy_swing_pp:.2f} | `{r.status}` | `{', '.join(r.gpu_verify_candidates)}` |"
        )
    lines.extend(["", "## Target Hit-Rate Capacity Plan", ""])
    lines.append("| Target Hit Rate | Min KV Slots | Policy | Predicted Hit (%) | Status |")
    lines.append("|---:|---:|---|---:|---|")
    for p in report.target_plans:
        pred_str = f"{p.predicted_hit_rate_pct:.2f}%" if p.predicted_hit_rate_pct is not None else "N/A"
        lines.append(
            f"| {p.target_hit_rate_pct:.1f}% | {p.min_tokens if p.min_tokens is not None else 'N/A'} "
            f"| `{p.policy or 'N/A'}` | {pred_str} | `{p.status or 'N/A'}` |"
        )
    lines.append("")
    return "\n".join(lines)
