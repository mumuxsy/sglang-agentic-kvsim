from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean, stdev

from sglang_agentic_kvsim.replay import RequestExecutionRecord, RunSummary, summarize_requests


def compute_token_weighted_hit_rate(records: Sequence[RequestExecutionRecord]) -> float:
    return summarize_requests(records)["token_weighted_hit_rate"]


@dataclass(frozen=True)
class MatrixCellResult:
    policy: str
    max_total_tokens: int
    server_hit_rate: float
    sim_hit_rate: float
    abs_error_pp: float
    signed_error_pp: float
    server_num_requests: int
    sim_num_requests: int
    server_failed: int
    sim_failed: int
    server_repeat_std_pp: float | None = None


@dataclass(frozen=True)
class MatrixEvaluationReport:
    cells: list[MatrixCellResult]
    mae_pp: float
    max_abs_error_pp: float
    passes_gate: bool
    passes_excellence: bool
    passes_stretch_0_3pp: bool
    per_policy_mae_pp: dict[str, float]
    per_capacity_mae_pp: dict[int, float]


def compare_runs(
    server: RunSummary, sim: RunSummary, *, server_repeat_std_pp: float | None = None
) -> MatrixCellResult:
    for key in ("dataset_name", "policy", "max_total_tokens", "page_size"):
        if getattr(server, key) != getattr(sim, key):
            raise ValueError(f"Cannot compare runs with different {key}")
    error = round(100 * (sim.token_weighted_hit_rate - server.token_weighted_hit_rate), 12)
    return MatrixCellResult(
        policy=server.policy,
        max_total_tokens=server.max_total_tokens,
        server_hit_rate=server.token_weighted_hit_rate,
        sim_hit_rate=sim.token_weighted_hit_rate,
        abs_error_pp=abs(error),
        signed_error_pp=error,
        server_num_requests=server.num_requests,
        sim_num_requests=sim.num_requests,
        server_failed=server.num_failed,
        sim_failed=sim.num_failed,
        server_repeat_std_pp=server_repeat_std_pp,
    )


def evaluate_matrix(cells: Sequence[MatrixCellResult]) -> MatrixEvaluationReport:
    if not cells:
        raise ValueError("An evaluation requires at least one cell")
    by_policy = defaultdict(list)
    by_capacity = defaultdict(list)
    for cell in cells:
        by_policy[cell.policy].append(cell.abs_error_pp)
        by_capacity[cell.max_total_tokens].append(cell.abs_error_pp)
    mae = fmean(c.abs_error_pp for c in cells)
    maximum = max(c.abs_error_pp for c in cells)
    all_valid = all(
        c.server_num_requests > 0
        and c.sim_num_requests == c.server_num_requests
        and c.server_failed == 0
        and c.sim_failed == 0
        for c in cells
    )
    passes_gate = all_valid and mae <= 2 and maximum <= 5
    return MatrixEvaluationReport(
        cells=list(cells),
        mae_pp=mae,
        max_abs_error_pp=maximum,
        passes_gate=passes_gate,
        passes_excellence=passes_gate and mae <= 1,
        passes_stretch_0_3pp=passes_gate and mae <= 0.3,
        per_policy_mae_pp={key: fmean(values) for key, values in by_policy.items()},
        per_capacity_mae_pp={key: fmean(values) for key, values in by_capacity.items()},
    )


def summarize_repeat_runs(run_summaries: Sequence[RunSummary]) -> dict[str, float]:
    if not run_summaries:
        raise ValueError("At least one repeat run is required")
    rates = [100 * run.token_weighted_hit_rate for run in run_summaries]
    return {
        "mean_pp": fmean(rates),
        "std_pp": stdev(rates) if len(rates) > 1 else 0.0,
        "range_pp": max(rates) - min(rates),
    }
