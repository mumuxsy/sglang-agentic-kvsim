from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import sqrt
from statistics import correlation

from .metrics import MatrixCellResult


@dataclass(frozen=True)
class CapacityRecommendation:
    target_hit_rate: float
    server_min_tokens: int | None
    server_policy: str | None
    sim_min_tokens: int | None
    sim_policy: str | None


@dataclass(frozen=True)
class PolicyRankingAlignment:
    max_total_tokens: int
    server_best_policy: str
    sim_best_policy: str
    server_best_hit_rate: float
    sim_best_hit_rate: float
    spearman: float | None
    kendall: float | None


@dataclass(frozen=True)
class CapacityPlanReport:
    rankings: list[PolicyRankingAlignment]
    recommendations: list[CapacityRecommendation]


def _ranks(values: list[float]) -> list[float]:
    return [
        sum(other < value for other in values) + (values.count(value) + 1) / 2 for value in values
    ]


def _alignment(cells: list[MatrixCellResult]) -> PolicyRankingAlignment:
    server = max(cells, key=lambda c: c.server_hit_rate)
    sim = max(cells, key=lambda c: c.sim_hit_rate)
    x = _ranks([c.server_hit_rate for c in cells])
    y = _ranks([c.sim_hit_rate for c in cells])
    score = count_x = count_y = 0
    for i, j in combinations(range(len(x)), 2):
        product = (x[i] - x[j]) * (y[i] - y[j])
        score += (product > 0) - (product < 0)
        count_x += x[i] != x[j]
        count_y += y[i] != y[j]
    denominator = sqrt(count_x * count_y)
    return PolicyRankingAlignment(
        max_total_tokens=server.max_total_tokens,
        server_best_policy=server.policy,
        sim_best_policy=sim.policy,
        server_best_hit_rate=server.server_hit_rate,
        sim_best_hit_rate=sim.sim_hit_rate,
        spearman=correlation(x, y) if denominator else None,
        kendall=score / denominator if denominator else None,
    )


def build_capacity_plan(
    cells: Sequence[MatrixCellResult], target_hit_rates: Sequence[float] = (0.5, 0.7, 0.85)
) -> CapacityPlanReport:
    groups = defaultdict(dict)
    for cell in cells:
        group = groups[cell.max_total_tokens]
        if cell.policy in group:
            raise ValueError("Duplicate policy at the same capacity")
        group[cell.policy] = cell
    rankings = [
        _alignment([group[p] for p in sorted(group)]) for _, group in sorted(groups.items())
    ]
    recommendations = []
    for target in target_hit_rates:
        if not 0 <= target <= 1:
            raise ValueError("Target hit rates must be between zero and one")
        server = next((r for r in rankings if r.server_best_hit_rate >= target), None)
        sim = next((r for r in rankings if r.sim_best_hit_rate >= target), None)
        recommendations.append(
            CapacityRecommendation(
                target,
                server.max_total_tokens if server else None,
                server.server_best_policy if server else None,
                sim.max_total_tokens if sim else None,
                sim.sim_best_policy if sim else None,
            )
        )
    return CapacityPlanReport(rankings, recommendations)
