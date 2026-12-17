from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .divergence import DivergenceReport
from .metrics import MatrixEvaluationReport
from .planner import CapacityPlanReport


def _table(headers: str, rows: list[tuple]) -> list[str]:
    def format_cell(value: Any) -> str:
        if value is None:
            return "N/A"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", r"\|").replace("\n", "<br>")

    return [
        "| " + headers + " |",
        "|" + " --- |" * (headers.count("|") + 1),
        *["| " + " | ".join(map(format_cell, row)) + " |" for row in rows],
        "",
    ]


def render_markdown_report(
    matrix: MatrixEvaluationReport,
    *,
    plan: CapacityPlanReport | None = None,
    repeat_stats: dict[str, Any] | None = None,
    ablations: list[dict[str, Any]] | None = None,
    divergences: dict[str, DivergenceReport] | None = None,
) -> str:
    lines = [
        "# KV cache evaluation",
        "",
        f"MAE {matrix.mae_pp:.4f} pp, MaxAE {matrix.max_abs_error_pp:.4f} pp",
        "",
        f"Gate {matrix.passes_gate}, excellence {matrix.passes_excellence}, stretch (0.3 pp) {matrix.passes_stretch_0_3pp}",
        "",
        "## Evaluation matrix",
        "",
    ]
    lines += _table(
        "Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp)",
        [
            (
                c.policy,
                c.max_total_tokens,
                f"{c.server_hit_rate:.2%}",
                f"{c.sim_hit_rate:.2%}",
                c.signed_error_pp,
                c.abs_error_pp,
                c.server_num_requests,
                c.server_failed,
                c.sim_num_requests,
                c.sim_failed,
                c.server_repeat_std_pp,
            )
            for c in matrix.cells
        ],
    )
    lines += _table("Policy | MAE (pp)", list(matrix.per_policy_mae_pp.items()))
    lines += _table("KV slots | MAE (pp)", list(matrix.per_capacity_mae_pp.items()))
    if plan is not None:
        lines.extend(["## Capacity plan", ""])
        lines += _table(
            "KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall",
            [
                (
                    r.max_total_tokens,
                    r.server_best_policy,
                    f"{r.server_best_hit_rate:.2%}",
                    r.sim_best_policy,
                    f"{r.sim_best_hit_rate:.2%}",
                    r.spearman,
                    r.kendall,
                )
                for r in plan.rankings
            ],
        )
        lines += _table(
            "Target | Server minimum | Policy | Sim minimum | Policy",
            [
                (
                    f"{r.target_hit_rate:.2%}",
                    r.server_min_tokens,
                    r.server_policy,
                    r.sim_min_tokens,
                    r.sim_policy,
                )
                for r in plan.recommendations
            ],
        )
    for title, content in (("Repeat statistics", repeat_stats), ("Ablations", ablations)):
        if content:
            lines.extend(
                [
                    f"## {title}",
                    "",
                    "```json",
                    json.dumps(content, indent=2, ensure_ascii=False),
                    "```",
                    "",
                ]
            )
    if divergences:
        lines.extend(["## Divergences", ""])
        for name, report in divergences.items():
            first = report.first_divergence
            lines.extend(
                [
                    f"### {name}",
                    "",
                    (
                        f"First divergence {first.turn_id if first else 'N/A'} | "
                        f"Request-level abs diff {report.request_level_abs_diff_pp:.4f} pp "
                        f"(net {report.net_signed_diff_pp:+.4f} pp, "
                        f"cancellation gap {report.cancellation_gap_pp:.4f} pp, "
                        f"divergent {report.divergent_turn_count}/{report.total_matched_turns})"
                    ),
                    "",
                    f"Completion order flipped {report.completion_order_flipped}, active request delta {report.active_requests_delta}",
                    "",
                ]
            )
            for label, ids in (
                ("Input mismatch", report.input_mismatch_turn_ids),
                ("Failed", report.failed_turn_ids),
                ("Missing on server", report.missing_on_server),
                ("Missing on simulator", report.missing_on_sim),
            ):
                if ids:
                    lines.extend([f"{label} {', '.join(ids)}", ""])
            lines += _table(
                "Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted",
                [
                    (
                        p.turn_id,
                        p.server_cached_tokens,
                        p.sim_cached_tokens,
                        p.delta_tokens,
                        p.evictable_size,
                        p.protected_size,
                        p.free_tokens,
                        p.evicted_tokens_before_admit,
                    )
                    for p in report.top_errors
                ],
            )
    return "\n".join(lines)


def write_report_bundle(
    output_dir: Path,
    matrix: MatrixEvaluationReport,
    *,
    plan: CapacityPlanReport | None = None,
    repeat_stats: dict[str, Any] | None = None,
    ablations: list[dict[str, Any]] | None = None,
    divergences: dict[str, DivergenceReport] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown_report(
        matrix, plan=plan, repeat_stats=repeat_stats, ablations=ablations, divergences=divergences
    )
    data = {
        "matrix": matrix,
        "plan": plan,
        "repeat_stats": repeat_stats,
        "ablations": ablations,
        "divergences": divergences,
    }
    (output_dir / "report.md").write_text(markdown, encoding="utf-8")
    (output_dir / "report.json").write_text(
        json.dumps(data, default=asdict, indent=2, ensure_ascii=False), encoding="utf-8"
    )
