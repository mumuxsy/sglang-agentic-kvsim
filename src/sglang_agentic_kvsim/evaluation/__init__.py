from .baselines import run_naive_serial_lru_baseline
from .divergence import DivergencePoint, DivergenceReport, locate_first_divergence
from .metrics import (
    MatrixCellResult,
    MatrixEvaluationReport,
    compare_runs,
    compute_token_weighted_hit_rate,
    evaluate_matrix,
    summarize_repeat_runs,
    verify_cell_record_integrity,
)
from .mrc import (
    MrcCapacityPoint,
    ShardsMrcResult,
    compute_exact_lru_mrc,
    compute_shards_mrc,
    run_ordered_serial_lru_baseline,
)
from .planner import (
    CapacityPlanReport,
    CapacityRecommendation,
    PolicyRankingAlignment,
    build_capacity_plan,
)
from .recommender import (
    CapacityPolicyRecommendation,
    GroupRegretEntry,
    PolicySensitivityCell,
    RecommendationReport,
    RegretAuditReport,
    TargetCapacityPlan,
    assess_capacity_sensitivity,
    evaluate_policy_regret,
    recommend_policies_for_dataset,
    render_recommendation_markdown,
)
from .report import render_markdown_report, write_report_bundle

__all__ = [
    "CapacityPlanReport",
    "CapacityPolicyRecommendation",
    "CapacityRecommendation",
    "DivergencePoint",
    "DivergenceReport",
    "GroupRegretEntry",
    "MatrixCellResult",
    "MatrixEvaluationReport",
    "MrcCapacityPoint",
    "PolicyRankingAlignment",
    "PolicySensitivityCell",
    "RecommendationReport",
    "RegretAuditReport",
    "ShardsMrcResult",
    "TargetCapacityPlan",
    "assess_capacity_sensitivity",
    "build_capacity_plan",
    "compare_runs",
    "compute_exact_lru_mrc",
    "compute_shards_mrc",
    "compute_token_weighted_hit_rate",
    "evaluate_matrix",
    "evaluate_policy_regret",
    "locate_first_divergence",
    "recommend_policies_for_dataset",
    "render_markdown_report",
    "render_recommendation_markdown",
    "run_naive_serial_lru_baseline",
    "run_ordered_serial_lru_baseline",
    "summarize_repeat_runs",
    "verify_cell_record_integrity",
    "write_report_bundle",
]
