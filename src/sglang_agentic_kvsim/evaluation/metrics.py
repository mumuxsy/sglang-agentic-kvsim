from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from statistics import fmean, stdev

from sglang_agentic_kvsim.replay import RequestExecutionRecord, RunSummary, summarize_requests


def compute_token_weighted_hit_rate(records: Sequence[RequestExecutionRecord]) -> float:
    return summarize_requests(records)["token_weighted_hit_rate"]


def verify_cell_record_integrity(
    server_records: Sequence[RequestExecutionRecord],
    sim_records: Sequence[RequestExecutionRecord],
    *,
    expected_turn_ids: Collection[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    srv_counts = Counter(r.turn_id for r in server_records)
    sim_counts = Counter(r.turn_id for r in sim_records)
    srv_dups = sorted(tid for tid, cnt in srv_counts.items() if cnt > 1)
    sim_dups = sorted(tid for tid, cnt in sim_counts.items() if cnt > 1)
    if srv_dups:
        errors.append(f"duplicate server turn_ids: {len(srv_dups)} ({srv_dups[0]})")
    if sim_dups:
        errors.append(f"duplicate sim turn_ids: {len(sim_dups)} ({sim_dups[0]})")

    srv_ids = set(srv_counts)
    sim_ids = set(sim_counts)
    if srv_ids != sim_ids:
        only_srv = sorted(srv_ids - sim_ids)
        only_sim = sorted(sim_ids - srv_ids)
        if only_srv:
            errors.append(f"missing on simulator: {len(only_srv)} ({only_srv[0]})")
        if only_sim:
            errors.append(f"missing on server: {len(only_sim)} ({only_sim[0]})")
    if expected_turn_ids is not None:
        expected = set(expected_turn_ids)
        if srv_ids != expected:
            errors.append(
                f"server turn_id set mismatch vs dataset ({len(srv_ids)} vs {len(expected)})"
            )
        if sim_ids != expected:
            errors.append(
                f"sim turn_id set mismatch vs dataset ({len(sim_ids)} vs {len(expected)})"
            )

    srv_by_id = {r.turn_id: r for r in server_records}
    sim_by_id = {r.turn_id: r for r in sim_records}
    failed = [
        tid
        for tid in sorted(srv_ids & sim_ids)
        if not srv_by_id[tid].success or not sim_by_id[tid].success
    ]
    if failed:
        errors.append(f"failed records: {len(failed)} ({failed[0]})")
    hash_mismatch = [
        tid
        for tid in sorted(srv_ids & sim_ids)
        if srv_by_id[tid].input_sha256 != sim_by_id[tid].input_sha256
    ]
    if hash_mismatch:
        errors.append(f"input_sha256 mismatch: {len(hash_mismatch)} ({hash_mismatch[0]})")
    prompt_mismatch = [
        tid
        for tid in sorted(srv_ids & sim_ids)
        if srv_by_id[tid].prompt_tokens != sim_by_id[tid].prompt_tokens
    ]
    if prompt_mismatch:
        errors.append(f"prompt_tokens mismatch: {len(prompt_mismatch)} ({prompt_mismatch[0]})")
    completion_mismatch = [
        tid
        for tid in sorted(srv_ids & sim_ids)
        if srv_by_id[tid].completion_tokens != sim_by_id[tid].completion_tokens
    ]
    if completion_mismatch:
        errors.append(
            f"completion_tokens mismatch: {len(completion_mismatch)} ({completion_mismatch[0]})"
        )
    return errors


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
    integrity_ok: bool = True
    integrity_errors: tuple[str, ...] = ()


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
    integrity_errors: tuple[str, ...] = ()


def compare_runs(
    server: RunSummary,
    sim: RunSummary,
    *,
    server_repeat_std_pp: float | None = None,
    server_records: Sequence[RequestExecutionRecord] | None = None,
    sim_records: Sequence[RequestExecutionRecord] | None = None,
    expected_turn_ids: Collection[str] | None = None,
) -> MatrixCellResult:
    for key in ("dataset_name", "policy", "max_total_tokens", "page_size"):
        if getattr(server, key) != getattr(sim, key):
            raise ValueError(f"Cannot compare runs with different {key}")
    error = round(100 * (sim.token_weighted_hit_rate - server.token_weighted_hit_rate), 12)
    errors: list[str] = []
    if server_records is not None or sim_records is not None:
        if server_records is None or sim_records is None:
            errors.append("both server_records and sim_records are required for integrity checks")
        else:
            errors.extend(
                verify_cell_record_integrity(
                    server_records,
                    sim_records,
                    expected_turn_ids=expected_turn_ids,
                )
            )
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
        integrity_ok=not errors,
        integrity_errors=tuple(errors),
    )


def evaluate_matrix(
    cells: Sequence[MatrixCellResult],
    *,
    expected_cells: Collection[tuple[str, int]] | None = None,
) -> MatrixEvaluationReport:
    if not cells:
        raise ValueError("An evaluation requires at least one cell")
    by_policy = defaultdict(list)
    by_capacity = defaultdict(list)
    seen_keys: Counter[tuple[str, int]] = Counter()
    matrix_errors: list[str] = []
    for cell in cells:
        by_policy[cell.policy].append(cell.abs_error_pp)
        by_capacity[cell.max_total_tokens].append(cell.abs_error_pp)
        seen_keys[(cell.policy, cell.max_total_tokens)] += 1
        if not cell.integrity_ok:
            for msg in cell.integrity_errors:
                matrix_errors.append(f"{cell.policy}@{cell.max_total_tokens}: {msg}")
    dups = sorted(key for key, cnt in seen_keys.items() if cnt > 1)
    if dups:
        matrix_errors.append(f"duplicate matrix cells: {dups}")
    if expected_cells is not None:
        expected_set = set(expected_cells)
        actual_set = set(seen_keys)
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        if missing:
            matrix_errors.append(f"missing expected matrix cells: {missing}")
        if extra:
            matrix_errors.append(f"unexpected extra matrix cells: {extra}")

    mae = fmean(c.abs_error_pp for c in cells)
    maximum = max(c.abs_error_pp for c in cells)
    all_valid = (
        not matrix_errors
        and all(
            c.server_num_requests > 0
            and c.sim_num_requests == c.server_num_requests
            and c.server_failed == 0
            and c.sim_failed == 0
            and c.integrity_ok
            for c in cells
        )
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
        integrity_errors=tuple(matrix_errors),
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
