from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from sglang_agentic_kvsim.trace import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    SessionRole,
    TraceMetadata,
    WekaConversionOptions,
    build_synthetic_reconciliation_dataset,
    compute_dataset_statistics,
    convert_weka_jsonl,
    convert_weka_record_to_sessions,
    export_sglang_agentic_trace_json,
    save_dataset,
)
from sglang_agentic_kvsim.trace.loader import validate_local_scopes

CALIB_TRAIN_INDICES = (111, 52, 128, 137, 210)
EVAL_MATRIX_INDICES = (4, 183, 154, 58, 148, 215)
EVAL_HELDOUT_INDICES = (182, 360, 155, 6)
V3_LONG_DECODE_INDICES = (376, 71, 174, 252)
V3_COMPACTION_BRANCH_INDICES = (203, 290, 41, 193)
SAMPLE_MINI_INDICES = (182, 360, 148)
SCALE_256K_INDICES = (0, 2, 3, 5)


def build_synthetic_stress_suite(*, block_size: int = 64) -> AgenticTraceDataset:
    sessions: list[AgenticSession] = []

    compaction_turns = [
        AgenticTurn(
            turn_id=f"compaction:main:{idx}",
            turn_index=idx,
            hash_ids=blocks,
            input_len=block_size * len(blocks),
            output_len=16,
            think_time_s=0.05 if idx else 0.0,
            priority=2,
        )
        for idx, blocks in enumerate(
            [
                list(range(1, 17)),
                list(range(1, 25)),
                list(range(1, 9)) + list(range(101, 109)),
                list(range(1, 9)) + list(range(101, 117)),
                list(range(1, 17)) + list(range(201, 209)),
            ]
        )
    ]
    comp_main = AgenticSession(
        session_id="compaction:main",
        trace_id="archetype_compaction",
        scope_id="archetype_compaction",
        arrival_time_s=0.0,
        priority=2,
        turns=compaction_turns,
    )
    sessions.append(comp_main)

    fan_main = AgenticSession(
        session_id="fanout:main",
        trace_id="archetype_fanout",
        scope_id="archetype_fanout",
        arrival_time_s=0.05,
        priority=2,
        turns=[
            AgenticTurn(
                turn_id="fanout:main:0",
                turn_index=0,
                hash_ids=list(range(1, 17)),
                input_len=16 * block_size,
                output_len=16,
                think_time_s=0.0,
                priority=2,
            ),
            AgenticTurn(
                turn_id="fanout:main:1",
                turn_index=1,
                hash_ids=list(range(1, 17)) + [901, 902, 903, 904],
                input_len=20 * block_size,
                output_len=24,
                think_time_s=0.05,
                priority=2,
                wait_for_session_ids=["fanout:sub:1", "fanout:sub:2", "fanout:sub:3"],
            ),
        ],
    )
    sessions.append(fan_main)
    for sub_idx in (1, 2, 3):
        sessions.append(
            AgenticSession(
                session_id=f"fanout:sub:{sub_idx}",
                trace_id="archetype_fanout",
                scope_id="archetype_fanout",
                role=SessionRole.SUBAGENT,
                arrival_time_s=0.05,
                priority=sub_idx % 3,
                parent_session_id="fanout:main",
                spawn_after_turn_id="fanout:main:0",
                spawn_delay_s=0.02,
                turns=[
                    AgenticTurn(
                        turn_id=f"fanout:sub:{sub_idx}:0",
                        turn_index=0,
                        hash_ids=list(range(1, 17)) + [300 * sub_idx + k for k in range(8)],
                        input_len=24 * block_size,
                        output_len=16,
                        think_time_s=0.0,
                        priority=sub_idx % 3,
                    ),
                    AgenticTurn(
                        turn_id=f"fanout:sub:{sub_idx}:1",
                        turn_index=1,
                        hash_ids=list(range(1, 17)) + [300 * sub_idx + k for k in range(12)],
                        input_len=28 * block_size,
                        output_len=16,
                        think_time_s=0.04,
                        priority=sub_idx % 3,
                    ),
                ],
            )
        )

    for prio_idx, prio in enumerate((2, 0, 0, 1)):
        base_id = 1000 * (prio_idx + 1)
        sessions.append(
            AgenticSession(
                session_id=f"sla:session:{prio_idx}",
                trace_id=f"archetype_sla_{prio_idx}",
                scope_id=f"archetype_sla_{prio_idx}",
                arrival_time_s=0.1 + 0.02 * prio_idx,
                priority=prio,
                turns=[
                    AgenticTurn(
                        turn_id=f"sla:session:{prio_idx}:{t_idx}",
                        turn_index=t_idx,
                        hash_ids=list(range(base_id, base_id + 16 + 4 * t_idx)),
                        input_len=(16 + 4 * t_idx) * block_size,
                        output_len=16,
                        think_time_s=0.08 if t_idx else 0.0,
                        priority=prio,
                    )
                    for t_idx in range(4)
                ],
            )
        )

    return AgenticTraceDataset(
        metadata=TraceMetadata(
            dataset_name="synthetic-stress-suite",
            source_dataset="synthetic",
            block_size=block_size,
            extra={
                "archetypes": [
                    "compaction_storm",
                    "deep_subagent_fanout_join",
                    "priority_sla_contention",
                    "capacity_cliff",
                ]
            },
        ),
        sessions=sessions,
    )


def _load_selected_records(raw_path: Path, needed: set[int]) -> dict[int, dict[str, Any]]:
    selected: dict[int, dict[str, Any]] = {}
    with raw_path.open("r", encoding="utf-8") as stream:
        for idx, line in enumerate(stream):
            if idx in needed:
                selected[idx] = json.loads(line)
                if len(selected) == len(needed):
                    break
    missing = sorted(needed - set(selected))
    if missing:
        raise ValueError(f"Missing raw Weka trace indices: {missing}")
    return selected


def _build_split(
    records: dict[int, dict[str, Any]],
    indices: tuple[int, ...],
    options: WekaConversionOptions,
) -> tuple[AgenticTraceDataset, list[str]]:
    sessions = []
    trace_ids: list[str] = []
    block_size: int | None = None
    for order_idx, raw_idx in enumerate(indices):
        raw = records[raw_idx]
        converted = convert_weka_record_to_sessions(raw, order_idx, options)
        if not converted:
            raise ValueError(f"Trace index {raw_idx} produced zero sessions under {options}")
        if block_size is not None and raw["block_size"] != block_size:
            raise ValueError("Mismatched Weka block sizes in split")
        block_size = raw["block_size"]
        trace_ids.append(raw["id"])
        sessions.extend(converted)
    metadata = TraceMetadata(
        dataset_name=options.dataset_name,
        source_dataset=options.source_dataset,
        block_size=block_size or 64,
        time_scale=options.time_scale,
        max_think_time_s=options.max_think_time_s,
        max_context_tokens=options.max_context_tokens,
        min_output_tokens=options.min_output_tokens,
    )
    dataset = AgenticTraceDataset(metadata=metadata, sessions=sessions)
    validate_local_scopes(dataset)
    return dataset, trace_ids


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_all_datasets(
    raw_weka: Path,
    out_dir: Path,
    sample_dir: Path,
    *,
    build_canonical_393: bool = False,
) -> dict[str, Any]:
    disjoint_sets = (
        set(CALIB_TRAIN_INDICES),
        set(EVAL_MATRIX_INDICES),
        set(EVAL_HELDOUT_INDICES),
        set(V3_LONG_DECODE_INDICES),
        set(V3_COMPACTION_BRANCH_INDICES),
    )
    for i in range(len(disjoint_sets)):
        for j in range(i + 1, len(disjoint_sets)):
            if disjoint_sets[i] & disjoint_sets[j]:
                raise AssertionError("Benchmark splits must be strictly trace-disjoint")

    needed = (
        set(CALIB_TRAIN_INDICES)
        | set(EVAL_MATRIX_INDICES)
        | set(EVAL_HELDOUT_INDICES)
        | set(V3_LONG_DECODE_INDICES)
        | set(V3_COMPACTION_BRANCH_INDICES)
        | set(SAMPLE_MINI_INDICES)
        | set(SCALE_256K_INDICES)
    )
    records = _load_selected_records(raw_weka, needed)

    out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    split_specs = [
        (
            "weka_calib_train",
            CALIB_TRAIN_INDICES,
            out_dir / "weka_calib_train.jsonl.gz",
            WekaConversionOptions(
                dataset_name="weka_calib_train",
                max_turns_per_session=10,
                include_subagents=True,
                max_context_tokens=24576,
                context_overflow_policy="drop_turn",
                time_scale=0.05,
                max_think_time_s=0.3,
                min_output_tokens=1,
                max_output_tokens=32,
                session_arrival_stagger_s=0.2,
                priority_mode="session_tiered",
            ),
        ),
        (
            "weka_eval_matrix",
            EVAL_MATRIX_INDICES,
            out_dir / "weka_eval_matrix.jsonl.gz",
            WekaConversionOptions(
                dataset_name="weka_eval_matrix",
                max_turns_per_session=10,
                include_subagents=True,
                max_context_tokens=24576,
                context_overflow_policy="drop_turn",
                time_scale=0.05,
                max_think_time_s=0.3,
                min_output_tokens=1,
                max_output_tokens=32,
                session_arrival_stagger_s=0.15,
                priority_mode="session_tiered",
            ),
        ),
        (
            "weka_eval_heldout",
            EVAL_HELDOUT_INDICES,
            out_dir / "weka_eval_heldout.jsonl.gz",
            WekaConversionOptions(
                dataset_name="weka_eval_heldout",
                max_turns_per_session=10,
                include_subagents=True,
                max_context_tokens=24576,
                context_overflow_policy="drop_turn",
                time_scale=0.05,
                max_think_time_s=0.3,
                min_output_tokens=1,
                max_output_tokens=32,
                session_arrival_stagger_s=0.15,
                priority_mode="session_tiered",
            ),
        ),
        (
            "weka_v3_long_decode",
            V3_LONG_DECODE_INDICES,
            out_dir / "weka_v3_long_decode.jsonl.gz",
            WekaConversionOptions(
                dataset_name="weka_v3_long_decode",
                max_turns_per_session=8,
                include_subagents=True,
                max_context_tokens=32768,
                context_overflow_policy="drop_turn",
                time_scale=0.10,
                max_think_time_s=1.0,
                min_output_tokens=1,
                max_output_tokens=192,
                session_arrival_stagger_s=0.25,
                priority_mode="session_tiered",
            ),
        ),
        (
            "weka_v3_compaction_branch",
            V3_COMPACTION_BRANCH_INDICES,
            out_dir / "weka_v3_compaction_branch.jsonl.gz",
            WekaConversionOptions(
                dataset_name="weka_v3_compaction_branch",
                max_turns_per_session=12,
                include_subagents=True,
                max_context_tokens=32768,
                context_overflow_policy="drop_turn",
                time_scale=0.05,
                max_think_time_s=0.6,
                min_output_tokens=1,
                max_output_tokens=64,
                session_arrival_stagger_s=0.2,
                priority_mode="session_tiered",
            ),
        ),
        (
            "weka_256k_cpu_scale",
            SCALE_256K_INDICES,
            out_dir / "weka_256k_cpu_scale.jsonl.gz",
            WekaConversionOptions(
                dataset_name="weka_256k_cpu_scale",
                max_turns_per_session=12,
                include_subagents=True,
                max_context_tokens=None,
                context_overflow_policy="drop_turn",
                time_scale=0.05,
                max_think_time_s=0.5,
                min_output_tokens=1,
                max_output_tokens=32,
                session_arrival_stagger_s=0.5,
                priority_mode="role_based",
            ),
        ),
        (
            "weka_mini",
            SAMPLE_MINI_INDICES,
            sample_dir / "weka_mini.jsonl.gz",
            WekaConversionOptions(
                dataset_name="weka_mini",
                max_turns_per_session=8,
                include_subagents=True,
                max_context_tokens=24576,
                context_overflow_policy="drop_turn",
                time_scale=0.05,
                max_think_time_s=0.3,
                min_output_tokens=1,
                max_output_tokens=32,
                session_arrival_stagger_s=0.15,
                priority_mode="session_tiered",
            ),
        ),
    ]

    manifest: dict[str, Any] = {"splits": {}}
    mini_dataset: AgenticTraceDataset | None = None
    for name, indices, target, options in split_specs:
        dataset, trace_ids = _build_split(records, indices, options)
        save_dataset(dataset, target)
        if name == "weka_mini":
            mini_dataset = dataset
        manifest["splits"][name] = {
            "path": str(target),
            "trace_indices": list(indices),
            "trace_ids": trace_ids,
            "sha256": _file_sha256(target),
            "stats": compute_dataset_statistics(dataset),
        }

    synthetic = build_synthetic_reconciliation_dataset(block_size=64)
    synthetic_path = sample_dir / "synthetic_reconciliation.json"
    save_dataset(synthetic, synthetic_path)
    manifest["splits"]["synthetic_reconciliation"] = {
        "path": str(synthetic_path),
        "sha256": _file_sha256(synthetic_path),
        "stats": compute_dataset_statistics(synthetic),
    }

    stress = build_synthetic_stress_suite(block_size=64)
    stress_path = sample_dir / "synthetic_stress_suite.json"
    save_dataset(stress, stress_path)
    manifest["splits"]["synthetic_stress_suite"] = {
        "path": str(stress_path),
        "sha256": _file_sha256(stress_path),
        "stats": compute_dataset_statistics(stress),
    }

    if build_canonical_393:
        canonical = convert_weka_jsonl(
            raw_weka,
            WekaConversionOptions(
                dataset_name="weka_canonical_393",
                max_traces=None,
                max_turns_per_session=None,
                include_subagents=True,
                max_context_tokens=None,
                time_scale=1.0,
                max_think_time_s=None,
                min_output_tokens=0,
                max_output_tokens=None,
                session_arrival_stagger_s=0.5,
                priority_mode="session_tiered",
            ),
        )
        canonical_path = out_dir / "weka_canonical_393.jsonl.gz"
        save_dataset(canonical, canonical_path)
        manifest["splits"]["weka_canonical_393"] = {
            "path": str(canonical_path),
            "sha256": _file_sha256(canonical_path),
            "stats": compute_dataset_statistics(canonical),
        }

    assert mini_dataset is not None
    sglang_export_path = sample_dir / "weka_mini_sglang_agentic_trace.json"
    exported = export_sglang_agentic_trace_json(mini_dataset, sglang_export_path)
    manifest["sglang_agentic_trace_export"] = {
        "path": str(sglang_export_path),
        "sha256": _file_sha256(sglang_export_path),
        "num_conversations": len(exported["conversations"]),
        "total_turns": sum(len(c) for c in exported["conversations"]),
    }

    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build disjoint Weka calibration and evaluation splits.")
    parser.add_argument("--raw-weka", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sample-dir", required=True)
    parser.add_argument("--build-canonical-393", action="store_true")
    args = parser.parse_args()
    manifest = build_all_datasets(
        Path(args.raw_weka),
        Path(args.out_dir),
        Path(args.sample_dir),
        build_canonical_393=args.build_canonical_393,
    )
    for name, info in manifest["splits"].items():
        stats = info["stats"]
        print(
            f"{name}: sessions={stats['num_sessions']} "
            f"(main={stats['num_main_sessions']}, sub={stats['num_subagent_sessions']}), "
            f"turns={stats['total_turns']}, input_tokens={stats['total_input_tokens']}, "
            f"strict_append={stats['strict_append_ratio']:.3f}, "
            f"partial_branch={stats['partial_branch_ratio']:.3f}, "
            f"rollback={stats['length_rollback_ratio']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
