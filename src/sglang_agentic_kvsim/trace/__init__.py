from __future__ import annotations

from sglang_agentic_kvsim.trace.loader import (
    build_exact_output_dataset,
    build_synthetic_reconciliation_dataset,
    export_sglang_agentic_trace_json,
    load_dataset,
    resolve_dataset_path,
    save_dataset,
)
from sglang_agentic_kvsim.trace.schema import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    HashScope,
    OutputReconciliationMode,
    SessionRole,
    TraceMetadata,
)
from sglang_agentic_kvsim.trace.text_converter import (
    TextTraceConversionOptions,
    convert_text_traces_to_dataset,
)
from sglang_agentic_kvsim.trace.token_codec import (
    DeterministicBlockTokenCodec,
    longest_common_prefix_len,
    token_ids_sha256,
)
from sglang_agentic_kvsim.trace.weka_converter import (
    WekaConversionOptions,
    compute_dataset_statistics,
    convert_weka_jsonl,
    convert_weka_record_to_sessions,
)

__all__ = [
    "AgenticSession",
    "AgenticTraceDataset",
    "AgenticTurn",
    "DeterministicBlockTokenCodec",
    "HashScope",
    "OutputReconciliationMode",
    "SessionRole",
    "TextTraceConversionOptions",
    "TraceMetadata",
    "WekaConversionOptions",
    "build_exact_output_dataset",
    "build_synthetic_reconciliation_dataset",
    "compute_dataset_statistics",
    "convert_text_traces_to_dataset",
    "convert_weka_jsonl",
    "convert_weka_record_to_sessions",
    "export_sglang_agentic_trace_json",
    "load_dataset",
    "longest_common_prefix_len",
    "resolve_dataset_path",
    "save_dataset",
    "token_ids_sha256",
]
