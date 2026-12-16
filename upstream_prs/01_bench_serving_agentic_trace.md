# Upstream PR Draft 1: Extend `bench_serving` `agentic-trace` for Closed-Loop Timing, Per-Turn Lengths, and Priority Replay

Target repository: `sgl-project/sglang` (pinned reference commit `a0646f11`, 2026-12-16)  
Target files:
- `python/sglang/benchmark/datasets/agentic_trace.py`
- `python/sglang/benchmark/datasets/common.py`
- `python/sglang/benchmark/server_traffic.py`

## Motivation

`AgenticTraceDataset` (`python/sglang/benchmark/datasets/agentic_trace.py`) and `wrap_multi_turn_request_func` (`python/sglang/benchmark/server_traffic.py:190-237`) currently enable multi-turn replay over `--backend sglang-oai-chat`, but several fields essential for faithful agentic KV cache evaluation and closed-loop simulation reconciliation are discarded or hardcoded:

1. **Per-turn output lengths and think times**: Every turn shares a single `DEFAULT_AGENTIC_OUTPUT_LEN = 220` (or global `--sharegpt-output-len`) and fires immediately on response completion with zero tool-execution or user think time (`think_time_s`). Real coding-agent workloads (such as SemiAnalysis AgentX Weka traces) exhibit heavy-tailed tool execution gaps between turns that directly control concurrent KV working-set overlap and eviction timing.
2. **Request priority propagation**: Multi-agent traces assign different priorities across main sessions and subagents, yet `AgenticTraceDataset` does not read optional `priority` metadata into `DatasetRow.extra_request_body`.
3. **Deterministic prefix reconciliation**: `wrap_multi_turn_request_func` always appends the live server reply (`output.generated_text`) to `prev_messages` (line 230). Under sampling variance or across runs, live output length drift shifts subsequent prompt token boundaries and breaks exact prefix-hit reconciliation against offline simulators.
4. **Session arrival timestamps**: `DatasetRow.timestamp` is populated for Mooncake traces but left `None` for `agentic-trace`, preventing timestamp-accurate multi-session interleaving.

## Backward-Compatible Schema Extension

All existing OpenHands / SWE-smith `agentic-trace` JSON files remain 100% valid with zero schema changes. Optional per-turn fields are recognized when present:

```json
{
  "metadata": {
    "dataset_name": "weka_mini",
    "source_dataset": "semianalysisai/cc-traces-weka-062126-256k"
  },
  "conversations": [
    [
      {
        "messages": [{"role": "user", "content": "..."}],
        "prompt_tokens": 18176,
        "output_tokens": 32,
        "think_time_s": 0.0,
        "arrival_time_s": 0.15,
        "session_id": "trace_0:main",
        "priority": 2,
        "recorded_assistant": null
      }
    ]
  ]
}
```

## Proposed Implementation Sketch

1. **`python/sglang/benchmark/datasets/common.py`**
   - Add optional `turn_metadata: Optional[List[Dict[str, Any]]] = None` to `DatasetRow` (default `None` to preserve full compatibility with single-turn datasets).
2. **`python/sglang/benchmark/datasets/agentic_trace.py`**
   - Populate `DatasetRow.timestamp` from `conversation[0].get("arrival_time_s")` when present.
   - Populate `DatasetRow.routing_key` from `conversation[0].get("session_id")` when present (enabling sticky session routing under Router/Topic 3.1 evaluation).
   - Extract per-turn `output_tokens`, `think_time_s`, `priority`, and `recorded_assistant` into `DatasetRow.turn_metadata`.
3. **`python/sglang/benchmark/server_traffic.py`** (`wrap_multi_turn_request_func`, lines 190-237)
   - Before each round `round_index > 0`, sleep for `turn_meta.get("think_time_s", 0.0)` seconds when positive (true closed-loop `submit(t_{k+1}) = finish(t_k) + think_time_k`).
   - Override `inner_input.output_len` with `turn_meta["output_tokens"]` when specified.
   - Forward `turn_meta["priority"]` into `inner_input.extra_request_body["priority"]` when `--send-priority` is enabled.
   - When `--agentic-use-recorded-assistant` is enabled and `turn_meta.get("recorded_assistant")` is non-null, append the recorded assistant content instead of `output.generated_text` so multi-turn prompt prefixes remain deterministic across live server and offline simulator runs.

## Verification Plan

- Existing `AgenticTraceDataset` unit tests pass unmodified when optional fields are omitted.
- Exported JSON format loads directly through upstream `sglang.benchmark.datasets.agentic_trace.AgenticTraceDataset.load()` without error (verified in `tests/test_trace_and_codec.py::test_upstream_sglang_agentic_trace_loader_compat` when `sglang` is installed; exact block-hash KV cache reconciliation uses the `/generate` `input_ids` path rather than synthetic placeholder chat text).
- Closed-loop timing test verifies `submit(t_1) >= max(finish(parents)) + think_time_s` against a mock chat server.
