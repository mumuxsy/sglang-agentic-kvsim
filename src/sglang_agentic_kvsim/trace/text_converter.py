from __future__ import annotations

import ast
import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from sglang_agentic_kvsim.trace.schema import (
    AgenticSession,
    AgenticTraceDataset,
    AgenticTurn,
    HashScope,
    SessionRole,
    TraceMetadata,
)


@dataclass(frozen=True)
class TextTraceConversionOptions:
    dataset_name: str
    tokenizer_path: str
    source_dataset: str | None = None
    source_license: str | None = None
    source_revision: str | None = None
    max_sessions: int | None = None
    session_offset: int = 0
    max_turns_per_session: int | None = None
    max_context_tokens: int | None = 28672
    context_overflow_policy: Literal["drop_turn", "truncate_tail"] = "drop_turn"
    time_scale: float = 1.0
    max_think_time_s: float | None = 1.0
    min_output_tokens: int = 1
    max_output_tokens: int | None = 96
    session_arrival_stagger_s: float = 0.25
    priority_mode: Literal["uniform", "session_tiered"] = "session_tiered"
    keep_messages: bool = True


_ROLE_ALIASES = {
    "human": "user",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "function": "tool",
    "observation": "tool",
}


def _flatten_content_blocks(
    content: Any,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    if content is None:
        return "", [], []
    if isinstance(content, str):
        return content, [], []
    if isinstance(content, list):
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for idx, block in enumerate(content):
            if isinstance(block, str):
                text_parts.append(block)
                continue
            if not isinstance(block, dict):
                text_parts.append(json.dumps(block, ensure_ascii=False))
                continue
            btype = str(block.get("type") or "")
            if btype == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": str(block.get("id") or f"tool_{idx}"),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name") or "tool"),
                            "arguments": block.get("input") if isinstance(block.get("input"), dict) else {},
                        },
                    }
                )
            elif btype == "tool_result":
                inner, _, _ = _flatten_content_blocks(block.get("content"))
                call_id = block.get("tool_use_id")
                if call_id is None or call_id == "":
                    call_id = block.get("id")
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(call_id) if (call_id is not None and call_id != "") else f"tool_{idx}",
                        "content": inner,
                    }
                )
            else:
                text_parts.append(json.dumps(block, ensure_ascii=False))
        return "\n".join(p for p in text_parts if p), tool_calls, tool_results
    return json.dumps(content, ensure_ascii=False), [], []


def _parse_messages(raw: Any, *, system_prompt: Any = None) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, str):
        text = raw.strip()
        try:
            items = json.loads(text)
        except json.JSONDecodeError:
            items = ast.literal_eval(text)
    else:
        raise TypeError(f"Unsupported messages container: {type(raw).__name__}")
    cleaned: list[dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        raw_role = entry.get("role") or entry.get("from")
        if not raw_role:
            continue
        role_str = str(raw_role).strip().lower()
        role_str = _ROLE_ALIASES.get(role_str, role_str)
        raw_content = entry.get("content") if "content" in entry else entry.get("value")
        text, extracted_calls, extracted_results = _flatten_content_blocks(raw_content)
        if extracted_results:
            cleaned.extend(extracted_results)
            if not text and not extracted_calls and not entry.get("tool_calls"):
                continue
        msg: dict[str, Any] = {"role": role_str, "content": text}
        for opt_key in ("name", "tool_call_id", "tool_calls"):
            val = entry.get(opt_key)
            if val is not None:
                msg[opt_key] = val
        if extracted_calls and not msg.get("tool_calls"):
            msg["tool_calls"] = extracted_calls
        cleaned.append(msg)
    if system_prompt is not None:
        sys_text, _, _ = _flatten_content_blocks(system_prompt)
        if sys_text:
            if cleaned and cleaned[0].get("role") == "system":
                if cleaned[0].get("content") != sys_text:
                    cleaned.insert(0, {"role": "system", "content": sys_text})
            else:
                cleaned.insert(0, {"role": "system", "content": sys_text})
    return cleaned


def _extract_delta_messages(
    prev_msgs: list[dict[str, Any]] | None, curr_msgs: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], str | None, bool, bool]:
    if prev_msgs is None:
        return list(curr_msgs), None, False, False
    common = 0
    limit = min(len(prev_msgs), len(curr_msgs))
    while common < limit and prev_msgs[common] == curr_msgs[common]:
        common += 1
    non_append = common < len(prev_msgs)
    if non_append:
        return list(curr_msgs), None, True, False
    tail = list(curr_msgs[common:])
    recorded_assistant: str | None = None
    has_structured_assistant = False
    if tail and tail[0].get("role") == "assistant":
        if tail[0].get("tool_calls") is not None:
            has_structured_assistant = True
        else:
            recorded_assistant = str(tail[0].get("content") or "")
            tail = tail[1:]
    if not tail:
        tail = [{"role": "user", "content": "Continue."}]
    return tail, recorded_assistant, False, has_structured_assistant


def _normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if not msg.get("tool_calls"):
            normalized.append(msg)
            continue
        cloned = dict(msg)
        fixed_calls: list[dict[str, Any]] = []
        for tc in msg["tool_calls"]:
            if not isinstance(tc, dict):
                continue
            tc_copy = dict(tc)
            fn = tc_copy.get("function")
            if isinstance(fn, dict):
                fn_copy = dict(fn)
                raw_args = fn_copy.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                        fn_copy["arguments"] = parsed if isinstance(parsed, dict) else {"raw": raw_args}
                    except json.JSONDecodeError:
                        fn_copy["arguments"] = {"raw": raw_args}
                elif not isinstance(raw_args, dict):
                    fn_copy["arguments"] = {}
                tc_copy["function"] = fn_copy
            fixed_calls.append(tc_copy)
        cloned["tool_calls"] = fixed_calls
        normalized.append(cloned)
    return normalized


def _tokenize_messages(tokenizer: Any, messages: list[dict[str, Any]]) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        _normalize_messages_for_template(messages),
        tokenize=True,
        add_generation_prompt=True,
    )
    if isinstance(encoded, dict) or hasattr(encoded, "input_ids"):
        ids = encoded["input_ids"]
    else:
        ids = encoded
    return [int(t) for t in ids]


def _extract_session_id(row: dict[str, Any], idx: int) -> str:
    for key in ("session_id", "id"):
        val = row.get(key)
        if val is not None and val != "":
            return str(val)
    return f"session_{idx}"


def _normalize_raw_row(row: dict[str, Any]) -> dict[str, Any]:
    req = row.get("request")
    resp = row.get("response")
    if not isinstance(req, dict):
        return row
    out = dict(row)
    if isinstance(req.get("messages"), list):
        out["_is_single_request"] = True
        if out.get("messages") is None:
            out["messages"] = req["messages"]
    if out.get("system") is None and req.get("system") is not None:
        out["system"] = req["system"]
    if not out.get("model") and req.get("model"):
        out["model"] = req["model"]
    if isinstance(resp, dict):
        usage = resp.get("usage")
        if isinstance(usage, dict) and out.get("output_tokens") is None and out.get("output_length") is None:
            comp = usage.get("completion_tokens")
            if comp is None:
                comp = usage.get("output_tokens")
            if comp is not None:
                out["output_tokens"] = int(comp)
    return out


def _unpack_conversation_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    row = _normalize_raw_row(row)
    raw_msgs = row.get("messages")
    sys_prompt = row.get("system")
    if row.get("_is_single_request"):
        if isinstance(raw_msgs, list):
            parsed = _parse_messages(raw_msgs, system_prompt=sys_prompt)
            clean_row = {k: v for k, v in row.items() if k != "system"}
            clean_row["messages"] = parsed
            return [clean_row]
        return [row]
    if not isinstance(raw_msgs, list) and isinstance(row.get("conversations"), list):
        raw_msgs = _parse_messages(row["conversations"], system_prompt=sys_prompt)
        row = {k: v for k, v in row.items() if k != "system"}
        row["messages"] = raw_msgs
    elif isinstance(raw_msgs, list) and (
        sys_prompt is not None
        or any(isinstance(m, dict) and isinstance(m.get("content"), list) for m in raw_msgs)
    ):
        raw_msgs = _parse_messages(raw_msgs, system_prompt=sys_prompt)
        row = {k: v for k, v in row.items() if k != "system"}
        row["messages"] = raw_msgs
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return [row]
    has_turn_metrics = isinstance(row.get("turn_metrics"), list) and len(row["turn_metrics"]) > 0
    last_role = raw_msgs[-1].get("role") if isinstance(raw_msgs[-1], dict) else None
    if not has_turn_metrics and last_role != "assistant":
        return [row]
    assistant_indices = [
        idx for idx, m in enumerate(raw_msgs) if isinstance(m, dict) and m.get("role") == "assistant"
    ]
    if not assistant_indices:
        return [row]
    metrics_list = row.get("turn_metrics") if has_turn_metrics else []
    unpacked: list[dict[str, Any]] = []
    prev_end_ts: float | None = None
    for turn_pos, asst_idx in enumerate(assistant_indices):
        prompt_msgs = raw_msgs[:asst_idx]
        if not prompt_msgs:
            continue
        meta = metrics_list[turn_pos] if turn_pos < len(metrics_list) else {}
        ts = meta.get("timestamp")
        api_time = float(meta.get("api_time_s") or 0.0)
        pre_gap = 0.0
        if prev_end_ts is not None and ts is not None:
            pre_gap = max(0.0, float(ts) - prev_end_ts)
        if ts is not None:
            prev_end_ts = float(ts) + api_time
        comp_tokens = meta.get("completion_tokens")
        if comp_tokens is None:
            asst_content = str(raw_msgs[asst_idx].get("content") or "")
            comp_tokens = max(16, len(asst_content) // 4)
        unpacked.append(
            {
                "session_id": row.get("session_id"),
                "model": row.get("model"),
                "source": row.get("source"),
                "source_dataset": row.get("source_dataset"),
                "license": row.get("license"),
                "source_license": row.get("source_license"),
                "messages": prompt_msgs,
                "output_tokens": int(comp_tokens),
                "pre_gap": pre_gap,
            }
        )
    return unpacked or [row]


def _read_text_trace_rows(input_path: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    is_gz = input_path.suffix == ".gz"
    inner_suffix = Path(input_path.stem).suffix if is_gz else input_path.suffix
    opener = gzip.open if is_gz else open

    if inner_suffix == ".json":
        with opener(input_path, "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        if isinstance(payload, dict) and isinstance(payload.get("conversations"), list):
            convs = payload["conversations"]
            if convs and isinstance(convs[0], list):
                for idx, conv in enumerate(convs):
                    sid = f"conv_{idx}"
                    for turn in conv:
                        grouped[sid].append(turn)
                return grouped
            sid = _extract_session_id(payload, 0)
            grouped[sid].extend(_unpack_conversation_row(payload))
            return grouped
        rows = payload if isinstance(payload, list) else [payload]
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                raise TypeError(f"{input_path}: expected JSON object at index {idx}")
            sid = _extract_session_id(row, idx)
            grouped[sid].extend(_unpack_conversation_row(row))
        return grouped

    with opener(input_path, "rt", encoding="utf-8") as stream:
        for idx, line in enumerate(stream):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{input_path}:{idx + 1}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise TypeError(f"{input_path}:{idx + 1}: expected JSON object per line")
            sid = _extract_session_id(row, idx)
            if isinstance(row.get("turns"), list):
                for turn in row["turns"]:
                    grouped[sid].append(turn)
            else:
                grouped[sid].extend(_unpack_conversation_row(row))
    return grouped


def convert_text_traces_to_dataset(
    input_path: Path, options: TextTraceConversionOptions
) -> tuple[AgenticTraceDataset, dict[str, Any]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(options.tokenizer_path)
    grouped = _read_text_trace_rows(input_path)
    session_ids = list(grouped.keys())[options.session_offset :]
    if options.max_sessions is not None:
        session_ids = session_ids[: options.max_sessions]

    inferred_source: str | None = None
    inferred_license: str | None = None
    for sid in session_ids:
        for raw in grouped[sid]:
            if inferred_source is None:
                cand_src = raw.get("source_dataset") or raw.get("source")
                if isinstance(cand_src, str) and cand_src.strip():
                    inferred_source = cand_src.strip()
            if inferred_license is None:
                cand_lic = raw.get("license") or raw.get("source_license")
                if isinstance(cand_lic, str) and cand_lic.strip():
                    inferred_license = cand_lic.strip()
            if inferred_source is not None and inferred_license is not None:
                break
        if inferred_source is not None and inferred_license is not None:
            break

    effective_source = options.source_dataset or inferred_source or "custom-text-trace"
    effective_license = options.source_license or inferred_license or "UNKNOWN"

    sessions: list[AgenticSession] = []
    stats = {
        "sessions_considered": len(session_ids),
        "sessions_kept": 0,
        "turns_seen": 0,
        "turns_kept": 0,
        "turns_dropped_overflow": 0,
        "turns_truncated_overflow": 0,
        "turns_dropped_empty": 0,
        "non_append_chat_turns": 0,
        "structured_tool_call_turns": 0,
    }

    for s_idx, sid in enumerate(session_ids):
        raw_turns = grouped[sid]
        if options.max_turns_per_session is not None:
            raw_turns = raw_turns[: options.max_turns_per_session]
        turns: list[AgenticTurn] = []
        prev_msgs: list[dict[str, Any]] | None = None
        priority = (
            (2 if s_idx % 3 == 0 else 1 if s_idx % 3 == 1 else 0)
            if options.priority_mode == "session_tiered"
            else 0
        )

        for raw in raw_turns:
            stats["turns_seen"] += 1
            raw = _normalize_raw_row(raw)
            raw_msgs = raw.get("messages") if "messages" in raw else raw.get("input")
            if raw_msgs is None and isinstance(raw.get("conversations"), list):
                raw_msgs = raw["conversations"]
            if raw_msgs is None:
                stats["turns_dropped_empty"] += 1
                continue
            full_msgs = _parse_messages(raw_msgs, system_prompt=raw.get("system"))
            if not full_msgs:
                stats["turns_dropped_empty"] += 1
                continue
            token_ids = _tokenize_messages(tokenizer, full_msgs)
            truncated = False
            if options.max_context_tokens is not None and len(token_ids) > options.max_context_tokens:
                if options.context_overflow_policy == "drop_turn":
                    stats["turns_dropped_overflow"] += 1
                    continue
                token_ids = token_ids[: options.max_context_tokens]
                truncated = True
                stats["turns_truncated_overflow"] += 1

            raw_out_val = (
                raw["output_length"]
                if "output_length" in raw and raw["output_length"] is not None
                else raw.get("output_tokens")
            )
            raw_out = int(raw_out_val) if raw_out_val is not None else 32
            out_len = max(options.min_output_tokens, raw_out)
            if options.max_output_tokens is not None:
                out_len = min(out_len, options.max_output_tokens)

            raw_gap = float(raw.get("pre_gap", raw.get("think_time_s", 0.0)) or 0.0)
            think_s = max(0.0, raw_gap * options.time_scale)
            if options.max_think_time_s is not None:
                think_s = min(think_s, options.max_think_time_s)
            if not turns:
                think_s = 0.0

            delta_msgs, prev_assistant, non_append, has_tool_call = _extract_delta_messages(
                prev_msgs, full_msgs
            )
            if non_append:
                stats["non_append_chat_turns"] += 1
            if has_tool_call:
                stats["structured_tool_call_turns"] += 1
            if prev_assistant is not None and turns and turns[-1].recorded_assistant_text is None:
                turns[-1] = turns[-1].model_copy(update={"recorded_assistant_text": prev_assistant})

            keep_turn_messages = options.keep_messages and not truncated and not non_append
            t_idx = len(turns)
            turns.append(
                AgenticTurn(
                    turn_id=f"{sid}:turn_{t_idx}",
                    turn_index=t_idx,
                    input_len=len(token_ids),
                    output_len=out_len,
                    input_token_ids=token_ids,
                    messages=delta_msgs if keep_turn_messages else None,
                    think_time_s=think_s,
                    priority=priority,
                    model=str(raw.get("model")) if raw.get("model") else None,
                )
            )
            prev_msgs = full_msgs
            stats["turns_kept"] += 1

        if not turns:
            continue
        sessions.append(
            AgenticSession(
                session_id=sid,
                trace_id=sid,
                scope_id=sid,
                role=SessionRole.MAIN,
                arrival_time_s=round(s_idx * options.session_arrival_stagger_s, 6),
                priority=priority,
                turns=turns,
            )
        )
        stats["sessions_kept"] += 1

    if not sessions:
        raise ValueError(f"No valid sessions converted from {input_path}")

    dataset = AgenticTraceDataset(
        metadata=TraceMetadata(
            dataset_name=options.dataset_name,
            source_dataset=effective_source,
            license=effective_license,
            block_size=16,
            hash_id_scope=HashScope.GLOBAL,
            extra={
                "source_license": effective_license,
                "source_revision": options.source_revision,
                "tokenizer_name": Path(options.tokenizer_path).name,
                "tokenized_from_real_text": True,
                "conversion_options": {
                    "max_context_tokens": options.max_context_tokens,
                    "context_overflow_policy": options.context_overflow_policy,
                    "time_scale": options.time_scale,
                    "max_think_time_s": options.max_think_time_s,
                    "min_output_tokens": options.min_output_tokens,
                    "max_output_tokens": options.max_output_tokens,
                    "session_arrival_stagger_s": options.session_arrival_stagger_s,
                    "priority_mode": options.priority_mode,
                },
                "conversion_stats": stats,
            },
        ),
        sessions=sessions,
    )
    return dataset, stats
