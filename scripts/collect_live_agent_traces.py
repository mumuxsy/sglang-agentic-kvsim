from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List relative file paths inside the repository matching an optional substring.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Relative directory path (e.g. 'src' or 'tests')."},
                    "contains": {"type": "string", "description": "Optional filename substring filter."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of lines from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside repository."},
                    "start_line": {"type": "integer", "description": "1-based start line."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (max 220 lines per call)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_code",
            "description": "Search for a regex pattern across Python files in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression pattern."},
                    "subdir": {"type": "string", "description": "Optional relative directory scope."},
                },
                "required": ["pattern"],
            },
        },
    },
]

DEFAULT_TASKS: list[tuple[str, str]] = [
    ("audit_closed_loop", "Inspect closed-loop scheduling and deadlock detection across src/sglang_agentic_kvsim/simulator/closed_loop.py and hisim_hooks.py. Read both files step by step and summarize 3 concrete invariants."),
    ("audit_token_codec", "Inspect src/sglang_agentic_kvsim/trace/token_codec.py and trace/schema.py to verify how hash_ids map deterministically to token IDs and how prefix LCP is preserved across turns."),
    ("audit_weka_converter", "Audit src/sglang_agentic_kvsim/trace/weka_converter.py and explain how subagent spawn dependencies, think times, and length rollbacks are reconstructed."),
    ("audit_text_converter", "Audit src/sglang_agentic_kvsim/trace/text_converter.py to verify how tool_calls, non-append rollbacks, and context overflow truncation preserve prefix boundaries."),
    ("audit_replay_client", "Examine src/sglang_agentic_kvsim/replay/client.py and server_inspector.py. Trace how Prometheus delta hit rate and deterministic dispatch gap work."),
    ("audit_calibration", "Inspect src/sglang_agentic_kvsim/simulator/calibration.py and predictor.py. Explain how Ridge + residual tree fitting and outlier filtering avoid cold-start distortion."),
    ("audit_async_collector", "Inspect src/sglang_agentic_kvsim/simulator/async_collector.py. Verify how CUDA events are pre-allocated, recorded without synchronize, and drained."),
    ("audit_divergence", "Audit src/sglang_agentic_kvsim/evaluation/divergence.py. Verify the exact token conservation identity of compute_miss_attribution and the 5 root-cause categories."),
    ("audit_recommender", "Inspect src/sglang_agentic_kvsim/evaluation/recommender.py and planner.py. Explain how timing-perturbation risk flagging and policy regret are calculated."),
    ("audit_mrc_shards", "Inspect src/sglang_agentic_kvsim/evaluation/mrc.py and baselines.py. Compare exact LRU MRC vs SHARDS sampled MRC and explain page alignment."),
    ("audit_custom_policies", "Audit src/sglang_agentic_kvsim/simulator/custom_policies.py and hisim_hooks.py. Explain how custom eviction strategies plug into SGLang's official TreeCore registry."),
    ("audit_cli_presets", "Inspect src/sglang_agentic_kvsim/cli.py, presets.py, and doctor.py. Verify preset override precedence and friendly error handling when optional deps are absent."),
    ("audit_metrics_integrity", "Examine src/sglang_agentic_kvsim/evaluation/metrics.py and report.py. List all integrity assertions enforced before comparing live GPU and offline runs."),
    ("audit_upstream_patches", "List and inspect upstream_prs/PATCH_VERIFICATION.md and the three upstream patches to summarize what each patch changes in SGLang."),
    ("audit_release_gate", "Inspect scripts/verify_release_manifest.py and pyproject.toml to verify packaging metadata, bundled assets, and automated release checks."),
    ("audit_tests_coverage", "List tests/ and read key unit test modules to summarize how pure-Python CI vs HiSim runtime tests are separated."),
]

SYSTEM_PROMPT = (
    "You are a senior systems engineer auditing an open-source Python repository for KV cache simulation. "
    "Use the provided read-only tools (list_files, grep_code, read_file) across multiple turns to inspect "
    "real source code before answering. Always call tools in at least 4 distinct turns to gather concrete "
    "line-level evidence, then write a concise, grounded final summary."
)


def _safe_rel_path(repo_root: Path, rel: str) -> Path | None:
    cleaned = rel.strip().lstrip("/")
    target = (repo_root / cleaned).resolve()
    try:
        target.relative_to(repo_root.resolve())
    except ValueError:
        return None
    return target


def _execute_tool(repo_root: Path, name: str, raw_args: str) -> str:
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError:
        return "Error: malformed JSON tool arguments."

    if name == "list_files":
        subdir = str(args.get("subdir") or "").strip()
        contains = str(args.get("contains") or "").strip().lower()
        base = _safe_rel_path(repo_root, subdir) if subdir else repo_root.resolve()
        if base is None or not base.exists():
            return f"Directory not found: {subdir}"
        files: list[str] = []
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if any(x in p.parts for x in (".git", "__pycache__", ".pytest_cache", ".ruff_cache", "dist")):
                continue
            rel = str(p.relative_to(repo_root.resolve()))
            if contains and contains not in rel.lower():
                continue
            files.append(rel)
            if len(files) >= 120:
                break
        return "\n".join(files) if files else "(no matching files)"

    if name == "read_file":
        rel = str(args.get("path") or "")
        target = _safe_rel_path(repo_root, rel)
        if target is None or not target.is_file():
            return f"File not found: {rel}"
        start = max(1, int(args.get("start_line") or 1))
        end = min(start + 219, max(start, int(args.get("end_line") or (start + 179))))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        sliced = lines[start - 1 : end]
        numbered = [f"{i}: {line}" for i, line in enumerate(sliced, start=start)]
        header = f"File: {rel} (lines {start}-{start + len(numbered) - 1} of {len(lines)})\n"
        return header + "\n".join(numbered)

    if name == "grep_code":
        pattern = str(args.get("pattern") or "")
        subdir = str(args.get("subdir") or "src").strip()
        base = _safe_rel_path(repo_root, subdir)
        if base is None or not base.exists():
            return f"Directory not found: {subdir}"
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return f"Invalid regex: {exc}"
        hits: list[str] = []
        for p in sorted(base.rglob("*.py")):
            if any(x in p.parts for x in (".git", "__pycache__")):
                continue
            rel = str(p.relative_to(repo_root.resolve()))
            for idx, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                if rx.search(line):
                    hits.append(f"{rel}:{idx}: {line.strip()[:160]}")
                    if len(hits) >= 60:
                        return "\n".join(hits)
        return "\n".join(hits) if hits else "(no matches)"

    return f"Unknown tool: {name}"


def _chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    timeout_s: float = 90.0,
) -> tuple[dict[str, Any], float]:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body, time.perf_counter() - t0
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            if attempt == 3:
                raise RuntimeError(f"API call failed after retries: {exc}") from exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Unreachable")


def _run_session(
    *,
    session_id: str,
    task_prompt: str,
    repo_root: Path,
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int,
    max_tokens: int,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_prompt},
    ]
    turns_log: list[dict[str, Any]] = []
    follow_ups = [
        "Verify one edge case or error-handling branch in a second related file before concluding.",
        "Cross-check how unit tests or callers exercise this exact behavior, then provide your final structured audit.",
    ]
    follow_idx = 0

    for turn_idx in range(max_turns):
        ts = time.time()
        body, api_lat_s = _chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
        )
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": msg.get("content") or "",
        }
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        usage = body.get("usage") or {}
        turns_log.append(
            {
                "turn_index": turn_idx,
                "timestamp": ts,
                "api_time_s": round(api_lat_s, 4),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "tool_call_count": len(tool_calls),
            }
        )
        messages.append(assistant_msg)

        if tool_calls:
            for tc in tool_calls:
                fn = tc.get("function") or {}
                tool_out = _execute_tool(
                    repo_root,
                    str(fn.get("name") or ""),
                    str(fn.get("arguments") or "{}"),
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or f"call_{turn_idx}",
                        "name": str(fn.get("name") or ""),
                        "content": tool_out[:6000],
                    }
                )
            continue

        if follow_idx < len(follow_ups) and turn_idx < max_turns - 1:
            messages.append({"role": "user", "content": follow_ups[follow_idx]})
            follow_idx += 1
            continue
        break

    return {
        "session_id": session_id,
        "model": model,
        "source": f"live_api:{model}",
        "license": "Apache-2.0",
        "messages": messages,
        "turn_metrics": turns_log,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect authentic multi-turn coding-agent trajectories from an OpenAI-compatible API."
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--base-url", default=os.getenv("MINIMAX_CODING_BASE_URL", "https://api.minimaxi.com/v1"))
    parser.add_argument("--api-key-env", default="MINIMAX_CODING_API_KEY")
    parser.add_argument("--model", default=os.getenv("MINIMAX_CODING_MODEL", "DeepSeek-Flash"))
    parser.add_argument("--num-sessions", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    api_key = os.getenv(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Environment variable {args.api_key_env} is not set.")
    repo_root = Path(args.repo_root).resolve()
    tasks = DEFAULT_TASKS[: args.num_sessions]
    sessions: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                _run_session,
                session_id=f"{args.model.lower().replace('.', '_')}_{sid}",
                task_prompt=prompt,
                repo_root=repo_root,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
            ): sid
            for sid, prompt in tasks
        }
        for fut in as_completed(futs):
            sid = futs[fut]
            rec = fut.result()
            sessions.append(rec)
            print(
                f"[collected] {sid}: turns={len(rec['turn_metrics'])}, "
                f"messages={len(rec['messages'])}, "
                f"max_prompt_tok={max((t.get('prompt_tokens') or 0) for t in rec['turn_metrics'])}",
                flush=True,
            )

    sessions.sort(key=lambda r: r["session_id"])
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if out_path.suffix == ".gz" else open
    with opener(out_path, "wt", encoding="utf-8") as stream:
        for row in sessions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    total_turns = sum(len(s["turn_metrics"]) for s in sessions)
    print(f"Saved {len(sessions)} sessions ({total_turns} turns) to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
