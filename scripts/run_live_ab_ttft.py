from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import fmean, median
from typing import Any

import aiohttp

from sglang_agentic_kvsim.evaluation import recommend_policies_for_dataset
from sglang_agentic_kvsim.replay.client import _dependencies
from sglang_agentic_kvsim.simulator import (
    CUSTOM_POLICY_SPECS,
    PredictorConfig,
    PredictorKind,
    prepare_sglang_custom_policy_env,
)
from sglang_agentic_kvsim.simulator.calibration import (
    ADMIN_KEY,
    _detect_gpu_name,
    _detect_sglang_version,
    _free_port,
    _post_admin,
    _stop_server,
    _wait_ready,
    _warmup_server,
)
from sglang_agentic_kvsim.trace import DeterministicBlockTokenCodec, load_dataset

DEFAULT_POLICY_CONFIGS: dict[str, dict[str, Any] | None] = {
    "lru": None,
    "slru": {"protected_threshold": 2},
    "tlru": {"threshold": 8192, "next_prompt_estimate": 2048},
    "priority": None,
}


async def _run_streaming_replay(
    base_url: str,
    dataset_path: Path,
    *,
    send_priority: bool,
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    codec = DeterministicBlockTokenCodec.from_metadata(dataset.metadata)
    deps = _dependencies(dataset)
    done = {k: asyncio.Event() for k in deps}
    finish_times: dict[str, float] = {}
    ttfts_ms: list[float] = []
    e2es_ms: list[float] = []
    prompt_total = 0
    cached_total = 0
    comp_total = 0
    failed = 0

    timeout = aiohttp.ClientTimeout(total=300.0)
    async with aiohttp.ClientSession(
        timeout=timeout, connector=aiohttp.TCPConnector(limit=0)
    ) as http:
        start = time.perf_counter()

        async def run_session(session: Any) -> None:
            nonlocal prompt_total, cached_total, comp_total, failed
            if session.spawn_after_turn_id is None:
                base_ready = session.arrival_time_s
            else:
                await done[session.spawn_after_turn_id].wait()
                base_ready = (
                    finish_times.get(session.spawn_after_turn_id, time.perf_counter() - start)
                    + session.spawn_delay_s
                )
            for turn in session.turns:
                for parent in deps[turn.turn_id]:
                    await done[parent].wait()
                    pf = finish_times.get(parent)
                    if pf is not None and pf > base_ready:
                        base_ready = pf
                if (turn.turn_index or turn.wait_for_session_ids) and turn.think_time_s > 0:
                    base_ready += turn.think_time_s
                delay = start + base_ready - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)

                ids = codec.materialize_turn_input_ids(session, turn)
                payload: dict[str, Any] = {
                    "input_ids": ids,
                    "stream": True,
                    "sampling_params": {
                        "max_new_tokens": turn.output_len,
                        "ignore_eos": True,
                        "temperature": 0.0,
                    },
                }
                if send_priority:
                    payload["priority"] = turn.priority if turn.priority is not None else session.priority

                t_sub = time.perf_counter()
                t_first: float | None = None
                last_meta: dict[str, Any] = {}
                try:
                    async with http.post(f"{base_url}/generate", json=payload) as resp:
                        resp.raise_for_status()
                        async for raw_line in resp.content:
                            line = raw_line.decode("utf-8", errors="ignore").strip()
                            if not line.startswith("data:"):
                                continue
                            body = line[5:].strip()
                            if body == "[DONE]":
                                break
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunk = json.loads(body)
                            if "meta_info" in chunk:
                                last_meta = chunk["meta_info"]
                    t_end = time.perf_counter()
                    if t_first is None:
                        t_first = t_end
                    ttfts_ms.append((t_first - t_sub) * 1000.0)
                    e2es_ms.append((t_end - t_sub) * 1000.0)
                    prompt_total += int(last_meta.get("prompt_tokens", len(ids)))
                    cached_total += int(last_meta.get("cached_tokens", 0))
                    comp_total += int(last_meta.get("completion_tokens", turn.output_len))
                except (aiohttp.ClientError, OSError, ValueError):
                    t_end = time.perf_counter()
                    failed += 1

                finish_times[turn.turn_id] = t_end - start
                base_ready = t_end - start
                done[turn.turn_id].set()

        async with asyncio.TaskGroup() as grp:
            for s in dataset.sessions:
                grp.create_task(run_session(s))
        duration_s = time.perf_counter() - start

    ttfts_sorted = sorted(ttfts_ms)
    e2es_sorted = sorted(e2es_ms)

    def _pct(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        idx = min(len(vals) - 1, int(q * (len(vals) - 1)))
        return vals[idx]

    return {
        "failed": failed,
        "duration_s": duration_s,
        "hit_rate_pct": (cached_total / prompt_total * 100.0) if prompt_total else 0.0,
        "prompt_tokens": prompt_total,
        "cached_tokens": cached_total,
        "completion_tokens": comp_total,
        "throughput_prompt_tok_s": prompt_total / max(duration_s, 1e-6),
        "ttft_mean_ms": fmean(ttfts_sorted) if ttfts_sorted else 0.0,
        "ttft_p50_ms": median(ttfts_sorted) if ttfts_sorted else 0.0,
        "ttft_p90_ms": _pct(ttfts_sorted, 0.90),
        "e2e_mean_ms": fmean(e2es_sorted) if e2es_sorted else 0.0,
        "e2e_p90_ms": _pct(e2es_sorted, 0.90),
    }


def _run_policy_on_gpu(
    *,
    model_path: str,
    dataset_path: Path,
    policy: str,
    max_total_tokens: int,
    mem_fraction_static: float,
    work_dir: Path,
    tag: str,
    custom_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = work_dir / f"{tag}.log"
    is_custom = policy in CUSTOM_POLICY_SPECS
    cli_policy = "lru" if is_custom else policy
    p_cfg = None if is_custom else DEFAULT_POLICY_CONFIGS.get(policy)
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        f"--model-path={model_path}",
        "--host=127.0.0.1",
        f"--port={port}",
        "--attention-backend=triton",
        "--disable-overlap-schedule",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        f"--radix-eviction-policy={cli_policy}",
        *(
            [f"--radix-eviction-policy-config={json.dumps(p_cfg)}"]
            if p_cfg is not None
            else []
        ),
        "--page-size=16",
        "--chunked-prefill-size=2048",
        f"--max-total-tokens={max_total_tokens}",
        f"--mem-fraction-static={mem_fraction_static}",
        f"--admin-api-key={ADMIN_KEY}",
        "--log-level=warning",
    ]
    env = os.environ.copy()
    bootstrap_dir: Path | None = None
    if is_custom:
        env, bootstrap_dir = prepare_sglang_custom_policy_env(
            policy,
            custom_config or {"stale_window": 256.0, "protected_threshold": 2},
            base_env=env,
            bootstrap_dir=work_dir / f"_plugin_{tag}",
        )
    else:
        env.pop("KVSIM_CUSTOM_EVICTION_POLICY", None)
        env.pop("KVSIM_CUSTOM_EVICTION_CONFIG", None)
    t0 = time.perf_counter()
    try:
        with log_path.open("wb") as log_file:
            proc = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
            try:
                _wait_ready(url, proc, log_path)
                _warmup_server(url, max_total_tokens)
                _post_admin(url, "/flush_cache")
                metrics = asyncio.run(
                    _run_streaming_replay(
                        url,
                        dataset_path,
                        send_priority=(policy in ("priority", "priority_slru")),
                    )
                )
            finally:
                _stop_server(proc)
                time.sleep(1.0)
    finally:
        if bootstrap_dir is not None and bootstrap_dir.exists():
            shutil.rmtree(bootstrap_dir, ignore_errors=True)
    metrics["wall_including_boot_s"] = time.perf_counter() - t0
    metrics["policy"] = policy
    return metrics


def _render_md(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    rec = payload["offline_recommendation"]
    agg = payload["live_ab_summary"]
    base = agg["baseline_lru"]
    chosen = agg["recommended"]
    d = agg["delta_recommended_vs_lru"]
    lines = [
        "# Live RTX 4090 Streaming A/B Proof (TTFT, E2E, Throughput & Hit Rate)",
        "",
        f"- Model: `{env['model_name']}` on `{env['gpu_name']}` (SGLang `{env['sglang_version']}`)",
        f"- Dataset: `{env['dataset']}`, `max_total_tokens={env['max_total_tokens']}`, `rounds={env['rounds']}` (interleaved SSE streaming)",
        f"- Offline decision (`{rec['total_sim_runs']}` pure-CPU sims in **`{rec['cpu_wall_time_s']:.2f}s`**, 0 GPU): selected **`{rec['recommended_policy']}`** (status `{rec['status']}`, predicted `{rec['recommended_hit_rate_pct']:.2f}%` vs `lru` `{rec['lru_hit_rate_pct']:.2f}%`, expected gain `{rec['gain_over_lru_pp']:+.2f} pp`)",
        "",
        "## Live Server A/B Result (Streaming TTFT, E2E, Throughput & Hit Rate)",
        "",
        "| Metric | Default `lru` | Recommended `" + rec["recommended_policy"] + "` | Delta / Improvement |",
        "|---|---:|---:|---:|",
        f"| Cache Hit Rate (%) | {base['hit_rate_pct']:.2f}% | {chosen['hit_rate_pct']:.2f}% | **`{d['hit_rate_gain_pp']:+.2f} pp`** |",
        f"| Mean TTFT (ms) | {base['ttft_mean_ms']:.1f} | {chosen['ttft_mean_ms']:.1f} | **`{d['ttft_mean_change_pct']:+.2f}%`** |",
        f"| P50 TTFT (ms) | {base['ttft_p50_ms']:.1f} | {chosen['ttft_p50_ms']:.1f} | **`{d['ttft_p50_change_pct']:+.2f}%`** |",
        f"| P90 TTFT (ms) | {base['ttft_p90_ms']:.1f} | {chosen['ttft_p90_ms']:.1f} | **`{d['ttft_p90_change_pct']:+.2f}%`** |",
        f"| Mean E2E (ms) | {base['e2e_mean_ms']:.1f} | {chosen['e2e_mean_ms']:.1f} | **`{d['e2e_mean_change_pct']:+.2f}%`** |",
        f"| Replay Wall Time (s) | {base['duration_s']:.2f} | {chosen['duration_s']:.2f} | **`{d['duration_change_pct']:+.2f}%`** |",
        f"| Prompt Throughput (tok/s) | {base['throughput_prompt_tok_s']:,.0f} | {chosen['throughput_prompt_tok_s']:,.0f} | **`{d['throughput_gain_pct']:+.2f}%`** |",
        "",
        "## Decision Cost Comparison",
        "",
    ]
    if rec.get("status") == "CUSTOM_SELECTED":
        est_2pol_gpu_s = agg.get("measured_2policy_gpu_ab_s", agg.get("estimated_4policy_gpu_sweep_s", 0.0) / 2.0)
        speedup_2pol = agg.get("decision_speedup_vs_2policy_gpu_ab", est_2pol_gpu_s / max(rec["cpu_wall_time_s"], 1e-6))
        lines.extend(
            [
                f"- Measured 2-policy (`lru` vs manual candidate `{rec['recommended_policy']}`) single-round live GPU A/B time: **`{est_2pol_gpu_s:.1f}s` (`{est_2pol_gpu_s / 60:.1f} GPU-min`)**",
                f"- Pure-CPU 2-policy offline screening (`{rec['total_sim_runs']}` sims): **`{rec['cpu_wall_time_s']:.2f}s`** -> **`{speedup_2pol:.2f}x` faster with zero GPU allocation**",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"- Estimated full 4-policy live GPU sweep at this single capacity: **`{agg['estimated_4policy_gpu_sweep_s']:.1f}s` (`{agg['estimated_4policy_gpu_sweep_s'] / 60:.1f} GPU-min`)**",
                f"- Pure-CPU `kvsim recommend` (`{rec['total_sim_runs']}` sims): **`{rec['cpu_wall_time_s']:.2f}s`** -> **`{agg['decision_speedup_vs_gpu_sweep']:.1f}x` faster with zero GPU allocation**",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live RTX 4090 A/B TTFT/E2E/Throughput proof for kvsim recommend.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--predictor-artifact", required=True)
    parser.add_argument("--max-total-tokens", type=int, default=61440)
    parser.add_argument("--mem-fraction-static", type=float, default=0.88)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--candidate-policy", default=None)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    dataset = load_dataset(dataset_path)
    if args.candidate_policy:
        rec_policy = args.candidate_policy.strip().lower()
        from sglang_agentic_kvsim.simulator import (
            EvictionPolicy,
            SimulationConfig,
            run_closed_loop_simulation,
        )

        t_cpu = time.perf_counter()
        pred = PredictorConfig(kind=PredictorKind.CALIBRATED_ML, artifact_path=args.predictor_artifact)
        _, lru_s = run_closed_loop_simulation(
            dataset,
            SimulationConfig(
                model_path=args.model_path,
                eviction_policy=EvictionPolicy.LRU,
                max_total_tokens=args.max_total_tokens,
                predictor=pred,
            ),
        )
        is_custom = rec_policy in CUSTOM_POLICY_SPECS
        _, cand_s = run_closed_loop_simulation(
            dataset,
            SimulationConfig(
                model_path=args.model_path,
                eviction_policy=EvictionPolicy.LRU if is_custom else EvictionPolicy(rec_policy),
                eviction_policy_config=None if is_custom else DEFAULT_POLICY_CONFIGS.get(rec_policy),
                custom_eviction_strategy=rec_policy if is_custom else None,
                custom_eviction_config={"stale_window": 256.0, "protected_threshold": 2} if is_custom else None,
                max_total_tokens=args.max_total_tokens,
                send_priority=(rec_policy in ("priority", "priority_slru")),
                predictor=pred,
            ),
        )
        cpu_wall_s = time.perf_counter() - t_cpu
        total_sim_runs = 2
        rec_hit_pct = cand_s.token_weighted_hit_rate * 100.0
        lru_hit_pct = lru_s.token_weighted_hit_rate * 100.0
        gain_over_lru = rec_hit_pct - lru_hit_pct
        rec_status = "CUSTOM_SELECTED"
    else:
        rec_report = recommend_policies_for_dataset(
            dataset,
            model_path=args.model_path,
            capacities=[args.max_total_tokens],
            predictor=PredictorConfig(
                kind=PredictorKind.CALIBRATED_ML,
                artifact_path=args.predictor_artifact,
            ),
            perturbation_scales=(0.95, 1.0, 1.05),
            max_workers=args.workers,
        )
        cap_rec = rec_report.by_capacity[0]
        rec_policy = cap_rec.recommended_policy
        cpu_wall_s = rec_report.cpu_wall_time_s
        total_sim_runs = rec_report.total_sim_runs
        rec_hit_pct = cap_rec.recommended_hit_rate_pct
        lru_hit_pct = cap_rec.lru_hit_rate_pct
        gain_over_lru = cap_rec.gain_over_lru_pp
        rec_status = cap_rec.status
    print(
        f"Offline decision ({cpu_wall_s:.2f}s CPU): "
        f"recommended={rec_policy} ({rec_hit_pct:.2f}% vs lru {lru_hit_pct:.2f}%, "
        f"status={rec_status})",
        flush=True,
    )

    runs: dict[str, list[dict[str, Any]]] = {"lru": [], rec_policy: []}
    with tempfile.TemporaryDirectory(prefix="kvsim_live_ab_") as tmp:
        tmp_dir = Path(tmp)
        for r_idx in range(args.rounds):
            order = ("lru", rec_policy) if r_idx % 2 == 0 else (rec_policy, "lru")
            for pol in order:
                res = _run_policy_on_gpu(
                    model_path=args.model_path,
                    dataset_path=dataset_path,
                    policy=pol,
                    max_total_tokens=args.max_total_tokens,
                    mem_fraction_static=args.mem_fraction_static,
                    work_dir=tmp_dir,
                    tag=f"r{r_idx}_{pol}",
                )
                if res["failed"] > 0:
                    raise RuntimeError(f"Live A/B round {r_idx} {pol} had {res['failed']} failures")
                runs[pol].append(res)
                print(
                    f"[round {r_idx}] {pol}: hit={res['hit_rate_pct']:.2f}% "
                    f"ttft_mean={res['ttft_mean_ms']:.1f}ms ttft_p90={res['ttft_p90_ms']:.1f}ms "
                    f"dur={res['duration_s']:.2f}s tput={res['throughput_prompt_tok_s']:.0f} tok/s",
                    flush=True,
                )

    def _avg(rows: list[dict[str, Any]]) -> dict[str, float]:
        keys = [
            "hit_rate_pct",
            "ttft_mean_ms",
            "ttft_p50_ms",
            "ttft_p90_ms",
            "e2e_mean_ms",
            "e2e_p90_ms",
            "duration_s",
            "throughput_prompt_tok_s",
            "wall_including_boot_s",
        ]
        return {k: fmean(r[k] for r in rows) for k in keys}

    base_avg = _avg(runs["lru"])
    rec_avg = _avg(runs[rec_policy])
    measured_2pol_gpu_s = base_avg["wall_including_boot_s"] + rec_avg["wall_including_boot_s"]
    est_4pol_gpu_s = 2.0 * measured_2pol_gpu_s
    if args.candidate_policy:
        cost_fields = {
            "measured_2policy_gpu_ab_s": measured_2pol_gpu_s,
            "decision_speedup_vs_2policy_gpu_ab": measured_2pol_gpu_s / max(cpu_wall_s, 1e-6),
        }
    else:
        cost_fields = {
            "estimated_4policy_gpu_sweep_s": est_4pol_gpu_s,
            "decision_speedup_vs_gpu_sweep": est_4pol_gpu_s / max(cpu_wall_s, 1e-6),
        }
    payload = {
        "environment": {
            "model_name": Path(args.model_path).name,
            "gpu_name": _detect_gpu_name(),
            "sglang_version": _detect_sglang_version(),
            "dataset": dataset_path.name,
            "max_total_tokens": args.max_total_tokens,
            "rounds": args.rounds,
        },
        "offline_recommendation": {
            "recommended_policy": rec_policy,
            "recommended_hit_rate_pct": rec_hit_pct,
            "lru_hit_rate_pct": lru_hit_pct,
            "gain_over_lru_pp": gain_over_lru,
            "status": rec_status,
            "total_sim_runs": total_sim_runs,
            "cpu_wall_time_s": cpu_wall_s,
        },
        "live_ab_summary": {
            "baseline_lru": base_avg,
            "recommended": rec_avg,
            "delta_recommended_vs_lru": {
                "hit_rate_gain_pp": rec_avg["hit_rate_pct"] - base_avg["hit_rate_pct"],
                "ttft_mean_change_pct": (rec_avg["ttft_mean_ms"] - base_avg["ttft_mean_ms"]) / base_avg["ttft_mean_ms"] * 100.0,
                "ttft_p50_change_pct": (rec_avg["ttft_p50_ms"] - base_avg["ttft_p50_ms"]) / base_avg["ttft_p50_ms"] * 100.0,
                "ttft_p90_change_pct": (rec_avg["ttft_p90_ms"] - base_avg["ttft_p90_ms"]) / base_avg["ttft_p90_ms"] * 100.0,
                "e2e_mean_change_pct": (rec_avg["e2e_mean_ms"] - base_avg["e2e_mean_ms"]) / base_avg["e2e_mean_ms"] * 100.0,
                "duration_change_pct": (rec_avg["duration_s"] - base_avg["duration_s"]) / base_avg["duration_s"] * 100.0,
                "throughput_gain_pct": (rec_avg["throughput_prompt_tok_s"] - base_avg["throughput_prompt_tok_s"]) / base_avg["throughput_prompt_tok_s"] * 100.0,
            },
            **cost_fields,
        },
        "runs": runs,
    }
    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
