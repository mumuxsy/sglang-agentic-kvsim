from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    SimulationConfig,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import compute_dataset_statistics, load_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pure-CPU 256K context KV cache scale benchmark.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[262144, 524288, 1048576])
    parser.add_argument("--policies", nargs="+", default=["lru", "slru"])
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--chunked-prefill-size", type=int, default=8192)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    dataset = load_dataset(Path(args.dataset))
    stats = compute_dataset_statistics(dataset)
    results = []

    for cap in args.capacities:
        for pol_name in args.policies:
            pol = EvictionPolicy(pol_name)
            pcfg = {"protected_threshold": 2} if pol == EvictionPolicy.SLRU else None
            cfg = SimulationConfig(
                model_path=args.model_path,
                eviction_policy=pol,
                eviction_policy_config=pcfg,
                max_total_tokens=cap,
                page_size=args.page_size,
                chunked_prefill_size=args.chunked_prefill_size,
                max_prefill_tokens=32768,
                max_running_requests=32,
                send_priority=pol == EvictionPolicy.PRIORITY,
            )
            t0 = time.perf_counter()
            _, summary = run_closed_loop_simulation(dataset, cfg)
            elapsed = time.perf_counter() - t0
            child_rss_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
            row = {
                "policy": pol_name,
                "max_total_tokens": cap,
                "num_requests": summary.num_requests,
                "total_prompt_tokens": summary.total_prompt_tokens,
                "total_cached_tokens": summary.total_cached_tokens,
                "hit_rate_pct": round(summary.token_weighted_hit_rate * 100.0, 4),
                "simulated_duration_s": round(summary.duration_s, 3),
                "wall_time_s": round(elapsed, 3),
                "peak_worker_rss_mib": round(child_rss_mb, 1),
                "equiv_qwen3_0_6b_kv_gib": round(cap * 114688 / (1024**3), 2),
                "equiv_qwen3_32b_kv_gib": round(cap * 64 * 2 * 8 * 128 * 2 / (1024**3), 2),
            }
            results.append(row)
            print(
                f"[256K CPU {pol_name}@{cap}] hit={row['hit_rate_pct']:.2f}% "
                f"wall={row['wall_time_s']:.2f}s rss={row['peak_worker_rss_mib']:.0f}MiB "
                f"(equiv Qwen3-0.6B KV={row['equiv_qwen3_0_6b_kv_gib']}GiB, "
                f"Qwen3-32B KV={row['equiv_qwen3_32b_kv_gib']}GiB)",
                flush=True,
            )

    payload = {
        "dataset": Path(args.dataset).name,
        "dataset_stats": stats,
        "runs": results,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
