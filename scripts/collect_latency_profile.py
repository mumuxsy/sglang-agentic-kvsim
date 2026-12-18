from __future__ import annotations

import argparse
import json
from pathlib import Path

from sglang_agentic_kvsim.simulator.calibration import calibrate_server_latency


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect GPU step latency profile and fit predictor.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[32768, 65536])
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--chunked-prefill-size", type=int, default=2048)
    parser.add_argument("--mem-fraction-static", type=float, default=0.88)
    parser.add_argument("--enable-cuda-graph", action="store_true")
    parser.add_argument("--enable-overlap-schedule", action="store_true")
    parser.add_argument(
        "--collector-mode",
        choices=["cuda_event", "sync"],
        default="cuda_event",
    )
    parser.add_argument("--max-outlier-ratio", type=float, default=4.0)
    parser.add_argument("--steps-output", required=True)
    parser.add_argument("--model-output", required=True)
    parser.add_argument("--metrics-output", required=True)
    args = parser.parse_args()

    summary = calibrate_server_latency(
        model_path=args.model_path,
        dataset_path=args.dataset,
        capacities=args.capacities,
        model_output=Path(args.model_output),
        metrics_output=Path(args.metrics_output),
        steps_output=Path(args.steps_output),
        page_size=args.page_size,
        chunked_prefill_size=args.chunked_prefill_size,
        mem_fraction_static=args.mem_fraction_static,
        enable_cuda_graph=args.enable_cuda_graph,
        enable_overlap_schedule=args.enable_overlap_schedule,
        collector_mode=args.collector_mode,
        max_outlier_ratio=args.max_outlier_ratio,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
