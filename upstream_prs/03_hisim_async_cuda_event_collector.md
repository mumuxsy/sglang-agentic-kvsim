# Upstream PR Draft 3: Non-Blocking CUDA-Event Step Latency Collector and Native Overlap-Schedule Support for SGLang HiSim

Target repository: `sgl-project/sglang` (verified against `origin/main` at `26453563`)
Target package: `tools/sglang-simulator` (`sglang_simulator`)
Target modules:
- `tools/sglang-simulator/src/sglang_simulator/tools/collect_baseline/hooks.py`
- `tools/sglang-simulator/src/sglang_simulator/tools/collect_baseline/collect.py`
- `tools/sglang-simulator/test/test_async_cuda_event_collector.py`

## Motivation

Upstream `sglang-simulator-collect` currently wraps every `Scheduler.run_batch` invocation in two host-blocking `current_platform.synchronize()` calls (`hooks.py:353-357`) and hard-rejects `--enable-overlap-schedule` (`collect.py:57-61`).

Controlled 3-round interleaved A/B/C/D measurements on an RTX 4090 with `Qwen3-0.6B` show two direct consequences:
1. Under eager execution (`--disable-overlap-schedule`), blocking sync collection executes 5,872 host device-synchronization barriers across a 3-round Weka replay (`weka_eval_heldout @ 45056`), inflating end-to-end replay duration by `+2.00%` (`74.742s` vs `73.277s`), early first-5 E2E latency by `+6.64%`, and median decode step time from `15.265 ms` to `15.531 ms`.
2. Under SGLang's production default (`--enable-overlap-schedule` with CUDA Graph), upstream `sglang-simulator-collect` refuses to start at all, forcing operators to collect profiles on a non-production execution mode.

## Proposed Upstream Changes

Patch bundle: `upstream_prs/03_hisim_async_cuda_event_collector.patch`.

1. **Collector Mode Flag (`--collector-mode {sync,cuda_event,metadata_only}`)**:
   - Preserves `sync` as the default for backward compatibility with existing scripts.
   - Adds `cuda_event` mode using a pre-warmed `AsyncEventPool` (64 `torch.cuda.Event(enable_timing=True)` pairs recorded on the stream during warmup), hooking `model_worker.forward_batch_generation` on `torch.cuda.current_stream()` inside `forward_stream_ctx`, harvesting finished events via non-blocking `end_ev.query()`, and draining remaining tail events only inside `/stop_profile`.
   - Adds `metadata_only` mode for zero-GPU-timing request and batch-shape tracing.
2. **Native Overlap-Schedule Support**:
   - Relaxes the `--disable-overlap-schedule` CLI guard in `collect.py` so it applies only when `--collector-mode sync` is selected; `cuda_event` and `metadata_only` run natively with `--enable-overlap-schedule` and CUDA Graph enabled.
3. **Backward-Compatible JSONL Telemetry**:
   - Keeps `iter_latency` (seconds) populated from `gpu_forward_ms / 1000.0` so downstream `train_ml_time_predictor` scripts work unchanged.
   - Appends `gpu_forward_ms`, `wall_start_timestamp`, `wall_end_timestamp`, `wall_elapsed_ms`, `collector_mode`, `enable_overlap`, `sync_calls_during_active`, `events_harvested_async`, and `events_dropped`.

## Empirical Evidence on RTX 4090

In `sglang-agentic-kvsim`, the local production collector (`src/sglang_agentic_kvsim/simulator/async_collector.py`, using the same worker-forward CUDA stream hook) was benchmarked across 18 interleaved live RTX 4090 runs (sync baseline reproduced via local `sync` mode):
- **Overlap + CUDA Graph (`cuda_event` vs uninstrumented normal server)**: `0` host sync calls during active replay, `881.7 / 881.7` events asynchronously harvested, `0` dropped events, with 3-round mean end-to-end runtime (`65.215 ± 0.031s` vs `65.221 ± 0.013s`, `-0.01%`) within measurement noise.
- **Downstream Simulation Accuracy Gains**: Recalibrating with CUDA-Event profiles cut `Qwen3-1.7B` Weka 4x3 MAE from `1.3939 pp` to `0.7442 pp`, reduced Default Overlap + CUDA Graph non-cliff 8-cell MAE from `0.3060 pp` to `0.0463 pp` (`MaxAE 0.1889 pp`, 6/8 cells exact `0.0000 pp`), and achieved `0.6376 pp` MAE on an unseen blind Weka 4x3 suite and `0.3513 pp` MAE zero-shot on a real text-tokenized SWE-bench OpenHands 4x3 suite.
