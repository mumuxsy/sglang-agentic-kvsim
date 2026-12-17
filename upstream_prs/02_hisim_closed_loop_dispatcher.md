# Upstream PR Draft 2: Closed-Loop Agentic Event Dispatcher and Deterministic Output Sampler for SGLang HiSim

Target repository: `sgl-project/sglang` (pinned reference commit `a0646f11`, 2026-12-16)  
Target package: `tools/sglang-simulator` (`sglang_simulator`)  
Target modules:
- `tools/sglang-simulator/src/sglang_simulator/simulation/sglang/scheduler.py` (`ReqDispatcher`, `C_SchedulerHook`)
- `tools/sglang-simulator/src/sglang_simulator/simulation/sglang/model_runner.py` (`C_ModelRunnerHook`)
- `tools/sglang-simulator/src/sglang_simulator/time_predictor/ml.py`

## Motivation

SGLang HiSim (`tools/sglang-simulator`) already executes SGLang's production `Scheduler`, `PrefillAdder`, `TokenToKVPoolAllocator`, and `UnifiedRadixCache` (including `lru`, `slru`, `tlru`, and `priority` eviction policies) on pure CPU with dummy weights. However, simulating closed-loop multi-turn agentic workloads currently encounters three structural limitations:

1. **Open-loop arrival assumption in `ReqDispatcher`**: Upstream `OFFLINE` mode expects all `total_request` entries to be queued before the event loop begins and pops strictly by static arrival timestamp. Multi-turn conversations and subagent fan-out/join graphs (`submit(t_{k+1}) = finish(t_k) + think_time_k`, `spawn(child) = finish(parent_turn) + spawn_delay`, `join(parent_next) = max(finish(children)) + think_time`) cannot be represented without either breaking causal dependencies or deadlocking `ReqDispatcher`.
2. **Constant-token stub sampling in `ModelRunner.sample`**: Upstream HiSim returns `torch.ones(...)` for every decoded token. When an agentic trace spans multiple turns and caches output KV alongside prompt KV (which `UnifiedRadixCache.cache_finished_req` splits at the prompt boundary with `priority + 1`), constant `1` output tokens can spuriously collide with synthetic token IDs or fail exact-output reconciliation.
3. **Cache eviction telemetry under allocation pressure**: Under KV pool pressure, `UnifiedRadixCache` invokes `_evict` directly on the allocation path rather than always passing through public `evict()`, making per-admission eviction diagnostics invisible unless `_evict` is instrumented.

## Proposed Upstream Integration

All mechanisms below have been implemented and validated end-to-end in `sglang-agentic-kvsim` (`src/sglang_agentic_kvsim/simulator/{closed_loop,hisim_hooks,predictor,runner}.py`) against live RTX 4090 SGLang 1.0.0 servers across `lru`, `slru`, `tlru`, and `priority`:

1. **DAG-aware `ClosedLoopDispatcher` mode in `scheduler.py`**:
   - Maintain a deterministic min-heap keyed by `(ready_time_s, topological_order, request_id)` so simultaneous events break ties identically across runs without wall-clock `time.time_ns()` noise.
   - Advance `StateManager.set_global_clock(next_event_time)` immediately when `active` is empty and pending future arrivals or think-time completions exist, eliminating idle-tick drift (`IDLE_CLOCK_STEP_S`).
   - Expose `on_request_finished(rid, sim_now)` from `Scheduler.process_batch_result` to release dependent next turns and spawned subagent sessions into the ready heap.
   - Enforce a zero-parameter one-tick asynchronous turnaround causality guard (`release_now = now + 1e-6 if self.waiting_queue else now`): when `waiting_queue` is non-empty at the end of step `k`, a zero-think closed-loop follow-up cannot physically complete its HTTP/ZMQ round-trip before step `k+1` drains the already-waiting queue. Under `--enable-priority-scheduling` and `--schedule-policy lpm`, omitting this guard allows freshly finished turns to jump ahead of waiting requests on the identical tick (`-16.29 pp` error on `priority` scheduling); adding this 2-line invariant eliminates the teleportation artifact (`0.0000 pp` error on `priority` scheduling) while leaving cache hit rates bit-for-bit unchanged across all 32 FCFS core evaluation cells (0/32 changed on full CPU re-verification).
   - Include an explicit cycle/deadlock detector before simulation starts and when the scheduler goes idle with unfinished dependents.
2. **Deterministic per-step output token hook in `model_runner.py`**:
   - Capture `[(req.rid, len(req.output_ids)) for req in batch.reqs]` inside `ForwardBatch.init_new`.
   - Support two explicit output reconciliation modes in `ModelRunner.sample`:
     - `FIXED_HISTORY` (default for block-hashed Weka traces): emit deterministic non-colliding token IDs from a reserved range outside the prompt codec alphabet so output tokens never cause false prefix hits across turns.
     - `EXACT_OUTPUT`: emit recorded `output_token_ids[step]` so multi-turn prompt+output KV reuse matches live deterministic greedy decoding token-for-token.
3. **Physics-backbone `Ridge-5` + `GBR-50` residual + inter-step scheduler overhead latency predictor**:
   - Fit separate non-negative `Ridge-5` backbones plus 50-tree `GBR` residual models on scale-normalized batch features `(batch_size, sum_extend_tokens, sum_prefix_tokens, max_seq_len, quadratic_attention_work)` and 9 extended batch-shape features from `sglang-simulator-collect` `schedule_batch.jsonl`, plus active back-to-back inter-step scheduler loop overhead extracted from step timestamps.
   - Apply clamped feature inputs with smooth exponential decay (`exp(-dist)`) outside the calibration bounding box so predictions transition continuously across the boundary into the monotonic positive `Ridge-5` extrapolation regime (eliminating boundary cliffs while remaining pure-JSON serializable with zero pickle dependency).
4. **Process-isolated runner (`subprocess.run`)**:
   - Because SGLang's runtime context, `StateManager`, and `C_SchedulerHook` retain process-global singletons, running each simulation inside an isolated worker subprocess guarantees bit-for-bit reproducibility across back-to-back policy/capacity sweeps and works cleanly from CLI, scripts, and interactive notebooks.

## Reference Calibration Results

Calibration accuracy, ablation, and cross-configuration robustness results comparing this closed-loop HiSim extension against live RTX 4090 SGLang 1.0.0 across `lru`, `slru`, `tlru`, `priority`, `lpm`, `--enable-priority-scheduling`, and `page_size=1` are documented in the project README, `reports/matrix_weka_4x5_report.md`, `reports/heldout_weka_4x3_report.md`, and `reports/cross_config_verification.md`.
