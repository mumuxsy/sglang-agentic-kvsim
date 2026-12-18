from __future__ import annotations

import os
from array import array
from dataclasses import dataclass, field
from pathlib import Path

from sglang_agentic_kvsim.replay.records import EffectiveServerConfig, RequestExecutionRecord
from sglang_agentic_kvsim.trace.schema import AgenticTraceDataset
from sglang_agentic_kvsim.trace.token_codec import DeterministicBlockTokenCodec, token_ids_sha256

from .closed_loop import ClosedLoopAgenticEngine, ScheduledTurnSpec
from .config import SimulationConfig
from .custom_policies import (
    CUSTOM_BACKEND_NAME,
    register_custom_tree_core_backend,
    restore_active_custom_strategy,
    set_active_custom_strategy,
)
from .predictor import CalibratedBatchLatencyModel, hisim_predictor_factory


@dataclass
class _Request:
    spec: ScheduledTurnSpec
    admitted: float | None = None
    first_token: float | None = None
    diagnostics: dict = field(default_factory=dict)

    def finish(self, req, now: float) -> RequestExecutionRecord:
        s = self.spec
        outputs = list(req.output_ids_through_stop)
        if outputs != s.expected_output_ids:
            raise RuntimeError(
                f"Unexpected output tokens for {s.request_id}: {len(outputs)} vs {s.output_len}"
            )
        dev_hits = int(getattr(req, "cached_tokens_device", 0))
        host_hits = int(getattr(req, "cached_tokens_host", 0))
        storage_hits = int(getattr(req, "cached_tokens_storage", 0))
        if req.cached_tokens > 0 and dev_hits == 0 and host_hits == 0 and storage_hits == 0:
            dev_hits = int(req.cached_tokens)
        return RequestExecutionRecord(
            request_id=s.request_id,
            session_id=s.session_id,
            trace_id=s.trace_id,
            turn_id=s.turn_id,
            turn_index=s.turn_index,
            role=s.role,
            priority=s.priority,
            submit_time_s=s.submit_time_s,
            queue_end_time_s=self.admitted,
            first_token_time_s=self.first_token,
            finish_time_s=now,
            ttft_s=self.first_token - s.submit_time_s if self.first_token is not None else None,
            e2e_latency_s=now - s.submit_time_s,
            expected_input_len=len(s.input_ids),
            prompt_tokens=len(req.origin_input_ids),
            expected_output_len=s.output_len,
            completion_tokens=len(outputs),
            cached_tokens=req.cached_tokens,
            cached_tokens_device=dev_hits,
            cached_tokens_host=host_hits,
            cached_tokens_storage=storage_hits,
            input_sha256=s.input_sha256,
            output_sha256=token_ids_sha256(outputs),
            prefix_lcp_with_prev_turn=s.prefix_lcp_with_prev_turn,
            retracted=req.retracted_stain,
            **self.diagnostics,
        )


def _server_args(config: SimulationConfig):
    from sglang.srt.server_args import ServerArgs
    from sglang_simulator.compat import apply_simulator_server_args
    from sglang_simulator.simulation.sglang.parallel import simulation_server_args

    fields = config.model_dump(
        include={
            "model_path",
            "tokenizer_path",
            "max_total_tokens",
            "page_size",
            "chunked_prefill_size",
            "max_prefill_tokens",
            "max_running_requests",
            "schedule_policy",
            "schedule_conservativeness",
            "enable_priority_scheduling",
            "disable_overlap_schedule",
            "enable_session_radix_cache",
            "enable_hierarchical_cache",
        }
    )
    if config.enable_hierarchical_cache:
        fields.update(
            hicache_ratio=config.hicache_ratio,
            hicache_size=config.hicache_size,
            hicache_write_policy=config.hicache_write_policy,
            hicache_io_backend=config.hicache_io_backend,
            hicache_mem_layout=config.hicache_mem_layout,
        )
    if config.max_mamba_cache_size is not None:
        fields["max_mamba_cache_size"] = config.max_mamba_cache_size
    if config.mamba_ssm_dtype is not None:
        fields["mamba_ssm_dtype"] = config.mamba_ssm_dtype
    if config.mamba_track_interval is not None:
        fields["mamba_track_interval"] = config.mamba_track_interval
    if config.hybrid_cache_checkpoints_level is not None:
        fields["hybrid_cache_checkpoints_level"] = config.hybrid_cache_checkpoints_level
    fields.update(
        device="cpu",
        load_format="dummy",
        random_seed=42,
        radix_eviction_policy=config.eviction_policy.value,
        radix_eviction_policy_config=config.eviction_policy_config,
    )
    apply_simulator_server_args(fields)
    args = simulation_server_args(ServerArgs(**fields))
    args.check_server_args()
    resolved = args.resolved_dict()
    return args, EffectiveServerConfig(**{key: resolved[key] for key in fields})


def run_hisim(dataset: AgenticTraceDataset, config: SimulationConfig):
    raw_mp = config.model_path.strip()
    looks_local = (
        raw_mp.startswith(("/", "./", "../", "~"))
        or "\\" in raw_mp
        or raw_mp.count("/") > 1
    )
    if looks_local and not Path(raw_mp).expanduser().exists():
        raise FileNotFoundError(
            f"Local model path not found: {config.model_path!r}. "
            "Use --preset <name> (see `kvsim presets`) or pass an existing directory / HuggingFace 'org/model' ID."
        )
    from sglang_simulator.simulation.sglang.hook_bootstrap import install_simulator_runtime_hooks

    install_simulator_runtime_hooks()

    import torch
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels
    from sglang.srt.managers.scheduler_components.request_receiver import SchedulerRequestReceiver
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.runtime_context import SpawnRanks, publish
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.server_args import PortArgs
    from sglang_simulator.simulation.manager import ConfigManager, StateManager
    from sglang_simulator.simulation.sglang.scheduler import C_SchedulerHook, request_stats_manager

    latency = CalibratedBatchLatencyModel(config.predictor)
    platform_cfg: dict = {"accelerator": {"name": "cpu"}}
    if config.memory_read_bandwidth_gb is not None:
        platform_cfg["memory_read_bandwidth_gb"] = config.memory_read_bandwidth_gb
    if config.memory_write_bandwidth_gb is not None:
        platform_cfg["memory_write_bandwidth_gb"] = config.memory_write_bandwidth_gb
    ConfigManager._raw_config = {
        "scheduler": {"ignore_cpu_overhead": True},
        "platform": platform_cfg,
    }
    ConfigManager.get_inference_time_predictor = hisim_predictor_factory(latency)
    args, effective = _server_args(config)
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    dispatcher = ClosedLoopAgenticEngine(
        dataset,
        DeterministicBlockTokenCodec.from_metadata(dataset.metadata),
        config.output_mode,
        strict_exact_output=config.strict_exact_output,
        client_dispatch_gap_s=config.client_dispatch_gap_ms / 1000.0,
    )
    active: dict[str, _Request] = {}
    order = []
    records = {}
    evicted = 0
    clock = StateManager.get_global_clock
    scheduler_holder: list = [None]

    def init_ipc(self, port_args):
        self.load_snapshot_writer = self.recv_from_tokenizer = None
        self.ipc_channels = SchedulerIpcChannels.create(
            port_args=port_args,
            is_rank_zero=False,
            skip_tokenizer_init=self.skip_tokenizer_init,
            metrics_enabled=False,
            enable_scripted_runtime=False,
        )

    def receive(self, local_reqs):
        dispatcher.check_deadlock()
        next_time = dispatcher.next_event_time()
        if not active and next_time is not None and next_time > clock():
            StateManager.set_global_clock(next_time)
        requests = list(local_reqs)
        for s in dispatcher.pop_ready(clock()):
            active[s.request_id] = _Request(s)
            order.append(s.request_id)
            params = SamplingParams(max_new_tokens=s.output_len, ignore_eos=True, temperature=0.0)
            params.normalize(None)
            requests.append(
                TokenizedGenerateReqInput(
                    rid=s.request_id,
                    input_text=None,
                    input_ids=array("q", s.input_ids),
                    input_embeds=None,
                    mm_inputs=None,
                    token_type_ids=None,
                    sampling_params=params,
                    priority=s.priority if config.send_priority else None,
                    return_logprob=False,
                    logprob_start_len=-1,
                    top_logprobs_num=0,
                    token_ids_logprob=None,
                    stream=False,
                )
            )
        return requests

    init_new = ForwardBatch.init_new

    def forward(cls, batch, *args, **kwargs):
        result = init_new(batch, *args, **kwargs)
        result.output_reqs = list(batch.reqs)
        return result

    def _in_flight_tokens(rid: str) -> int:
        sched = scheduler_holder[0]
        if sched is None:
            return 0
        inflight_steps = getattr(sched, "inflight_steps", None)
        if inflight_steps:
            batches = [getattr(step, "batch", None) for step in inflight_steps]
        else:
            queue = getattr(sched, "result_queue", None)
            batches = [item[0] for item in queue] if queue else []
        pending = 0
        for prev_batch in batches:
            if prev_batch is None:
                continue
            is_ext = bool(getattr(prev_batch.forward_mode, "is_extend", lambda: False)())
            chunked = getattr(prev_batch, "chunked_req", None) if is_ext else None
            chunked_rid = chunked.rid if chunked is not None else None
            if rid != chunked_rid and any(r.rid == rid for r in prev_batch.reqs):
                pending += 1
        return pending

    def sample(self, logits, forward_batch):
        tokens = [
            dispatcher.expected_output_token(
                req.rid, len(req.output_ids) + _in_flight_tokens(req.rid)
            )
            if req.rid in active
            else 0
            for req in forward_batch.output_reqs
        ]
        return torch.tensor(tokens, dtype=torch.int64, device=self.device)

    original_evict = UnifiedRadixCache._evict

    def evict(self, *args, **kwargs):
        nonlocal evicted
        result = original_evict(self, *args, **kwargs)
        evicted += result.num_tokens_evicted
        return result

    original_add = PrefillAdder.add_one_req

    def admit(self, req, *args, **kwargs):
        state = active[req.rid]
        before = len(self.can_run_list)
        result = original_add(self, req, *args, **kwargs)
        if state.admitted is None and len(self.can_run_list) > before:
            state.admitted = clock()
            if config.record_cache_diagnostics:
                state.diagnostics.update(
                    first_chunk_cached_tokens=req.prefix_len,
                    evictable_size_at_admit=self.tree_cache.evictable_size(),
                    protected_size_at_admit=self.tree_cache.protected_size(),
                    free_tokens_at_admit=self.token_to_kv_pool_allocator.available_size(),
                    evicted_tokens_before_admit=evicted,
                )
        return result

    original_process = Scheduler.process_batch_result

    def process(self, batch, result):
        original_process(self, batch, result)
        C_SchedulerHook.ITERATION_STATS.clear()
        now = clock()
        for req in batch.reqs:
            state = active.get(req.rid)
            if state is None:
                continue
            if state.spec.output_len and req.output_ids and state.first_token is None:
                state.first_token = now
            if req.finished():
                records[req.rid] = state.finish(req, now)
                del active[req.rid]
                request_stats_manager.stats.pop(req.rid, None)
                release_now = now + 1e-6 if self.waiting_queue else now
                dispatcher.on_turn_finished(req.rid, release_now)
        if not dispatcher.has_pending_work():
            self.gracefully_exit = True

    def idle(self):
        if active:
            raise RuntimeError(f"SGLang could not schedule requests: {list(active)}")

    Scheduler.init_ipc_channels = init_ipc
    SchedulerRequestReceiver.recv_requests = receive
    ForwardBatch.init_new = classmethod(forward)
    ModelRunner.sample = sample
    UnifiedRadixCache._evict = evict
    PrefillAdder.add_one_req = admit
    Scheduler.process_batch_result = process
    Scheduler.on_idle = idle
    prev_backend_env = os.environ.get("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND")
    prev_custom_spec = None
    if config.custom_eviction_strategy is not None:
        register_custom_tree_core_backend()
        prev_custom_spec = set_active_custom_strategy(
            config.custom_eviction_strategy, config.custom_eviction_config
        )
        os.environ["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"] = CUSTOM_BACKEND_NAME
    scheduler = None
    try:
        scheduler = Scheduler(args, PortArgs.init_new(args))
        scheduler_holder[0] = scheduler
        scheduler.run_event_loop()
    finally:
        if config.custom_eviction_strategy is not None:
            restore_active_custom_strategy(prev_custom_spec)
            if prev_backend_env is None:
                os.environ.pop("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", None)
            else:
                os.environ["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"] = prev_backend_env
        if scheduler is not None:
            scheduler.release_host_resources()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    return [records[rid] for rid in order], effective, latency.get_metrics(), evicted
