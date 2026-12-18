from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EffectiveServerConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_path: str
    radix_eviction_policy: str = "lru"
    radix_eviction_policy_config: dict[str, Any] | None = None
    max_total_tokens: int
    page_size: int = 1
    chunked_prefill_size: int | None = None
    max_prefill_tokens: int | None = None
    schedule_policy: str = "fcfs"
    enable_priority_scheduling: bool = False
    disable_overlap_schedule: bool = False
    enable_session_radix_cache: bool = False
    max_running_requests: int | None = None
    schedule_conservativeness: float = 1.0
    attention_backend: str | None = None
    disable_cuda_graph: bool | None = None
    disable_decode_cuda_graph: bool | None = None
    disable_prefill_cuda_graph: bool | None = None
    enable_mixed_chunk: bool | None = None
    enable_hierarchical_cache: bool = False
    hicache_ratio: float | None = None
    hicache_size: int | None = None
    hicache_write_policy: str | None = None
    hicache_io_backend: str | None = None
    hicache_mem_layout: str | None = None
    max_mamba_cache_size: int | None = None
    mamba_ssm_dtype: str | None = None
    mamba_track_interval: int | None = None
    hybrid_cache_checkpoints_level: int | None = None


class PrometheusSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp_s: float
    prompt_tokens_total: float = 0.0
    generation_tokens_total: float = 0.0
    cached_tokens_device_total: float = 0.0
    cached_tokens_host_total: float = 0.0
    cached_tokens_storage_total: float = 0.0
    cached_tokens_all_total: float = 0.0
    cache_hit_rate_gauge: float | None = None


class RequestExecutionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    session_id: str
    trace_id: str
    turn_id: str
    turn_index: int
    role: str = "main"
    priority: int = 0
    logical_ready_time_s: float | None = None
    submit_time_s: float
    queue_end_time_s: float | None = None
    first_token_time_s: float | None = None
    finish_time_s: float
    ttft_s: float | None = None
    e2e_latency_s: float
    expected_input_len: int
    prompt_tokens: int
    expected_output_len: int
    completion_tokens: int
    cached_tokens: int
    cached_tokens_device: int | None = None
    cached_tokens_host: int | None = None
    cached_tokens_storage: int | None = None
    first_chunk_cached_tokens: int | None = None
    input_sha256: str
    output_sha256: str | None = None
    output_token_ids: list[int] | None = None
    prefix_lcp_with_prev_turn: int | None = None
    retracted: bool = False
    success: bool = True
    error: str | None = None
    evictable_size_at_admit: int | None = None
    protected_size_at_admit: int | None = None
    free_tokens_at_admit: int | None = None
    evicted_tokens_before_admit: int = 0


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runner_kind: str
    dataset_name: str
    policy: str
    policy_config: dict[str, Any] | None = None
    max_total_tokens: int
    page_size: int
    num_requests: int
    num_succeeded: int
    num_failed: int
    total_prompt_tokens: int
    total_cached_tokens: int
    total_cached_tokens_device: int | None = None
    total_cached_tokens_host: int | None = None
    total_completion_tokens: int
    token_weighted_hit_rate: float
    device_token_weighted_hit_rate: float | None = None
    host_token_weighted_hit_rate: float | None = None
    prometheus_delta_hit_rate: float | None = None
    gauge_mean_hit_rate: float | None = None
    duration_s: float
    wall_time_s: float
    predictor_fallback_rate: float | None = None
    server_config: EffectiveServerConfig | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
