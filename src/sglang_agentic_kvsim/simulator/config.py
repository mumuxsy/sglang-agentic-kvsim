from __future__ import annotations

import difflib
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sglang_agentic_kvsim.trace.schema import OutputReconciliationMode


class EvictionPolicy(StrEnum):
    LRU = "lru"
    SLRU = "slru"
    TLRU = "tlru"
    PRIORITY = "priority"


class PredictorKind(StrEnum):
    LINEAR = "linear"
    CALIBRATED_ML = "calibrated_ml"
    REPLAY_KNN = "replay_knn"


class PredictorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: PredictorKind = PredictorKind.LINEAR
    artifact_path: str | None = None
    base_ms: float = Field(default=2.0, ge=0.0)
    per_extend_token_ms: float = Field(default=0.03, ge=0.0)
    per_decode_token_ms: float = Field(default=0.0005, ge=0.0)
    decode_base_ms: float = Field(default=5.0, ge=0.0)
    knn_k: int = Field(default=3, ge=1)
    timing_scale: float = Field(default=1.0, gt=0.0)


class SimulationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_path: str
    tokenizer_path: str | None = None
    eviction_policy: EvictionPolicy = EvictionPolicy.LRU
    eviction_policy_config: dict[str, Any] | None = None
    custom_eviction_strategy: str | None = None
    custom_eviction_config: dict[str, Any] | None = None
    max_total_tokens: int = Field(gt=0)
    page_size: int = Field(default=16, gt=0)
    chunked_prefill_size: int | None = 2048
    max_prefill_tokens: int | None = 16384
    max_running_requests: int | None = 64
    schedule_policy: str = "fcfs"
    schedule_conservativeness: float = Field(default=1.0, gt=0.0)
    enable_priority_scheduling: bool = False
    send_priority: bool = False
    disable_overlap_schedule: bool = True
    enable_session_radix_cache: bool = False
    enable_hierarchical_cache: bool = False
    hicache_ratio: float | None = Field(default=None, gt=0.0)
    hicache_size: int = Field(default=0, ge=0)
    hicache_write_policy: str = "write_through"
    hicache_io_backend: str = "kernel"
    hicache_mem_layout: str = "page_first"
    max_mamba_cache_size: int | None = Field(default=None, gt=0)
    mamba_ssm_dtype: str | None = None
    mamba_track_interval: int | None = Field(default=None, gt=0)
    hybrid_cache_checkpoints_level: int | None = Field(default=None, ge=2, le=3)
    memory_read_bandwidth_gb: float | None = Field(default=None, gt=0.0)
    memory_write_bandwidth_gb: float | None = Field(default=None, gt=0.0)
    output_mode: OutputReconciliationMode = OutputReconciliationMode.FIXED_HISTORY
    strict_exact_output: bool = False
    ignore_cpu_overhead: bool = True
    record_cache_diagnostics: bool = True
    client_dispatch_gap_ms: float = Field(default=0.0, ge=0.0)
    predictor: PredictorConfig = Field(default_factory=PredictorConfig)

    @model_validator(mode="after")
    def validate_policy_config(self) -> SimulationConfig:
        if self.eviction_policy == EvictionPolicy.TLRU:
            cfg = self.eviction_policy_config or {}
            threshold = cfg.get("threshold")
            next_est = cfg.get("next_prompt_estimate")
            if threshold is None or next_est is None or threshold <= next_est or next_est < 0:
                raise ValueError(
                    "TLRU requires eviction_policy_config with threshold > next_prompt_estimate >= 0"
                )
        if self.eviction_policy == EvictionPolicy.SLRU and self.eviction_policy_config:
            protected = self.eviction_policy_config.get("protected_threshold", 2)
            if protected < 1:
                raise ValueError(f"SLRU protected_threshold must be >= 1, got {protected}")
        if self.custom_eviction_strategy is not None:
            from sglang_agentic_kvsim.simulator.custom_policies import CUSTOM_POLICY_SPECS

            key = self.custom_eviction_strategy.strip().lower()
            if key not in CUSTOM_POLICY_SPECS:
                available = ", ".join(sorted(CUSTOM_POLICY_SPECS))
                hint = difflib.get_close_matches(key, sorted(CUSTOM_POLICY_SPECS), n=1, cutoff=0.4)
                did_you_mean = f" Did you mean '{hint[0]}'?" if hint else ""
                raise ValueError(
                    f"Unknown custom_eviction_strategy '{self.custom_eviction_strategy}'.{did_you_mean} "
                    f"Available: {available}"
                )
            self.custom_eviction_strategy = key
        return self
