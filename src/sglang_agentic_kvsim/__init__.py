from __future__ import annotations

from sglang_agentic_kvsim.doctor import render_doctor_report, run_environment_doctor
from sglang_agentic_kvsim.evaluation import (
    compute_exact_lru_mrc,
    compute_shards_mrc,
    recommend_policies_for_dataset,
)
from sglang_agentic_kvsim.presets import (
    BUILTIN_PRESETS,
    BUILTIN_SAMPLES,
    list_presets,
    resolve_preset,
)
from sglang_agentic_kvsim.simulator import (
    EvictionPolicy,
    PredictorConfig,
    PredictorKind,
    SimulationConfig,
    run_closed_loop_simulation,
)
from sglang_agentic_kvsim.trace import (
    compute_dataset_statistics,
    load_dataset,
    save_dataset,
)

__version__ = "0.1.0"

__all__ = [
    "BUILTIN_PRESETS",
    "BUILTIN_SAMPLES",
    "EvictionPolicy",
    "PredictorConfig",
    "PredictorKind",
    "SimulationConfig",
    "__version__",
    "compute_dataset_statistics",
    "compute_exact_lru_mrc",
    "compute_shards_mrc",
    "list_presets",
    "load_dataset",
    "recommend_policies_for_dataset",
    "render_doctor_report",
    "resolve_preset",
    "run_closed_loop_simulation",
    "run_environment_doctor",
    "save_dataset",
]
