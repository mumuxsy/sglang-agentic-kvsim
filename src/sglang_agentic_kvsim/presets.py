from __future__ import annotations

import difflib
import json
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelPreset:
    name: str
    description: str
    model_subpath: str
    public_model_id: str
    predictor_kind: str
    profile_filename: str | None
    page_size: int = 16
    chunked_prefill_size: int = 2048
    enable_overlap_schedule: bool = False
    max_running_requests: int = 64
    max_mamba_cache_size: int | None = None
    mamba_ssm_dtype: str | None = None
    mamba_track_interval: int | None = None
    default_capacities: tuple[int, ...] = (28672, 45056, 65536)


BUILTIN_PRESETS: dict[str, ModelPreset] = {
    "qwen3-0.6b-rtx4090": ModelPreset(
        name="qwen3-0.6b-rtx4090",
        description="Qwen3-0.6B eager on RTX 4090 (CUDA-Event calibrated, page_size=16)",
        model_subpath="models/qwen3_0_6b",
        public_model_id="Qwen/Qwen3-0.6B",
        predictor_kind="calibrated_ml",
        profile_filename="qwen3_0_6b_rtx4090_event_latency.json",
        page_size=16,
        chunked_prefill_size=2048,
        enable_overlap_schedule=False,
        default_capacities=(28672, 45056, 65536),
    ),
    "qwen3-0.6b-rtx4090-sync": ModelPreset(
        name="qwen3-0.6b-rtx4090-sync",
        description="Qwen3-0.6B eager on RTX 4090 (sync-calibrated primary 4x5/heldout benchmark profile)",
        model_subpath="models/qwen3_0_6b",
        public_model_id="Qwen/Qwen3-0.6B",
        predictor_kind="calibrated_ml",
        profile_filename="qwen3_0_6b_rtx4090_latency.json",
        page_size=16,
        chunked_prefill_size=2048,
        enable_overlap_schedule=False,
        default_capacities=(28672, 45056, 65536),
    ),
    "qwen3-0.6b-rtx4090-overlap-cg": ModelPreset(
        name="qwen3-0.6b-rtx4090-overlap-cg",
        description="Qwen3-0.6B default overlap + CUDA Graph on RTX 4090 (CUDA-Event calibrated)",
        model_subpath="models/qwen3_0_6b",
        public_model_id="Qwen/Qwen3-0.6B",
        predictor_kind="calibrated_ml",
        profile_filename="qwen3_0_6b_rtx4090_overlap_cg_event_latency.json",
        page_size=16,
        chunked_prefill_size=2048,
        enable_overlap_schedule=True,
        default_capacities=(28672, 45056, 65536),
    ),
    "qwen3-1.7b-rtx4090": ModelPreset(
        name="qwen3-1.7b-rtx4090",
        description="Qwen3-1.7B eager on RTX 4090 (CUDA-Event calibrated, page_size=16)",
        model_subpath="models/qwen3_1_7b",
        public_model_id="Qwen/Qwen3-1.7B",
        predictor_kind="calibrated_ml",
        profile_filename="qwen3_1_7b_rtx4090_event_latency.json",
        page_size=16,
        chunked_prefill_size=2048,
        enable_overlap_schedule=False,
        default_capacities=(32768, 53248, 77824),
    ),
    "qwen3.5-4b-rtx4090": ModelPreset(
        name="qwen3.5-4b-rtx4090",
        description="Qwen3.5-4B Hybrid Gated DeltaNet + Full Attention (24 linear + 8 full, 262K native) on RTX 4090",
        model_subpath="models/qwen3_5_4b",
        public_model_id="Qwen/Qwen3.5-4B",
        predictor_kind="calibrated_ml",
        profile_filename="qwen3_5_4b_rtx4090_event_latency.json",
        page_size=16,
        chunked_prefill_size=2048,
        enable_overlap_schedule=False,
        max_running_requests=24,
        max_mamba_cache_size=96,
        mamba_ssm_dtype="bfloat16",
        mamba_track_interval=256,
        default_capacities=(28672, 45056, 60048),
    ),
    "qwen3-256k-cpu": ModelPreset(
        name="qwen3-256k-cpu",
        description="28-layer 256K-context config-only linear scaling fixture (no weights needed; 1M slots = 256 GiB Qwen3-32B KV equiv)",
        model_subpath="models/qwen3_256k",
        public_model_id="Qwen/Qwen3-32B",
        predictor_kind="linear",
        profile_filename=None,
        page_size=16,
        chunked_prefill_size=8192,
        enable_overlap_schedule=False,
        default_capacities=(131072, 262144, 524288, 1048576),
    ),
}

BUILTIN_SAMPLES: dict[str, str] = {
    "sample:weka-mini": "sample/weka_mini.jsonl.gz",
    "sample:swebench-mini": "sample/swebench_mini.jsonl.gz",
    "sample:deepseek-flash-mini": "sample/deepseek_flash_mini.jsonl.gz",
    "sample:synthetic": "sample/synthetic_reconciliation.json",
}


def _assets_root() -> Path:
    root = Path(str(resources.files("sglang_agentic_kvsim").joinpath("assets")))
    if root.is_dir():
        return root
    raise FileNotFoundError(
        f"Bundled kvsim assets directory not found at {root}. Reinstall sglang-agentic-kvsim."
    )


def resolve_sample_path(source: str | Path) -> Path | str:
    if isinstance(source, Path):
        return source
    if source in BUILTIN_SAMPLES:
        target = _assets_root() / BUILTIN_SAMPLES[source]
        if not target.is_file():
            raise FileNotFoundError(f"Bundled sample '{source}' missing at {target}")
        return target
    if source.startswith("sample:"):
        available = ", ".join(sorted(BUILTIN_SAMPLES))
        hint = difflib.get_close_matches(source, sorted(BUILTIN_SAMPLES), n=1, cutoff=0.45)
        did_you_mean = f" Did you mean '{hint[0]}'?" if hint else ""
        raise ValueError(f"Unknown sample URI '{source}'.{did_you_mean} Available samples: {available}")
    return source


def list_presets() -> list[dict[str, Any]]:
    root = _assets_root()
    rows: list[dict[str, Any]] = []
    for preset in BUILTIN_PRESETS.values():
        model_dir = root / preset.model_subpath
        profile_path = root / "profiles" / preset.profile_filename if preset.profile_filename else None
        rows.append(
            {
                **asdict(preset),
                "model_available": (model_dir / "config.json").is_file(),
                "profile_available": True if profile_path is None else profile_path.is_file(),
            }
        )
    return rows


def resolve_preset(name: str) -> dict[str, Any]:
    if name not in BUILTIN_PRESETS:
        available = ", ".join(sorted(BUILTIN_PRESETS))
        hint = difflib.get_close_matches(name, sorted(BUILTIN_PRESETS), n=1, cutoff=0.4)
        did_you_mean = f" Did you mean '{hint[0]}'?" if hint else ""
        raise ValueError(f"Unknown preset '{name}'.{did_you_mean} Available presets: {available}")
    preset = BUILTIN_PRESETS[name]
    root = _assets_root()
    model_dir = root / preset.model_subpath
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Bundled model config missing for preset '{name}': {model_dir}")
    profile_path: Path | None = None
    calibrated_dispatch_gap_ms = 0.0
    if preset.profile_filename is not None:
        profile_path = root / "profiles" / preset.profile_filename
        if not profile_path.is_file():
            raise FileNotFoundError(
                f"Bundled latency profile missing for preset '{name}': {profile_path}"
            )
        meta = json.loads(profile_path.read_text(encoding="utf-8")).get("metadata") or {}
        calibrated_dispatch_gap_ms = float(meta.get("client_dispatch_gap_ms", 0.0))
    return {
        "name": preset.name,
        "description": preset.description,
        "model_path": str(model_dir),
        "public_model_id": preset.public_model_id,
        "predictor_kind": preset.predictor_kind,
        "predictor_artifact": str(profile_path) if profile_path is not None else None,
        "page_size": preset.page_size,
        "chunked_prefill_size": preset.chunked_prefill_size,
        "enable_overlap_schedule": preset.enable_overlap_schedule,
        "max_running_requests": preset.max_running_requests,
        "max_mamba_cache_size": preset.max_mamba_cache_size,
        "mamba_ssm_dtype": preset.mamba_ssm_dtype,
        "mamba_track_interval": preset.mamba_track_interval,
        "client_dispatch_gap_ms": 0.0,
        "calibrated_dispatch_gap_ms": calibrated_dispatch_gap_ms,
        "default_capacities": list(preset.default_capacities),
    }
