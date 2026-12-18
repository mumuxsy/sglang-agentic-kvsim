from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CUSTOM_BACKEND_NAME = "kvsim_custom"
ENV_POLICY_NAME = "KVSIM_CUSTOM_EVICTION_POLICY"
ENV_POLICY_CONFIG = "KVSIM_CUSTOM_EVICTION_CONFIG"


@dataclass(frozen=True)
class CustomPolicySpec:
    name: str
    summary: str
    default_config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CUSTOM_POLICY_SPECS: dict[str, CustomPolicySpec] = {
    "priority_slru": CustomPolicySpec(
        name="priority_slru",
        summary="Priority-tiered SLRU: protects higher-priority sessions, then multi-hit nodes within equal priority.",
        default_config={"protected_threshold": 2},
    ),
    "trunk_slru": CustomPolicySpec(
        name="trunk_slru",
        summary="Ancestor-aware SLRU with logical idle aging: fixes SGLang leaf-zero SLRU blind spot on active multi-turn sessions.",
        default_config={"protected_threshold": 2, "stale_window": 256.0},
    ),
    "ws_srpt": CustomPolicySpec(
        name="ws_srpt",
        summary="Agentic Working-Set SRPT: evicts stale sessions by LRU, and among active sessions retains older branches to completion to prevent cyclic LRU thrashing.",
        default_config={"stale_window": 256.0},
    ),
    "invested_ws": CustomPolicySpec(
        name="invested_ws",
        summary="Sunk-cost Working-Set Retention: evicts stale sessions by LRU, and among active sessions protects deeper prefix chains with higher recompute cost.",
        default_config={"stale_window": 256.0},
    ),
}

_ACTIVE_SPEC: tuple[str, dict[str, Any]] | None = None


def list_custom_policies() -> list[dict[str, Any]]:
    return [spec.to_dict() for spec in CUSTOM_POLICY_SPECS.values()]


def _current_logical_tick() -> float:
    from sglang.srt.mem_cache.unified_cache.components import base as comp_base

    return float(getattr(comp_base, "_LAST_ACCESS_TIME_COUNTER_FLOAT", 0.0))


def _walk_root_path(node: Any) -> list[Any]:
    path: list[Any] = []
    cur = node
    while cur is not None and getattr(cur, "parent", None) is not None:
        path.append(cur)
        cur = cur.parent
    return path


def _path_prefix_tokens(path: list[Any]) -> int:
    total = 0
    for item in path:
        key = getattr(item, "key", None)
        if key is not None:
            total += len(key)
    return total


def _session_branch_creation_time(path: list[Any], fallback: float) -> float:
    if not path:
        return fallback
    root_child = path[-1]
    if len(path) >= 2 and len(getattr(root_child, "children", {})) > 1:
        return float(getattr(path[-2], "creation_time", fallback))
    return float(getattr(root_child, "creation_time", fallback))


def build_custom_eviction_strategy(
    name: str,
    config: dict[str, Any] | None = None,
) -> Any:
    key = name.strip().lower()
    if key not in CUSTOM_POLICY_SPECS:
        available = ", ".join(sorted(CUSTOM_POLICY_SPECS))
        raise ValueError(f"Unknown custom eviction strategy '{name}'. Available: {available}")
    from sglang.srt.mem_cache.evict_policy import EvictionStrategy

    merged = {**CUSTOM_POLICY_SPECS[key].default_config, **(config or {})}

    if key == "priority_slru":
        protected_threshold = int(merged.get("protected_threshold", 2))

        class PrioritySLRUStrategy(EvictionStrategy):
            def get_priority(self, node: Any) -> tuple[int, int, float]:
                protected = 1 if int(getattr(node, "hit_count", 0)) >= protected_threshold else 0
                return (
                    int(getattr(node, "priority", 0)),
                    protected,
                    float(getattr(node, "last_access_time", 0.0)),
                )

        return PrioritySLRUStrategy()

    if key == "trunk_slru":
        protected_threshold = int(merged.get("protected_threshold", 2))
        stale_window = float(merged.get("stale_window", 256.0))

        class TrunkSLRUStrategy(EvictionStrategy):
            def get_priority(self, node: Any) -> tuple[int, int, int, float]:
                last_access = float(getattr(node, "last_access_time", 0.0))
                if (_current_logical_tick() - last_access) > stale_window:
                    return (0, 0, 0, last_access)
                path = _walk_root_path(node)
                max_hits = max((int(getattr(item, "hit_count", 0)) for item in path), default=0)
                protected = 1 if max_hits >= protected_threshold else 0
                return (1, int(getattr(node, "priority", 0)), protected, last_access)

        return TrunkSLRUStrategy()

    if key == "ws_srpt":
        stale_window = float(merged.get("stale_window", 256.0))

        class WorkingSetSRPTStrategy(EvictionStrategy):
            def get_priority(self, node: Any) -> tuple[int, int, float, float]:
                last_access = float(getattr(node, "last_access_time", 0.0))
                if (_current_logical_tick() - last_access) > stale_window:
                    return (0, 0, 0.0, last_access)
                path = _walk_root_path(node)
                branch_created = _session_branch_creation_time(
                    path, float(getattr(node, "creation_time", last_access))
                )
                return (
                    1,
                    int(getattr(node, "priority", 0)),
                    -branch_created,
                    last_access,
                )

        return WorkingSetSRPTStrategy()

    stale_window = float(merged.get("stale_window", 256.0))

    class InvestedWorkingSetStrategy(EvictionStrategy):
        def get_priority(self, node: Any) -> tuple[int, int, int, float]:
            last_access = float(getattr(node, "last_access_time", 0.0))
            if (_current_logical_tick() - last_access) > stale_window:
                return (0, 0, 0, last_access)
            path = _walk_root_path(node)
            prefix_tokens = _path_prefix_tokens(path)
            return (
                1,
                int(getattr(node, "priority", 0)),
                prefix_tokens,
                last_access,
            )

    return InvestedWorkingSetStrategy()


def _resolve_active_spec() -> tuple[str, dict[str, Any]]:
    if _ACTIVE_SPEC is not None:
        return _ACTIVE_SPEC
    env_name = os.getenv(ENV_POLICY_NAME, "").strip()
    if not env_name:
        raise RuntimeError(
            f"Custom tree core backend '{CUSTOM_BACKEND_NAME}' invoked without {ENV_POLICY_NAME}"
        )
    raw_cfg = os.getenv(ENV_POLICY_CONFIG, "").strip()
    cfg = json.loads(raw_cfg) if raw_cfg else {}
    return env_name, cfg


def register_custom_tree_core_backend() -> None:
    from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
        get_tree_core_factory,
        register_tree_core_backend,
    )

    if get_tree_core_factory(CUSTOM_BACKEND_NAME) is not None:
        return

    def _custom_tree_core_factory(params: Any, components: Any) -> Any:
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

        core = UnifiedTreeCore(params, components)
        policy_name, policy_cfg = _resolve_active_spec()
        core.eviction_strategy = build_custom_eviction_strategy(policy_name, policy_cfg)
        return core

    register_tree_core_backend(CUSTOM_BACKEND_NAME, _custom_tree_core_factory)


def set_active_custom_strategy(
    name: str | None,
    config: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    global _ACTIVE_SPEC
    previous = _ACTIVE_SPEC
    if name is None:
        _ACTIVE_SPEC = None
    else:
        key = name.strip().lower()
        if key not in CUSTOM_POLICY_SPECS:
            available = ", ".join(sorted(CUSTOM_POLICY_SPECS))
            raise ValueError(f"Unknown custom eviction strategy '{name}'. Available: {available}")
        _ACTIVE_SPEC = (key, dict(config or {}))
    return previous


def restore_active_custom_strategy(previous: tuple[str, dict[str, Any]] | None) -> None:
    global _ACTIVE_SPEC
    _ACTIVE_SPEC = previous


def prepare_sglang_custom_policy_env(
    strategy_name: str,
    strategy_config: dict[str, Any] | None = None,
    base_env: dict[str, str] | None = None,
    bootstrap_dir: Path | None = None,
) -> tuple[dict[str, str], Path]:
    key = strategy_name.strip().lower()
    if key not in CUSTOM_POLICY_SPECS:
        available = ", ".join(sorted(CUSTOM_POLICY_SPECS))
        raise ValueError(
            f"Unknown custom eviction strategy '{strategy_name}'. Available: {available}"
        )
    target_dir = bootstrap_dir or Path(tempfile.mkdtemp(prefix="kvsim_custom_policy_"))
    target_dir.mkdir(parents=True, exist_ok=True)
    hook_code = (
        "import importlib.abc\n"
        "import os\n"
        "import sys\n\n"
        "_TARGET = 'sglang.srt.mem_cache.unified_cache.tree_core_registry'\n\n"
        "class _KvsimLoaderWrapper(importlib.abc.Loader):\n"
        "    def __init__(self, inner):\n"
        "        self._inner = inner\n"
        "    def create_module(self, spec):\n"
        "        if hasattr(self._inner, 'create_module'):\n"
        "            return self._inner.create_module(spec)\n"
        "        return None\n"
        "    def exec_module(self, module):\n"
        "        self._inner.exec_module(module)\n"
        "        from sglang_agentic_kvsim.simulator.custom_policies import (\n"
        "            register_custom_tree_core_backend,\n"
        "        )\n"
        "        register_custom_tree_core_backend()\n\n"
        "class _KvsimRegistryFinder(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname != _TARGET:\n"
        "            return None\n"
        "        for finder in sys.meta_path:\n"
        "            if finder is self:\n"
        "                continue\n"
        "            spec = finder.find_spec(fullname, path, target)\n"
        "            if spec is not None and spec.loader is not None:\n"
        "                spec.loader = _KvsimLoaderWrapper(spec.loader)\n"
        "                return spec\n"
        "        return None\n\n"
        "if os.getenv('KVSIM_CUSTOM_EVICTION_POLICY'):\n"
        "    sys.meta_path.insert(0, _KvsimRegistryFinder())\n"
    )
    (target_dir / "sitecustomize.py").write_text(hook_code, encoding="utf-8")
    env = dict(os.environ if base_env is None else base_env)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{target_dir}{os.pathsep}{existing_pp}" if existing_pp else str(target_dir)
    env["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"] = CUSTOM_BACKEND_NAME
    env[ENV_POLICY_NAME] = key
    env[ENV_POLICY_CONFIG] = json.dumps(strategy_config or {}, sort_keys=True)
    return env, target_dir
