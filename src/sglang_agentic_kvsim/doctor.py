from __future__ import annotations

import importlib
import importlib.metadata
import platform
import shutil
import subprocess
import sys
from typing import Any

from sglang_agentic_kvsim.presets import BUILTIN_SAMPLES, list_presets, resolve_sample_path


def _check_module(import_name: str, dist_name: str | None = None) -> dict[str, Any]:
    pkg = dist_name or import_name
    try:
        importlib.import_module(import_name)
        try:
            ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            ver = "installed"
        return {"installed": True, "version": ver}
    except ImportError:
        return {"installed": False, "version": None}


def _detect_gpu() -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "name": None}
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        if out:
            return {"available": True, "name": out.splitlines()[0].strip()}
    except (OSError, subprocess.SubprocessError):
        pass
    return {"available": False, "name": None}


def run_environment_doctor() -> dict[str, Any]:
    core = {
        "numpy": _check_module("numpy"),
        "pydantic": _check_module("pydantic"),
        "aiohttp": _check_module("aiohttp"),
        "scikit-learn": _check_module("sklearn", "scikit-learn"),
    }
    optional = {
        "torch": _check_module("torch"),
        "sglang": _check_module("sglang"),
        "sglang-simulator": _check_module("sglang_simulator", "sglang-simulator"),
        "transformers": _check_module("transformers"),
        "modelscope": _check_module("modelscope"),
    }
    presets = list_presets()
    samples = {}
    for key in BUILTIN_SAMPLES:
        try:
            resolved = resolve_sample_path(key)
            samples[key] = {"available": True, "path": str(resolved)}
        except FileNotFoundError:
            samples[key] = {"available": False, "path": None}

    hisim_ready = optional["torch"]["installed"] and optional["sglang"]["installed"] and optional["sglang-simulator"]["installed"]
    core_ready = all(v["installed"] for v in core.values()) and all(p["model_available"] and p["profile_available"] for p in presets)

    hints: list[str] = []
    if not hisim_ready:
        hints.append(
            "For closed-loop HiSim CPU simulation (`kvsim simulate`, `kvsim recommend`), install sglang and sglang-simulator (see README Quickstart)."
        )
    if not optional["transformers"]["installed"]:
        hints.append(
            'For real text trace tokenization (`kvsim convert-text-traces`), run: pip install "sglang-agentic-kvsim[text]"'
        )
    if not optional["modelscope"]["installed"]:
        hints.append(
            'For `ms://` ModelScope Hub datasets, run: pip install "sglang-agentic-kvsim[modelscope]"'
        )

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "core_ready": core_ready,
        "hisim_ready": hisim_ready,
        "gpu": _detect_gpu(),
        "core_dependencies": core,
        "optional_dependencies": optional,
        "bundled_presets": [
            {
                "name": p["name"],
                "ready": p["model_available"] and p["profile_available"],
                "description": p["description"],
            }
            for p in presets
        ],
        "bundled_samples": samples,
        "hints": hints,
    }


def render_doctor_report(report: dict[str, Any]) -> str:
    lines = [
        f"kvsim environment doctor (Python {report['python']} on {report['platform']})",
        "",
        "Core dependencies:",
    ]
    for name, info in report["core_dependencies"].items():
        mark = "OK" if info["installed"] else "MISSING"
        ver = f" ({info['version']})" if info["version"] else ""
        lines.append(f"  [{mark}] {name}{ver}")
    lines.append("")
    lines.append("Optional capabilities:")
    for name, info in report["optional_dependencies"].items():
        mark = "OK" if info["installed"] else "--"
        ver = f" ({info['version']})" if info["version"] else " (not installed)"
        lines.append(f"  [{mark}] {name}{ver}")
    gpu = report["gpu"]
    lines.append(f"  [{'OK' if gpu['available'] else '--'}] GPU: {gpu['name'] or 'CPU-only (supported for trace/MRC/HiSim simulation)'}")
    lines.append("")
    lines.append("Bundled presets (ready from any working directory):")
    for p in report["bundled_presets"]:
        lines.append(f"  [{'OK' if p['ready'] else 'MISSING'}] {p['name']}: {p['description']}")
    lines.append("")
    lines.append("Bundled sample datasets:")
    for key, info in report["bundled_samples"].items():
        lines.append(f"  [{'OK' if info['available'] else 'MISSING'}] {key}")
    lines.append("")
    lines.append(
        f"Summary: core={'READY' if report['core_ready'] else 'INCOMPLETE'}, "
        f"hisim_cpu_sim={'READY' if report['hisim_ready'] else 'NOT INSTALLED (trace/MRC/eval still ready)'}"
    )
    if report["hints"]:
        lines.append("")
        lines.append("Next steps:")
        for h in report["hints"]:
            lines.append(f"  - {h}")
    return "\n".join(lines)
