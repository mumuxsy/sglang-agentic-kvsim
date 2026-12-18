# Contributing to `sglang-agentic-kvsim`

Thank you for your interest in contributing to `sglang-agentic-kvsim`.

## Development Setup

Install the package in editable mode with developer tools:

```bash
pip install -e ".[dev]"
```

For full closed-loop HiSim CPU simulation and live GPU replay, install `sglang` and `sglang-simulator`, then verify the environment:

```bash
kvsim doctor
```

## Coding & Quality Checks

Before opening a pull request, run:

```bash
pytest -q
ruff check src tests scripts
python3 scripts/verify_release_manifest.py
```

Key repository conventions:
- Keep core trace, MRC, evaluation, preset, and CLI modules importable in pure Python without requiring `torch`, `sglang`, or `sglang_simulator`.
- Preserve third-party dataset licensing metadata (for example, `CC-BY-4.0` for SWE-bench trajectories) and never relabel external corpora.
- Do not commit local filesystem paths, credentials, large model weights, or temporary run caches.
- When adding a new custom eviction strategy, register it in `src/sglang_agentic_kvsim/simulator/custom_policies.py` and include both unit tests and a live SGLang verification run.

## Submitting Upstream SGLang Patches

Changes intended for `sgl-project/sglang` should be kept as minimal, stack-verified `.patch` files under `upstream_prs/` with clear verification notes in `upstream_prs/PATCH_VERIFICATION.md`.
