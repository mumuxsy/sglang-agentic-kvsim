#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_VENV="$(mktemp -d -t kvsim_clean_venv_XXXXXX)"
cleanup() {
  rm -rf "$TMP_VENV"
}
trap cleanup EXIT

export CUDA_VISIBLE_DEVICES=""
if command -v uv >/dev/null 2>&1; then
  uv venv "$TMP_VENV" --quiet
  uv pip install --python "$TMP_VENV/bin/python" "${REPO_DIR}[dev]" --quiet
else
  python3 -m venv "$TMP_VENV"
  "$TMP_VENV/bin/pip" install --quiet "${REPO_DIR}[dev]"
fi

(
  cd /tmp
  "$TMP_VENV/bin/kvsim" --version >/dev/null
  "$TMP_VENV/bin/kvsim" doctor >/dev/null
  "$TMP_VENV/bin/kvsim" presets >/dev/null
  "$TMP_VENV/bin/kvsim" demo --no-hisim --html-report "$TMP_VENV/demo.html" >/dev/null
  test -s "$TMP_VENV/demo.html"
  "$TMP_VENV/bin/kvsim" stats --dataset sample:weka-mini >/dev/null
  "$TMP_VENV/bin/kvsim" stats --dataset sample:swebench-mini >/dev/null
  "$TMP_VENV/bin/kvsim" stats --dataset sample:deepseek-flash-mini >/dev/null
  "$TMP_VENV/bin/kvsim" baseline-serial \
    --dataset sample:synthetic \
    --max-total-tokens 1024 \
    --page-size 16 >/dev/null
)

"$TMP_VENV/bin/pytest" -q \
  --ignore="$REPO_DIR/tests/test_hisim_closed_loop_cpu.py" \
  "$REPO_DIR/tests"

if [[ "${1:-}" == "--with-hisim-python" && -n "${2:-}" ]]; then
  HISIM_PY="$2"
  (
    cd /tmp
    "$HISIM_PY" -m sglang_agentic_kvsim.cli simulate \
      --preset qwen3-0.6b-rtx4090 \
      --dataset sample:weka-mini \
      --policy lru \
      --max-total-tokens 45056 >/dev/null
  )
  echo "Pure-CPU HiSim CLI simulation verification PASSED."
fi

echo "Clean GPU-free pip install verification PASSED."
