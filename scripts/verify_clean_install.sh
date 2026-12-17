#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_VENV="$(mktemp -d -t kvsim_clean_venv_XXXXXX)"
cleanup() {
  rm -rf "$TMP_VENV"
}
trap cleanup EXIT

export CUDA_VISIBLE_DEVICES=""
python3 -m venv "$TMP_VENV"
"$TMP_VENV/bin/pip" install --upgrade pip >/dev/null
"$TMP_VENV/bin/pip" install "${REPO_DIR}[dev]" >/dev/null

"$TMP_VENV/bin/kvsim" --help >/dev/null
"$TMP_VENV/bin/kvsim" stats --dataset "$REPO_DIR/data/sample/weka_mini.jsonl.gz" >/dev/null
"$TMP_VENV/bin/kvsim" baseline-serial \
  --dataset "$REPO_DIR/data/sample/synthetic_reconciliation.json" \
  --max-total-tokens 1024 \
  --page-size 16 >/dev/null

"$TMP_VENV/bin/pytest" -q \
  --ignore="$REPO_DIR/tests/test_hisim_closed_loop_cpu.py" \
  "$REPO_DIR/tests"

if [[ "${1:-}" == "--with-hisim-python" && -n "${2:-}" ]]; then
  HISIM_PY="$2"
  "$HISIM_PY" -m sglang_agentic_kvsim.cli simulate \
    --dataset "$REPO_DIR/data/sample/weka_mini.jsonl.gz" \
    --model-path "$REPO_DIR/configs/models/qwen3_0_6b" \
    --policy lru \
    --max-total-tokens 45056 \
    --predictor-kind calibrated_ml \
    --predictor-artifact "$REPO_DIR/configs/qwen3_0_6b_rtx4090_latency.json" >/dev/null
  echo "Pure-CPU HiSim CLI simulation verification PASSED."
fi

echo "Clean GPU-free pip install verification PASSED."
