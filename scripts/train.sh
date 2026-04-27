#!/usr/bin/env bash
set -euo pipefail

# ── Usage ────────────────────────────────────────────────────────────────────
# ./scripts/train.sh                    # auto-detect environment
# ./scripts/train.sh --skip-before      # skip pre-training inference
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=============================="
echo "  Qwen2-0.5B LoRA Training"
echo "=============================="
echo "Project root: ${PROJECT_ROOT}"

# Load .env if present
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
    set -a; source "${PROJECT_ROOT}/.env"; set +a
    echo ".env loaded"
fi

# Detect GPU
if command -v nvidia-smi &>/dev/null; then
    echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    echo "VRAM: $(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)"
else
    echo "No NVIDIA GPU detected — running on CPU"
fi

cd "${PROJECT_ROOT}"

python src/train.py \
    --config-dir configs \
    "$@"
