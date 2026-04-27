#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ADAPTER_PATH="${1:-./outputs/checkpoints}"

echo "Running inference with adapter: ${ADAPTER_PATH}"

if [[ -f "${PROJECT_ROOT}/.env" ]]; then
    set -a; source "${PROJECT_ROOT}/.env"; set +a
fi

cd "${PROJECT_ROOT}"

python src/train.py \
    --config-dir configs \
    --skip-training \
    --adapter-path "${ADAPTER_PATH}"
