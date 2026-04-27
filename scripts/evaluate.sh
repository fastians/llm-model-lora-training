#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BEFORE="${1:-./outputs/before_training.json}"
AFTER="${2:-./outputs/after_training.json}"

echo "Evaluating: ${BEFORE} vs ${AFTER}"

cd "${PROJECT_ROOT}"

python -c "
from src.evaluate import evaluate_and_print
evaluate_and_print('${BEFORE}', '${AFTER}')
"
