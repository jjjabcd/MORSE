#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${PROJECT_ROOT}/config/bpq.json"
CKPT_PATH="${PROJECT_ROOT}/ckpts/router/bpq/best.pt"

cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" evaluate.py \
    --config "${CONFIG_PATH}" \
    --checkpoint "${CKPT_PATH}" \
    "$@"
