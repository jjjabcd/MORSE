#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${PROJECT_ROOT}/config/bdq.json"

cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" train.py --config "${CONFIG_PATH}" "$@"
