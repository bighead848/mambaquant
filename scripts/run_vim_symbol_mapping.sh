#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/stage2/vim_symbol_mapping.yaml}"
LOG_DIR="$ROOT_DIR/results/logs"
LOG_FILE="${LOG_FILE:-$LOG_DIR/stage2_symbol_mapping.log}"

mkdir -p "$LOG_DIR"

PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
python -m src.hooks.vim_ssm_extractor --config "$CONFIG_PATH" "$@" 2>&1 | tee "$LOG_FILE"
