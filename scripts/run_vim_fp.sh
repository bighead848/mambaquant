#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/stage1/vim_s_fp.yaml}"
LOG_DIR="$ROOT_DIR/results/logs"
LOG_FILE="${LOG_FILE:-$LOG_DIR/stage1_fp_baseline.log}"

mkdir -p "$LOG_DIR"

PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
python -m src.backbones.vim_runner --config "$CONFIG_PATH" "$@" 2>&1 | tee "$LOG_FILE"
