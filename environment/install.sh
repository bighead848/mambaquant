#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_DIR="$ROOT_DIR/third_party"
LOG_DIR="$ROOT_DIR/results/logs"
LOG_FILE="$LOG_DIR/stage0_env.log"

mkdir -p "$THIRD_PARTY_DIR" "$LOG_DIR"
: > "$LOG_FILE"

clone_or_update() {
  local name="$1"
  local url="$2"
  local dir="$THIRD_PARTY_DIR/$name"

  if [ -d "$dir/.git" ]; then
    echo "[update] $name" | tee -a "$LOG_FILE"
    git -C "$dir" fetch --all --tags --prune | tee -a "$LOG_FILE"
  else
    echo "[clone] $name <- $url" | tee -a "$LOG_FILE"
    rm -rf "$dir"
    git clone "$url" "$dir" | tee -a "$LOG_FILE"
  fi

  echo "[commit] $name $(git -C "$dir" rev-parse HEAD)" | tee -a "$LOG_FILE"
}

clone_or_update "Vim" "https://github.com/hustvl/Vim.git"
clone_or_update "VMamba" "https://github.com/MzeroMiko/VMamba.git"
clone_or_update "mamba_ssm" "https://github.com/state-spaces/mamba.git"

echo "[env] python $(python --version 2>&1)" | tee -a "$LOG_FILE"
echo "[done] Stage 0 bootstrap artifacts prepared" | tee -a "$LOG_FILE"
