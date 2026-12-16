#!/usr/bin/env bash
# Start DP-VOXLET Web UI & REST API on Huawei Cloud ECS (port 8000)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-8000}"
ENV_NAME="${ENV_NAME:-dp-voxlet}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# Set DP_VOXLET_LIGHT_MODE=1 on <=4GB RAM CPU servers to skip Whisper/ECAPA real-time analysis
export DP_VOXLET_LIGHT_MODE="${DP_VOXLET_LIGHT_MODE:-0}"

if [ -d "$HOME/miniforge3" ]; then
  export PATH="$HOME/miniforge3/bin:$PATH"
fi

if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
fi

cd "${PROJECT_DIR}"
echo "[DP-VOXLET] Starting FastAPI server on 0.0.0.0:${PORT} (LIGHT_MODE=${DP_VOXLET_LIGHT_MODE})..."
exec uvicorn server:app --app-dir "${PROJECT_DIR}/frontend" --host 0.0.0.0 --port "${PORT}" --workers 1
