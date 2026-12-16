#!/usr/bin/env bash
# One-shot setup script for Huawei Cloud ECS (Ubuntu 20.04/22.04/24.04 or EulerOS)
# Automatically detects NVIDIA GPU (CUDA 12.4) vs CPU-only instance and configures China HF mirror.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-dp-voxlet}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

echo "============================================================"
echo " DP-VOXLET Huawei Cloud One-Shot Setup"
echo " Project : ${PROJECT_DIR}"
echo " Mirror  : ${HF_ENDPOINT}"
echo "============================================================"

# 1. Install system audio tools (ffmpeg + libsndfile)
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq ffmpeg libsndfile1 git curl build-essential
elif command -v yum >/dev/null 2>&1; then
  sudo yum install -y ffmpeg libsndfile git curl gcc gcc-c++ || true
fi

# 2. Ensure Miniforge3 / Conda is installed
if ! command -v conda >/dev/null 2>&1; then
  if [ ! -d "$HOME/miniforge3" ]; then
    echo "[Setup] Installing Miniforge3..."
    curl -fsSL -o /tmp/miniforge.sh "https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease/Miniforge3-Linux-x86_64.sh" \
      || curl -fsSL -o /tmp/miniforge.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
    rm -f /tmp/miniforge.sh
  fi
  export PATH="$HOME/miniforge3/bin:$PATH"
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

# 3. Create Python 3.10 environment with pre-built pyworld & ffmpeg
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "[Setup] Creating conda environment '${ENV_NAME}' (Python 3.10)..."
  conda create -y -n "$ENV_NAME" python=3.10 ffmpeg pip pyworld einops -c conda-forge
fi
conda activate "$ENV_NAME"

# 4. Install PyTorch 2.5.1 (auto-select CUDA 12.4 vs CPU)
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[Setup] NVIDIA GPU detected -> installing PyTorch 2.5.1+cu124..."
  pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
else
  echo "[Setup] No NVIDIA GPU detected -> installing PyTorch 2.5.1 (CPU)..."
  pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
fi

# 5. Install Python dependencies & VC wrappers
pip install -r "${PROJECT_DIR}/deploy/requirements_cloud.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install --no-deps speechbrain
pip install --no-deps "git+https://github.com/myshell-ai/OpenVoice.git"
pip install --no-deps "git+https://github.com/lifeiteng/naturalspeech3_facodec.git"
pip install --no-deps -e "${PROJECT_DIR}/code/dpvc"

# 6. Pre-download model weights via China mirror
python "${PROJECT_DIR}/deploy/download_weights.py" --china-mirror

# 7. Run quick smoke test
python "${PROJECT_DIR}/frontend/test_api.py"

echo ""
echo "============================================================"
echo " Setup Complete! Start the server with:"
echo "   bash deploy/start_server.sh"
echo " Then visit: http://<HUAWEICLOUD_EIP>:8000"
echo "============================================================"
