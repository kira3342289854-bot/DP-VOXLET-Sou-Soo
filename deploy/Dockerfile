FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

# Install CPU PyTorch 2.5.1 by default (replace /whl/cpu with /whl/cu124 for GPU image)
RUN pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r deploy/requirements_cloud.txt -i https://pypi.tuna.tsinghua.edu.cn/simple && \
    pip install --no-cache-dir --no-deps speechbrain && \
    pip install --no-cache-dir --no-deps "git+https://github.com/myshell-ai/OpenVoice.git" && \
    pip install --no-cache-dir --no-deps "git+https://github.com/lifeiteng/naturalspeech3_facodec.git" && \
    pip install --no-cache-dir --no-deps -e code/dpvc

EXPOSE 8000
CMD ["uvicorn", "server:app", "--app-dir", "frontend", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
