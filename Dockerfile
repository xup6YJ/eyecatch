# EyeCatch API (pipeline v3.1 + 公制估計 Depth Pro) — GPU 推論映像
# 權重不打包進映像: 以 volume 掛載 ./models；容器第一次啟動時自動下載 (scripts/docker-entrypoint.sh)
# 沒有 GPU 時啟動即顯示錯誤並停止
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/hf HF_HUB_OFFLINE=1 \
    SPECIES=cat REFINE=1 YOLO_CONFIG_DIR=/tmp/Ultralytics

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# torch / torchvision 已由 base image 提供 (2.4.1 / 0.19.1, CUDA 12.1)
RUN grep -vE '^(torch|torchvision)==' requirements.txt > /tmp/req.txt \
    && pip install --no-cache-dir -r /tmp/req.txt \
    && pip install --no-cache-dir --no-deps "depth_pro @ https://github.com/apple/ml-depth-pro/archive/9e65e4dbe9568d23c546fcec53302b10445e109e.zip"

COPY pipeline.py metric.py ./
COPY api/ api/
COPY tools/ tools/
COPY scripts/ scripts/
COPY samples/ samples/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s \
    CMD curl -fs http://localhost:8000/health || exit 1
CMD ["bash", "scripts/docker-entrypoint.sh"]
