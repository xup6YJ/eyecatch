# EyeCatch API (pipeline v3) — GPU 推論映像
# 權重不打包進映像: 以 volume 掛載 ./models (先執行 scripts/download_models.sh)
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
    && pip install --no-cache-dir -r /tmp/req.txt

COPY pipeline.py ./
COPY api/ api/
COPY tools/ tools/
COPY scripts/ scripts/
COPY samples/ samples/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
    CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
