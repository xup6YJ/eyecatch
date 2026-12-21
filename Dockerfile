# EyeCatch API (pipeline v3.1 + 公制估計 Depth Pro) — GPU 推論映像
# 權重不打包進映像: 以 volume 掛載 ./models；容器第一次啟動時自動下載 (scripts/docker-entrypoint.sh)
# 沒有 GPU 時啟動即顯示錯誤並停止
#
# 使用方式: docker compose up --build（GPU、port、volume 設定在 docker-compose.yml）
# 哪些檔案不進映像: 見 .dockerignore（data/、models/、outputs/、docs/、env/ 等）

# 基底: 官方 PyTorch runtime 映像，已含 CUDA 12.1、cuDNN 9 與 torch 2.4.1 / torchvision 0.19.1
# 用 runtime（不是 devel）版本：只需要執行，不需要編譯 CUDA 程式，映像較小
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

# PYTHONDONTWRITEBYTECODE: 不產生 .pyc；PYTHONUNBUFFERED: print 立即輸出，docker logs 才看得到即時訊息
# HF_HOME / HF_HUB_OFFLINE=1: transformers 只讀本機模型（models/），執行時不連 Hugging Face
# SPECIES / REFINE: pipeline 預設值，可由 .env 覆寫（見 .env.example）
# YOLO_CONFIG_DIR: Ultralytics 設定檔放到可寫入的 /tmp，避免找不到可寫的家目錄而出現警告
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/hf HF_HUB_OFFLINE=1 \
    SPECIES=cat REFINE=1 YOLO_CONFIG_DIR=/tmp/Ultralytics

# 系統套件: libglib2.0-0、libgl1 是 OpenCV 執行所需；curl 給下面的 HEALTHCHECK 用
# 同一個 RUN 裡刪掉 apt 快取，避免留在映像層裡佔空間
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# 先只複製 requirements.txt 再安裝：只改程式碼時，這一層與下面的 pip 層可沿用快取，不必重裝套件
COPY requirements.txt .
# torch / torchvision 已由 base image 提供 (2.4.1 / 0.19.1, CUDA 12.1)
# → 從 requirements.txt 濾掉這兩行再安裝，避免 pip 重新下載另一個版本的 torch（數 GB，且 CUDA 版本可能不合）
# Depth Pro 不在 PyPI：固定 GitHub commit 安裝（可重現）；--no-deps 避免它的相依套件把已裝好的版本換掉
RUN grep -vE '^(torch|torchvision)==' requirements.txt > /tmp/req.txt \
    && pip install --no-cache-dir -r /tmp/req.txt \
    && pip install --no-cache-dir --no-deps "depth_pro @ https://github.com/apple/ml-depth-pro/archive/9e65e4dbe9568d23c546fcec53302b10445e109e.zip"

# 只複製執行所需的程式與範例（模型權重不放進映像，由 volume 提供）
COPY pipeline.py metric.py ./
# api/: FastAPI 程式與網頁（static/，含網頁上的範例圖）
COPY api/ api/
# tools/: 容器內也能跑 tools/run_folder.py 批次推論
COPY tools/ tools/
# scripts/: 啟動腳本 docker-entrypoint.sh、模型下載腳本 download_models.sh
COPY scripts/ scripts/
# samples/: README 的範例圖、CSV 與參考輸出（部署驗證時比對 API 結果用）
COPY samples/ samples/

# API 埠號（對外對應在 docker-compose.yml 的 ports）
EXPOSE 8000
# 健康檢查: 每 30 秒打一次 /health，5 秒內沒回應算失敗
# start-period=900s: 第一次啟動要下載約 5 GB 模型，給 15 分鐘寬限，期間的失敗不算
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s \
    CMD curl -fs http://localhost:8000/health || exit 1
# 啟動: 檢查 GPU → 缺模型就下載到 ./models → uvicorn 啟動 API（見 scripts/docker-entrypoint.sh）
CMD ["bash", "scripts/docker-entrypoint.sh"]
