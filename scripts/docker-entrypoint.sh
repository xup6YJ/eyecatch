#!/usr/bin/env bash
# 容器啟動流程：① 檢查 GPU（沒有就停止）② 第一次啟動自動下載模型 ③ 啟動 API
set -euo pipefail
cd /app
# 容器以 root 執行；讓掛載到主機的 ./models 內新建的檔案，主機使用者也能讀寫 / 刪除
umask 0000

python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    print("\n" + "=" * 70)
    print("錯誤：找不到可用的 NVIDIA GPU，EyeCatch 無法執行。")
    print("ERROR: no usable NVIDIA GPU found. EyeCatch requires a CUDA GPU.")
    print("請確認：1) 主機有 NVIDIA GPU 與驅動（nvidia-smi 可執行）")
    print("        2) 已安裝 NVIDIA Container Toolkit")
    print("        3) 以 docker compose up 或 docker run --gpus all 啟動")
    print("=" * 70 + "\n")
    sys.exit(1)
print(f"[eyecatch] GPU: {torch.cuda.get_device_name(0)}")
PY

need=0
for f in models/yolo11x-seg.pt models/sam2.1_l.pt \
         models/vitpose-h-ap10k-hf/config.json models/vitpose-h-ap10k-hf/model.safetensors \
         models/vitpose-h-ap10k-hf/preprocessor_config.json \
         $( [ "${METRIC:-1}" = 1 ] && echo models/depth_pro.pt ); do
  [ -f "$f" ] || { need=1; echo "[eyecatch] 缺少 $f"; }
done
if [ "$need" = 1 ]; then
  echo "[eyecatch] 第一次啟動：自動下載模型到 ./models（約 5 GB，視網速需數分鐘，之後啟動不會再下載）"
  bash scripts/download_models.sh
fi

echo "[eyecatch] 載入模型並啟動 API（約 30 秒）… 完成後開啟 http://localhost:8000/"
exec uvicorn api.main:app --host 0.0.0.0 --port 8000
