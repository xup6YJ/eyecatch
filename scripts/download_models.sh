#!/usr/bin/env bash
# 下載 pipeline v3 所需權重到 ./models（完成後約 5.0 GB；過程中暫存約 2.5 GB，結束即刪除）
#   yolo11x-seg.pt      ultralytics 官方 (AGPL-3.0)
#   sam2.1_l.pt         ultralytics 官方轉存的 SAM 2.1-L (Apache-2.0)
#   vitpose-h-ap10k-hf  easy_ViTPose 的 ViTPose++-H AP-10K 專家+head (HF: JunkyByte/easy_ViTPose)
#                       以 tools/convert_ap10k.py 轉為 transformers 格式 (設定取自 usyd-community/vitpose-plus-huge)
#   depth_pro.pt        Apple Depth Pro (HF: apple/DepthPro, Apple Sample Code License)，公制估計用 (metric.py)
# Docker 使用者不需手動執行：容器第一次啟動時會自動呼叫本腳本（scripts/docker-entrypoint.sh）。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
mkdir -p models
export HF_HUB_OFFLINE=0
# 轉換用的原始 checkpoint 暫存在 models/ 底下（同一個磁碟），轉換完刪除，避免塞滿系統碟 / 容器層
export HF_HOME="$PWD/models/.hf_tmp"

$PY - <<'PY'
import shutil
from pathlib import Path
from ultralytics.utils.downloads import attempt_download_asset
for w in ("yolo11x-seg.pt", "sam2.1_l.pt"):
    dst = Path("models") / w
    if dst.exists():
        print("[models] 已存在", dst); continue
    print("[models] 下載", w)
    p = Path(attempt_download_asset(w))
    shutil.move(str(p), str(dst))        # 可跨檔案系統 (models/ 可能是掛載的 volume)
    print("[models] ->", dst)
PY

if [ ! -f models/vitpose-h-ap10k-hf/model.safetensors ]; then
  echo "[models] 下載並轉換 ViTPose++-H AP-10K（約 2.5 GB）"
  $PY tools/convert_ap10k.py
fi
if [ "${METRIC:-1}" = 1 ] && [ ! -f models/depth_pro.pt ]; then
  echo "[models] 下載 Depth Pro（約 1.9 GB，公制估計用；設 METRIC=0 可略過）"
  $PY - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
p = hf_hub_download("apple/DepthPro", "depth_pro.pt")   # 暫存在 models/.hf_tmp
shutil.copyfile(p, "models/depth_pro.pt.part")
Path("models/depth_pro.pt.part").rename("models/depth_pro.pt")
print("[models] -> models/depth_pro.pt")
PY
fi
rm -rf models/.hf_tmp
# 容器以 root 執行時下載的檔案屬於 root；開放讀寫，讓主機使用者之後也能讀取 / 刪除 ./models
chmod -R a+rwX models
ls -lh models models/vitpose-h-ap10k-hf
