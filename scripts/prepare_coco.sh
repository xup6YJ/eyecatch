#!/usr/bin/env bash
# 準備 COCO 資料 (僅批次重現實驗需要; 只用 API / samples 測試可跳過)
#   1) 下載 instances_{train,val}2017.json
#   2) 產生 ≥2 隻 SPECIES 的 image id 清單
#   3) 只下載這些圖片 (val -> data/coco/val_ge2, train -> data/coco/train_<species>)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
SPECIES=${SPECIES:-cat}
mkdir -p data/coco
if [ ! -f data/coco/annotations/instances_val2017.json ]; then
  curl -L -o data/coco/ann.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  unzip -q -o data/coco/ann.zip -d data/coco && rm data/coco/ann.zip
fi
cp -n configs/${SPECIES}_exclusions.json data/coco/ 2>/dev/null || true
SPECIES=$SPECIES $PY tools/make_ids.py
SPECIES=$SPECIES $PY tools/download_coco_images.py
