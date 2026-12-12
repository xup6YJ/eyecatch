#!/usr/bin/env bash
# 下載 pipeline v3 所需權重到 ./models (約 1.3 GB)
#   yolo11x-seg.pt      ultralytics 官方 (AGPL-3.0)
#   sam2.1_l.pt         ultralytics 官方轉存的 SAM 2.1-L (Apache-2.0)
#   vitpose-h-ap10k-hf  easy_ViTPose 的 ViTPose++-H AP-10K 專家+head (HF: JunkyByte/easy_ViTPose)
#                       以 tools/convert_ap10k.py 轉為 transformers 格式 (設定取自 usyd-community/vitpose-plus-huge)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export HF_HOME=${HF_HOME:-$PWD/.cache/hf}
mkdir -p models
$PY - <<'PY'
from pathlib import Path
from ultralytics.utils.downloads import attempt_download_asset
for w in ("yolo11x-seg.pt", "sam2.1_l.pt"):
    dst = Path("models") / w
    if dst.exists():
        print("exists", dst); continue
    p = Path(attempt_download_asset(w))
    p.replace(dst); print("->", dst)
PY
if [ ! -f models/vitpose-h-ap10k-hf/config.json ]; then
  $PY tools/convert_ap10k.py
fi
ls -lh models
