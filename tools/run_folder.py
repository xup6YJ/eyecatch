"""對任意資料夾的圖片執行 pipeline（預設 v3.1，不需 COCO 標註）, 輸出 CSV + 視覺化
用法: SPECIES=cat python tools/run_folder.py samples/images outputs/demo
輸出: <out>/per_animal.csv  每隻一列：是否可量測、沒過的閘門條件、左右眼 kp / 質心座標、IOD（px，及 mm）
      <out>/pairs.csv       每對一列：pipeline.measure() 的 pairs 原樣輸出（R–R px，及 mm）
      <out>/vis/*.jpg       pipeline.draw() 的圖，再由 metric.annotate() 加註 mm
METRIC=1（預設）時另含 mm 估計欄位（*_mm、Z_head_*_m、focal_px；metric.py / Depth Pro）

與 pipeline.py --all 的差別：這裡吃任意圖片、有 mm，但沒有翻轉一致性與 ground truth 評估（實驗用請跑 pipeline.py）。
"""
import os, sys, glob
import cv2, pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # 讓 tools/ 底下能 import 專案根目錄的模組
import pipeline as P  # noqa: E402
import metric as MM  # noqa: E402

# 參數：輸入資料夾、輸出資料夾（都可省略）
src = sys.argv[1] if len(sys.argv) > 1 else "samples/images"
out = sys.argv[2] if len(sys.argv) > 2 else "outputs/demo"
os.makedirs(os.path.join(out, "vis"), exist_ok=True)
files = sorted(f for e in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(src, f"*.{e}")))
A, R = [], []                                   # A：每隻一列（per_animal.csv），R：每對一列（pairs.csv）
for f in tqdm(files, desc=f"pipeline v3 [{P.SPECIES}]", unit="img"):
    bgr = cv2.imread(f); name = os.path.basename(f)
    an = P.process(bgr); per, pairs = P.measure(an)     # 推論 → 像素距離（與 API 相同流程）
    mi = MM.add_mm(bgr, an, per, pairs) or {}           # 就地加入 mm 欄位；METRIC=0 時為 {}
    for i, (a, m) in enumerate(zip(an, per)):
        # 攤平成一列：failed_checks 列出沒過的閘門條件；座標欄位如 right_centroid_x（沒有質心時為 None）
        e = a["eyes"]
        A.append(dict(file=name, animal=i, det_score=round(a["det_score"], 3), measurable=a["measurable"],
                      failed_checks=";".join(k for k, v in a["gate_checks"].items() if not v),
                      frontal_ratio=round(a["frontal_ratio"], 3),
                      **{f"{s}_{k}_{ax}": (round(e[s][k][n], 2) if e[s].get(k) else None)
                         for s in ("right", "left") for k in ("kp", "centroid") for n, ax in ((0, "x"), (1, "y"))},
                      IOD_kp_px=m["IOD_kp_px"], IOD_centroid_px=m["IOD_centroid_px"],
                      **{k: m[k] for k in ("IOD_kp_mm", "IOD_centroid_mm", "Z_head_kp_m", "Z_head_centroid_m") if k in m},
                      **({"focal_px": mi["focal_px"]} if mi else {})))
    for p in pairs:
        R.append(dict(file=name, **p))
    P.draw(bgr, an, per, pairs, os.path.join(out, "vis", name))     # 先畫像素結果，再加註 mm
    MM.annotate(os.path.join(out, "vis", name), an, per, pairs)
pd.DataFrame(A).to_csv(os.path.join(out, "per_animal.csv"), index=False)
pd.DataFrame(R).to_csv(os.path.join(out, "pairs.csv"), index=False)
print(f"{len(files)} 張, {len(A)} 隻 ({sum(a['measurable'] for a in A)} 隻可量測), {len(R)} 對 -> {out}")
