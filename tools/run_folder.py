"""對任意資料夾的圖片執行 pipeline v3 (不需 COCO), 輸出 CSV + 視覺化
用法: SPECIES=cat python tools/run_folder.py samples/images outputs/demo
輸出: <out>/per_animal.csv, <out>/pairs.csv, <out>/vis/*.jpg
METRIC=1（預設）時另含 mm 估計欄位（*_mm、Z_head_*_m、focal_px；metric.py / Depth Pro）
"""
import os, sys, glob
import cv2, pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pipeline as P  # noqa: E402
import metric as MM  # noqa: E402

src = sys.argv[1] if len(sys.argv) > 1 else "samples/images"
out = sys.argv[2] if len(sys.argv) > 2 else "outputs/demo"
os.makedirs(os.path.join(out, "vis"), exist_ok=True)
files = sorted(f for e in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(src, f"*.{e}")))
A, R = [], []
for f in tqdm(files, desc=f"pipeline v3 [{P.SPECIES}]", unit="img"):
    bgr = cv2.imread(f); name = os.path.basename(f)
    an = P.process(bgr); per, pairs = P.measure(an)
    mi = MM.add_mm(bgr, an, per, pairs) or {}
    for i, (a, m) in enumerate(zip(an, per)):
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
    P.draw(bgr, an, per, pairs, os.path.join(out, "vis", name))
    MM.annotate(os.path.join(out, "vis", name), an, per, pairs)
pd.DataFrame(A).to_csv(os.path.join(out, "per_animal.csv"), index=False)
pd.DataFrame(R).to_csv(os.path.join(out, "pairs.csv"), index=False)
print(f"{len(files)} 張, {len(A)} 隻 ({sum(a['measurable'] for a in A)} 隻可量測), {len(R)} 對 -> {out}")
