"""§10 — 用 COCO train 貓量測集（無標註、非測試集）的翻轉一致性評估兩個在 Animal-Pose 上無法判別的參數
(a) 眼睛 / 鼻子 kp 分數：依分數區間看翻轉後 IOD 相對差（只看其他閘門條件都通過者）
(b) 輪廓內半徑 r：r = 0.15 vs 0.32·IOD（Animal-Pose 貓正確 kp 誤差 p99）時，多少隻的判定改變、改變者翻轉是否穩定
"""
import os, json, glob
import numpy as np, pandas as pd
from pycocotools import mask as mu

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rows = []
for p in glob.glob(os.path.join(ROOT, "outputs/v3_cat/json/train2017_*.json")):
    r = json.load(open(p))
    fc = {f["animal"]: f for f in r.get("flip_check", {}).get("per_animal", [])}
    for i, a in enumerate(r["animals"]):
        m = mu.decode(r["coco_results"][i]["segmentation"]).astype(bool); H, W = m.shape
        L, R = a["eyes"]["left"]["kp"], a["eyes"]["right"]["kp"]; iod = float(np.hypot(L[0] - R[0], L[1] - R[1]))

        def inside(pt, rr):
            x, y = int(round(pt[0])), int(round(pt[1])); x0, x1, y0, y1 = max(0, x - rr), min(W, x + rr + 1), max(0, y - rr), min(H, y + rr + 1)
            return bool(x0 < x1 and y0 < y1 and m[y0:y1, x0:x1].any())
        g = a["gate_checks"]
        row = dict(image_id=r["image_id"], animal=i, eye_sc=min(a["eyes"]["left"]["kp_score"], a["eyes"]["right"]["kp_score"]),
                   nose_sc=a["nose"]["kp_score"], others_ok=g["resolution"] and g["frontal"],
                   in015=g["eyes_in_own_mask"], flip=(fc.get(i, {}).get("kp") or {}).get("IOD_rel_diff"))
        for k, f in (("in032", 0.32), ("in022", 0.22)):
            rr = max(3, int(f * iod)); row[k] = inside(L, rr) and inside(R, rr)
        rows.append(row)
A = pd.DataFrame(rows); A.to_csv(os.path.join(ROOT, "outputs/param_audit/coco_train_gate.csv"), index=False)
q = lambda s: f"n={s.notna().sum():4d} 翻轉 IOD 差中位 {s.median():.3f}" if s.notna().any() else "n=0"
print(f"COCO train 貓量測集 {len(A)} 隻（翻轉配對成功 {A.flip.notna().sum()}）")
print("\n(a) 解析度與正面度都通過、且在輪廓內者，依眼睛分數（兩眼較低者）分組：")
B = A[A.others_ok & A.in015]
for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.1)):
    print(f"  眼分數 [{lo:.1f}, {hi:.1f}): {q(B[(B.eye_sc >= lo) & (B.eye_sc < hi)].flip)}")
print("  依鼻子分數分組（眼分數 ≥0.5）：")
C = B[B.eye_sc >= .5]
for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, 1.1)):
    print(f"  鼻分數 [{lo:.1f}, {hi:.1f}): {q(C[(C.nose_sc >= lo) & (C.nose_sc < hi)].flip)}")
print("\n(b) 輪廓內半徑（其他條件皆通過者）：")
G = A[A.others_ok & (A.eye_sc >= .5) & (A.nose_sc >= .5)]
for name, col in (("r=0.15（目前）", "in015"), ("r=0.22（p95）", "in022"), ("r=0.32（p99）", "in032")):
    print(f"  {name}: 擋下 {(~G[col]).sum()} 隻")
chg = G[~G.in015 & G.in032]
print(f"  0.15 擋下但 0.32 會放行的 {len(chg)} 隻：{q(chg.flip)}；對照 兩者都放行：{q(G[G.in015].flip)}；兩者都擋：{q(G[~G.in032].flip)}")
print("  改變者 image_id:", sorted(chg.image_id.unique().tolist())[:20])
