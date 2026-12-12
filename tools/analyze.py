"""彙整 outputs/json/*.json -> 評估指標 + CSV
用法: python tools/analyze.py
"""
import json, glob, os, io, contextlib
import numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "outputs")
SPLIT = os.environ.get("COCO_SPLIT", "val2017")
TARGET = os.environ.get("TARGET", "all")
SUB = ("" if SPLIT == "val2017" else f"{SPLIT}_") + ("" if TARGET == "all" else f"{TARGET}_")
ANIMALS = list(range(16, 26)) if os.environ.get("TARGET", "all") == "all" else \
    [{"bird": 16, "cat": 17, "dog": 18, "horse": 19, "sheep": 20, "cow": 21, "elephant": 22, "bear": 23,
      "zebra": 24, "giraffe": 25}[os.environ["TARGET"]]]
MODELS, DEFS = ("coco", "ap10k"), ("kp", "centroid")
# 可量測性閘門 (只用單次推論資訊; 翻轉一致性保留作驗證, 不拿來篩選以免循環論證)
G_SCORE, G_RES, G_FRONTAL, G_NOSE = 0.5, 15.0, 0.8, 0.5   # 眼 kp 信心, IOD 最小像素, IOD/平均(眼-鼻距離), 鼻 kp 信心
reps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, SUB + "json", "*.json")))]
print(f"images processed: {len(reps)}")

# ------------------------------------------------------------------ 1. 動物分割
with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(os.path.join(ROOT, f"data/coco/annotations/instances_{SPLIT}.json"))
res = [r for rep in reps for r in rep["coco_results"]]
img_ids = [rep["image_id"] for rep in reps]
seg = {}
if res:
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(res)
        E = COCOeval(gt, dt, "segm"); E.params.imgIds = img_ids; E.params.catIds = ANIMALS
        E.evaluate(); E.accumulate(); E.summarize()
    seg = dict(zip(["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L", "AR1", "AR10", "AR100", "AR_S", "AR_M", "AR_L"],
                   map(float, E.stats)))
ious = [m["mask_iou"] for rep in reps for m in rep["gt_mask_iou"]]
n_pred = sum(len(rep["animals"]) for rep in reps); n_gt = sum(rep["n_gt_animals"] for rep in reps)
print(f"\n=== 1. 動物實例分割 (Mask2Former, {len(reps)} 張, 類別 {ANIMALS}) ===")
print(f"COCO mask AP={seg.get('AP', 0):.3f}  AP50={seg.get('AP50', 0):.3f}  AP75={seg.get('AP75', 0):.3f}  "
      f"AP_S/M/L={seg.get('AP_S', 0):.3f}/{seg.get('AP_M', 0):.3f}/{seg.get('AP_L', 0):.3f}  AR100={seg.get('AR100', 0):.3f}")
print(f"預測動物 {n_pred} / GT 動物 {n_gt};  匹配後 mask IoU: mean={np.mean(ious):.3f} median={np.median(ious):.3f} "
      f"(IoU≥0.5: {np.mean(np.array(ious) >= .5):.1%})")
print(f"偵測到 ≥2 隻動物的圖: {sum(len(r['animals']) >= 2 for r in reps)}/{len(reps)}")

# ------------------------------------------------------------------ 2. 逐隻動物表
rows = []
for rep in reps:
    iou = {m["animal"]: m["mask_iou"] for m in rep["gt_mask_iou"]}
    for i, a in enumerate(rep["animals"]):
        row = dict(image_id=rep["image_id"], animal=i, category=a["category"], seg_score=a["score"],
                   bbox_w=a["bbox"][2], bbox_h=a["bbox"][3], gt_iou=iou.get(i))
        for m in MODELS:
            ev = a["pose"][m]
            per = rep["models"][m]["per_animal"][i]
            fc = {f["animal"]: f for f in rep["models"][m]["flip_check"]["per_animal"]}.get(i, {})
            for s in ("left", "right"):
                e = ev.get(s, {})
                row[f"{m}_{s}_kp_score"] = e.get("kp_score")
                row[f"{m}_{s}_kp_x"], row[f"{m}_{s}_kp_y"] = (e["kp"] if "kp" in e else (None, None))
                row[f"{m}_{s}_cen_x"], row[f"{m}_{s}_cen_y"] = (e["centroid"] if "centroid" in e else (None, None))
                row[f"{m}_{s}_cen_kp_off"] = e.get("centroid_kp_offset_px")
                row[f"{m}_{s}_eye_mask_area"] = e.get("mask_area")
            nose = ev.get("nose", {}).get("kp")
            L, R = ev.get("left", {}).get("kp"), ev.get("right", {}).get("kp")
            iod = per["IOD_kp_px"]
            fr = iod / np.mean([np.hypot(L[0] - nose[0], L[1] - nose[1]), np.hypot(R[0] - nose[0], R[1] - nose[1])]) \
                if (iod and nose) else None
            row[f"{m}_frontal_ratio"] = fr
            row[f"{m}_nose_score"] = ev.get("nose", {}).get("kp_score")
            row[f"{m}_gate"] = bool(iod and min(ev["left"]["kp_score"], ev["right"]["kp_score"]) >= G_SCORE
                                    and (row[f"{m}_nose_score"] or 0) >= G_NOSE
                                    and iod >= G_RES and fr is not None and fr >= G_FRONTAL)
            for d in DEFS:
                row[f"{m}_IOD_{d}"] = per[f"IOD_{d}_px"]
                row[f"{m}_IOD_{d}_norm"] = per[f"IOD_{d}_norm_bbox_diag"]
                f = fc.get(d, {})
                row[f"{m}_{d}_flip_IOD_rel"] = f.get("IOD_rel_diff")
                # 左右錯置/失敗: 翻轉後的 L 眼離 mirror(原 R 眼) 超過半個 IOD
                row[f"{m}_{d}_flip_LR_fail"] = (max(f["err_Lflip_vs_mirR"], f["err_Rflip_vs_mirL"]) > 0.5 * f["IOD"]) if f else None
        rows.append(row)
A = pd.DataFrame(rows)
A.to_csv(os.path.join(OUT, SUB + "per_animal.csv"), index=False)

prow = []
for rep in reps:
    for m in MODELS:
        fcp = {(p["a"], p["b"]): p for p in rep["models"][m]["flip_check"]["pairs"]}
        for p in rep["models"][m]["right_eye_pairs"]:
            r = dict(image_id=rep["image_id"], a=p["a"], b=p["b"], model=m,
                     cat_a=rep["animals"][p["a"]]["category"], cat_b=rep["animals"][p["b"]]["category"])
            for d in DEFS:
                r[f"RR_{d}_px"] = p[f"RR_{d}_px"]; r[f"RR_{d}_in_mean_IOD"] = p[f"RR_{d}_in_mean_IOD"]
                r[f"{d}_flip_LL_vs_RR_rel"] = fcp.get((p["a"], p["b"]), {}).get(d, {}).get("rel_diff")
            prow.append(r)
P = pd.DataFrame(prow)
P.to_csv(os.path.join(OUT, SUB + "pairs.csv"), index=False)

# ------------------------------------------------------------------ 3. 眼睛偵出率
print("\n=== 2. 眼睛偵出 (kp score ≥ 0.3) 與 SAM 眼睛 mask 成功率 ===")
for m in MODELS:
    both_kp = A[f"{m}_IOD_kp"].notna(); both_cen = A[f"{m}_IOD_centroid"].notna()
    sc = pd.concat([A[f"{m}_left_kp_score"], A[f"{m}_right_kp_score"]]).dropna()
    print(f"{m:6s} 雙眼 kp: {both_kp.mean():.1%}  雙眼 mask: {both_cen.mean():.1%}  "
          f"(有雙眼 kp 者 mask 成功 {both_cen[both_kp].mean():.1%})  eye kp score median={sc.median():.2f}")

# ------------------------------------------------------------------ 4. 翻轉一致性
def stats(x):
    x = pd.Series(x).dropna()
    return f"n={len(x):4d} median={x.median():6.2%} mean={x.mean():6.2%} p90={x.quantile(.9):6.2%}" if len(x) else "n=0"

print("\n=== 3. 水平翻轉一致性 (同一隻動物, 相對差 |d-d_flip|/d) ===")
REL = A["coco_IOD_kp"].notna() & A["ap10k_IOD_kp"].notna() & A["coco_IOD_centroid"].notna() & A["ap10k_IOD_centroid"].notna()
BIG = REL & (A[["coco_IOD_kp", "ap10k_IOD_kp"]].min(axis=1) >= 20)
print(f"(共同子集: 兩模型、兩定義皆有值 n={REL.sum()}; 其中 IOD≥20px n={BIG.sum()})")
for m in MODELS:
    for d in DEFS:
        lr = A.loc[REL, f"{m}_{d}_flip_LR_fail"].dropna().astype(bool)
        print(f"{m:6s} {d:8s} IOD:  {stats(A.loc[REL, f'{m}_{d}_flip_IOD_rel'])} | IOD≥20px: "
              f"{stats(A.loc[BIG, f'{m}_{d}_flip_IOD_rel'])} | 左右錯置/失敗率 {lr.mean():.1%}")
for m in MODELS:
    for d in DEFS:
        print(f"{m:6s} {d:8s} 原L-L vs 翻轉R-R: {stats(P.loc[P.model == m, f'{d}_flip_LL_vs_RR_rel'])}")

# ------------------------------------------------------------------ 5. 跨模型一致性
print("\n=== 4. 兩個 pose 模型之間 (同一隻動物) ===")
S = A[REL].copy()
for d in DEFS:
    r = S[f"ap10k_IOD_{d}"] / S[f"coco_IOD_{d}"]
    print(f"IOD 比值 ap10k/coco [{d:8s}]: median={r.median():.3f}  IQR=[{r.quantile(.25):.3f},{r.quantile(.75):.3f}]  "
          f"|差|>10% 比例={((r - 1).abs() > .1).mean():.1%}")
for s in ("left", "right"):
    for d, (x, y) in (("kp", ("kp_x", "kp_y")), ("centroid", ("cen_x", "cen_y"))):
        dd = np.hypot(S[f"ap10k_{s}_{x}"] - S[f"coco_{s}_{x}"], S[f"ap10k_{s}_{y}"] - S[f"coco_{s}_{y}"]) / S["coco_IOD_kp"]
        print(f"{s:5s} eye 位置差 / IOD [{d:8s}]: median={dd.median():.3f}  p90={dd.quantile(.9):.3f}")

# ------------------------------------------------------------------ 5b. 閘門後
print(f"\n=== 4b. 可量測性閘門 (雙眼 kp≥{G_SCORE}, 鼻 kp≥{G_NOSE}, IOD≥{G_RES:.0f}px, 正面度 IOD/眼鼻距≥{G_FRONTAL}) ===")
for m in MODELS:
    g = A[f"{m}_gate"]
    print(f"{m:6s} 通過 {g.sum()}/{len(A)} ({g.mean():.1%})")
    for d in DEFS:
        lr = A.loc[g, f"{m}_{d}_flip_LR_fail"].dropna().astype(bool)
        print(f"   {d:8s} 翻轉 IOD 相對差: {stats(A.loc[g, f'{m}_{d}_flip_IOD_rel'])} | 左右錯置/失敗 {lr.mean():.1%}"
              f"  (未通過者: {stats(A.loc[~g, f'{m}_{d}_flip_IOD_rel'])})")
GG = A["coco_gate"] & A["ap10k_gate"] & A["coco_IOD_centroid"].notna() & A["ap10k_IOD_centroid"].notna()
print(f"兩模型皆通過 n={GG.sum()}:")
for d in DEFS:
    r = A.loc[GG, f"ap10k_IOD_{d}"] / A.loc[GG, f"coco_IOD_{d}"]
    print(f"   IOD 比值 ap10k/coco [{d:8s}]: median={r.median():.3f} IQR=[{r.quantile(.25):.3f},{r.quantile(.75):.3f}] |差|>10%={((r-1).abs()>.1).mean():.1%}")
key = A.set_index(["image_id", "animal"])
for m in MODELS:
    Pm = P[P.model == m].copy()
    ok = [key.loc[(r.image_id, r.a), f"{m}_gate"] and key.loc[(r.image_id, r.b), f"{m}_gate"] for r in Pm.itertuples()]
    Pm = Pm[np.array(ok, dtype=bool)] if len(Pm) else Pm
    for d in DEFS:
        print(f"   {m:6s} {d:8s} R-R 配對(兩隻皆通過) 原L-L vs 翻轉R-R: {stats(Pm[f'{d}_flip_LL_vs_RR_rel'])}")
A.to_csv(os.path.join(OUT, SUB + "per_animal.csv"), index=False)

# ------------------------------------------------------------------ 6. 各類別
print("\n=== 5. 各類別 (ap10k, kp) ===")
g = A.groupby("category")
tab = pd.DataFrame({"n": g.size(),
                    "雙眼kp率_coco": g["coco_IOD_kp"].apply(lambda x: x.notna().mean()),
                    "雙眼kp率_ap10k": g["ap10k_IOD_kp"].apply(lambda x: x.notna().mean()),
                    "IOD_px_median": g["ap10k_IOD_kp"].median(),
                    "IOD/bbox對角_median": g["ap10k_IOD_kp_norm"].median(),
                    "flipΔ_coco": g["coco_kp_flip_IOD_rel"].median(),
                    "flipΔ_ap10k": g["ap10k_kp_flip_IOD_rel"].median(),
                    "閘門通過率_ap10k": g["ap10k_gate"].mean()})
with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 250, "display.max_columns", 20):
    print(tab.sort_values("n", ascending=False))
json.dump(dict(seg=seg, mean_iou=float(np.mean(ious)), n_pred=n_pred, n_gt=n_gt),
          open(os.path.join(OUT, SUB + "summary_seg.json"), "w"), indent=1)
print(f"\nCSV: {os.path.join(OUT, SUB + 'per_animal.csv')}  {os.path.join(OUT, SUB + 'pairs.csv')}")
