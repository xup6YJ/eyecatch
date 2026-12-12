"""Pipeline v3 結果彙整 -> outputs/v3_<species>/{summary.txt, per_animal.csv, pairs.csv}
用法: SPECIES=cat python tools/analyze_v3.py
"""
import os, io, json, glob, contextlib
import numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECIES = os.environ.get("SPECIES", "cat")
CID = {"cat": 17, "sheep": 20, "dog": 18, "cow": 21, "horse": 19, "bear": 23}[SPECIES]
OUT = os.path.join(ROOT, "outputs", f"{os.environ.get('PIPELINE_VERSION', 'v3.2')}_{SPECIES}")
reps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, "json", "*.json")))]
lines = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)


def q(x, ps=(50, 90)):
    x = pd.Series(x).dropna()
    return "n=0" if not len(x) else f"n={len(x)} median={x.median():.3g} " + " ".join(f"p{p}={np.percentile(x, p):.3g}" for p in ps if p != 50)


say(f"=== Pipeline v3 [{SPECIES}] : {len(reps)} 張 (val {sum(r['split'] == 'val2017' for r in reps)}, "
    f"train {sum(r['split'] == 'train2017' for r in reps)}) ===")
cfg = reps[0]["config"] if reps else {}
say("config:", json.dumps(cfg, ensure_ascii=False))

# ---------------- 1. 偵測 / 分割 ----------------
say("\n--- 1. 偵測與輪廓分割 ---")
for sp in ("val2017", "train2017"):
    R = [r for r in reps if r["split"] == sp]
    if not R:
        continue
    npred, ngt = sum(len(r["animals"]) for r in R), sum(r["n_gt"] for r in R)
    ge2 = sum(len(r["animals"]) >= 2 for r in R)
    rej = sum(a["mask_src"].startswith("yolo (refine") for r in R for a in r["animals"])
    say(f"{sp}: 偵測 {npred} 隻 / GT {ngt} 隻; 偵測到 ≥2 隻的圖 {ge2}/{len(R)}; SAM2 精修被退回 {rej} 隻"
        + ("  (train 為 YOLO 訓練資料, 偵測結果偏樂觀, 不作分割評估)" if sp == "train2017" else ""))
V = [r for r in reps if r["split"] == "val2017"]
if V:
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(os.path.join(ROOT, "data/coco/annotations/instances_val2017.json"))
        E = COCOeval(gt, gt.loadRes([x for r in V for x in r["coco_results"]]), "segm")
        E.params.imgIds = [r["image_id"] for r in V]; E.params.catIds = [CID]; E.evaluate(); E.accumulate(); E.summarize()
    ious = [g["mask_iou"] for r in V for g in r["gt_mask_iou"]]
    say(f"val 輪廓: COCO mask AP={E.stats[0]:.3f} AP50={E.stats[1]:.3f} AP75={E.stats[2]:.3f} AR100={E.stats[8]:.3f}; "
        f"匹配 GT mask IoU {q(ious, (10,))}")
say(f"推論時間 (單次 pipeline, 不含翻轉驗證): {q([r['time_ms'] for r in reps[1:]], (90,))} ms/img")

# ---------------- 2. 逐隻 ----------------
rows = []
for r in reps:
    fc = {f["animal"]: f for f in r.get("flip_check", {}).get("per_animal", [])}
    for i, (a, m) in enumerate(zip(r["animals"], r["per_animal"])):
        e = a["eyes"]; f = fc.get(i, {})
        row = dict(split=r["split"], image_id=r["image_id"], animal=i, det_score=a["det_score"], mask_src=a["mask_src"],
                   measurable=a["measurable"], confidence=m.get("confidence"), frontal_ratio=a["frontal_ratio"], nose_score=a["nose"]["kp_score"],
                   **{f"fail_{k}": not v for k, v in a["gate_checks"].items()},
                   **{f"{s}_{k}": e[s].get(k) for s in ("left", "right") for k in ("kp_score", "eye_box_src", "centroid_kp_offset_px", "mask_area")},
                   **{f"{s}_kp_x": e[s]["kp"][0] for s in ("left", "right")}, **{f"{s}_kp_y": e[s]["kp"][1] for s in ("left", "right")},
                   **{f"{s}_cen_x": (e[s].get("centroid") or [None, None])[0] for s in ("left", "right")},
                   **{f"{s}_cen_y": (e[s].get("centroid") or [None, None])[1] for s in ("left", "right")},
                   IOD_kp_px=m["IOD_kp_px"], IOD_centroid_px=m["IOD_centroid_px"],
                   IOD_kp_norm=m["IOD_kp_norm_bbox_diag"], IOD_centroid_norm=m["IOD_centroid_norm_bbox_diag"])
        for how in ("kp", "centroid"):
            g = f.get(how)
            row[f"flip_IOD_rel_{how}"] = g["IOD_rel_diff"] if g else None
            row[f"flip_LR_fail_{how}"] = (max(g["err_Lflip_vs_mirR"], g["err_Rflip_vs_mirL"]) > 0.5 * g["IOD"]) if g else None
        rows.append(row)
A = pd.DataFrame(rows)
# 人工排除清單 (data/coco/cat_exclusions.json): scope=image 整張不量; scope=pairs 只排除 R–R
EXP = os.path.join(ROOT, f"data/coco/{SPECIES}_exclusions.json")
EX = json.load(open(EXP))["items"] if os.path.exists(EXP) else []
EX_IMG = {(e["split"], e["image_id"]) for e in EX if e["scope"] == "image"}
EX_PAIR = {(e["split"], e["image_id"]) for e in EX}
A["excluded"] = [(s, i) in EX_IMG for s, i in zip(A.split, A.image_id)]
A.loc[A.excluded, "measurable"] = False
A.to_csv(os.path.join(OUT, "per_animal.csv"), index=False)
P = []
for r in reps:
    fp = {(x["a"], x["b"]): x for x in r.get("flip_check", {}).get("pairs", [])}
    for p in r["right_eye_pairs"]:
        x = fp.get((p["a"], p["b"]), {})
        P.append(dict(split=r["split"], image_id=r["image_id"], **{k: v for k, v in p.items()},
                      flip_rel_kp=(x.get("kp") or {}).get("rel_diff"), flip_rel_centroid=(x.get("centroid") or {}).get("rel_diff")))
P = pd.DataFrame(P)
P["excluded"] = [(s, i) in EX_PAIR for s, i in zip(P.split, P.image_id)]
P.loc[P.excluded, "both_measurable"] = False
P.to_csv(os.path.join(OUT, "pairs.csv"), index=False)

say("\n--- 2. 可量測性閘門 ---")
say(f"人工排除: {len(EX)} 張 (整張 {len(EX_IMG)}, 僅 R–R {len(EX_PAIR) - len(EX_IMG)}); 被排除的配對 {int(P.excluded.sum())} 對")
M = A[A.measurable]
say(f"通過 {len(M)}/{len(A)} 隻 ({len(M)/max(1,len(A)):.1%});  各條件未通過數: " +
    ", ".join(f"{c[5:]}={int(A[c].sum())}" for c in A.columns if c.startswith("fail_")))
say(f"≥2 隻皆通過的圖: {(M.groupby(['split','image_id']).size() >= 2).sum()} 張;  可量 R–R 配對 (兩隻皆通過): {int(P.both_measurable.sum())} 對")

# ---------------- 3. 量測值 ----------------
say("\n--- 3. 量測結果 (僅通過閘門者) ---")
for how in ("kp", "centroid"):
    say(f"IOD [{how:8s}] px: {q(M[f'IOD_{how}_px'], (10, 90))};  / bbox 對角: {q(M[f'IOD_{how}_norm'], (10, 90))}")
PM = P[P.both_measurable]
for how in ("kp", "centroid"):
    say(f"R–R [{how:8s}] px: {q(PM[f'RR_{how}_px'], (10, 90))}")
say(f"眼睛 mask 成功率 (通過者的眼睛): {(M[['left_eye_box_src','right_eye_box_src']] == 'mask').values.mean():.1%};  "
    f"質心–keypoint 偏移 px: {q(pd.concat([M.left_centroid_kp_offset_px, M.right_centroid_kp_offset_px]), (90,))}")

# ---------------- 4. 精密度 ----------------
say("\n--- 4. 精密度: 水平翻轉一致性 (通過者 vs 未通過者) ---")
for how in ("kp", "centroid"):
    lr = M[f"flip_LR_fail_{how}"].dropna().astype(bool)
    say(f"[{how:8s}] IOD 相對差 通過: {q(M[f'flip_IOD_rel_{how}'], (90,))} | 未通過: {q(A[~A.measurable][f'flip_IOD_rel_{how}'], (90,))} | 通過者左右錯置 {lr.mean():.1%}")
    say(f"[{how:8s}] R–R: 原圖 L–L vs 翻轉 R–R 相對差 (兩隻皆通過): {q(PM[f'flip_rel_{how}'], (90,))}")

# ---------------- 5. 兩種定義一致性 ----------------
say("\n--- 5. keypoint vs 質心 (同一隻, Bland–Altman) ---")
B = M.dropna(subset=["IOD_kp_px", "IOD_centroid_px"])
d = B.IOD_centroid_px - B.IOD_kp_px; rel = d / B.IOD_kp_px
say(f"IOD 質心 − kp: mean {d.mean():+.2f} px, 95% LoA [{d.mean()-1.96*d.std():+.2f}, {d.mean()+1.96*d.std():+.2f}] px; 相對 mean {rel.mean():+.2%}")

# ---------------- 6. 不確定度 (由 Animal-Pose GT 轉換) ----------------
say("\n--- 6. 量測不確定度 (Animal-Pose 同物種 GT, 實驗 B; 以 IOD 正規化後套用到 COCO 尺度) ---")
half = cfg.get("eye_half", 0.2)
eb_dir = os.path.join(ROOT, "outputs", f"exp_b_half{half:.2f}" + ("" if SPECIES == "sheep" else f"_{SPECIES}"))
if os.path.exists(os.path.join(eb_dir, "exp_b_per_sheep.csv")):
    X = pd.read_csv(os.path.join(eb_dir, "exp_b_per_sheep.csv"))
    X = X[(X.pose == "ap10k") & X.gt_both]
    for how, meth in (("kp", "kp"), ("centroid", "sam2_multi")):
        Y = X[X.method == meth].dropna(subset=["eL"])
        e = np.concatenate([Y.eL, Y.eR])                          # 誤差 / IOD_gt
        s1 = np.sqrt(np.mean(e ** 2) / 2)                         # 每軸 σ (IOD 單位)
        say(f"[{how:8s}] 單眼誤差/IOD: median {np.median(e):.3f}, RMS {np.sqrt(np.mean(e**2)):.3f} → σ_1D={s1:.3f}·IOD; "
            f"IOD 相對誤差 MAPE {Y.iod_rel.abs().mean():.1%} (bias {Y.iod_rel.mean():+.1%}); "
            f"R–R σ ≈ √2·σ_1D = {np.sqrt(2)*s1:.3f}·IOD → 以本資料 IOD 中位 {M[f'IOD_{how}_px'].median():.1f}px ≈ ±{np.sqrt(2)*s1*M[f'IOD_{how}_px'].median():.1f} px (1σ)")
else:
    say(f"(找不到 {eb_dir}, 略過)")

open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n->", OUT)
