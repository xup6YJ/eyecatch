"""最終測試: pipeline v3 vs 人工盲標 GT (COCO val2017, 以 COCO GT 實例為單位)
用法: SPECIES=cat python tools/eval_gt_v3.py [data/gt/cat_val_eyes_gt.json]
輸出: outputs/v3_<species>/final_test.{txt,csv}, final_test_pairs.csv

對應: 預測輪廓與 COCO GT 實例 mask 以 IoU 匈牙利配對 (IoU≥0.5 才算偵測到)
指標 (IOD_gt = 人工標注雙眼距離, 作每隻貓的尺度):
  e = ||p - g|| / IOD_gt;  NME = mean(e);  PCK@t = mean(e ≤ t)
  左右錯置: 交換 L/R 後誤差和更小
  IOD rel = (IOD_pred − IOD_gt)/IOD_gt → bias, MAPE;  Bland–Altman: mean(d) ± 1.96·SD(d) (px)
  R–R rel = (RR_pred − RR_gt)/RR_gt (同圖兩隻 GT 右眼皆可見)
  閘門: 正類 = GT 雙眼可見 → precision / recall
  信賴區間: 以「圖片」為單位 bootstrap 2000 次 (同圖動物不獨立)
"""
import os, io, sys, json, glob, contextlib
import numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools import mask as mu
from scipy.optimize import linear_sum_assignment

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECIES = os.environ.get("SPECIES", "cat")
OUT = os.path.join(ROOT, "outputs", f"{os.environ.get('PIPELINE_VERSION', 'v3.1')}_{SPECIES}")
GT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, f"data/gt/{SPECIES}_val_eyes_gt.json")
SMOKE = {39769, 49810, 63552}                    # 凍結前曾目視的 val 圖 (§9.4)
DEFS = ("kp", "centroid")
d2 = lambda p, q: float(np.hypot(p[0] - q[0], p[1] - q[1]))
rng = np.random.default_rng(0)
lines = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)


with contextlib.redirect_stdout(io.StringIO()):
    coco = COCO(os.path.join(ROOT, "data/coco/annotations/instances_val2017.json"))
G = json.load(open(GT))["annotations"]
gt = {g["ann_id"]: g for g in G}
EXP = os.path.join(ROOT, f"data/coco/{SPECIES}_exclusions.json")
EX = json.load(open(EXP))["items"] if os.path.exists(EXP) else []
EX_IMG = {e["image_id"] for e in EX if e["split"] == "val2017" and e["scope"] == "image"}
EX_PAIR = {e["image_id"] for e in EX if e["split"] == "val2017"}

rows, prs = [], []
for p in sorted(glob.glob(os.path.join(OUT, "json", "val2017_*.json"))):
    rep = json.load(open(p)); iid = rep["image_id"]
    anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=iid, catIds=[coco.getCatIds(catNms=[SPECIES])[0]], iscrowd=False))]
    gm = [coco.annToMask(a).astype(bool) for a in anns]
    pm = [mu.decode(r["segmentation"]).astype(bool) for r in rep["coco_results"]]
    match = {}
    if gm and pm:
        M = np.array([[(a & b).sum() / max(1, (a | b).sum()) for b in pm] for a in gm])
        for i, j in zip(*linear_sum_assignment(-M)):
            if M[i, j] >= 0.5:
                match[anns[i]["id"]] = (int(j), float(M[i, j]))
    per_img = {}
    for a in anns:
        g = gt.get(a["id"])
        if g is None:
            continue
        gR, gL = g.get("right"), g.get("left")
        both = bool(gR) and bool(gL)
        r = dict(image_id=iid, ann_id=a["id"], gt_face=g.get("face_visible") is True, gt_both=both,
                 iod_gt=d2(gR, gL) if both else np.nan, detected=a["id"] in match, excluded=iid in EX_IMG)
        if r["detected"]:
            j, iou = match[a["id"]]; pa = rep["animals"][j]
            r.update(pred_idx=j, mask_iou=iou, gate=pa["measurable"] and iid not in EX_IMG,
                     **{f"fail_{k}": not v for k, v in pa["gate_checks"].items()})
            for side, gp in (("right", gR), ("left", gL)):
                r[f"hallu_{side}"] = gp is None and g.get("face_visible") is True and pa["eyes"][side]["kp_score"] >= 0.5
            for d in DEFS:
                pR, pL = pa["eyes"]["right"].get(d), pa["eyes"]["left"].get(d)
                if both and pR and pL:
                    eR, eL = d2(pR, gR) / r["iod_gt"], d2(pL, gL) / r["iod_gt"]
                    sw = d2(pR, gL) + d2(pL, gR) < d2(pR, gR) + d2(pL, gL)
                    iod = d2(pR, pL)
                    r.update({f"{d}_eR": eR, f"{d}_eL": eL, f"{d}_swap": sw, f"{d}_iod": iod,
                              f"{d}_iod_rel": (iod - r["iod_gt"]) / r["iod_gt"], f"{d}_iod_diff": iod - r["iod_gt"]})
            per_img[a["id"]] = (r, pa)
        else:
            r["gate"] = False
        rows.append(r)
    ids = list(per_img)
    for x in range(len(anns)):
        for y in range(x + 1, len(anns)):
            ga, gb = gt.get(anns[x]["id"]), gt.get(anns[y]["id"])
            if not (ga and gb and ga.get("right") and gb.get("right")):
                continue
            rr_gt = d2(ga["right"], gb["right"])
            pr = dict(image_id=iid, a=anns[x]["id"], b=anns[y]["id"], rr_gt=rr_gt, excluded=iid in EX_PAIR,
                      both_detected=anns[x]["id"] in per_img and anns[y]["id"] in per_img)
            if pr["both_detected"]:
                (ra, pa), (rb, pb) = per_img[anns[x]["id"]], per_img[anns[y]["id"]]
                pr["both_gate"] = ra["gate"] and rb["gate"] and not pr["excluded"]
                for d in DEFS:
                    p, q = pa["eyes"]["right"].get(d), pb["eyes"]["right"].get(d)
                    if p and q:
                        pr[f"{d}_rr"] = d2(p, q); pr[f"{d}_rr_rel"] = (d2(p, q) - rr_gt) / rr_gt
                        pr[f"{d}_rr_diff"] = d2(p, q) - rr_gt
            prs.append(pr)

A, P = pd.DataFrame(rows), pd.DataFrame(prs)
A.to_csv(os.path.join(OUT, "final_test.csv"), index=False); P.to_csv(os.path.join(OUT, "final_test_pairs.csv"), index=False)


def boot(df, f, B=2000):
    """以圖片為單位 bootstrap 的 95% CI"""
    imgs = df.image_id.unique()
    if len(imgs) < 3:
        return ""
    g = {i: df[df.image_id == i] for i in imgs}
    v = [f(pd.concat([g[i] for i in rng.choice(imgs, len(imgs))])) for _ in range(B)]
    v = [x for x in v if x == x]
    return f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]" if v else ""


def report(A, P, tag):
    say(f"\n=========== {tag} ===========")
    say(f"GT 實例 {len(A)} 隻 ({A.image_id.nunique()} 張): 臉可見 {int(A.gt_face.sum())}, 雙眼可見 {int(A.gt_both.sum())}")
    say(f"偵測: {int(A.detected.sum())}/{len(A)}；雙眼可見者被偵測 {int(A[A.gt_both].detected.sum())}/{int(A.gt_both.sum())}"
        f"；匹配輪廓 IoU 中位 {A.mask_iou.median():.3f}" if "mask_iou" in A else "")
    pos, gate = A.gt_both, A.gate.astype(bool)
    tp = int((pos & gate).sum())
    say(f"閘門 (正類=GT 雙眼可見): 通過 {int(gate.sum())}, TP {tp} → precision {tp / max(1, gate.sum()):.1%}, recall {tp / max(1, pos.sum()):.1%}")
    hl = A[[c for c in A.columns if c.startswith("hallu_")]].fillna(False).astype(bool).values.sum() if "hallu_right" in A else 0
    nv = int(((A.gt_face) & ~A.gt_both).sum())
    say(f"幻覺: GT 看不到的眼睛卻 kp_score≥0.5: {int(hl)} 次 (GT 有不可見眼睛的臉 {nv} 隻)")
    for sub, name in ((A[A.gt_both & A.detected], "所有雙眼可見且偵測到的"), (A[A.gt_both & A.gate.astype(bool)], "通過閘門的 (實際報告的量測)")):
        say(f"\n-- 眼睛定位/IOD：{name} --")
        for d in DEFS:
            S = sub.dropna(subset=[f"{d}_eR"]) if f"{d}_eR" in sub else sub.iloc[0:0]
            if not len(S):
                say(f"[{d}] n=0"); continue
            e = np.concatenate([S[f"{d}_eR"], S[f"{d}_eL"]])
            dd = S[f"{d}_iod_diff"]
            say(f"[{d:8s}] n={len(S)}: NME {e.mean():.3f} {boot(S, lambda X: np.r_[X[f'{d}_eR'], X[f'{d}_eL']].mean())}"
                f" | 正規化眼睛位置誤差中位數 {np.median(e):.3f}"
                f" | PCK@0.1 {np.mean(e <= .1):.1%} PCK@0.2 {np.mean(e <= .2):.1%} | 左右錯置 {S[f'{d}_swap'].mean():.1%}"
                f" | IOD bias {S[f'{d}_iod_rel'].mean():+.1%} MAPE {S[f'{d}_iod_rel'].abs().mean():.1%} "
                f"{boot(S, lambda X: X[f'{d}_iod_rel'].abs().mean())} | BA {dd.mean():+.2f} ± {1.96 * dd.std():.2f} px")
    if len(P):
        for sub, name in ((P[P.both_detected & ~P.excluded], "兩隻皆偵測到 (未排除)"), (P[P.get("both_gate", False) == True], "兩隻皆通過閘門 (實際報告的 R–R)")):
            say(f"\n-- 右眼距離 R–R：{name} --")
            for d in DEFS:
                S = sub.dropna(subset=[f"{d}_rr"]) if f"{d}_rr" in sub else sub.iloc[0:0]
                if not len(S):
                    say(f"[{d}] n=0"); continue
                say(f"[{d:8s}] n={len(S)} 對: 相對誤差 bias {S[f'{d}_rr_rel'].mean():+.2%}, MAPE {S[f'{d}_rr_rel'].abs().mean():.2%} "
                    f"{boot(S, lambda X: X[f'{d}_rr_rel'].abs().mean())}; 絕對誤差中位 {S[f'{d}_rr_diff'].abs().median():.1f} px; "
                    f"BA {S[f'{d}_rr_diff'].mean():+.2f} ± {1.96 * S[f'{d}_rr_diff'].std():.2f} px")


report(A, P, f"最終測試 COCO val2017 [{SPECIES}] 全部")
report(A[~A.image_id.isin(SMOKE)], P[~P.image_id.isin(SMOKE)] if len(P) else P, "敏感度: 排除凍結前看過的 3 張")
open(os.path.join(OUT, "final_test.txt"), "w").write("\n".join(lines) + "\n")
print("\n->", OUT)
