"""以人工 GT 評估眼睛定位與量測準確度
用法: TARGET=sheep python tools/eval_gt.py [data/gt/sheep_eyes_gt.json]

指標 (IOD_gt = GT 雙眼距離, 作為每隻動物的尺度正規化):
  眼睛定位  e_i = ||p_i - g_i||_2 / IOD_gt
            NME   = mean(e_i)
            PCK@t = mean(e_i <= t),  t = 0.1, 0.2
            左右錯置: 交換 L/R 後的誤差和 < 原誤差和
  雙眼距離  rel_err = (IOD_pred - IOD_gt) / IOD_gt      -> bias = mean, MAPE = mean|.|
            Bland-Altman: mean diff ± 1.96·SD (px)
  右眼距離  rel_err = (RR_pred - RR_gt) / RR_gt         (兩隻皆有 GT 右眼的配對)
  閘門      以「GT 兩眼皆可見」為正類: precision / recall
            幻覺率 = GT 該眼不可見, 但模型給出 kp_score>=0.5 的比例
"""
import os, sys, json, glob
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TARGET = os.environ.get("TARGET", "sheep")
GT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, f"data/gt/{TARGET}_eyes_gt.json")
MODELS, DEFS = ("coco", "ap10k"), ("kp", "centroid")
G_SCORE, G_RES, G_FRONTAL, G_NOSE = 0.5, 15.0, 0.8, 0.5
d2 = lambda p, q: float(np.hypot(p[0] - q[0], p[1] - q[1]))

gt = {(a["image_id"], a["animal"]): a for a in json.load(open(GT))["annotations"]}
pred = {}
for p in glob.glob(os.path.join(ROOT, "outputs", f"{TARGET}_json", "*.json")):
    rep = json.load(open(p))
    for i, a in enumerate(rep["animals"]):
        pred[(rep["image_id"], i)] = a
print(f"GT 標註 {len(gt)} 隻; 臉可見 {sum(g.get('face_visible') is True for g in gt.values())}; "
      f"雙眼皆可見 {sum(bool(g.get('right')) and bool(g.get('left')) for g in gt.values())}")


def gate(ev):
    L, R, N = ev.get("left"), ev.get("right"), ev.get("nose")
    if not (L and R and N):
        return False
    iod = d2(L["kp"], R["kp"])
    fr = iod / np.mean([d2(L["kp"], N["kp"]), d2(R["kp"], N["kp"])])
    return min(L["kp_score"], R["kp_score"]) >= G_SCORE and N["kp_score"] >= G_NOSE and iod >= G_RES and fr >= G_FRONTAL


rows = []
for key, g in gt.items():
    a = pred.get(key)
    if a is None:
        continue
    gR, gL = g.get("right"), g.get("left")
    both = bool(gR) and bool(gL)
    for m in MODELS:
        ev = a["pose"][m]
        r = dict(image_id=key[0], animal=key[1], model=m, gt_both=both, gt_face=g.get("face_visible") is True,
                 gate=gate(ev), iod_gt=d2(gR, gL) if both else None)
        for side, gp in (("right", gR), ("left", gL)):
            e = ev.get(side)
            r[f"hallu_{side}"] = (gp is None and g.get("face_visible") is not None and e is not None and e["kp_score"] >= G_SCORE)
        for d in DEFS:
            pR, pL = (ev.get("right") or {}).get(d), (ev.get("left") or {}).get(d)
            if both and pR and pL:
                eR, eL = d2(pR, gR) / r["iod_gt"], d2(pL, gL) / r["iod_gt"]
                swapped = d2(pR, gL) + d2(pL, gR) < d2(pR, gR) + d2(pL, gL)
                iod_p = d2(pR, pL)
                r.update({f"{d}_eR": eR, f"{d}_eL": eL, f"{d}_swap": swapped,
                          f"{d}_iod": iod_p, f"{d}_iod_rel": (iod_p - r["iod_gt"]) / r["iod_gt"]})
        rows.append(r)
E = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
E.to_csv(os.path.join(ROOT, "outputs", f"{TARGET}_gt_eval_per_animal.csv"), index=False)


def block(D, title):
    print(f"\n=== {title} ===")
    for m in MODELS:
        for d in DEFS:
            X = D[(D.model == m) & D[f"{d}_eR"].notna()] if f"{d}_eR" in D else D.iloc[:0]
            if not len(X):
                print(f"{m:6s} {d:8s} n=0"); continue
            e = pd.concat([X[f"{d}_eR"], X[f"{d}_eL"]])
            rel = X[f"{d}_iod_rel"]; diff = X[f"{d}_iod"] - X["iod_gt"]
            print(f"{m:6s} {d:8s} n={len(X):3d} | NME={e.mean():.3f} PCK@0.1={np.mean(e <= .1):.1%} PCK@0.2={np.mean(e <= .2):.1%} "
                  f"左右錯置={X[f'{d}_swap'].mean():.1%} | IOD bias={rel.mean():+.1%} MAPE={rel.abs().mean():.1%} "
                  f"中位|err|={rel.abs().median():.1%} | Bland-Altman {diff.mean():+.2f}±{1.96*diff.std():.2f}px")


block(E, "全部『GT 雙眼可見』且模型有雙眼預測者")
block(E[E.gate], "其中通過閘門者 (各模型自己的閘門)")

print("\n=== 閘門 vs GT (正類 = GT 雙眼皆可見) ===")
for m in MODELS:
    X = E[(E.model == m) & (E.gt_face | ~E.gt_both)]
    tp = (X.gate & X.gt_both).sum(); fp = (X.gate & ~X.gt_both).sum(); fn = (~X.gate & X.gt_both).sum()
    acc = X[X.gate & X.gt_both]
    good = (acc["kp_iod_rel"].abs() <= .1).mean() if len(acc) else float("nan")
    hall = X[["hallu_right", "hallu_left"]].values.sum() / max(1, (~X.gt_both).sum())
    print(f"{m:6s} precision={tp/max(1,tp+fp):.1%} recall={tp/max(1,tp+fn):.1%} (TP={tp} FP={fp} FN={fn}) | "
          f"通過且 |IOD誤差|≤10%: {good:.1%} | 不可見眼被高信心幻覺: {hall:.2f} 眼/隻")

# ---- 兩隻動物右眼距離
print("\n=== 兩隻動物右眼距離 (兩隻皆有 GT 右眼) ===")
by_img = {}
for (iid, i), g in gt.items():
    if g.get("right") and (iid, i) in pred:
        by_img.setdefault(iid, []).append(i)
prs = []
for iid, idx in by_img.items():
    for x in range(len(idx)):
        for y in range(x + 1, len(idx)):
            i, j = idx[x], idx[y]
            rr_gt = d2(gt[(iid, i)]["right"], gt[(iid, j)]["right"])
            for m in MODELS:
                for d in DEFS:
                    p = (pred[(iid, i)]["pose"][m].get("right") or {}).get(d)
                    q = (pred[(iid, j)]["pose"][m].get("right") or {}).get(d)
                    if p and q:
                        rr = d2(p, q)
                        prs.append(dict(image_id=iid, a=i, b=j, model=m, d=d, rr_gt=rr_gt, rr=rr,
                                        rel=(rr - rr_gt) / rr_gt, abs_px=abs(rr - rr_gt)))
PR = pd.DataFrame(prs)
PR.to_csv(os.path.join(ROOT, "outputs", f"{TARGET}_gt_eval_pairs.csv"), index=False)
if len(PR):
    for (m, d), X in PR.groupby(["model", "d"]):
        print(f"{m:6s} {d:8s} n={len(X):3d} | 相對誤差 bias={X.rel.mean():+.2%} MAPE={X.rel.abs().mean():.2%} "
              f"中位={X.rel.abs().median():.2%} | 絕對誤差中位={X.abs_px.median():.1f}px p90={X.abs_px.quantile(.9):.1f}px")
