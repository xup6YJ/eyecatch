"""§10 全參數系統化檢查 — 分割階段（開發資料 = 羊的 COCO val 47 張；貓 val 為測試集，不使用）
(a) 精修一致性門檻 REFINE_MIN_IOU：SAM2 mask 與 YOLO mask 的 IoU ≥ t 才採用 SAM2，否則退回 YOLO
    準則 = mask AP；與最佳值做以圖片為單位的配對 bootstrap（500 次）
(b) 偵測信心門檻 DET_CONF：準則 = F1（IoU ≥ 0.5 的匈牙利匹配）；配對 bootstrap 與最佳值比較
來源: outputs/exp_a/results_yolo.json 與 results_yolo_sam2.json（同一組 YOLO 偵測，以 (image, score) 對應）
用法: python tools/param_audit_seg.py
"""
import os, io, json, copy, contextlib
import numpy as np, pandas as pd
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mu
from scipy.optimize import linear_sum_assignment

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
B = 500
DATASET = os.environ.get("DATASET", "coco")          # coco = 羊的 COCO val；oi_cat = 貓的 Open Images 開發集
if DATASET == "oi_cat":
    CID, GT_JSON, IDS_JSON, EXP, TAG = 17, "data/openimages/cat_dev/annotations.json", "data/openimages/cat_dev/ids.json", "outputs/exp_a_cat_oi", "oi_cat_"
else:
    CID, GT_JSON, IDS_JSON, EXP, TAG = 20, "data/coco/annotations/instances_val2017.json", "data/coco/sheep_val2017_ids.json", "outputs/exp_a", ""
with contextlib.redirect_stdout(io.StringIO()):
    coco = COCO(os.path.join(ROOT, GT_JSON))
ids = json.load(open(os.path.join(ROOT, IDS_JSON)))
print(f"資料集: {DATASET}（{len(ids)} 張）")
Y = json.load(open(os.path.join(ROOT, EXP, "results_yolo.json")))
S = {(r["image_id"], round(r["score"], 5)): r for r in json.load(open(os.path.join(ROOT, EXP, "results_yolo_sam2.json")))}
rng = np.random.default_rng(0)
OUT = os.path.join(ROOT, "outputs", "param_audit"); os.makedirs(OUT, exist_ok=True)

# 每個偵測: YOLO mask 與 SAM2 mask 的 IoU
for r in Y:
    s = S[(r["image_id"], round(r["score"], 5))]
    r["iou_ys"] = float(mu.iou([s["segmentation"]], [r["segmentation"]], [0])[0][0]); r["sam2_seg"] = s["segmentation"]
iou = np.array([r["iou_ys"] for r in Y if r["score"] >= 0.25])
print(f"YOLO vs SAM2 mask IoU（conf≥0.25 的 {len(iou)} 個偵測）: 中位 {np.median(iou):.3f}, "
      f"<0.5 有 {np.sum(iou < .5)} 個, <0.7 有 {np.sum(iou < .7)} 個, <0.9 有 {np.sum(iou < .9)} 個")


def evaluator(res):
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(coco, coco.loadRes(res), "segm"); E.params.imgIds = ids; E.params.catIds = [CID]; E.evaluate()
    return E


def ap(E, sample):
    I, A = len(E.params.imgIds), len(E.params.areaRng)
    E2 = copy.copy(E); E2.evalImgs = [E.evalImgs[a * I + s] for a in range(A) for s in sample]
    p = copy.deepcopy(E.params); p.imgIds = list(range(len(sample))); E2.params = p; E2._paramsEval = copy.deepcopy(p)
    with contextlib.redirect_stdout(io.StringIO()):
        E2.accumulate()
    pr = E2.eval["precision"][:, :, 0, 0, -1]
    return float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0


samples = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
full = list(range(len(ids)))
TH = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
EV, rows = {}, []
for t in tqdm(TH, desc="REFINE_MIN_IOU", dynamic_ncols=True):
    res = [dict(image_id=r["image_id"], category_id=CID, score=r["score"],
                segmentation=r["sam2_seg"] if r["iou_ys"] >= t else r["segmentation"]) for r in Y]
    EV[t] = evaluator(res)
    rows.append(dict(t=t, AP=ap(EV[t], full), n_fallback=int(sum(r["iou_ys"] < t for r in Y if r["score"] >= .25))))
R = pd.DataFrame(rows); best = R.loc[R.AP.idxmax(), "t"]
bs = {t: np.array([ap(EV[t], s) for s in samples]) for t in tqdm(TH, desc="bootstrap", dynamic_ncols=True)}
R["ΔAP_vs_best"] = R.AP - R.AP.max()
R["95%CI"] = [f"[{np.percentile(bs[t] - bs[best], 2.5):+.4f}, {np.percentile(bs[t] - bs[best], 97.5):+.4f}]" for t in R.t]
R["label"] = R.t.map(lambda t: "全用 SAM2" if t == 0 else ("全用 YOLO" if t > 1 else ""))
print(f"\n(a) 精修一致性門檻（{DATASET}，mask AP；n_fallback = conf≥0.25 中退回 YOLO 的偵測數）")
print(R.round(4).to_string(index=False)); R.to_csv(os.path.join(OUT, TAG + "seg_refine_min_iou.csv"), index=False)

# ---- (b) 偵測信心門檻：以 v3 的 mask（t=0.5 精修規則）計算 F1 ----
gts = {i: [coco.annToMask(a).astype(bool) for a in coco.loadAnns(coco.getAnnIds(imgIds=i, catIds=[CID], iscrowd=False))] for i in ids}
pm = {i: [(r["score"], mu.decode(r["sam2_seg"] if r["iou_ys"] >= .5 else r["segmentation"]).astype(bool)) for r in Y if r["image_id"] == i] for i in ids}
CT = np.round(np.arange(0.05, 0.71, 0.05), 2)
per = np.zeros((len(CT), len(ids), 3))                  # tp, npred, ngt
for k, c in enumerate(CT):
    for j, i in enumerate(ids):
        P_ = [m for s, m in pm[i] if s >= c]; G = gts[i]; tp = 0
        if P_ and G:
            M = np.array([[(a & b).sum() / max(1, (a | b).sum()) for b in G] for a in P_])
            a_, b_ = linear_sum_assignment(-M); tp = int((M[a_, b_] >= .5).sum())
        per[k, j] = (tp, len(P_), len(G))
f1 = lambda X: 2 * X[..., 0].sum(-1) / np.maximum(1, X[..., 1].sum(-1) + X[..., 2].sum(-1))
F = f1(per); kb = int(F.argmax())
bf = np.array([f1(per[:, s]) for s in samples])         # B x len(CT)
rows = []
for k, c in enumerate(CT):
    d = bf[:, k] - bf[:, kb]
    rows.append(dict(conf=c, precision=per[k, :, 0].sum() / max(1, per[k, :, 1].sum()), recall=per[k, :, 0].sum() / per[k, :, 2].sum(),
                     F1=F[k], ΔF1_vs_best=F[k] - F[kb], **{"95%CI": f"[{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]"}))
C = pd.DataFrame(rows)
print(f"\n(b) 偵測信心門檻（{DATASET}，F1 @ IoU 0.5；最佳 conf={CT[kb]:.2f}）")
print(C.round(4).to_string(index=False)); C.to_csv(os.path.join(OUT, TAG + "seg_det_conf.csv"), index=False)
