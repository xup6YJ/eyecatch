"""多模型視覺化比較圖 (第一欄一律為 Ground Truth)
A) 動物輪廓: [COCO GT | Mask2Former | YOLO11x-seg | YOLO11x→SAM2.1]   來源: outputs/exp_a[_cat]/results_*.json
用法: SPECIES=cat python tools/make_comparison_figs.py  -> docs/figs/exp_a_compare_<species>.jpg
"""
import os, io, json, contextlib
import numpy as np, cv2
from pycocotools.coco import COCO
from pycocotools import mask as mu

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECIES = os.environ.get("SPECIES", "cat")
CID = {"cat": 17, "sheep": 20}[SPECIES]
DATASET = os.environ.get("DATASET", "coco")            # oi_cat = 貓的外部開發集（Open Images）
EXP = os.path.join(ROOT, "outputs", "exp_a" + ("" if SPECIES == "sheep" else f"_{SPECIES}") + ("_oi" if DATASET == "oi_cat" else ""))
if DATASET == "oi_cat":
    GT_JSON, IDS_JSON, IMG_DIR, GT_NAME, TAG = ("data/openimages/cat_dev/annotations.json", "data/openimages/cat_dev/ids.json",
                                               "data/openimages/cat_dev/images", "Ground Truth (Open Images)", "cat_oi")
else:
    GT_JSON, IDS_JSON, IMG_DIR, GT_NAME, TAG = ("data/coco/annotations/instances_val2017.json", f"data/coco/{SPECIES}_val2017_ids.json",
                                               "data/coco/val_ge2", "Ground Truth (COCO)", SPECIES)
FIG = os.path.join(ROOT, "docs", "figs"); os.makedirs(FIG, exist_ok=True)
COLS = [(255, 80, 80), (80, 160, 255), (80, 220, 120), (255, 200, 0), (200, 120, 255), (0, 220, 220), (255, 120, 200)]
CFG = [("gt", GT_NAME), ("m2f", "Mask2Former Swin-L"), ("yolo", "YOLO11x-seg"), ("yolo_sam2", "YOLO11x -> SAM 2.1")]
TH = 0.25                                   # 與 v3 一致的信心門檻
W_TILE = 420

with contextlib.redirect_stdout(io.StringIO()):
    c = COCO(os.path.join(ROOT, GT_JSON))
ids = json.load(open(os.path.join(ROOT, IDS_JSON)))
R = {k: json.load(open(os.path.join(EXP, f"results_{k}.json"))) for k, _ in CFG[1:]}


def paint(im, masks, title):
    t = im.copy()
    for i, m in enumerate(masks):
        col = np.array(COLS[i % len(COLS)][::-1])
        t[m] = (0.5 * t[m] + 0.5 * col).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(t, cs, -1, COLS[i % len(COLS)][::-1], 2)
    s = W_TILE / t.shape[1]; t = cv2.resize(t, (W_TILE, int(t.shape[0] * s)))
    cv2.rectangle(t, (0, 0), (W_TILE, 26), (0, 0, 0), -1)
    cv2.putText(t, f"{title}  n={len(masks)}", (6, 19), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return t


# 挑選: 依 GT 數量多、與各設定差異大者 (最能看出差別), 取 6 張
def miou(iid, k):
    g = [c.annToMask(a).astype(bool) for a in c.loadAnns(c.getAnnIds(imgIds=iid, catIds=[CID], iscrowd=False))]
    p = [mu.decode(r["segmentation"]).astype(bool) for r in R[k] if r["image_id"] == iid and r["score"] >= TH]
    return np.mean([max([(a & b).sum() / max(1, (a | b).sum()) for b in p] or [0]) for a in g])


score = {i: np.ptp([miou(i, k) for k in R]) for i in ids}
pick = sorted(ids, key=lambda i: -score[i])[:6]
rows = []
for iid in pick:
    info = c.imgs[iid]
    im = cv2.imread(os.path.join(ROOT, IMG_DIR, info["file_name"]))
    tiles = [paint(im, [c.annToMask(a).astype(bool) for a in c.loadAnns(c.getAnnIds(imgIds=iid, catIds=[CID], iscrowd=False))], CFG[0][1])]
    for k, name in CFG[1:]:
        ms = [mu.decode(r["segmentation"]).astype(bool) for r in sorted(R[k], key=lambda r: -r["score"]) if r["image_id"] == iid and r["score"] >= TH]
        tiles.append(paint(im, ms, f"{name} ({miou(iid, k):.2f})"))
    rows.append(np.hstack([cv2.copyMakeBorder(t, 0, 0, 0, 4, cv2.BORDER_CONSTANT) for t in tiles]))
    print(iid, {k: round(miou(iid, k), 3) for k in R})
Wm = max(r.shape[1] for r in rows)
out = os.path.join(FIG, f"exp_a_compare_{TAG}.jpg")
cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(r, 0, 6, 0, Wm - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("->", out, "(括號內 = 每隻 GT 的最佳匹配 IoU 平均)")
