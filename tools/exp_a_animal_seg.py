"""實驗 A: 動物輪廓分割消融 (COCO val2017, ≥2 隻羊的 47 張圖, 只評估 sheep)

設定:
  m2f          Mask2Former Swin-L (COCO instance)
  yolo         YOLO11x-seg (retina_masks, 原圖解析度 mask)
  yolo+sam2    YOLO11x-seg bbox -> SAM 2.1-L (bbox prompt) 重新分割
  m2f+sam2     Mask2Former bbox -> SAM 2.1-L (bbox prompt) 重新分割
指標:
  COCO mask AP / AP50 / AP75 / AP_S/M/L / AR100      (全部偵測 score>=0.05)
  操作點 score>=0.5:  precision / recall @IoU0.5, 匹配 mask IoU, Boundary IoU (Cheng et al. 2021, d=2% 對角線)
  黏連率: 預測 mask 同時覆蓋 ≥2 隻 GT 羊各 >20% 面積 的比例
  推論時間 (ms/img, 含 GPU 同步, 第一張暖機不計)
用法: python tools/exp_a_animal_seg.py
"""
import os, io, json, time, contextlib
import numpy as np, torch, cv2, pandas as pd
from PIL import Image
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
from ultralytics import YOLO, SAM

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# DATASET=oi_cat → 貓的外部開發集（Open Images V7，tools/build_openimages_cat.py）；預設為 COCO val
DATASET = os.environ.get("DATASET", "coco")
if DATASET == "oi_cat":
    GT_JSON = os.path.join(ROOT, "data/openimages/cat_dev/annotations.json")
    IDS_JSON = os.path.join(ROOT, "data/openimages/cat_dev/ids.json")
    IMG_DIR = os.path.join(ROOT, "data/openimages/cat_dev/images")
else:
    GT_JSON = os.path.join(ROOT, "data/coco/annotations/instances_val2017.json")
    IDS_JSON = os.path.join(ROOT, f"data/coco/{os.environ.get('SPECIES', 'sheep')}_val2017_ids.json")
    IMG_DIR = os.path.join(ROOT, "data/coco/val_ge2")
OUT = os.path.join(ROOT, "outputs", "exp_a" + ("" if os.environ.get("SPECIES", "sheep") == "sheep" else "_" + os.environ["SPECIES"]) + ("_oi" if DATASET == "oi_cat" else "")); os.makedirs(OUT, exist_ok=True)
MODELS = os.path.join(ROOT, "models"); os.makedirs(MODELS, exist_ok=True)
SPECIES = os.environ.get("SPECIES", "sheep")
SHEEP = {"cat": 17, "dog": 18, "horse": 19, "sheep": 20, "cow": 21, "bear": 23}[SPECIES]   # 目標類別 id (變數名沿用)
LOW, OP = 0.05, 0.5
DEV = "cuda"

with contextlib.redirect_stdout(io.StringIO()):
    coco = COCO(GT_JSON)
ids = json.load(open(IDS_JSON))

m2f_proc = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-large-coco-instance")
m2f = Mask2FormerForUniversalSegmentation.from_pretrained("facebook/mask2former-swin-large-coco-instance").to(DEV).eval()
M2F_SHEEP = [k for k, v in m2f.config.id2label.items() if v == SPECIES][0]
yolo = YOLO(os.path.join(MODELS, "yolo11x-seg.pt"))
YOLO_SHEEP = [k for k, v in yolo.names.items() if v == SPECIES][0]
sam2 = SAM(os.path.join(MODELS, "sam2.1_l.pt"))


def sync():
    torch.cuda.synchronize()


@torch.no_grad()
def run_m2f(img):
    inp = m2f_proc(images=img, return_tensors="pt").to(DEV)
    r = m2f_proc.post_process_instance_segmentation(m2f(**inp), threshold=LOW, target_sizes=[img.size[::-1]],
                                                     return_binary_maps=True)[0]
    out = []
    for k, s in enumerate(r["segments_info"]):
        if s["label_id"] == M2F_SHEEP:
            m = r["segmentation"][k].cpu().numpy().astype(bool)
            if m.any():
                out.append((m, float(s["score"])))
    return out


def run_yolo(path, W, H):
    r = yolo.predict(path, conf=LOW, classes=[YOLO_SHEEP], retina_masks=True, verbose=False, max_det=300)[0]
    if r.masks is None:
        return []
    ms = r.masks.data.cpu().numpy().astype(bool)
    return [(m[:H, :W], float(s)) for m, s in zip(ms, r.boxes.conf.cpu().numpy()) if m.any()]


def box_of(m):
    ys, xs = np.where(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def refine_sam2(path, dets, W, H):
    if not dets:
        return []
    r = sam2(path, bboxes=[box_of(m) for m, _ in dets], verbose=False)[0]
    ms = r.masks.data.cpu().numpy().astype(bool)
    return [(m[:H, :W], s) for m, (_, s) in zip(ms, dets)]


def boundary(m, d):
    m = m.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    return (m - cv2.erode(m, k)).astype(bool)


def biou(p, g, d):
    bp, bg = boundary(p, d) & p, boundary(g, d) & g
    u = (bp | bg).sum()
    return (bp & bg).sum() / u if u else 1.0


CONFIGS = ["m2f", "yolo", "yolo+sam2", "m2f+sam2"]
res = {c: [] for c in CONFIGS}
op_rows, times = [], {c: [] for c in CONFIGS}
vis_ids = ids[:6]
for n, iid in enumerate(tqdm(ids, desc="exp A", unit="img", dynamic_ncols=True)):
    info = coco.imgs[iid]
    path = os.path.join(IMG_DIR, info["file_name"])
    img = Image.open(path).convert("RGB"); W, H = img.size
    sync(); t = time.perf_counter(); d_m2f = run_m2f(img); sync(); t_m2f = time.perf_counter() - t
    sync(); t = time.perf_counter(); d_yolo = run_yolo(path, W, H); sync(); t_yolo = time.perf_counter() - t
    sync(); t = time.perf_counter(); d_ys = refine_sam2(path, d_yolo, W, H); sync(); t_ys = time.perf_counter() - t
    sync(); t = time.perf_counter(); d_ms = refine_sam2(path, d_m2f, W, H); sync(); t_ms = time.perf_counter() - t
    dets = {"m2f": d_m2f, "yolo": d_yolo, "yolo+sam2": d_ys, "m2f+sam2": d_ms}
    if n > 0:   # 第一張含 cudnn/模型暖機
        for c, tt in zip(CONFIGS, [t_m2f, t_yolo, t_yolo + t_ys, t_m2f + t_ms]):
            times[c].append(tt * 1000)
    gts = [coco.annToMask(a).astype(bool) for a in coco.loadAnns(coco.getAnnIds(imgIds=iid, catIds=[SHEEP], iscrowd=False))]
    d_px = max(1, int(round(0.02 * np.hypot(W, H))))
    for c, D in dets.items():
        for m, s in D:
            r = mask_utils.encode(np.asfortranarray(m.astype(np.uint8))); r["counts"] = r["counts"].decode()
            res[c].append(dict(image_id=iid, category_id=SHEEP, score=s, segmentation=r))
        P = [m for m, s in D if s >= OP]
        M = np.array([[(p & g).sum() / max(1, (p | g).sum()) for g in gts] for p in P]) if P and gts else np.zeros((len(P), len(gts)))
        tp, ious, bious = 0, [], []
        if P and gts:
            ri, ci = linear_sum_assignment(-M)
            for i, j in zip(ri, ci):
                if M[i, j] >= 0.5:
                    tp += 1; ious.append(M[i, j]); bious.append(biou(P[i], gts[j], d_px))
        merged = sum(sum((p & g).sum() / max(1, g.sum()) > 0.2 for g in gts) >= 2 for p in P)
        op_rows.append(dict(config=c, image_id=iid, n_pred=len(P), n_gt=len(gts), tp=tp,
                            iou_sum=sum(ious), biou_sum=sum(bious), merged=merged))
    if iid in vis_ids:
        tiles = []
        for c in CONFIGS:
            im = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            for k, (m, s) in enumerate([x for x in dets[c] if x[1] >= OP]):
                col = np.array([(k * 67) % 255, (k * 131 + 80) % 255, (k * 199 + 160) % 255])
                im[m] = (0.5 * im[m] + 0.5 * col).astype(np.uint8)
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(im, cs, -1, tuple(int(x) for x in col), 2)
            cv2.putText(im, c, (8, 28), 0, 0.9, (255, 255, 255), 3); cv2.putText(im, c, (8, 28), 0, 0.9, (0, 0, 0), 1)
            tiles.append(im)
        cv2.imwrite(os.path.join(OUT, f"vis_{iid}.jpg"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))

# ---------------- 彙整 ----------------
OPD = pd.DataFrame(op_rows)
rows = []
for c in CONFIGS:
    json.dump(res[c], open(os.path.join(OUT, f"results_{c.replace('+', '_')}.json"), "w"))
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(coco, coco.loadRes(res[c]), "segm") if res[c] else None
        E.params.imgIds = ids; E.params.catIds = [SHEEP]; E.evaluate(); E.accumulate(); E.summarize()
    s = E.stats
    X = OPD[OPD.config == c]
    tp = X.tp.sum()
    rows.append({"config": c, "AP": s[0], "AP50": s[1], "AP75": s[2], "AP_S": s[3], "AP_M": s[4], "AP_L": s[5], "AR100": s[8],
                 f"P@{OP}": tp / max(1, X.n_pred.sum()), f"R@{OP}": tp / max(1, X.n_gt.sum()),
                 "mIoU(TP)": X.iou_sum.sum() / max(1, tp), "BoundaryIoU(TP)": X.biou_sum.sum() / max(1, tp),
                 "黏連率": X.merged.sum() / max(1, X.n_pred.sum()), "ms/img": np.mean(times[c])})
T = pd.DataFrame(rows).set_index("config")
T.to_csv(os.path.join(OUT, "exp_a_summary.csv"))
with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 250, "display.max_columns", 30):
    print(f"\n實驗 A [{SPECIES}]: {len(ids)} 張, GT {OPD[OPD.config == 'm2f'].n_gt.sum()} 隻 (iscrowd=0)")
    print(T.to_string())
print("->", OUT)
