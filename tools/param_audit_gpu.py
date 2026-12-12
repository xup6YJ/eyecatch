"""§10 全參數系統化檢查 — GPU 部分（只用開發資料 Animal-Pose test，GT bbox 輸入 = top-down，隔離偵測誤差）
(1) 眼睛 mask 候選：每隻眼睛存下 SAM 2.1 multimask 的 3 個候選（分數、面積、是否含 kp、質心）→ 離線掃描選擇規則
(2) 解析度：把影像縮小，使 GT 雙眼距離 = 8/10/12/15/20/25/30/40 px，以 v3 完全相同的程式量誤差 → 決定最小 IOD
用法: SPECIES=cat python tools/param_audit_gpu.py   (使用凍結的 pipeline.py；方框 = 該物種先驗)
輸出: outputs/param_audit/{species}_eye_candidates.csv, {species}_resolution.csv
"""
import os, sys, json
import numpy as np, cv2, pandas as pd, torch
from PIL import Image
from tqdm import tqdm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
os.environ.setdefault("SPECIES", "cat")
import pipeline as P  # noqa: E402

SP = P.SPECIES
OUT = os.path.join(ROOT, "outputs", "param_audit"); os.makedirs(OUT, exist_ok=True)
ann = json.load(open(os.path.join(ROOT, "data/animalpose/ann/annotations/animalpose_test.json")))
imgs = {i["id"]: i for i in ann["images"]}
items = [a for a in ann["annotations"] if f"/{SP}/" in imgs[a["image_id"]]["file_name"]
         and a["keypoints"][2] > 0 and a["keypoints"][5] > 0]
TARGETS = [8, 10, 12, 15, 20, 25, 30, 40]


@torch.no_grad()
def run(bgr, box):
    """與 pipeline.process 相同的眼睛流程（bbox 用 GT）；回傳 animal dict 與 SAM 原始候選"""
    H, W = bgr.shape[:2]
    an = [dict(det_score=1.0, box=box, mask=np.ones((H, W), bool))]
    P.sam2.set_image(bgr)
    P.keypoints(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), an)
    a = an[0]
    half = max(3.0, P.EYE_HALF * P.dist(a["eyes"]["left"]["kp"], a["eyes"]["right"]["kp"]))
    prm = []
    for s in ("left", "right"):
        x, y = a["eyes"][s]["kp"]
        prm.append((s, [max(0, x - half), max(0, y - half), min(W - 1, x + half), min(H - 1, y + half)], [x, y]))
    m, b = P.sam2.inference_features(P.sam2.features, src_shape=(H, W), bboxes=[p[1] for p in prm],
                                     points=[[p[2]] for p in prm], labels=[[1], [1]], multimask_output=True)
    ms = m.cpu().numpy().reshape(2, 3, H, W); sc = b[:, 4].cpu().numpy().reshape(2, 3)
    return a, prm, ms, sc, half


cand_rows, res_rows = [], []
for a in tqdm(items, desc=f"param audit [{SP}]", unit="animal"):
    info = imgs[a["image_id"]]
    bgr0 = cv2.imread(os.path.join(ROOT, "data/animalpose/test_images/x", info["file_name"]))
    k = a["keypoints"]; gL0, gR0 = np.array(k[0:2]), np.array(k[3:5]); iod0 = float(np.linalg.norm(gL0 - gR0))
    x, y, w, h = a["bbox"]
    # ---- (1) 原解析度：存 3 個候選 ----
    an, prm, ms, sc, half = run(bgr0, [x, y, x + w, y + h])
    for j, (s, box, (px, py)) in enumerate(prm):
        g = gL0 if s == "left" else gR0
        area_box = (box[2] - box[0]) * (box[3] - box[1])
        xi, yi = int(round(px)), int(round(py))
        H, W = bgr0.shape[:2]; xi, yi = min(W - 1, max(0, xi)), min(H - 1, max(0, yi))
        kp_err = float(np.linalg.norm(np.array([px, py]) - g)) / iod0
        for c in range(3):
            mk = ms[j, c]; ar = int(mk.sum())
            if ar:
                ys, xs = np.where(mk); cen = np.array([xs.mean(), ys.mean()]); err = float(np.linalg.norm(cen - g)) / iod0
            else:
                err = np.nan
            cand_rows.append(dict(ann_id=a["id"], side=s, cand=c, score=float(sc[j, c]), area=ar,
                                  area_ratio=ar / max(1.0, area_box), contains_kp=bool(mk[yi, xi]) if ar else False,
                                  err=err, kp_err=kp_err, iod_gt=iod0, half=half))
    # ---- (2) 解析度：縮小到目標 IOD ----
    for t in [None] + [t for t in TARGETS if t < iod0]:
        s_ = 1.0 if t is None else t / iod0
        bgr = bgr0 if t is None else cv2.resize(bgr0, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA)
        H, W = bgr.shape[:2]
        aa = [dict(det_score=1.0, box=[x * s_, y * s_, (x + w) * s_, (y + h) * s_], mask=np.ones((H, W), bool))]
        P.sam2.set_image(bgr)
        P.keypoints(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), aa)
        P.eye_masks(aa, H, W)                                   # v3 原樣的眼睛分割（含現行選擇規則）
        e = aa[0]["eyes"]; gL, gR = gL0 * s_, gR0 * s_; iod_t = iod0 * s_
        r = dict(ann_id=a["id"], target=("native" if t is None else t), iod_gt_px=iod_t)
        for how in ("kp", "centroid"):
            L, R = e["left"].get(how), e["right"].get(how)
            if L and R:
                r[f"{how}_nme"] = (np.linalg.norm(np.array(L) - gL) + np.linalg.norm(np.array(R) - gR)) / 2 / iod_t
                r[f"{how}_iod_rel"] = (P.dist(L, R) - iod_t) / iod_t
        res_rows.append(r)

pd.DataFrame(cand_rows).to_csv(os.path.join(OUT, f"{SP}_eye_candidates.csv"), index=False)
pd.DataFrame(res_rows).to_csv(os.path.join(OUT, f"{SP}_resolution.csv"), index=False)
print("->", OUT, len(items), "animals")
