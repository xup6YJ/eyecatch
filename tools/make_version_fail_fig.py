"""§7.2.7 版本比較的失敗案例圖：v3.2 誤差大幅升高的貓（GT | v3.1 | v3.2）
畫出：GT 眼睛位置（+）、各版本的眼睛 mask 輪廓與質心（×）；臉很小，所以裁切眼睛附近並放大。
需要：outputs/v3.1_cat、outputs/v3.2_cat 的 json / final_test.csv；眼睛 mask 由兩版 pipeline 重新產生（argv[1], argv[2] 的 json）。
用法：
  for v in v3.1 v3.2; do PIPELINE_VERSION=$v FLIP=0 python tools/dump_eye_masks.py outputs/masks_$v.json; done
  python tools/make_version_fail_fig.py outputs/masks_v3.1.json outputs/masks_v3.2.json  -> docs/figs/version_compare_fail.jpg
"""
import os, sys, json
import numpy as np, cv2, pandas as pd
from pycocotools.coco import COCO
import io, contextlib

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CATS = [(117374, 2066662), (375493, 2066637), (398810, 51110)]
MK = {"v3.1": json.load(open(sys.argv[1])), "v3.2": json.load(open(sys.argv[2]))}
gt = {a["ann_id"]: a for a in json.load(open(os.path.join(ROOT, "samples/gt/cat_val_eyes_gt.json")))["annotations"]}
with contextlib.redirect_stdout(io.StringIO()):
    coco = COCO(os.path.join(ROOT, "data/coco/annotations/instances_val2017.json"))
CR, CL, CG = (0, 255, 255), (255, 0, 255), (0, 255, 0)      # BGR：右眼黃、左眼洋紅、GT 綠
S = 360                                                      # 每格輸出寬度


def tile(bgr, box, scale, title, sub, draw):
    x0, y0, x1, y1 = box
    t = cv2.resize(bgr[y0:y1, x0:x1], ((x1 - x0) * scale, (y1 - y0) * scale), interpolation=cv2.INTER_CUBIC)
    draw(t, lambda p: (int((p[0] - x0 + 0.5) * scale), int((p[1] - y0 + 0.5) * scale)))
    t = cv2.resize(t, (S, int(S * t.shape[0] / t.shape[1])))
    head = np.full((44, S, 3), 30, np.uint8)
    cv2.putText(head, title, (6, 18), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(head, sub, (6, 37), 0, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([head, t])


rows = []
for iid, aid in CATS:
    info = coco.imgs[iid]
    bgr = cv2.imread(os.path.join(ROOT, "data/coco/val_ge2", info["file_name"]))
    H, W = bgr.shape[:2]
    g = gt[aid]; gR, gL = np.array(g["right"]), np.array(g["left"]); iod_gt = float(np.linalg.norm(gR - gL))
    c = (gR + gL) / 2; half = max(12, int(1.6 * iod_gt))
    box = (int(max(0, c[0] - half)), int(max(0, c[1] - half)), int(min(W, c[0] + half)), int(min(H, c[1] + half)))
    scale = max(1, int(round(S / (box[2] - box[0]))))

    def draw_gt(t, f):
        for p, col in ((gR, CR), (gL, CL)):
            cv2.drawMarker(t, f(p), col, cv2.MARKER_CROSS, 22, 2)
    tiles = [tile(bgr, box, scale, f"COCO val {iid}: Human GT", f"IOD {iod_gt:.1f} px (cat not measurable: too small)", draw_gt)]
    for v in ("v3.1", "v3.2"):
        ft = pd.read_csv(os.path.join(ROOT, f"outputs/{v}_cat/final_test.csv"))
        row = ft[ft.ann_id == aid].iloc[0]; k = int(row.pred_idx)
        rep = json.load(open(os.path.join(ROOT, f"outputs/{v}_cat/json/val2017_{iid}.json")))
        e = rep["animals"][k]["eyes"]; masks = MK[v][str(iid)][k]

        def draw_pred(t, f, e=e, masks=masks):
            for p, col in ((gR, CG), (gL, CG)):
                cv2.drawMarker(t, f(p), col, cv2.MARKER_CROSS, 14, 1)
            for s, col in (("right", CR), ("left", CL)):
                if masks[s]:
                    m = np.zeros(bgr.shape[:2], np.uint8); yx = np.array(masks[s]); m[yx[:, 0], yx[:, 1]] = 1
                    mm = cv2.resize(m[box[1]:box[3], box[0]:box[2]], ((box[2] - box[0]) * scale, (box[3] - box[1]) * scale), interpolation=cv2.INTER_NEAREST)
                    cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(t, cs, -1, col, 2)
                if e[s].get("centroid"):
                    cv2.drawMarker(t, f(e[s]["centroid"]), col, cv2.MARKER_TILTED_CROSS, 18, 2)
        rule = "rule: contains kp, area <= 1.2x box" if v == "v3.1" else "SAM standard: highest score"
        tiles.append(tile(bgr, box, scale, f"{v} ({rule})", f"IOD {row.centroid_iod:.1f} px, error {abs(row.centroid_iod_rel):.1%}", draw_pred))
    hh = max(t.shape[0] for t in tiles)
    rows.append(np.hstack([cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 4, cv2.BORDER_CONSTANT) for t in tiles]))
leg = np.full((30, rows[0].shape[1], 3), 30, np.uint8)
cv2.putText(leg, "yellow = right eye, magenta = left eye (cat's own); +: GT (green + in pred columns); x: mask centroid; outline: eye mask",
            (6, 20), 0, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
out = os.path.join(ROOT, "docs/figs/version_compare_fail.jpg")
cv2.imwrite(out, np.vstack([leg] + [cv2.copyMakeBorder(r, 0, 6, 0, 0, cv2.BORDER_CONSTANT) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("->", out)
