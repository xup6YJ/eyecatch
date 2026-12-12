"""眼睛定位比較圖 (第一欄為 Ground Truth): Animal-Pose test 貓 (外部 GT)
欄: [GT 眼睛 (人工) | ViTPose AP-10K keypoint | SAM 2.1 眼睛 mask + 質心 (方框 0.20·IOD)]
與 v3 相同的程式碼 (import pipeline), 但以 GT bbox 輸入 (top-down, 隔離偵測誤差), 同實驗 B。
挑圖: 固定亂數種子 0 從雙眼可見的貓中抽 8 隻 (不挑好看的)
用法: SPECIES=cat python tools/make_eye_compare_fig.py -> docs/figs/exp_b_eye_compare_cat.jpg
"""
import os, sys, json, random
import numpy as np, cv2
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
os.environ.setdefault("SPECIES", "cat")
import pipeline as P                                    # noqa: E402  (載入 v3 模型與設定)

SP = P.SPECIES
ann = json.load(open(os.path.join(ROOT, "data/animalpose/ann/annotations/animalpose_test.json")))
imgs = {i["id"]: i for i in ann["images"]}
cand = [a for a in ann["annotations"] if f"/{SP}/" in imgs[a["image_id"]]["file_name"]
        and a["keypoints"][2] > 0 and a["keypoints"][5] > 0]
pick = random.Random(0).sample(cand, 8)
CL, CR, CG = (255, 0, 255), (0, 255, 255), (0, 255, 0)


def crop_tile(t, c, h, title):
    H, W = t.shape[:2]
    x0, y0, x1, y1 = int(max(0, c[0] - h)), int(max(0, c[1] - .75 * h)), int(min(W, c[0] + h)), int(min(H, c[1] + .75 * h))
    t = cv2.resize(t[y0:y1, x0:x1], (360, int(360 * (y1 - y0) / max(1, x1 - x0))), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(t, (0, 0), (360, 22), (0, 0, 0), -1)
    cv2.putText(t, title, (5, 16), 0, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return t


rows = []
for a in pick:
    info = imgs[a["image_id"]]
    bgr = cv2.imread(os.path.join(ROOT, "data/animalpose/test_images/x", info["file_name"]))
    H, W = bgr.shape[:2]
    k = a["keypoints"]; gL, gR = (k[0], k[1]), (k[3], k[4])
    x, y, w, h = a["bbox"]
    an = [dict(det_score=1.0, box=[x, y, x + w, y + h], mask=np.ones((H, W), bool))]
    P.sam2.set_image(bgr)
    P.keypoints(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), an)
    P.eye_masks(an, H, W)
    e = an[0]["eyes"]
    iod = P.dist(gL, gR); c = ((gL[0] + gR[0]) / 2, (gL[1] + gR[1]) / 2); hw = max(1.6 * iod, 30)
    big = max(1, int(round(iod / 25)))
    t0 = bgr.copy()
    for g, col in ((gL, CL), (gR, CR)):
        cv2.drawMarker(t0, tuple(map(int, g)), col, cv2.MARKER_CROSS, 6 * big + 6, big)
    t1 = bgr.copy(); err = []
    for s, g, col in (("left", gL, CL), ("right", gR, CR)):
        p = e[s]["kp"]; err.append(P.dist(p, g) / iod)
        cv2.drawMarker(t1, tuple(map(int, g)), CG, cv2.MARKER_CROSS, 6 * big + 6, 1)
        cv2.circle(t1, tuple(map(int, map(round, p))), 2 * big + 1, col, -1)
    t2 = bgr.copy(); err2 = []
    for s, g, col in (("left", gL, CL), ("right", gR, CR)):
        cv2.drawMarker(t2, tuple(map(int, g)), CG, cv2.MARKER_CROSS, 6 * big + 6, 1)
        if "mask" in e[s]:
            cs, _ = cv2.findContours(e[s]["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(t2, cs, -1, col, 1)
            q = e[s]["centroid"]; err2.append(P.dist(q, g) / iod)
            cv2.drawMarker(t2, tuple(map(int, map(round, q))), col, cv2.MARKER_TILTED_CROSS, 4 * big + 4, big)
    rows.append([crop_tile(t0, c, hw, f"GT (Animal-Pose)  IOD={iod:.0f}px"),
                 crop_tile(t1, c, hw, f"ViTPose kp   err/IOD={np.mean(err):.3f}"),
                 crop_tile(t2, c, hw, f"SAM2 mask+centroid  err/IOD={np.mean(err2):.3f}" if err2 else "SAM2: no valid mask")])
    print(info["file_name"], f"kp {np.mean(err):.3f}", f"sam2 {np.mean(err2):.3f}" if err2 else "sam2 fail")
lines = []
for r in rows:
    hh = max(t.shape[0] for t in r)
    lines.append(np.hstack([cv2.copyMakeBorder(t, 0, hh - t.shape[0] + 4, 0, 4, cv2.BORDER_CONSTANT) for t in r]))
leg = np.zeros((26, lines[0].shape[1], 3), np.uint8)
cv2.putText(leg, "magenta = animal's LEFT eye, yellow = RIGHT eye, green + = GT; dot = keypoint, x = mask centroid",
            (6, 18), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
os.makedirs(os.path.join(ROOT, "docs/figs"), exist_ok=True)
out = os.path.join(ROOT, "docs/figs", f"exp_b_eye_compare_{SP}.jpg")
cv2.imwrite(out, np.vstack([leg] + lines), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("->", out)
