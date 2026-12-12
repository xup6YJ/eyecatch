"""README 專案摘要的範例圖 -> docs/figs/summary_example.jpg
兩張 COCO val 圖的 pipeline 輸出（最終版本 v3.1）：彩色輪廓、眼睛中心（SAM 質心）、雙眼距離與右眼距離（px）、可信度。
用法：python tools/make_summary_fig.py   （需要 outputs/v3.1_cat/json 與 data/coco/val_ge2 原圖）
"""
import os, json, itertools
import numpy as np, cv2
from pycocotools import mask as mask_utils

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
VER = os.environ.get("PIPELINE_VERSION", "v3.1")
IDS = [402473, 413395]
W, FONT = 640, cv2.FONT_HERSHEY_SIMPLEX
YELLOW, MAGENTA, WHITE = (0, 230, 255), (255, 0, 255), (255, 255, 255)
COLS = [(80, 200, 120), (255, 170, 60), (60, 140, 255)]  # BGR
CONF = {"high": "high confidence", "medium": "medium confidence"}


def cross(im, p, col, s=9, t=2):
    x, y = int(round(p[0])), int(round(p[1]))
    for dx, dy in ((s, 0), (0, s)):
        cv2.line(im, (x - dx, y - dy), (x + dx, y + dy), (0, 0, 0), t + 2, cv2.LINE_AA)
        cv2.line(im, (x - dx, y - dy), (x + dx, y + dy), col, t, cv2.LINE_AA)


OCC = []   # 已被佔用的矩形，避免標籤互相遮住


def label(im, xy, text, border, fill=(0, 0, 0), fg=WHITE, size=0.55, offsets=((0, 0),)):
    (w, h), _ = cv2.getTextSize(text, FONT, size, 1)
    best = None
    for dx, dy in offsets:
        x = int(min(max(2, xy[0] + dx - w / 2 - 5), im.shape[1] - w - 12))
        y = int(min(max(h + 8, xy[1] + dy), im.shape[0] - 6))
        r = (x, y - h - 6, x + w + 10, y + 5)
        hit = any(not (r[2] < o[0] or r[0] > o[2] or r[3] < o[1] or r[1] > o[3]) for o in OCC)
        if best is None or not hit:
            best = (x, y)
        if not hit:
            break
    x, y = best
    OCC.append((x, y - h - 6, x + w + 10, y + 5))
    cv2.rectangle(im, (x, y - h - 6), (x + w + 10, y + 5), fill, -1)
    cv2.rectangle(im, (x, y - h - 6), (x + w + 10, y + 5), border, 1)
    cv2.putText(im, text, (x + 5, y), FONT, size, fg, 1, cv2.LINE_AA)


def panel(iid):
    img = cv2.imread(os.path.join(ROOT, "data/coco/val_ge2", f"{iid:012d}.jpg"))
    rep = json.load(open(os.path.join(ROOT, f"outputs/{VER}_cat/json/val2017_{iid}.json")))
    sc = W / img.shape[1]
    S = lambda p: (p[0] * sc, p[1] * sc)  # noqa: E731
    im = cv2.resize(img, (W, round(img.shape[0] * sc)))
    OCC.clear()
    per = {p["animal"]: p for p in rep["per_animal"]}
    order = sorted(range(len(rep["animals"])), key=lambda k: rep["animals"][k]["box"][0])
    name = {k: chr(65 + i) for i, k in enumerate(order)}
    for i, k in enumerate(order):                                   # 輪廓
        m = cv2.resize(mask_utils.decode(rep["coco_results"][k]["segmentation"]).astype(np.uint8), (im.shape[1], im.shape[0]),
                       interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ov = im.copy(); cv2.drawContours(ov, cs, -1, COLS[i], -1); im = cv2.addWeighted(ov, 0.18, im, 0.82, 0)
        cv2.drawContours(im, cs, -1, COLS[i], 2, cv2.LINE_AA)
    R = {k: S(rep["animals"][k]["eyes"]["right"]["centroid"]) for k in order if per[k]["measurable"]}
    for a, b in itertools.combinations(sorted(R), 2):               # 右眼距離
        cv2.line(im, tuple(map(int, R[a])), tuple(map(int, R[b])), YELLOW, 2, cv2.LINE_AA)
    for i, k in enumerate(order):
        e = rep["animals"][k]["eyes"]
        L_, R_ = S(e["left"]["centroid"]), S(e["right"]["centroid"])
        cross(im, R_, YELLOW); cross(im, L_, MAGENTA)
        for q in (L_, R_):
            OCC.append((q[0] - 12, q[1] - 12, q[0] + 12, q[1] + 12))
        top = min(L_[1], R_[1]); iod = np.hypot(L_[0] - R_[0], L_[1] - R_[1])
        conf = CONF.get(per[k].get("confidence"), "not measurable")
        label(im, ((L_[0] + R_[0]) / 2, top - max(26, 1.1 * iod)), f"{name[k]}: {conf}", COLS[i], fill=COLS[i], fg=(0, 0, 0))
        label(im, ((L_[0] + R_[0]) / 2, max(L_[1], R_[1]) + max(34, 1.0 * iod)), f"IOD {per[k]['IOD_centroid_px']:.0f} px", WHITE)
    for a, b in itertools.combinations(sorted(R), 2):
        p, q = R[a], R[b]
        rr = [x for x in rep["right_eye_pairs"] if {x["a"], x["b"]} == {a, b}][0]["RR_centroid_px"]
        label(im, ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), f"R-R ({name[a]}-{name[b]}) {rr:.0f} px", YELLOW,
              offsets=((0, -14), (0, 30), (0, -42), (0, 58), (-80, 30), (80, 30), (-80, -14), (80, -14), (0, 90), (0, -70), (120, 60), (-120, 60), (140, -40), (-140, -40), (0, 120)))
    return im


ims = [panel(i) for i in IDS]
h = max(i.shape[0] for i in ims)
row = np.hstack([cv2.copyMakeBorder(ims[0], 0, h - ims[0].shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)),
                 cv2.copyMakeBorder(ims[1], 0, h - ims[1].shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))])
leg = np.full((34, row.shape[1], 3), 255, np.uint8)
cross(leg, (18, 17), YELLOW); cv2.putText(leg, "right eye", (34, 23), FONT, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
cross(leg, (140, 17), MAGENTA); cv2.putText(leg, "left eye", (156, 23), FONT, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
cv2.line(leg, (258, 17), (292, 17), YELLOW, 3, cv2.LINE_AA); cv2.putText(leg, "right eye to right eye (R-R)", (300, 23), FONT, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
cv2.putText(leg, "coloured outline = one cat; distances in pixels", (590, 23), FONT, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
out = os.path.join(ROOT, "docs/figs/summary_example.jpg")
cv2.imwrite(out, np.vstack([leg, row]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("->", out)
