"""最終測試比較圖 -> docs/figs/final_test_gt_vs_pred.jpg

左欄：使用者盲標的 GT；右欄：pipeline 的 SAM 2 眼睛 mask 質心（主要結果，不畫 keypoint）。
兩欄畫法相同：黃 + = 右眼、洋紅 + = 左眼、黃線 = 兩兩右眼距離（R-R）；同一隻貓在兩欄用同一個代號（A、B…）。
兩欄都畫每隻貓的細輪廓（左 = COCO GT、右 = pipeline），同一隻貓同一個顏色；右欄另標可信度（high / medium / not measurable，灰色 = 未通過閘門）。
每列下方的說明條列出 GT 與預測的距離（px），數字不疊在圖上。
圖片：前 4 列 = 全部 4 對可報告 R-R 的圖；後 2 列 = 失敗案例（身分錯置 333772、閉眼 187236）。

用法: python tools/make_final_test_fig.py
需要：outputs/<PIPELINE_VERSION>_cat/{json,final_test.csv,final_test_pairs.csv}（預設 v3.1）與 data/coco/val_ge2 原圖。
"""
import itertools
import json
import os
import string

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
VER = os.environ.get("PIPELINE_VERSION", "v3.1")
OUT = os.path.join(ROOT, "outputs", f"{VER}_cat")
IDS = [402473, 413395, 551815, 555705, 333772, 187236]
NOTES = {  # 失敗案例的說明（其餘列自動產生）
    333772: "Failure: two cats merged into one detection; eyes of the black cat assigned to the white cat's outline",
    187236: "Failure: annotator saw no face (sleeping, eyes closed), but cat B passed the gate",
}
W, GAP, FONT = 520, 6, cv2.FONT_HERSHEY_SIMPLEX
YELLOW, MAGENTA, WHITE, GREY = (0, 230, 255), (255, 0, 255), (255, 255, 255), (150, 150, 150)
CAT_COLS = [(80, 200, 120), (255, 170, 60), (60, 140, 255), (200, 120, 255)]  # 輪廓顏色（BGR）
BG = (30, 30, 30)

gt = json.load(open(os.path.join(ROOT, "samples/gt/cat_val_eyes_gt.json")))["annotations"]
ft = pd.read_csv(os.path.join(OUT, "final_test.csv"))
fp = pd.read_csv(os.path.join(OUT, "final_test_pairs.csv"))
coco = COCO(os.path.join(ROOT, "data/coco/annotations/instances_val2017.json"))


def outline(im, m, col):
    m = cv2.resize(m.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(im, cs, -1, col, 2, cv2.LINE_AA)
    ys, xs = np.nonzero(m)
    return (xs.mean(), ys.mean()) if len(xs) else (0, 0)


def head_xy(pts, fallback, iod):
    """代號位置：兩眼中點往上 0.9 個雙眼距離；沒有眼睛時用輪廓中心。"""
    pts = [p for p in pts if p is not None]
    if not pts:
        return fallback
    x = np.mean([p[0] for p in pts]); y = min(p[1] for p in pts)
    return (x, y - max(18, 0.9 * iod))


def cross(im, p, col, s, t):
    x, y = int(round(p[0])), int(round(p[1]))
    cv2.line(im, (x - s, y), (x + s, y), (0, 0, 0), t + 2, cv2.LINE_AA)
    cv2.line(im, (x, y - s), (x, y + s), (0, 0, 0), t + 2, cv2.LINE_AA)
    cv2.line(im, (x - s, y), (x + s, y), col, t, cv2.LINE_AA)
    cv2.line(im, (x, y - s), (x, y + s), col, t, cv2.LINE_AA)


def tag(im, xy, text, col):
    (w, h), _ = cv2.getTextSize(text, FONT, 0.55, 1)
    x = int(min(max(0, xy[0] - (w + 8) / 2), im.shape[1] - w - 8))
    y = int(min(max(h + 6, xy[1]), im.shape[0] - 4))
    cv2.rectangle(im, (x, y - h - 6), (x + w + 8, y + 2), col, -1)
    OCC.append((x, y - h - 6, x + w + 8, y + 2))
    cv2.putText(im, text, (x + 4, y - 3), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


OCC = []   # 目前面板已被佔用的矩形 (x0, y0, x1, y1)：眼睛標記、代號、距離標籤


def _hit(r):
    return any(not (r[2] < o[0] or r[0] > o[2] or r[3] < o[1] or r[1] > o[3]) for o in OCC)


def occupy_point(p, s=10):
    OCC.append((p[0] - s, p[1] - s, p[0] + s, p[1] + s))


def dlabel(im, xy, text, offsets):
    """在影像上標距離（黑底白字）。依序嘗試 offsets 中的 (dx, dy)，取第一個不與已佔用區域重疊的位置"""
    (w, h), _ = cv2.getTextSize(text, FONT, 0.5, 1)
    best = None
    for dx, dy in offsets:
        x = int(min(max(2, xy[0] + dx - w / 2 - 4), im.shape[1] - w - 10))
        y = int(min(max(h + 6, xy[1] + dy), im.shape[0] - 6))
        r = (x, y - h - 5, x + w + 8, y + 4)
        if best is None:
            best = r
        if not _hit(r):
            best = r
            break
    x0, y0, x1, y1 = best
    OCC.append(best)
    cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.rectangle(im, (x0, y0), (x1, y1), YELLOW if text.startswith("R-R") else WHITE, 1)
    cv2.putText(im, text, (x0 + 4, y1 - 4), FONT, 0.5, WHITE, 1, cv2.LINE_AA)


RR_OFF = [(0, -16), (0, 30), (0, -40), (0, 54), (-70, -16), (70, -16), (-70, 30), (70, 30)]
IOD_OFF = [(0, 50), (0, 74), (0, -46), (-60, 50), (60, 50), (0, 98), (-95, 10), (95, 10), (-95, 40), (95, 40), (-95, -30), (95, -30)]


def bar(text_lines, width, h_line=22, col=WHITE, size=0.5):
    b = np.full((h_line * len(text_lines) + 6, width, 3), BG, np.uint8)
    for i, t in enumerate(text_lines):
        cv2.putText(b, t, (8, 17 + i * h_line), FONT, size, col, 1, cv2.LINE_AA)
    return b


def panels(iid):
    img = cv2.imread(os.path.join(ROOT, "data/coco/val_ge2", f"{iid:012d}.jpg"))
    pred = json.load(open(os.path.join(OUT, "json", f"val2017_{iid}.json")))
    sc = W / img.shape[1]
    S = lambda p: (p[0] * sc, p[1] * sc)  # noqa: E731
    L = cv2.resize(img, (W, round(img.shape[0] * sc)))
    R = L.copy()
    anns = sorted([a for a in gt if a["image_id"] == iid], key=lambda a: a["bbox"][0])
    rows = ft[ft.image_id == iid].set_index("ann_id")
    letter = {a["ann_id"]: string.ascii_uppercase[i] for i, a in enumerate(anns)}
    pred2letter = {int(r.pred_idx): letter[aid] for aid, r in rows.iterrows() if r.detected and not pd.isna(r.pred_idx)}
    extra = iter(string.ascii_uppercase[len(anns):])
    for k in range(len(pred["animals"])):
        pred2letter.setdefault(k, next(extra))

    # ---- left: GT（COCO GT 輪廓 + 盲標眼睛）
    col_of = {letter[a["ann_id"]]: CAT_COLS[i % len(CAT_COLS)] for i, a in enumerate(anns)}
    rights = [S(a["right"]) for a in anns if a.get("right")]
    labels = []
    for a in anns:
        col = col_of[letter[a["ann_id"]]]
        cen = outline(L, coco.annToMask(coco.anns[a["ann_id"]]), col)
        eyes = [S(a[k]) for k in ("right", "left") if a.get(k)]
        iod = np.hypot(*np.subtract(*eyes)) if len(eyes) == 2 else 20
        lab = letter[a["ann_id"]] + ("" if eyes else (" no face" if not a.get("face_visible") else " eyes not visible"))
        labels.append((head_xy(eyes, cen, iod), lab, col))
    OCC.clear()
    for p, q in itertools.combinations(rights, 2):
        cv2.line(L, tuple(map(int, p)), tuple(map(int, q)), YELLOW, 2, cv2.LINE_AA)
    for a in anns:
        if a.get("right"):
            cross(L, S(a["right"]), YELLOW, 8, 2)
        if a.get("left"):
            cross(L, S(a["left"]), MAGENTA, 8, 2)
    for a in anns:
        for k in ("right", "left"):
            if a.get(k):
                occupy_point(S(a[k]))
    for xy, lab, col in labels:
        tag(L, xy, lab, col)
    for p, q in itertools.combinations(rights, 2):
        dlabel(L, ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), f"R-R {np.hypot(p[0] - q[0], p[1] - q[1]) / sc:.0f} px", RR_OFF)
    for a in anns:
        if a.get("right") and a.get("left"):
            r_, l_ = a["right"], a["left"]
            mid = S(((r_[0] + l_[0]) / 2, max(r_[1], l_[1])))
            dlabel(L, mid, f"IOD {np.hypot(r_[0] - l_[0], r_[1] - l_[1]):.0f} px", IOD_OFF)

    # ---- right: pipeline, centroid only
    conf = {p["animal"]: (p["confidence"] if p["measurable"] else None) for p in pred["per_animal"]}
    pcol = {k: col_of.get(pred2letter[k], CAT_COLS[k % len(CAT_COLS)]) if conf.get(k) else GREY for k in range(len(pred["animals"]))}
    cen = {k: outline(R, mask_utils.decode(cr["segmentation"]), pcol[k]) for k, cr in enumerate(pred["coco_results"])}
    meas_r = {k: S(an["eyes"]["right"]["centroid"]) for k, an in enumerate(pred["animals"])
              if conf.get(k) and an["eyes"]["right"].get("centroid")}
    OCC.clear()
    for (a, b) in itertools.combinations(sorted(meas_r), 2):
        cv2.line(R, tuple(map(int, meas_r[a])), tuple(map(int, meas_r[b])), YELLOW, 2, cv2.LINE_AA)
    labels = []
    for k, an in enumerate(pred["animals"]):
        c = conf.get(k)
        eyes = [S(an["eyes"][sd]["kp"]) for sd in ("right", "left")]  # 只用來放代號
        iod = np.hypot(*np.subtract(*eyes))
        labels.append((head_xy(eyes, cen[k], iod), f"{pred2letter[k]} {c}" if c else f"{pred2letter[k]} not measurable", pcol[k]))
        if c:
            for side, col in (("right", YELLOW), ("left", MAGENTA)):
                if an["eyes"][side].get("centroid"):
                    cross(R, S(an["eyes"][side]["centroid"]), col, 8, 2)
    for k, an in enumerate(pred["animals"]):
        if conf.get(k):
            for sd in ("right", "left"):
                if an["eyes"][sd].get("centroid"):
                    occupy_point(S(an["eyes"][sd]["centroid"]))
    for xy, lab, col in labels:
        tag(R, xy, lab, col)
    for (a, b) in itertools.combinations(sorted(meas_r), 2):
        p, q = meas_r[a], meas_r[b]
        dlabel(R, ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), f"R-R {np.hypot(p[0] - q[0], p[1] - q[1]) / sc:.0f} px", RR_OFF)
    for k, an in enumerate(pred["animals"]):
        er, el = an["eyes"]["right"].get("centroid"), an["eyes"]["left"].get("centroid")
        if conf.get(k) and er and el:
            dlabel(R, S(((er[0] + el[0]) / 2, max(er[1], el[1]))), f"IOD {np.hypot(er[0] - el[0], er[1] - el[1]):.0f} px", IOD_OFF)

    # ---- numbers (centroid, px)
    nums = []
    for aid, r in sorted(rows.iterrows(), key=lambda t: letter[t[0]]):
        if r.gt_both and r.gate and not pd.isna(r.centroid_iod):
            nums.append(f"{letter[aid]}: IOD GT {r.iod_gt:.1f} / pred {r.centroid_iod:.1f}")
    for _, r in fp[(fp.image_id == iid) & (fp.both_gate == True)].iterrows():  # noqa: E712
        nums.append(f"R-R {'-'.join(sorted((letter[r.a], letter[r.b])))}: GT {r.rr_gt:.1f} / pred {r.centroid_rr:.1f} (err {abs(r.centroid_rr_rel):.1%})")
    return L, R, nums


W2 = 2 * W + GAP
title = np.full((30, W2, 3), BG, np.uint8)
cv2.putText(title, "Human GT (blind annotation)", (8, 21), FONT, 0.62, WHITE, 1, cv2.LINE_AA)
cv2.putText(title, "Pipeline: SAM 2 eye-mask centroid", (W + GAP + 8, 21), FONT, 0.62, WHITE, 1, cv2.LINE_AA)
legend = np.full((26, W2, 3), BG, np.uint8)
cross(legend, (16, 13), YELLOW, 6, 2); cv2.putText(legend, "right eye", (28, 18), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
cross(legend, (126, 13), MAGENTA, 6, 2); cv2.putText(legend, "left eye", (138, 18), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
cv2.line(legend, (230, 13), (260, 13), YELLOW, 2, cv2.LINE_AA); cv2.putText(legend, "right eye to right eye (R-R)", (268, 18), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
cv2.putText(legend, "Distances in px. Same letter = same cat.", (530, 18), FONT, 0.5, GREY, 1, cv2.LINE_AA)
blocks = [title, legend]
for i, iid in enumerate(IDS):
    L, R, nums = panels(iid)
    h = max(L.shape[0], R.shape[0])
    row = np.full((h, W2, 3), BG, np.uint8)
    row[:L.shape[0], :W] = L
    row[:R.shape[0], W + GAP:] = R
    head = bar([f"({i + 1}) COCO val {iid}"], W2, 24, WHITE, 0.55)
    lines = [NOTES[iid]] if iid in NOTES else []
    lines += ["   ".join(nums)] if nums else []
    foot = bar(lines or ["(no measurable pair)"], W2, 22, (180, 230, 255), 0.5)
    blocks += [np.full((10, W2, 3), BG, np.uint8), head, row, foot]
dst = os.path.join(ROOT, "docs/figs/final_test_gt_vs_pred.jpg")
cv2.imwrite(dst, np.vstack(blocks), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("->", os.path.abspath(dst))
