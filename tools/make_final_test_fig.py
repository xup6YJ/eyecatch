"""最終測試比較圖 -> docs/figs/final_test_gt_vs_pred.jpg

左欄：使用者盲標的 GT；右欄：pipeline 的 SAM 2 眼睛 mask 質心（主要結果，不畫 keypoint）。
兩欄畫法相同：黃 + = 右眼、洋紅 + = 左眼、黃線 = 兩兩右眼距離（R-R）；同一隻貓在兩欄用同一個代號（A、B…）。
右欄另畫每隻貓的細輪廓與可信度（high / medium / not measurable）。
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


def cross(im, p, col, s, t):
    x, y = int(round(p[0])), int(round(p[1]))
    cv2.line(im, (x - s, y), (x + s, y), (0, 0, 0), t + 2, cv2.LINE_AA)
    cv2.line(im, (x, y - s), (x, y + s), (0, 0, 0), t + 2, cv2.LINE_AA)
    cv2.line(im, (x - s, y), (x + s, y), col, t, cv2.LINE_AA)
    cv2.line(im, (x, y - s), (x, y + s), col, t, cv2.LINE_AA)


def tag(im, xy, text, col):
    (w, h), _ = cv2.getTextSize(text, FONT, 0.55, 1)
    x, y = max(0, int(xy[0])), max(h + 6, int(xy[1]))
    cv2.rectangle(im, (x, y - h - 6), (x + w + 8, y + 2), col, -1)
    cv2.putText(im, text, (x + 4, y - 3), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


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

    # ---- left: GT
    rights = [S(a["right"]) for a in anns if a.get("right")]
    for p, q in itertools.combinations(rights, 2):
        cv2.line(L, tuple(map(int, p)), tuple(map(int, q)), YELLOW, 2, cv2.LINE_AA)
    for a in anns:
        x, y, w, h = [v * sc for v in a["bbox"]]
        lab = letter[a["ann_id"]] + ("" if a.get("right") or a.get("left") else (" no face" if not a.get("face_visible") else " eyes not visible"))
        tag(L, (x, y), lab, WHITE)
        if a.get("right"):
            cross(L, S(a["right"]), YELLOW, 8, 2)
        if a.get("left"):
            cross(L, S(a["left"]), MAGENTA, 8, 2)

    # ---- right: pipeline, centroid only
    conf = {p["animal"]: (p["confidence"] if p["measurable"] else None) for p in pred["per_animal"]}
    for k, (an, cr) in enumerate(zip(pred["animals"], pred["coco_results"])):
        m = mask_utils.decode(cr["segmentation"]).astype(np.uint8)
        m = cv2.resize(m, (R.shape[1], R.shape[0]), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = CAT_COLS[k % len(CAT_COLS)] if conf.get(k) else GREY
        cv2.drawContours(R, cs, -1, col, 2, cv2.LINE_AA)
    meas_r = {}
    for k, an in enumerate(pred["animals"]):
        if not conf.get(k):
            continue
        e = an["eyes"]
        if e["right"].get("centroid"):
            meas_r[k] = S(e["right"]["centroid"])
    for (a, b) in itertools.combinations(sorted(meas_r), 2):
        cv2.line(R, tuple(map(int, meas_r[a])), tuple(map(int, meas_r[b])), YELLOW, 2, cv2.LINE_AA)
    for k, an in enumerate(pred["animals"]):
        x0, y0 = an["box"][0] * sc, an["box"][1] * sc
        c = conf.get(k)
        tag(R, (x0, y0), f"{pred2letter[k]} {c}" if c else f"{pred2letter[k]} not measurable",
            CAT_COLS[k % len(CAT_COLS)] if c else GREY)
        if c:
            for side, col in (("right", YELLOW), ("left", MAGENTA)):
                if an["eyes"][side].get("centroid"):
                    cross(R, S(an["eyes"][side]["centroid"]), col, 8, 2)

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
cv2.putText(legend, "Distances in px. Same letter = same cat in both columns.", (530, 18), FONT, 0.5, GREY, 1, cv2.LINE_AA)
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
