"""最終測試比較圖 -> docs/figs/final_test_gt_vs_pred.jpg

左欄：使用者盲標的 GT（黃 + = 右眼、洋紅 + = 左眼、黃線 = 兩兩右眼距離；看不到臉 / 眼睛時標註文字）。
右欄：pipeline 的標註圖（outputs/<PIPELINE_VERSION>_cat/vis，預設 v3.1）。
圖片：前 4 列 = 全部 4 對可報告 R–R 的圖；後 2 列 = 失敗案例（身分錯置 333772、閉眼 187236）。

用法: python tools/make_final_test_fig.py   （需先跑 pipeline.py 產生 vis，並有 data/coco/val_ge2 原圖）
"""
import itertools
import json
import os

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
VER = os.environ.get("PIPELINE_VERSION", "v3.1")
IDS = [402473, 413395, 551815, 555705, 333772, 187236]
W = 520
HEAD = 24
YELLOW, MAGENTA, RED = (0, 230, 255), (255, 0, 255), (40, 40, 230)  # BGR

gt = json.load(open(os.path.join(ROOT, "samples/gt/cat_val_eyes_gt.json")))["annotations"]


def header(img, text):
    bar = np.zeros((HEAD, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def cross(im, p, col, s=9, t=3):
    x, y = int(round(p[0])), int(round(p[1]))
    cv2.line(im, (x - s, y), (x + s, y), col, t, cv2.LINE_AA)
    cv2.line(im, (x, y - s), (x, y + s), col, t, cv2.LINE_AA)


def gt_panel(iid):
    im = cv2.imread(os.path.join(ROOT, "data/coco/val_ge2", f"{iid:012d}.jpg"))
    anns = [a for a in gt if a["image_id"] == iid]
    rights = [a["right"] for a in anns if a.get("right")]
    for p, q in itertools.combinations(rights, 2):
        cv2.line(im, tuple(map(int, p)), tuple(map(int, q)), YELLOW, 2, cv2.LINE_AA)
    for a in anns:
        if a.get("right"):
            cross(im, a["right"], YELLOW)
        if a.get("left"):
            cross(im, a["left"], MAGENTA)
        if not a.get("right") and not a.get("left"):
            x, y, w, h = a["bbox"]
            txt = "no face" if not a.get("face_visible") else "no eyes"
            cv2.putText(im, txt, (int(x + w / 2) - 30, int(y + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2, cv2.LINE_AA)
    return im


rows = []
for iid in IDS:
    left = gt_panel(iid)
    right = cv2.imread(os.path.join(ROOT, "outputs", f"{VER}_cat", "vis", f"val2017_{iid}.jpg"))
    assert left is not None and right is not None, iid
    left = cv2.resize(left, (W, round(left.shape[0] * W / left.shape[1])))
    right = cv2.resize(right, (W, round(right.shape[0] * W / right.shape[1])))
    left = header(left, f"Human GT (blind)  {iid}")
    right = header(right, f"Pipeline {VER}  (kp / centroid)")
    rows.append(np.hstack([left, np.zeros((left.shape[0], 4, 3), np.uint8), right]))
out = os.path.join(ROOT, "docs/figs/final_test_gt_vs_pred.jpg")
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("->", os.path.abspath(out))
