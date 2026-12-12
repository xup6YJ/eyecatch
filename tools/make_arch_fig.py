"""繪製系統架構圖 -> docs/architecture.png

設計目標：一讀就懂。主流程 5 步由左到右，每步 = 白話標題 + 使用的模型 + 真實範例縮圖 + 對應題號；
門檻等細節放在 docs/architecture.md 的表格，不放進圖裡。
範例：COCO val 551815（兩隻貓），pipeline 輸出 samples/json/val2017_551815.json。

用法: python tools/make_arch_fig.py
"""
import json
import os

import cv2
import matplotlib
import numpy as np
from pycocotools import mask as mask_utils

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
IMG = os.path.join(ROOT, "samples", "images", "000000551815.jpg")
RES = os.path.join(ROOT, "samples", "json", "val2017_551815.json")

for fam in ("Noto Sans CJK TC", "Noto Serif CJK TC", "AR PL UKai TW MBE"):
    if any(fam == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False

YMAX = 66
EDGE, INK, SUB = "#3C4650", "#1d2329", "#55606b"
CAT_COL = [(230, 75, 75), (70, 130, 230)]  # RGB：#0 紅、#1 藍
STEP_BG = ["#DCEBDD", "#DCEBDD", "#FBE7C6", "#DCEBDD", "#F4D9E4"]

# ---------------------------------------------------------------- 範例縮圖
img = cv2.cvtColor(cv2.imread(IMG), cv2.COLOR_BGR2RGB)
res = json.load(open(RES))
H, W = img.shape[:2]
masks = [mask_utils.decode(r["segmentation"]).astype(bool) for r in res["coco_results"]]
A = res["animals"]
T = max(2, W // 220)  # 線寬


def pt(p):
    return int(round(p[0])), int(round(p[1]))


def thumb_outline():
    out = img.copy()
    for m, c in zip(masks, CAT_COL):
        out[m] = (0.55 * out[m] + 0.45 * np.array(c)).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, c, T + 1)
    for i, a in enumerate(A):
        x0, y0 = pt(a["box"][:2])
        cv2.putText(out, f"#{i}", (x0 + 8, y0 + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, CAT_COL[i], 4)
    return out


def face_crop():
    """兩隻貓的臉部區域（含眼、鼻），供步驟 2–5 共用同一視角。"""
    ps = np.array([a["eyes"][s]["kp"] for a in A for s in ("left", "right")] + [a["nose"]["kp"] for a in A])
    x0, y0 = ps.min(0) - [70, 80]
    x1, y1 = ps.max(0) + [70, 80]
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(W, int(x1)), min(H, int(y1))
    return x0, y0, x1, y1


def thumb_kp():
    out = img.copy()
    for i, a in enumerate(A):
        for s, col in (("left", (255, 230, 0)), ("right", (0, 230, 120))):
            cv2.circle(out, pt(a["eyes"][s]["kp"]), 7, col, -1)
            cv2.circle(out, pt(a["eyes"][s]["kp"]), 7, (0, 0, 0), 1)
        cv2.circle(out, pt(a["nose"]["kp"]), 7, (255, 255, 255), -1)
        cv2.circle(out, pt(a["nose"]["kp"]), 7, (0, 0, 0), 1)
    return out


def thumb_gate():
    out = img.copy()
    for i, a in enumerate(A):
        x0, y0, x1, y1 = [int(v) for v in a["box"]]
        ok = a["measurable"]
        col = (40, 170, 60) if ok else (220, 50, 50)
        cv2.rectangle(out, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), col, T + 1)
        cv2.putText(out, f"#{i} OK" if ok else f"#{i} NO", (x0 + 12, y0 + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 4)
    return out


def thumb_eyes():
    out = img.copy()
    for a in A:
        for s in ("left", "right"):
            e = a["eyes"][s]
            bx = e["eye_box"]
            cv2.rectangle(out, (bx[0], bx[1]), (bx[2], bx[3]), (255, 0, 255), 2)
    return out


def thumb_measure():
    out = img.copy()
    pa = res["per_animal"]
    for i, a in enumerate(A):
        L, R = pt(a["eyes"]["left"]["centroid"]), pt(a["eyes"]["right"]["centroid"])
        cv2.line(out, L, R, (255, 255, 255), T + 1)
        for p in (L, R):
            cv2.circle(out, p, 5, (255, 255, 255), -1)
        mid = ((L[0] + R[0]) // 2 - 55, min(L[1], R[1]) - 28)
        txt = f"IOD {pa[i]['IOD_centroid_px']:.0f}px"
        cv2.putText(out, txt, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(out, txt, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    R0, R1 = pt(A[0]["eyes"]["right"]["centroid"]), pt(A[1]["eyes"]["right"]["centroid"])
    cv2.line(out, R0, R1, (255, 220, 0), T + 1)
    rr = res["right_eye_pairs"][0]["RR_centroid_px"]
    pos = ((R0[0] + R1[0]) // 2 - 60, max(R0[1], R1[1]) + 42)
    cv2.putText(out, f"R-R {rr:.0f}px", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5)
    cv2.putText(out, f"R-R {rr:.0f}px", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 220, 0), 2)
    return out


fx0, fy0, fx1, fy1 = face_crop()
face = lambda im: im[fy0:fy1, fx0:fx1]  # noqa: E731
thumbs = [thumb_outline(), face(thumb_kp()), thumb_gate(), face(thumb_eyes()), face(thumb_measure())]

# ---------------------------------------------------------------- 版面
STEPS = [
    ("①", "找出每一隻貓", "YOLO11x-seg 偵測\n+ SAM 2.1 精修輪廓", "[題 2] 動物輪廓"),
    ("②", "找眼睛和鼻子", "ViTPose++\n（AP-10K 動物模型）", "左眼 / 右眼 / 鼻 的點"),
    ("③", "這隻能量嗎？", "可量測性檢查\n正臉、夠大、眼睛在自己身上", "不能量的不報數字"),
    ("④", "把眼睛框出來", "SAM 2.1\n（以眼睛點為提示）", "[題 2] 眼睛 mask / 框"),
    ("⑤", "量距離", "取眼睛 mask 的中心點\n算像素距離", "[題 3] 雙眼距離 IOD\n[題 4] 兩隻右眼距離 R–R"),
]

fig = plt.figure(figsize=(18, 6.6), dpi=150)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 180)
ax.set_ylim(0, YMAX)
ax.axis("off")

ax.text(90, YMAX - 1.6, "EyeCatch 系統架構：一張照片 → 每隻貓的雙眼距離、任兩隻貓的右眼距離",
        ha="center", va="top", fontsize=17, weight="bold", color=INK)

# 輸入
ax.add_patch(FancyBboxPatch((2.5, 29), 11, 16, boxstyle="round,pad=0.4,rounding_size=1.5", fc="#E8EEF7", ec=EDGE, lw=1.3))
ax.text(8, 40.5, "輸入", ha="center", fontsize=13, weight="bold", color=INK)
ax.text(8, 34.5, "一張有\n≥2 隻貓\n的照片", ha="center", va="center", fontsize=10.5, color=SUB, linespacing=1.3)

CW, GAP, X0, Y0, CH = 29.5, 3.3, 17.5, 15.5, 43
for k, (num, title, how, out) in enumerate(STEPS):
    x = X0 + k * (CW + GAP)
    ax.add_patch(FancyBboxPatch((x, Y0), CW, CH, boxstyle="round,pad=0.4,rounding_size=1.8",
                                fc=STEP_BG[k], ec=EDGE, lw=1.4))
    ax.text(x + CW / 2, Y0 + CH - 1.6, f"{num} {title}", ha="center", va="top", fontsize=15, weight="bold", color=INK)
    ax.text(x + CW / 2, Y0 + CH - 7.4, how, ha="center", va="top", fontsize=10, color=SUB, linespacing=1.35)
    # 縮圖
    th = thumbs[k]
    tw, thh = CW - 3, 22
    r = min(tw / th.shape[1], thh / th.shape[0] * 1.0)
    w_, h_ = th.shape[1] * r, th.shape[0] * r
    cx, cy = x + CW / 2, Y0 + 18.3
    iax = fig.add_axes([(cx - w_ / 2) / 180, (cy - h_ / 2) / YMAX, w_ / 180, h_ / YMAX])
    iax.imshow(th)
    iax.set_xticks([]); iax.set_yticks([])
    for s in iax.spines.values():
        s.set_color(EDGE); s.set_linewidth(0.8)
    # 產出
    ax.text(x + CW / 2, Y0 + 3.2, out, ha="center", va="center", fontsize=10.5, weight="bold", color="#7a2a48",
            linespacing=1.3)
    # 箭頭
    xs = (13.9 + 0.4) if k == 0 else (x - GAP + 0.4)
    ax.add_patch(FancyArrowPatch((xs, Y0 + 21.5), (x - 0.5, Y0 + 21.5),
                                 arrowstyle="-|>", mutation_scale=20, lw=2, color=EDGE))

ax.text(X0 + 2.5 * CW + 2 * GAP, Y0 - 1.6,
        "縮圖為實際輸出（COCO val 551815）：① 紅/藍 = 兩隻貓；②④⑤ 為臉部放大；② 黃 = 左眼、綠 = 右眼、白 = 鼻（貓自己的左右）",
        ha="center", va="top", fontsize=9, color=SUB)

# 使用方式（底列）
y = 3.6
items = [("網頁  http://localhost:8000/", "登入 → 上傳照片 → 看結果"),
         ("API  /docs", "POST /v1/measure、/v1/visualize"),
         ("批次", "pipeline.py / tools/run_folder.py")]
ax.text(2.5, y + 4.4, "怎麼用", fontsize=12, weight="bold", color=INK, va="center")
for i, (t, s) in enumerate(items):
    bx = 12 + i * 33
    ax.add_patch(FancyBboxPatch((bx, y), 30, 8, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#DDE7EA", ec=EDGE, lw=1))
    ax.text(bx + 15, y + 5.6, t, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(bx + 15, y + 2.3, s, ha="center", va="center", fontsize=9, color=SUB)
ax.plot([12, 108], [y - 0.9, y - 0.9], color=EDGE, lw=1.2)
ax.text(60, y - 1.4, "三種入口都跑同一條 ①–⑤ 流程", ha="center", va="top", fontsize=9, color=SUB)
ax.add_patch(FancyArrowPatch((111.5, y + 4), (119, y + 4), arrowstyle="-|>", mutation_scale=16, lw=1.6, color=EDGE))
ax.add_patch(FancyBboxPatch((119.5, y), 58, 8, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#F4D9E4", ec=EDGE, lw=1))
ax.text(148.5, y + 5.6, "輸出", ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
ax.text(148.5, y + 2.3, "JSON / CSV（每隻 IOD、每對 R–R）+ 標註圖　·　Docker 一行啟動", ha="center", va="center",
        fontsize=9, color=SUB)

out = os.path.join(ROOT, "docs", "architecture.png")
fig.savefig(out, facecolor="white")
print("->", os.path.abspath(out))
