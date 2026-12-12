"""繪製系統架構圖 -> docs/architecture.png
用法: python tools/make_arch_fig.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for fam in ("Noto Sans CJK TC", "Noto Serif CJK TC", "AR PL UKai TW MBE"):
    if any(fam == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False

C = dict(io="#E8EEF7", model="#DCEBDD", check="#FBE7C6", out="#F4D9E4", val="#EDE4F5", api="#DDE7EA",
         edge="#3C4650")
fig, ax = plt.subplots(figsize=(17, 10.5), dpi=150)
ax.set_xlim(0, 170); ax.set_ylim(0, 105); ax.axis("off")


def box(x, y, w, h, title, body="", color="model", fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                fc=C[color], ec=C["edge"], lw=1.3))
    ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top", fontsize=fs, weight="bold", color="#1d2329")
    if body:
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=fs - 2.2, color="#2b333b", linespacing=1.35)
    return (x, y, w, h)


def arrow(a, b, label="", side="r2l", dashed=False, lx=0, ly=0):
    (ax0, ay0, aw, ah), (bx0, by0, bw, bh) = a, b
    if side == "r2l":
        p, q = (ax0 + aw + 0.4, ay0 + ah / 2), (bx0 - 0.4, by0 + bh / 2)
    elif side == "b2t":
        p, q = (ax0 + aw / 2, ay0 - 0.4), (bx0 + bw / 2, by0 + bh + 0.4)
    elif side == "t2b":
        p, q = (ax0 + aw / 2, ay0 + ah + 0.4), (bx0 + bw / 2, by0 - 0.4)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.4, color=C["edge"],
                                 linestyle=(0, (4, 3)) if dashed else "-", connectionstyle="arc3,rad=0"))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha="center", va="bottom", fontsize=8.5,
                color="#444", bbox=dict(fc="white", ec="none", pad=0.6))


ax.text(85, 103, "EyeCatch 系統架構（pipeline v3）— COCO 多隻貓：輪廓 / 眼睛分割 → 雙眼距離 IOD、兩兩右眼距離 R–R",
        ha="center", va="top", fontsize=14, weight="bold")

# --- API / Docker 層 ---
api = box(4, 84, 162, 11, "服務層：FastAPI（/health、POST /v1/measure，Swagger /docs，Basic / API-Key 驗證）  ·  Docker（CUDA 12.1，權重以 volume 掛載）",
          "批次模式：pipeline.py --all（COCO val+train ≥2 隻貓 512 張）  ·  tools/run_folder.py（任意資料夾 → CSV + 視覺化）", "api", fs=11)

# --- 主流程 ---
img = box(4, 58, 18, 16, "輸入影像", "RGB\n(COCO / 上傳)", "io")
yolo = box(28, 58, 24, 16, "YOLO11x-seg", "實例偵測 + 分割\nconf ≥ 0.25\n只取目標物種", "model")
sam_o = box(58, 64, 30, 14, "SAM 2.1-L（bbox prompt）", "輪廓精修\n與 YOLO mask IoU < 0.5 → 退回 YOLO", "model")
outline = box(94, 66, 26, 10, "動物輪廓 mask", "[題 2] 輪廓", "out")
pose = box(58, 40, 30, 16, "ViTPose++-H（AP-10K head）", "輸入 YOLO bbox\nL / R 眼、鼻 keypoint + score", "model")
gate = box(94, 37, 30, 22, "可量測性閘門（5 條件）", "雙眼 kp score ≥ 0.5\n鼻 kp score ≥ 0.5\nIOD ≥ 15 px\n正面度 IOD / 眼鼻距 ≥ 0.9\n雙眼落在自身輪廓內", "check")
sam_e = box(130, 40, 36, 16, "SAM 2.1-L（眼睛）", "prompt = kp 正點 + 方框\n半邊長 0.20·IOD（貓）\nmultimask，取含 kp 者", "model")
centers = box(130, 18, 36, 15, "眼睛中心（兩者並報、不混用）", "kp：ViTPose keypoint\ncentroid：眼睛 mask 質心\n[題 2] 眼睛框 = mask 外接框", "out")
meas = box(88, 18, 36, 15, "量測（像素，解剖學左右）", "[題 3] IOD = ‖L − R‖ (歐氏)\n[題 4] R–R = ‖R_i − R_j‖ (歐氏)\n每隻/每對 × {kp, centroid}", "out")

arrow(img, yolo)
arrow(yolo, sam_o, "bbox", lx=-1, ly=1)
arrow(sam_o, outline)
arrow(yolo, pose, "bbox", lx=-1, ly=-4)
arrow(pose, gate)
arrow(gate, sam_e, "附旗標", ly=0.5)
arrow(sam_e, centers, side="b2t")
ax.add_patch(FancyArrowPatch((130 - 0.4, 25.5), (124 + 0.4, 25.5), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=C["edge"]))
ax.add_patch(FancyArrowPatch((107, 66 - 0.4), (107, 59 + 0.4), arrowstyle="-|>", mutation_scale=14, lw=1.2,
                             color=C["edge"], linestyle=(0, (4, 3))))
ax.text(108, 62.4, "輪廓 mask", fontsize=8.5, color="#444", ha="left")

# --- 驗證 ---
ax.add_patch(FancyBboxPatch((4, 1.5), 78, 30, boxstyle="round,pad=0.4,rounding_size=1.6", fc="#FAF7FC", ec="#7d6a8c", lw=1.2,
                            linestyle=(0, (5, 3))))
ax.text(43, 30.2, "驗證（設計與結果見 README / docs/ablation_log.md）", ha="center", va="top", fontsize=11, weight="bold", color="#4a3a5a")
box(6, 16, 36, 10.5, "開發集：Animal-Pose test 貓 200 隻", "外部 GT、pHash 無洩漏\n2-fold CV 選方框與閘門門檻", "val", fs=9.5)
box(45, 16, 35, 10.5, "最終測試：COCO val 人工盲標", "17 張 / 35 隻；pipeline 凍結後\n只評一次（NME、MAPE、BA）", "val", fs=9.5)
box(6, 3.5, 36, 10.5, "精密度：水平翻轉一致性", "IOD 不變、L/R 互換\n（不作篩選，避免循環論證）", "val", fs=9.5)
box(45, 3.5, 35, 10.5, "人工排除（R–R 無物理意義）", "拼貼 11、鏡像 6、畫作 4 張\nconfigs/cat_exclusions.json", "val", fs=9.5)
ax.add_patch(FancyArrowPatch((82.5, 25.5), (88 - 0.4, 25.5), arrowstyle="<|-", mutation_scale=14, lw=1.2, color="#7d6a8c",
                             linestyle=(0, (4, 3))))

# 圖例
for k, (c, t) in enumerate((("io", "輸入"), ("model", "模型"), ("check", "品質檢查"), ("out", "輸出 / 量測"), ("val", "驗證"))):
    ax.add_patch(FancyBboxPatch((90 + k * 15.5, 4), 3, 3, boxstyle="round,pad=0.2", fc=C[c], ec=C["edge"]))
    ax.text(94.5 + k * 15.5, 5.5, t, va="center", fontsize=9.5)

out = os.path.join(ROOT, "docs", "architecture.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("->", os.path.abspath(out))
