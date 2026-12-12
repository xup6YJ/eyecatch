"""
深度模型視覺比較圖（README §7.10）：Depth Pro vs UniDepth v2

  docs/figs/depth_compare_human.jpg  人臉（絕對尺度）：第一欄 = GT（COCO 人工標注眼睛 + 文獻瞳距約 63 mm）
  docs/figs/depth_compare_cat.jpg    貓（相對深度）：第一欄 = 原圖 + pixel 量測（貓沒有深度 GT）
挑圖：固定種子 0 隨機抽（人臉取最正面四分位、貓取有 ≥2 隻可量測的圖），不挑好看的。
深度圖：同一列兩個模型共用色階（該列兩模型深度的 2–98 百分位），近 = 亮、遠 = 暗。

用法：WY_ROOT=<資料所在專案根目錄> python tools/make_depth_compare_fig.py
"""
import os
import numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("WY_ROOT", HERE)
# METRIC_DEPTH_DIR：深度推論結果；METRIC_OUT_DIR：tools/metric_distance_eval.py 的輸出（per_cat_mm / pairs_mm，依 pipeline 版本）
MDIR = os.environ.get("METRIC_DEPTH_DIR", os.path.join(HERE, "outputs/metric_depth"))
MOUT = os.environ.get("METRIC_OUT_DIR", MDIR)
MODELS = [("depthpro", "Depth Pro"), ("unidepth", "UniDepth v2")]
OUT = os.path.join(HERE, "docs/figs")
N, SEED = 4, 0
os.makedirs(OUT, exist_ok=True)


def img(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def find(fname):
    for d in ("data/coco/train_person", "data/coco/train_cat", "data/coco/val_ge2", "data/coco/train_sel"):
        p = os.path.join(ROOT, d, fname)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(fname)


def depth(sub, m, iid):
    z = np.load(os.path.join(HERE, sub, m, f"{iid}.npz"))
    return z["depth"].astype(np.float32), float(z["f_px"])


def show_depth(ax, d, lo, hi):
    ax.imshow(np.clip((1 / d - 1 / hi) / (1 / lo - 1 / hi), 0, 1), cmap="magma")  # 以 1/Z 顯示：近 = 亮


def human():
    faces = pd.read_csv(os.path.join(HERE, "outputs/metric_depth/human_faces.csv"))
    ipd = pd.read_csv(os.path.join(HERE, "outputs/metric_depth_human/human_ipd_mm.csv"))
    h2 = faces[faces.subset == "H2"]
    top = h2[h2.frontal_ratio >= h2.frontal_ratio.quantile(0.75)]
    pick = top.sample(N, random_state=SEED)
    fig, axs = plt.subplots(N, 3, figsize=(11, 3.3 * N))
    for r, (_, f) in enumerate(pick.iterrows()):
        im = img(find(f.file))
        cx, cy = (f.Lx + f.Rx) / 2, (f.Ly + f.Ry) / 2
        s = max(6 * f.IPD_px, 80)
        x0, x1 = int(max(cx - s, 0)), int(min(cx + s, f.W)); y0, y1 = int(max(cy - s, 0)), int(min(cy + s, f.H))
        ds = {m: depth("outputs/metric_depth_human", m, f.image_id) for m, _ in MODELS}
        crop = np.concatenate([ds[m][0][y0:y1, x0:x1].ravel() for m, _ in MODELS])
        lo, hi = np.percentile(crop, [2, 98])
        ax = axs[r, 0]; ax.imshow(im[y0:y1, x0:x1])
        ax.plot([f.Lx - x0, f.Rx - x0], [f.Ly - y0, f.Ry - y0], "c-", lw=1.5)
        ax.plot([f.Lx - x0, f.Rx - x0], [f.Ly - y0, f.Ry - y0], "co", ms=4)
        ax.set_title(f"GT: COCO eye keypoints\nIPD {f.IPD_px:.0f} px, reference ~63 mm", fontsize=9)
        for c, (m, name) in enumerate(MODELS, 1):
            q = ipd[(ipd.ann_id == f.ann_id) & (ipd.model == m)].iloc[0]
            ax = axs[r, c]; show_depth(ax, ds[m][0][y0:y1, x0:x1], lo, hi)
            ax.plot([f.Lx - x0, f.Rx - x0], [f.Ly - y0, f.Ry - y0], "c-", lw=1.5)
            ax.set_title(f"{name}: IPD {q.IPD_mm:.0f} mm (x{q.IPD_mm / 63:.2f})\nZ {q.Z_m:.2f} m, f {q.f_px:.0f} px", fontsize=9)
        for ax in axs[r]:
            ax.axis("off")
        axs[r, 0].text(0, -0.02, f"COCO train {f.image_id}", transform=axs[r, 0].transAxes, fontsize=7, va="top")
    fig.suptitle("Absolute scale check: human interpupillary distance (GT = COCO annotation, ~63 mm literature)\n"
                 "random frontal faces (seed 0); depth shown as 1/Z (bright = near), shared scale per row", fontsize=10)
    fig.tight_layout()
    p = os.path.join(OUT, "depth_compare_human.jpg"); fig.savefig(p, dpi=90); plt.close(fig)
    print(p)


def cat():
    pc = pd.read_csv(os.path.join(MOUT, "per_cat_mm.csv"))
    pr = pd.read_csv(os.path.join(MOUT, "pairs_mm.csv"))
    pc = pc[(pc.eye_def == "centroid") & (pc.split == "train2017")]
    pr = pr[(pr.eye_def == "centroid") & (pr.split == "train2017")]
    ids = pd.Series(sorted(pr.image_id.unique())).sample(N, random_state=SEED).tolist()
    fig, axs = plt.subplots(N, 3, figsize=(13, 3.6 * N))
    cols = ["#00e5ff", "#ffea00", "#76ff03", "#ff4081"]
    for r, iid in enumerate(ids):
        im = img(find(f"{iid:012d}.jpg"))
        ds = {m: depth("outputs/metric_depth", m, iid) for m, _ in MODELS}
        lo, hi = np.percentile(np.concatenate([ds[m][0].ravel() for m, _ in MODELS]), [2, 98])
        cats = pc[(pc.image_id == iid) & (pc.model == "depthpro")].sort_values("animal")
        axs[r, 0].imshow(im)
        for c in range(3):
            if c:
                show_depth(axs[r, c], ds[MODELS[c - 1][0]][0], lo, hi)
            for k, (_, a) in enumerate(cats.iterrows()):
                axs[r, c].plot(a.Rx, a.Ry, "o", color=cols[k % 4], ms=5, mec="k")
        lines0 = [f"#{a.animal}: IOD {a.IOD_px:.0f} px" for _, a in cats.iterrows()]
        axs[r, 0].set_title("Image (no depth GT for cats)\n" + ", ".join(lines0), fontsize=9)
        for c, (m, name) in enumerate(MODELS, 1):
            s = pc[(pc.image_id == iid) & (pc.model == m)].sort_values("animal")
            pp = pr[(pr.image_id == iid) & (pr.model == m)]
            t = ", ".join(f"#{a.animal}: {a['IOD_mm_r0.5']:.0f} mm @ {a['Z_r0.5']:.1f} m" for _, a in s.iterrows())
            rr = ", ".join(f"R-R {q.RR_mm_3d / 10:.0f} cm" for _, q in pp.iterrows())
            axs[r, c].set_title(f"{name} (f {s.f_px.iloc[0]:.0f} px)\nIOD {t}\n{rr}", fontsize=8)
        for ax in axs[r]:
            ax.axis("off")
        axs[r, 0].text(0, -0.02, f"COCO train {iid}", transform=axs[r, 0].transAxes, fontsize=7, va="top")
    fig.suptitle("Cats: depth / focal estimates of the two models (random images with >=2 measurable cats, seed 0)\n"
                 "dots = right eyes; depth shown as 1/Z (bright = near), shared scale per row", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.965))   # 留空間給總標題，避免蓋住第一列的子標題
    p = os.path.join(OUT, "depth_compare_cat.jpg"); fig.savefig(p, dpi=90); plt.close(fig)
    print(p)


if __name__ == "__main__":
    human()
    cat()
