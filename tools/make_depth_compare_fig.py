"""
深度模型視覺比較圖（README §7.3）：Depth Pro vs UniDepth v2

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


BOX = dict(boxstyle="round,pad=0.35", fc=(0, 0, 0, 0.72), ec="none")


def panel_text(ax, main, sub=None):
    """面板左下角的數字框：大字 = 重點，小字 = 補充"""
    ax.text(0.02, 0.03, main + ("" if sub is None else "\n" + sub), transform=ax.transAxes, ha="left", va="bottom",
            color="white", fontsize=12, fontweight="bold", linespacing=1.35, bbox=BOX)


def headers(fig, axs, names, note):
    for c, n in enumerate(names):
        axs[0, c].set_title(n, fontsize=14, fontweight="bold", pad=10)
    fig.text(0.5, 0.995, note, ha="center", va="top", fontsize=10, color="#444")


def row_label(ax, text):
    ax.text(-0.04, 0.5, text, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=10, color="#333")


def human():
    faces = pd.read_csv(os.path.join(HERE, "outputs/metric_depth/human_faces.csv"))
    ipd = pd.read_csv(os.path.join(HERE, "outputs/metric_depth_human/human_ipd_mm.csv"))
    h2 = faces[faces.subset == "H2"]
    top = h2[h2.frontal_ratio >= h2.frontal_ratio.quantile(0.75)]
    pick = top.sample(N, random_state=SEED)
    fig, axs = plt.subplots(N, 3, figsize=(14, 4.2 * N))
    for r, (_, f) in enumerate(pick.iterrows()):
        im = img(find(f.file))
        cx, cy = (f.Lx + f.Rx) / 2, (f.Ly + f.Ry) / 2
        s = max(6 * f.IPD_px, 80)
        x0, x1 = int(max(cx - s, 0)), int(min(cx + s, f.W)); y0, y1 = int(max(cy - s, 0)), int(min(cy + s, f.H))
        ds = {m: depth("outputs/metric_depth_human", m, f.image_id) for m, _ in MODELS}
        crop = np.concatenate([ds[m][0][y0:y1, x0:x1].ravel() for m, _ in MODELS])
        lo, hi = np.percentile(crop, [2, 98])
        ax = axs[r, 0]; ax.imshow(im[y0:y1, x0:x1])
        ax.plot([f.Lx - x0, f.Rx - x0], [f.Ly - y0, f.Ry - y0], "-o", color="#00e5ff", lw=2, ms=5)
        panel_text(ax, f"IPD {f.IPD_px:.0f} px", "reference ≈ 63 mm")
        for c, (m, name) in enumerate(MODELS, 1):
            q = ipd[(ipd.ann_id == f.ann_id) & (ipd.model == m)].iloc[0]
            ax = axs[r, c]; show_depth(ax, ds[m][0][y0:y1, x0:x1], lo, hi)
            ax.plot([f.Lx - x0, f.Rx - x0], [f.Ly - y0, f.Ry - y0], "-", color="#00e5ff", lw=2)
            panel_text(ax, f"IPD {q.IPD_mm:.0f} mm  (×{q.IPD_mm / 63:.2f})", f"Z {q.Z_m:.2f} m · f {q.f_px:.0f} px")
        for ax in axs[r]:
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        row_label(axs[r, 0], f"COCO train {f.image_id}")
    headers(fig, axs, ["GT: COCO eye annotation", "Depth Pro (selected)", "UniDepth v2"],
            "Human interpupillary distance as a ruler (≈ 63 mm). Depth shown as 1/Z: bright = near; same colour scale within a row.")
    fig.tight_layout(rect=(0.01, 0, 1, 0.985), h_pad=1.2, w_pad=0.6)
    p = os.path.join(OUT, "depth_compare_human.jpg"); fig.savefig(p, dpi=85); plt.close(fig)
    print(p)


def cat():
    pc = pd.read_csv(os.path.join(MOUT, "per_cat_mm.csv"))
    pr = pd.read_csv(os.path.join(MOUT, "pairs_mm.csv"))
    pc = pc[(pc.eye_def == "centroid") & (pc.split == "train2017")]
    pr = pr[(pr.eye_def == "centroid") & (pr.split == "train2017")]
    ids = pd.Series(sorted(pr.image_id.unique())).sample(N, random_state=SEED).tolist()
    fig, axs = plt.subplots(N, 3, figsize=(15, 4.0 * N))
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
                axs[r, c].plot(a.Rx, a.Ry, "o", color=cols[k % 4], ms=8, mec="k", mew=1.2)
                axs[r, c].annotate(f"#{int(a.animal)}", (a.Rx, a.Ry), xytext=(7, -7), textcoords="offset points",
                                   color=cols[k % 4], fontsize=11, fontweight="bold",
                                   bbox=dict(boxstyle="round,pad=0.15", fc=(0, 0, 0, 0.6), ec="none"))
        panel_text(axs[r, 0], "  ".join(f"#{int(a.animal)} {a.IOD_px:.0f} px" for _, a in cats.iterrows()), "IOD (pixels)")
        for c, (m, name) in enumerate(MODELS, 1):
            sdf = pc[(pc.image_id == iid) & (pc.model == m)].sort_values("animal")
            pp = pr[(pr.image_id == iid) & (pr.model == m)]
            main = "  ".join(f"#{int(a.animal)} {a['IOD_mm_r0.5']:.0f} mm" for _, a in sdf.iterrows())
            rr = " · ".join(f"R-R {q.RR_mm_3d / 10:.0f} cm" for _, q in pp.iterrows())
            sub = f"Z {' / '.join(f'{z:.1f}' for z in sdf['Z_r0.5'])} m · f {sdf.f_px.iloc[0]:.0f} px · {rr}"
            panel_text(axs[r, c], main, sub)
        for ax in axs[r]:
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        row_label(axs[r, 0], f"COCO train {iid}")
    headers(fig, axs, ["Image (no depth GT for cats)", "Depth Pro (selected)", "UniDepth v2"],
            "Random images with ≥ 2 measurable cats (seed 0). Dots = right eyes. Depth shown as 1/Z: bright = near; same colour scale within a row.")
    fig.tight_layout(rect=(0.01, 0, 1, 0.985), h_pad=1.2, w_pad=0.6)
    p = os.path.join(OUT, "depth_compare_cat.jpg"); fig.savefig(p, dpi=85); plt.close(fig)
    print(p)


if __name__ == "__main__":
    human()
    cat()
